"""The services this proxy knows, from its config file and its database, and which of them a session gets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.models.agent_session import SessionStanding
from litellm.models.service import StoredService
from litellm.types.proxy.services import (
    SERVICE_PATH_PREFIX,
    ServiceAccess,
    ServiceDefinition,
    ServiceListing,
    ServiceStatus,
)

_CONFIG: Final = TypeAdapter(tuple[ServiceDefinition, ...])


@dataclass(frozen=True, slots=True)
class Service:
    service_id: str
    definition: ServiceDefinition


def parse_config_services(raw: object) -> Mapping[str, Service]:
    """The ``services`` list of a config file. A mistake in it stops the proxy, so no rule is ever silently lost."""
    definitions: Final = _CONFIG.validate_python(raw or ())
    named: Final = {definition.name: definition for definition in definitions}
    if len(named) != len(definitions):
        raise ValueError("services in the config file: two of them have the same name")
    return MappingProxyType({name: Service(f"config:{name}", definition) for name, definition in named.items()})


def read_stored_service(row: StoredService) -> Service | None:
    try:
        described: Final = {**row.settings, **row.model_dump(exclude={"service_id", "settings"})}
        return Service(row.service_id, ServiceDefinition.model_validate(described))
    except ValidationError as error:
        verbose_proxy_logger.error(
            "Stored service %s is not usable: %s fields are wrong", row.name, error.error_count()
        )
        return None


def granted_names(standing: SessionStanding) -> frozenset[str]:
    """What the agent and the team are both given. A person's own list only narrows it, as with models."""
    shared: Final = frozenset(standing.agent_services) & frozenset(standing.team_services)
    return shared & frozenset(standing.person_services) if standing.person_services else shared


def usable_services(
    standing: SessionStanding, configured: Mapping[str, Service], asked: Sequence[str] | None = None
) -> Mapping[str, Service]:
    names: Final = granted_names(standing) if asked is None else granted_names(standing) & frozenset(asked)
    stored_names: Final = frozenset(row.name for row in standing.stored_services)
    for name in sorted(names & stored_names & configured.keys()):
        verbose_proxy_logger.error("Service %s is in the config file and in the database, so neither is used", name)
    stored: Final = tuple(
        service
        for row in standing.stored_services
        if row.name in names - configured.keys() and (service := read_stored_service(row)) is not None
    )
    known: Final = {
        **{service.definition.name: service for service in stored},
        **{name: configured[name] for name in names & configured.keys() - stored_names},
    }
    return MappingProxyType({name: known[name] for name in sorted(known) if known[name].definition.enabled})


def base_url(name: str) -> str:
    return f"{SERVICE_PATH_PREFIX}/{name}"


def service_access(asked: Sequence[str], usable: Mapping[str, Service]) -> tuple[ServiceAccess, ...]:
    def status(name: str) -> ServiceStatus:
        return "ready" if name in usable else "not_allowed"

    return tuple(
        ServiceAccess(name=name, base_url=base_url(name), status=status(name)) for name in dict.fromkeys(asked)
    )


def service_listing(service: Service) -> ServiceListing:
    definition: Final = service.definition
    return ServiceListing(
        name=definition.name,
        base_url=base_url(definition.name),
        status="ready" if definition.enabled else "not_allowed",
        url=definition.url,
        extra_hosts=definition.extra_hosts,
        allow=definition.allow,
        how_to_use=definition.how_to_use,
    )
