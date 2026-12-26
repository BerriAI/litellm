"""The services this proxy knows, from its config file and its database, and which of them a session gets."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.models.agent_session import SessionStanding
from litellm.models.service import PersonServices, StoredService
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.types.proxy.services import (
    SERVICE_DEFINITION,
    SERVICE_PATH_PREFIX,
    HttpService,
    PostgresService,
    ServiceAccess,
    ServiceDefinition,
    ServiceListing,
    ServiceStatus,
)

ConnectUrl: TypeAlias = Callable[[str], str]

_NOT_GIVEN: Final = SessionRefusal("service_not_in_session", "Not given to this run, or no such service")
_CONFIG: Final = TypeAdapter(tuple[ServiceDefinition, ...])


@dataclass(frozen=True, slots=True)
class Service:
    service_id: str
    definition: ServiceDefinition

    @property
    def personal(self) -> bool:
        """Whether each person connects their own key for it."""
        return self.definition.source == "user"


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
        return Service(row.service_id, SERVICE_DEFINITION.validate_python(described))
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
    standing: SessionStanding,
    configured: Mapping[str, Service],
    user_id: str | None,
    asked: Sequence[str] | None = None,
) -> Mapping[str, Service]:
    """The services a session gets. One that acts for no person gets none that need a person's own key."""
    names: Final = granted_names(standing) if asked is None else granted_names(standing) & frozenset(asked)
    known: Final = _known_services(names, standing.stored_services, configured)
    return (
        known
        if user_id is not None
        else MappingProxyType({name: service for name, service in known.items() if not service.personal})
    )


def reachable_services(person: PersonServices, configured: Mapping[str, Service]) -> Mapping[str, Service]:
    """What a person's teams give them, whichever agent they use it through."""
    given: Final = frozenset(person.team_services)
    names: Final = given & frozenset(person.person_services) if person.person_services else given
    return _known_services(names, person.stored_services, configured)


def given_service(session: AdmittedSession, configured: Mapping[str, Service], name: str) -> Service | SessionRefusal:
    """The service a session calls by name, of any type, when it still has it."""
    grant: Final = session.grant
    return usable_services(session.standing, configured, grant.user_id, grant.services).get(name) or _NOT_GIVEN


def _known_services(
    names: frozenset[str], rows: Sequence[StoredService], configured: Mapping[str, Service]
) -> Mapping[str, Service]:
    stored_names: Final = frozenset(row.name for row in rows)
    for name in sorted(names & stored_names & configured.keys()):
        verbose_proxy_logger.error("Service %s is in the config file and in the database, so neither is used", name)
    stored: Final = tuple(
        service
        for row in rows
        if row.name in names - configured.keys() and (service := read_stored_service(row)) is not None
    )
    known: Final = {
        **{service.definition.name: service for service in stored},
        **{name: configured[name] for name in names & configured.keys() - stored_names},
    }
    return MappingProxyType({name: known[name] for name in sorted(known) if known[name].definition.enabled})


def base_url(name: str) -> str:
    return f"{SERVICE_PATH_PREFIX}/{name}"


def _status(service: Service | None, connected: Collection[str]) -> ServiceStatus:
    if service is None or not service.definition.enabled:
        return "not_allowed"
    return "not_connected" if service.personal and service.definition.name not in connected else "ready"


def service_access(
    name: str, service: Service | None, connected: Collection[str], connect_url: ConnectUrl
) -> ServiceAccess:
    status: Final = _status(service, connected)
    return ServiceAccess(
        name=name,
        base_url=base_url(name),
        status=status,
        connect_url=connect_url(name) if status == "not_connected" else None,
    )


def service_url(service: ServiceDefinition) -> str:
    match service:
        case HttpService(url=url):
            return url
        case PostgresService(host=host, database=database):
            return f"postgres://{host}/{database}"


def other_hosts(service: ServiceDefinition) -> tuple[str, ...]:
    return service.extra_hosts if isinstance(service, HttpService) else ()


def service_listing(service: Service, connected: Collection[str], connect_url: ConnectUrl) -> ServiceListing:
    definition: Final = service.definition
    access: Final = service_access(definition.name, service, connected, connect_url)
    return ServiceListing(
        name=access.name,
        base_url=access.base_url,
        status=access.status,
        connect_url=access.connect_url,
        type=definition.type,
        url=service_url(definition),
        extra_hosts=other_hosts(definition),
        allow=definition.allow if isinstance(definition, HttpService) else (),
        how_to_use=definition.how_to_use,
    )
