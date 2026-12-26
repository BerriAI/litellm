"""The list of services: what each caller can use, and where proxy admins change it."""

import uuid
from collections.abc import Collection
from functools import partial
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError
from typing_extensions import assert_never

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.caller import Admin, NoOne, Person, Platform, SessionToken, caller_kind
from litellm.proxy.agent_sessions.dependencies import Caller, Sessions
from litellm.proxy.agent_sessions.errors import SessionRefusal, session_exception, unless_refused
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.proxy.agent_sessions.request_auth import admitted_session
from litellm.proxy.agent_sessions.settings import require_agent_sessions
from litellm.proxy.services.catalog import (
    Service,
    reachable_services,
    read_stored_service,
    service_listing,
    usable_services,
)
from litellm.proxy.services.configured import configured_services, find_service
from litellm.proxy.services.connections import connect_url, given_for
from litellm.proxy.services.dependencies import AdminOnly, Keys, Stored
from litellm.proxy.services.runtime import SECRET_PREFIXES_SETTING, key_source, key_sources
from litellm.repositories.service_repository import ServiceRepository
from litellm.types.proxy.agent_sessions import OnBehalfOf
from litellm.types.proxy.services import (
    SERVICES_ROUTE,
    DeleteServiceResponse,
    ManagedService,
    ManagedServicesResponse,
    ServiceDefinition,
    ServiceKeySource,
    ServicesResponse,
    secret_refs,
)
from litellm.types.secret_managers.named import DEFAULT_MANAGER

router: Final = APIRouter(prefix=SERVICES_ROUTE, tags=["services"], dependencies=[Depends(require_agent_sessions)])
management_router: Final = APIRouter(
    prefix="/management/v1", tags=["services"], dependencies=[Depends(require_agent_sessions)]
)

_NOT_ADMITTED: Final = SessionRefusal("route_not_allowed", "Only a live agent session can list its services")


def _person_asked_for(
    user_id: str | None = None, sso_user_id: str | None = None, email: str | None = None
) -> OnBehalfOf | None:
    if not (user_id or sso_user_id or email):
        return None
    try:
        return OnBehalfOf(user_id=user_id or None, sso_user_id=sso_user_id or None, email=email or None)
    except ValidationError:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, {"error": "Pass exactly one of user_id, sso_user_id, or email"}
        ) from None


@router.get("")
async def list_services(
    request: Request,
    caller: Caller,
    sessions: Sessions,
    stored: Stored,
    keys: Keys,
    on_behalf_of: Annotated[OnBehalfOf | None, Depends(_person_asked_for)],
    team_id: str | None = None,
) -> ServicesResponse:
    """What the caller can use and how to call it, never a key.

    A session token gets the services it can call now. An agent key with `team_id`, and one of `user_id`,
    `sso_user_id`, or `email` for a person, gets what a session for them could ask for. A person gets what their teams
    give them, and a proxy admin gets every service.
    """
    usable, user_id = await _visible(request, caller, sessions, stored, team_id, on_behalf_of)
    connected: Final = await keys.connected(user_id, usable)
    link: Final = partial(connect_url, request)
    return ServicesResponse(services=tuple(service_listing(service, connected, link) for service in usable))


async def _visible(
    request: Request,
    caller: UserAPIKeyAuth,
    sessions: AgentSessions,
    stored: ServiceRepository,
    team_id: str | None,
    on_behalf_of: OnBehalfOf | None,
) -> tuple[Collection[Service], str | None]:
    """The services this caller can see, and the person whose own keys they would use."""
    kind: Final = caller_kind(caller)
    if team_id is not None and not isinstance(kind, SessionToken):
        acting: Final = unless_refused(await sessions.acting_for(caller, team_id, on_behalf_of, None))
        return usable_services(acting.standing, configured_services(), acting.user_id).values(), acting.user_id
    match kind:
        case SessionToken():
            session: Final = admitted_session(request, caller)
            if session is None:
                raise session_exception(_NOT_ADMITTED)
            grant: Final = session.grant
            usable: Final = usable_services(session.standing, configured_services(), grant.user_id, grant.services)
            return usable.values(), grant.user_id
        case Admin():
            return (*configured_services().values(), *await _stored_services(stored)), None
        case Person(user_id=user_id):
            person: Final = await stored.find_for_person(user_id)
            if not person.usable:
                return (), user_id
            return reachable_services(person, configured_services()).values(), user_id
        case Platform() | NoOne():
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, {"error": "An agent key has to say which team, with team_id"}
            )
        case _:
            assert_never(kind)


async def _stored_services(stored: ServiceRepository) -> tuple[Service, ...]:
    return tuple(filter(None, map(read_stored_service, await stored.find())))


@management_router.get("/services")
async def manage_services(_: AdminOnly, stored: Stored) -> ManagedServicesResponse:
    """Every service with its settings, and where the keys of new ones may be stored. Never a key."""
    configured: Final = tuple(
        ManagedService(definition=service.definition, in_config_file=True) for service in configured_services().values()
    )
    added: Final = tuple(
        ManagedService(definition=service.definition, in_config_file=False)
        for service in await _stored_services(stored)
    )
    sources: Final = tuple(
        ServiceKeySource(name=name, prefixes=tuple(source.prefixes)) for name, source in key_sources().items()
    )
    return ManagedServicesResponse(services=(*configured, *added), sources=sources)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_service(service: ServiceDefinition, admin: AdminOnly, stored: Stored) -> ServiceDefinition:
    """Add an API or a database that agent sessions can be given. Grant it with `services` in the `object_permission` of an agent
    and a team, or with `access_service_names` in an access group."""
    _check_refs(service)
    created: Final = service.name not in configured_services() and await stored.insert(
        str(uuid.uuid4()), service, admin.user_id
    )
    if not created:
        raise HTTPException(status.HTTP_409_CONFLICT, {"error": f"A service named {service.name} already exists"})
    return service


@router.get("/{name}")
async def get_service(name: str, _: AdminOnly, stored: Stored) -> ServiceDefinition:
    found: Final = await find_service(name, stored)
    if found is None:
        raise _no_such_service(name)
    return found.definition


@router.put("/{name}")
async def update_service(
    name: str, service: ServiceDefinition, admin: AdminOnly, stored: Stored, keys: Keys
) -> ServiceDefinition:
    """Replace a service's settings. A service from the config file is changed there.

    Changing the address or where the key goes disconnects everyone who connected their own key.
    """
    if service.name != name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, {"error": "A service can't be renamed"})
    _refuse_configured(name)
    _check_refs(service)
    before: Final = next(iter(await stored.find((name,))), None)
    if before is None or not await stored.update(service, admin.user_id):
        raise _no_such_service(name)
    known: Final = read_stored_service(before)
    if known is None or _keys_go_elsewhere(known.definition, service):
        await keys.disconnect_everyone(before.service_id)
    return service


@router.delete("/{name}")
async def delete_service(name: str, _: AdminOnly, stored: Stored, keys: Keys) -> DeleteServiceResponse:
    _refuse_configured(name)
    before: Final = next(iter(await stored.find((name,))), None)
    if before is None or not await stored.delete(name):
        raise _no_such_service(name)
    await keys.disconnect_everyone(before.service_id)
    return DeleteServiceResponse(name=name)


def _no_such_service(name: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, {"error": f"No service named {name}"})


def _refuse_configured(name: str) -> None:
    if name in configured_services():
        raise HTTPException(status.HTTP_409_CONFLICT, {"error": f"{name} is set in the config file, change it there"})


def _keys_go_elsewhere(before: ServiceDefinition, after: ServiceDefinition) -> bool:
    return before.source != after.source or given_for(before) != given_for(after)


def _check_refs(service: ServiceDefinition) -> None:
    refs: Final = secret_refs(service)
    if not refs:
        return
    source: Final = key_source(service.source)
    if source is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, {"error": f"No secret manager in secret_managers is named {service.source}"}
        )
    if not all(map(source.allows, refs)):
        setting: Final = (
            f"general_settings.{SECRET_PREFIXES_SETTING}"
            if service.source == DEFAULT_MANAGER
            else f"the prefixes of {service.source}"
        )
        raise HTTPException(status.HTTP_400_BAD_REQUEST, {"error": f"Every ref has to start with one of {setting}"})
