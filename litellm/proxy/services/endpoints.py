"""The list of services: what each caller can use, and where proxy admins change it."""

import uuid
from collections.abc import Collection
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
    read_stored_service,
    service_listing,
    usable_services,
)
from litellm.proxy.services.configured import configured_services, find_service
from litellm.proxy.services.dependencies import AdminOnly, Stored
from litellm.proxy.services.keys import ref_allowed
from litellm.proxy.services.runtime import SECRET_PREFIXES_SETTING, secret_prefixes
from litellm.repositories.service_repository import ServiceRepository
from litellm.types.proxy.agent_sessions import OnBehalfOf
from litellm.types.proxy.services import (
    SERVICES_ROUTE,
    DeleteServiceResponse,
    ServiceDefinition,
    ServicesResponse,
)

router: Final = APIRouter(prefix=SERVICES_ROUTE, tags=["services"], dependencies=[Depends(require_agent_sessions)])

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
    on_behalf_of: Annotated[OnBehalfOf | None, Depends(_person_asked_for)],
    team_id: str | None = None,
) -> ServicesResponse:
    """What the caller can use and how to call it, never a key.

    A session token gets the services it can call now. An agent key with `team_id`, and one of `user_id`,
    `sso_user_id`, or `email` for a person, gets what a session for them could ask for. A proxy admin gets every service.
    """
    visible: Final = await _visible(request, caller, sessions, stored, team_id, on_behalf_of)
    return ServicesResponse(services=tuple(map(service_listing, visible)))


async def _visible(
    request: Request,
    caller: UserAPIKeyAuth,
    sessions: AgentSessions,
    stored: ServiceRepository,
    team_id: str | None,
    on_behalf_of: OnBehalfOf | None,
) -> Collection[Service]:
    kind: Final = caller_kind(caller)
    if team_id is not None and not isinstance(kind, SessionToken):
        acting: Final = unless_refused(await sessions.acting_for(caller, team_id, on_behalf_of, None))
        return usable_services(acting.standing, configured_services()).values()
    match kind:
        case SessionToken():
            session: Final = admitted_session(request, caller)
            if session is None:
                raise session_exception(_NOT_ADMITTED)
            return usable_services(session.standing, configured_services(), session.grant.services).values()
        case Admin():
            rows: Final = tuple(map(read_stored_service, await stored.find()))
            return (*configured_services().values(), *filter(None, rows))
        case Person() | Platform() | NoOne():
            raise HTTPException(status.HTTP_403_FORBIDDEN, {"error": "Only a proxy admin can manage services"})
        case _:
            assert_never(kind)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_service(service: ServiceDefinition, admin: AdminOnly, stored: Stored) -> ServiceDefinition:
    """Add an API that agent sessions can be given. Grant it with `services` in the `object_permission` of an agent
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
async def update_service(name: str, service: ServiceDefinition, admin: AdminOnly, stored: Stored) -> ServiceDefinition:
    """Replace a service's settings. A service from the config file is changed there."""
    if service.name != name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, {"error": "A service can't be renamed"})
    _refuse_configured(name)
    _check_refs(service)
    if not await stored.update(service, admin.user_id):
        raise _no_such_service(name)
    return service


@router.delete("/{name}")
async def delete_service(name: str, _: AdminOnly, stored: Stored) -> DeleteServiceResponse:
    _refuse_configured(name)
    if not await stored.delete(name):
        raise _no_such_service(name)
    return DeleteServiceResponse(name=name)


def _no_such_service(name: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, {"error": f"No service named {name}"})


def _refuse_configured(name: str) -> None:
    if name in configured_services():
        raise HTTPException(status.HTTP_409_CONFLICT, {"error": f"{name} is set in the config file, change it there"})


def _check_refs(service: ServiceDefinition) -> None:
    if not all(ref_allowed(placement.ref, secret_prefixes()) for placement in service.auth):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            {"error": f"Every ref has to start with one of general_settings.{SECRET_PREFIXES_SETTING}"},
        )
