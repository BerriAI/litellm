"""Where a person connects, replaces, or removes their own key for a service, over the API or on LiteLLM's own page.
No route here returns a key, and an agent's or a session's token can't use any of them."""

import hmac
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import ValidationError
from typing_extensions import assert_never

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy.agent_sessions.caller import Admin, NoOne, Person, Platform, SessionToken, caller_kind
from litellm.proxy.agent_sessions.dependencies import Caller
from litellm.proxy.agent_sessions.settings import require_agent_sessions
from litellm.proxy.mcp_server.byok_oauth_endpoints import get_authenticated_browser_user_id
from litellm.proxy.services.catalog import Service, reachable_services
from litellm.proxy.services.configured import configured_services, find_service
from litellm.proxy.services.connect_page import SignedIn, connect_page, message_page, page_seal, sign_in
from litellm.proxy.services.connections import PersonalKeys
from litellm.proxy.services.dependencies import Keys, Stored
from litellm.proxy.services.runtime import proxy_master_key
from litellm.repositories.service_repository import ServiceRepository
from litellm.types.proxy.services import SERVICES_ROUTE, ConnectServiceRequest, ServiceConnectionResponse

router: Final = APIRouter(
    prefix=f"{SERVICES_ROUTE}/{{name}}", tags=["services"], dependencies=[Depends(require_agent_sessions)]
)

_KEY_BODY: Final = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": ConnectServiceRequest.model_json_schema()}},
    }
}
_NOT_A_KEY: Final = "This does not look like a key. It has to be one line of plain text"


@dataclass(frozen=True, slots=True)
class _CantConnect:
    status_code: int
    message: str


def _person(caller: Caller) -> str:
    kind: Final = caller_kind(caller)
    match kind:
        case Person(user_id=str(user_id)) | Admin(user_id=str(user_id)):
            return user_id
        case SessionToken() | Platform() | Admin() | NoOne():
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, {"error": "Only a person, with their own key, can connect a service"}
            )
        case _:
            assert_never(kind)


async def _sent_key(request: Request) -> ConnectServiceRequest:
    """Read here and not by FastAPI, whose validation errors repeat what was sent."""
    try:
        return ConnectServiceRequest.model_validate_json(await request.body())
    except ValidationError:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, {"error": 'Send a JSON object with one field, "key"'}
        ) from None


PersonId: TypeAlias = Annotated[str, Depends(_person)]
SentKey: TypeAlias = Annotated[ConnectServiceRequest, Depends(_sent_key)]


@router.put("/connection", openapi_extra=_KEY_BODY)
async def connect_service(
    name: str, user_id: PersonId, sent: SentKey, stored: Stored, keys: Keys
) -> ServiceConnectionResponse:
    """Give LiteLLM your own key for a service, or replace the one you gave. It is never returned by any route."""
    service: Final = await _connectable(name, user_id, stored)
    if isinstance(service, _CantConnect):
        raise _raised(service)
    if not await keys.connect(user_id, service, sent.key.get_secret_value()):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, {"error": _NOT_A_KEY})
    return ServiceConnectionResponse(name=name, connected=True)


@router.delete("/connection")
async def disconnect_service(name: str, user_id: PersonId, stored: Stored, keys: Keys) -> ServiceConnectionResponse:
    """Remove your own key for a service. The next call an agent makes for you is refused."""
    service: Final = await find_service(name, stored)
    if service is None:
        raise _raised(_nothing_to_connect(name))
    await keys.disconnect(user_id, service)
    return ServiceConnectionResponse(name=name, connected=False)


@router.get("/connect", include_in_schema=False)
async def show_connect_page(name: str, request: Request, stored: Stored, keys: Keys) -> Response:
    return await _page(name, request, stored, keys, None)


@router.post("/connect", include_in_schema=False)
async def submit_connect_page(name: str, request: Request, stored: Stored, keys: Keys) -> Response:
    person: Final = await _signed_in(request)
    if person is None:
        return sign_in(request, name)
    service: Final = await _connectable(name, person.user_id, stored)
    if isinstance(service, _CantConnect):
        return message_page(service.message, service.status_code)
    form: Final = await request.form(max_files=0, max_fields=4)
    seal, action, key = (str(form.get(field) or "") for field in ("seal", "action", "key"))
    if not hmac.compare_digest(seal.encode(), page_seal(_page_secret(), person, service).encode()):
        return await _page(name, request, stored, keys, "This page was out of date. Check the address and try again")
    if action == "disconnect":
        await keys.disconnect(person.user_id, service)
    elif not await keys.connect(person.user_id, service, key.strip()):
        return await _page(name, request, stored, keys, _NOT_A_KEY)
    return RedirectResponse("connect", status_code=status.HTTP_303_SEE_OTHER)


async def _page(
    name: str, request: Request, stored: ServiceRepository, keys: PersonalKeys, problem: str | None
) -> Response:
    person: Final = await _signed_in(request)
    if person is None:
        return sign_in(request, name)
    service: Final = await _connectable(name, person.user_id, stored)
    if isinstance(service, _CantConnect):
        return message_page(service.message, service.status_code)
    return connect_page(
        service,
        person,
        page_seal(_page_secret(), person, service),
        connected=bool(await keys.connected(person.user_id, (service,))),
        said=problem,
        status_code=status.HTTP_400_BAD_REQUEST if problem else status.HTTP_200_OK,
    )


async def _signed_in(request: Request) -> SignedIn | None:
    user_id: Final = await get_authenticated_browser_user_id(request)
    return SignedIn(user_id, request.cookies.get("token", "")) if user_id is not None else None


def _page_secret() -> str:
    secret: Final = proxy_master_key()
    if not secret:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, {"error": "This proxy has no master key"})
    return secret


async def _connectable(name: str, user_id: str, stored: ServiceRepository) -> Service | _CantConnect:
    """The service, when it takes each person's own key and one of this person's teams is given it."""
    person: Final = await stored.find_for_person(user_id)
    if not person.usable or user_id == LITELLM_PROXY_ADMIN_NAME:
        return _CantConnect(status.HTTP_403_FORBIDDEN, "Agents can't act for this account, so it can't connect keys")
    service: Final = reachable_services(person, configured_services()).get(name)
    return service if service is not None and service.personal else _nothing_to_connect(name)


def _nothing_to_connect(name: str) -> _CantConnect:
    return _CantConnect(status.HTTP_404_NOT_FOUND, f"You have no service named {name} to connect")


def _raised(refused: _CantConnect) -> HTTPException:
    return HTTPException(refused.status_code, {"error": refused.message})
