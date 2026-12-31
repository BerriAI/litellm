"""The HTTP side of change requests: reading a body, and answering a refusal. No route exists while they are off."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Annotated, Final, NoReturn, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, ValidationError
from typing_extensions import override

from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.change_refusal import NOT_FOUND, Refused
from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute
from litellm.proxy.agent_endpoints.change_requests import (
    Actor,
    AgentChangeDetail,
    AgentChangePage,
    Decision,
    EditableAgent,
    ListQuery,
    Restore,
    Submit,
    decide,
    editable_agents,
    invalid_field,
    page,
    propose,
    read,
    restore,
    withdraw,
)
from litellm.proxy.agent_endpoints.team_grant import VIEWERS, not_a_person
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.utils import get_gateway_custom_url

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_NOT_JSON: Final = Refused("invalid_body", "Send a JSON object.", "body")


def _refuse(refusal: Refused) -> NoReturn:
    # A missing change or agent looks exactly like a missing route.
    detail: Final = "Not Found" if refusal.code == "not_found" else refusal.detail
    raise HTTPException(refusal.status, detail=detail)


class _JsonRoute(ChangeRequestGatedRoute):
    """Answers a body that is not JSON in the shape of every other refusal here."""

    @override
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def handle(request: Request) -> Response:
            # Reading a form first keeps its bytes readable after authentication has parsed it.
            if is_form_content_type(request.headers.get("content-type", "")):
                await request.body()
            try:
                return await handler(request)
            except ProxyException as exc:
                # Authentication hides a change from someone who may not decide it.
                if (exc.code, exc.param) == ("404", "change_request"):
                    _refuse(NOT_FOUND)
                if (exc.code, exc.param) != ("400", "request_body"):
                    raise
                _refuse(_NOT_JSON)

        return handle


class _Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


async def _caller(
    request: Request,
    auth: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> UserAPIKeyAuth:
    """The authenticated caller. A form is refused only now, so that a missing key answers as it does elsewhere."""
    if is_form_content_type(request.headers.get("content-type", "")) and await request.body():
        _refuse(_NOT_JSON)
    return auth


_Auth: TypeAlias = Annotated[UserAPIKeyAuth, Depends(_caller)]


async def _database(auth: UserAPIKeyAuth) -> PrismaClient:
    """The database, once ``auth`` may use the agent features."""
    from litellm.proxy.proxy_server import prisma_client

    await check_feature_access_for_user(auth, "agents")
    if prisma_client is None:
        _refuse(Refused("store_unavailable", "Change requests require a database."))
    return prisma_client


def _actor(auth: UserAPIKeyAuth, change_id: str = "") -> Actor:
    machine: Final = not_a_person(auth)
    if machine is not None:
        _refuse(machine)
    if not auth.user_id:
        _refuse(Refused("forbidden", "You do not have permission to perform this action."))
    # Postgres stores no NUL, so no change has an ID that holds one.
    if "\x00" in change_id:
        _refuse(NOT_FOUND)
    return Actor(
        auth.user_id, admin=auth.user_role == LitellmUserRoles.PROXY_ADMIN, view_only=auth.user_role in VIEWERS
    )


def _answer(result: AgentChangeDetail | Refused) -> AgentChangeDetail:
    if isinstance(result, Refused):
        _refuse(result)
    return result


router: Final = APIRouter(route_class=_JsonRoute, tags=["Agent change requests"])


@router.post(
    "/v1/change_requests",
    status_code=201,
    openapi_extra={"requestBody": {"content": {"application/json": {"schema": Submit.model_json_schema()}}}},
)
async def propose_agent_change(request: Request, auth: _Auth) -> AgentChangeDetail:
    """Propose a change to an agent, for an admin to review. Answers 404 unless `enable_change_requests` is on."""
    client: Final = await _database(auth)
    try:
        submitted: Final = Submit.model_validate_json(await request.body(), strict=True)
    except ValidationError as exc:
        _refuse(invalid_field(exc))
    proxy_url: Final = get_gateway_custom_url(str(request.base_url))
    return _answer(await propose(client, auth, submitted, proxy_url=proxy_url))


@router.get("/v1/change_requests")
async def list_agent_changes(
    auth: _Auth, status: str | None = None, resource_id: str | None = None, cursor: str | None = None
) -> AgentChangePage:
    """Changes to agents, newest first. With ``status=deployed`` and an agent, the versions it has had."""
    client: Final = await _database(auth)
    actor: Final = _actor(auth)
    try:
        query: Final = ListQuery.model_validate({"status": status, "resource_id": resource_id, "cursor": cursor})
    except ValidationError as exc:
        _refuse(invalid_field(exc))
    found: Final = await page(client, actor, query)
    if isinstance(found, Refused):
        _refuse(found)
    return found


@router.get("/v1/change_requests/agents")
async def list_editable_agents(auth: _Auth, team_id: str = "") -> tuple[EditableAgent, ...]:
    """The agents you may propose changes to for one of your teams, as they are now."""
    client: Final = await _database(auth)
    if not team_id.strip() or "\x00" in team_id:
        _refuse(Refused("invalid_field", "Select a team.", "team_id"))
    # A key limited to some routes may reach this list and not the route that takes the proposal.
    if not RouteChecks.key_allowed_routes_grant("/v1/change_requests", auth):
        _refuse(Refused("forbidden", "This key may not propose changes."))
    agents: Final = await editable_agents(client, auth, team_id)
    if isinstance(agents, Refused):
        _refuse(agents)
    return agents


@router.get("/v1/change_requests/{change_id}")
async def get_agent_change(change_id: str, auth: _Auth) -> AgentChangeDetail:
    """One change to an agent. Members see the ones they proposed."""
    client: Final = await _database(auth)
    return _answer(await read(client, _actor(auth, change_id), change_id))


@router.post(
    "/v1/change_requests/{change_id}/withdraw",
    openapi_extra={"requestBody": {"content": {"application/json": {"schema": _Empty.model_json_schema()}}}},
)
async def withdraw_agent_change(change_id: str, request: Request, auth: _Auth) -> AgentChangeDetail:
    """Withdraw a proposal you made and no longer want."""
    client: Final = await _database(auth)
    actor: Final = _actor(auth, change_id)
    body: Final = await request.body()
    if body:
        try:
            _Empty.model_validate_json(body, strict=True)
        except ValidationError:
            _refuse(Refused("invalid_body", "Send an empty body or an empty JSON object.", "body"))
    return _answer(await withdraw(client, actor, change_id))


@router.post(
    "/v1/change_requests/{change_id}/decide",
    openapi_extra={"requestBody": {"content": {"application/json": {"schema": Decision.model_json_schema()}}}},
)
async def decide_agent_change(change_id: str, request: Request, auth: _Auth) -> AgentChangeDetail:
    """Approve or reject a member's proposed change. Another admin has to, never its author."""
    client: Final = await _database(auth)
    actor: Final = _actor(auth, change_id)
    try:
        decision: Final = Decision.model_validate_json(await request.body(), strict=True)
    except ValidationError as exc:
        _refuse(invalid_field(exc))
    return _answer(await decide(client, actor, change_id, decision))


@router.post(
    "/v1/agents/{agent_id}/rollback",
    openapi_extra={"requestBody": {"content": {"application/json": {"schema": Restore.model_json_schema()}}}},
)
async def rollback_agent(agent_id: str, request: Request, auth: _Auth) -> AgentChangeDetail:
    """Bring back an earlier version of an agent as its newest one. It keeps the credentials it has now."""
    client: Final = await _database(auth)
    actor: Final = _actor(auth, agent_id)
    try:
        wanted: Final = Restore.model_validate_json(await request.body(), strict=True)
    except ValidationError as exc:
        _refuse(invalid_field(exc))
    return _answer(await restore(client, actor, agent_id, wanted))
