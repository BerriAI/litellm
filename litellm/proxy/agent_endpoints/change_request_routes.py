from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final, NoReturn, TypeAlias, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints import change_requests, change_views
from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.change_refusal import EXPLAINED, Refused
from litellm.proxy.agent_endpoints.change_request_flag import ChangeRequestGatedRoute, generic_not_found_exception
from litellm.proxy.agent_endpoints.change_requests import Decision, Restore, Submit
from litellm.proxy.agent_endpoints.change_views import NOT_FOUND, Actor, AgentChangeDetail, AgentChangePage, Filters
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, check_key
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.utils import PrismaClient, get_custom_url

router: Final = APIRouter(route_class=ChangeRequestGatedRoute, tags=["Agent change requests"])
_ROOT: Final = "/v1/change_requests"
_FORBIDDEN: Final = Refused("forbidden", "You do not have permission to perform this action.")
T = TypeVar("T")
Body = TypeVar("Body", bound=BaseModel)


class _Withdraw(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _refuse(refusal: Refused) -> NoReturn:
    # A missing change looks exactly like a missing route, as it does while the feature is off.
    if refusal.code == "not_found":
        raise generic_not_found_exception()
    raise HTTPException(refusal.status, detail=refusal.detail)


def _result(value: T | Refused) -> T:
    if isinstance(value, Refused):
        _refuse(value)
    return value


@dataclass(frozen=True, slots=True)
class _Caller:
    client: PrismaClient
    auth: UserAPIKeyAuth
    actor: Actor


async def _caller(
    request: Request,
    auth: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> _Caller:
    from litellm.proxy.proxy_server import prisma_client

    await check_feature_access_for_user(auth, "agents")
    if not auth.user_id or not auth.user_id.strip():
        proposing: Final = request.method == "POST" and request.url.path.rstrip("/").endswith(_ROOT)
        _refuse(MEMBERSHIP_REQUIRED if proposing else _FORBIDDEN)
    if "\x00" in request.url.path:
        _refuse(NOT_FOUND)  # no stored ID can hold one
    if prisma_client is None:
        _refuse(Refused("store_unavailable", "Change requests require a database."))
    return _Caller(prisma_client, auth, Actor(auth.user_id, auth.user_role == LitellmUserRoles.PROXY_ADMIN))


Caller: TypeAlias = Annotated[_Caller, Depends(_caller)]


def _schema(model: type[BaseModel]) -> dict[str, object]:  # mutable-ok: FastAPI takes only a dict
    return {
        "requestBody": {
            "required": model is not _Withdraw,
            "content": {"application/json": {"schema": model.model_json_schema()}},
        }
    }


def _invalid(error: ValidationError, model: type[BaseModel]) -> Refused:
    first: Final = error.errors(include_input=False)[0]
    name: Final = ".".join(map(str, first["loc"])) or "body"
    if model is _Withdraw:
        return Refused("invalid_body", "Send an empty body or an empty JSON object.", "body")
    if model is Filters and name in ("cursor", "limit"):
        return Refused("invalid_page", "Use a valid cursor and a page size between 1 and 100.", name)
    explanation: Final = first["msg"] if first["type"] == EXPLAINED else None
    if model is Decision and name == "note":
        return Refused("invalid_note", explanation or "Enter a note of at most 2,000 characters.", name)
    return Refused("invalid_field", explanation or "Check this field and try again.", name)


async def _body(request: Request, model: type[Body]) -> Body:
    raw: Final = await request.body()
    if raw and is_form_content_type(request.headers.get("content-type", "")):
        _refuse(Refused("invalid_body", "Send a JSON object.", "body"))
    try:
        return model.model_validate_json(b"{}" if model is _Withdraw and not raw else raw, strict=True)
    except ValidationError as exc:
        _refuse(_invalid(exc, model))


def _filters(query: Mapping[str, str], given: int) -> Filters:
    if given != len(query):
        _refuse(Refused("invalid_field", "Specify each filter only once.", "query"))
    try:
        return Filters.model_validate(dict(query))
    except ValidationError as exc:
        _refuse(_invalid(exc, Filters))


@router.post(_ROOT, status_code=201, openapi_extra=_schema(Submit))
async def propose_agent_change(request: Request, caller: Caller) -> AgentChangeDetail:
    submitted: Final = await _body(request, Submit)
    refusal: Final = await check_key(caller.auth, submitted.team_id, submitted.resource_id)
    if refusal is not None:
        _refuse(refusal)
    return _result(
        await change_requests.propose(
            caller.client,
            global_agent_registry,
            caller.actor,
            submitted,
            proxy_url=get_custom_url(str(request.base_url)),
        )
    )


@router.get(_ROOT + "/{id}")
async def get_agent_change(id: str, caller: Caller) -> AgentChangeDetail:
    return _result(await transaction(caller.client, lambda tx: change_views.read(tx, caller.actor, id)))


@router.get(_ROOT)
async def list_agent_changes(
    request: Request,
    caller: Caller,
    status: str | None = None,
    resource_id: str | None = None,
    limit: str = "50",
    cursor: str | None = None,
) -> AgentChangePage:
    filters: Final = _filters(request.query_params, len(request.query_params.multi_items()))
    return _result(await transaction(caller.client, lambda tx: change_views.page(tx, caller.actor, filters)))


@router.post(_ROOT + "/{id}/decide", openapi_extra=_schema(Decision))
async def decide_agent_change(id: str, request: Request, caller: Caller) -> AgentChangeDetail:
    decision: Final = await _body(request, Decision)
    return _result(await change_requests.decide(caller.client, global_agent_registry, caller.actor, id, decision))


@router.post(_ROOT + "/{id}/withdraw", openapi_extra=_schema(_Withdraw))
async def withdraw_agent_change(id: str, request: Request, caller: Caller) -> AgentChangeDetail:
    await _body(request, _Withdraw)
    return _result(await change_requests.withdraw(caller.client, caller.actor, id))


@router.post("/v1/agents/{agent_id}/rollback", openapi_extra=_schema(Restore))
async def rollback_agent(agent_id: str, request: Request, caller: Caller) -> AgentChangeDetail:
    wanted: Final = await _body(request, Restore)
    return _result(await change_requests.restore(caller.client, global_agent_registry, caller.actor, agent_id, wanted))
