from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_revision import Refused
from litellm.proxy.agent_endpoints.change_request_commands import Decision, Proposal, Resolve, Restore, Rollback, Submit
from litellm.proxy.agent_endpoints.change_request_flag import ChangeRequestGatedRoute, generic_not_found_exception
from litellm.proxy.agent_endpoints.change_request_grants import MEMBERSHIP_REQUIRED, check_proposer
from litellm.proxy.agent_endpoints.change_request_listing import AgentChangePage, Listing
from litellm.proxy.agent_endpoints.change_request_reads import (
    FORBIDDEN,
    Actor,
    AgentChangeDetail,
    Status,
)
from litellm.proxy.agent_endpoints.change_requests import Command, commit_change, get
from litellm.proxy.agent_endpoints.store_transaction import run_in_store_transaction
from litellm.proxy.agent_endpoints.versioned_agent_store import raise_refusal
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.utils import PrismaClient, get_custom_url

router: Final = APIRouter(route_class=ChangeRequestGatedRoute, tags=["Agent change requests"])
_ROOT: Final = "/v1/change_requests"
T = TypeVar("T", bound=BaseModel)


class _Withdraw(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Status | None = None
    resource_id: Annotated[str, Field(min_length=1)] | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 50
    cursor: Annotated[str, Field(min_length=1, max_length=2048)] | None = None


def _result(value: T | Refused) -> T:
    if isinstance(value, Refused):
        if value.http_status == 404:
            raise generic_not_found_exception()
        if value.code in (
            "invalid_destination",
            "destination_incompatible",
            "unknown_field",
            "empty_change",
            "unresolved_redaction_marker",
        ):
            raise_refusal(replace(value, code="invalid_field"))
        raise_refusal(value)
    return value


@dataclass(frozen=True, slots=True)
class _Context:
    client: PrismaClient
    auth: UserAPIKeyAuth
    actor: Actor

    async def commit(self, command: Command) -> AgentChangeDetail:
        return _result(await commit_change(self.client, global_agent_registry, self.actor, command))


if not callable(user_api_key_auth):
    raise TypeError("Expected an authentication dependency")


async def _context(request: Request, auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> _Context:
    from litellm.proxy.proxy_server import prisma_client

    await check_feature_access_for_user(auth, "agents")
    if not auth.user_id or not auth.user_id.strip():
        if request.method == "POST" and request.url.path.rstrip("/").endswith(_ROOT):
            raise_refusal(MEMBERSHIP_REQUIRED)
        raise_refusal(FORBIDDEN)
    if prisma_client is None:
        raise_refusal(Refused(503, "store_unavailable", "Change requests require a database."))
    return _Context(prisma_client, auth, Actor(auth.user_id, auth.user_role == LitellmUserRoles.PROXY_ADMIN))


Context: TypeAlias = Annotated[_Context, Depends(_context)]


def _schema(model: type[BaseModel]) -> Mapping[str, object]:
    return {
        "requestBody": {
            "required": model is not _Withdraw,
            "content": {"application/json": {"schema": model.model_json_schema()}},
        }
    }


def _invalid(error: ValidationError, model: type[BaseModel]) -> Refused:
    location: Final = error.errors(include_input=False, include_context=False)[0]["loc"]
    name: Final = ".".join(map(str, location)) or "body"
    if model is _Withdraw:
        return Refused(400, "invalid_body", "Send an empty body or an empty JSON object.", "body")
    if model is Decision and name == "note":
        return Refused(400, "invalid_note", "Enter a note of at most 2,000 characters.", name)
    if model is _Filters and name in ("cursor", "limit"):
        return Refused(400, "invalid_page", "Use a valid cursor and a page size between 1 and 100.", name)
    return Refused(400, "invalid_field", "Check this field and try again.", name)


async def _body(request: Request, model: type[T]) -> T:
    raw: Final = await request.body()
    if raw and is_form_content_type(request.headers.get("content-type", "")):
        raise_refusal(Refused(400, "invalid_body", "Send a JSON object.", "body"))
    try:
        return model.model_validate_json(b"{}" if model is _Withdraw and not raw else raw, strict=True)
    except ValidationError as exc:
        raise_refusal(_invalid(exc, model))


@router.post(_ROOT, status_code=201, openapi_extra=dict(_schema(Submit)))
async def propose_agent_change(request: Request, context: Context) -> AgentChangeDetail:
    intent: Final = await _body(request, Submit)
    error: Final = intent.validate_intent() or await check_proposer(context.auth, intent.team_id, intent.resource_id)
    if error:
        raise_refusal(error)
    return await context.commit(Proposal(intent, get_custom_url(str(request.base_url))))


@router.get(_ROOT + "/{id}")
async def get_agent_change(id: str, context: Context) -> AgentChangeDetail:
    return _result(await get(context.client, context.actor, id))


@router.get(_ROOT)
async def list_agent_changes(
    request: Request,
    context: Context,
    status: str | None = None,
    resource_id: str | None = None,
    limit: str = "50",
    cursor: str | None = None,
) -> AgentChangePage:
    if not limit.isascii() or not limit.isdecimal():
        raise_refusal(Refused(400, "invalid_page", "Use a page size between 1 and 100.", "limit"))
    if len(request.query_params.multi_items()) != len(request.query_params):
        raise_refusal(Refused(400, "invalid_field", "Specify each filter only once.", "query"))
    try:
        query: Final = _Filters.model_validate(dict(request.query_params))
    except ValidationError as exc:
        raise_refusal(_invalid(exc, _Filters))
    listing: Final = Listing(context.actor, query.status, query.resource_id, query.limit, query.cursor)
    return _result(await run_in_store_transaction(context.client, listing.page))


@router.post(_ROOT + "/{id}/decide", openapi_extra=dict(_schema(Decision)))
async def decide_agent_change(id: str, request: Request, context: Context) -> AgentChangeDetail:
    decision: Final = await _body(request, Decision)
    error: Final = decision.validate_note()
    if error:
        raise_refusal(error)
    return await context.commit(Resolve(id, decision))


@router.post(_ROOT + "/{id}/withdraw", openapi_extra=dict(_schema(_Withdraw)))
async def withdraw_agent_change(id: str, request: Request, context: Context) -> AgentChangeDetail:
    await _body(request, _Withdraw)
    return await context.commit(Resolve(id, None))


@router.post("/v1/agents/{agent_id}/rollback", openapi_extra=dict(_schema(Restore)))
async def rollback_agent(agent_id: str, request: Request, context: Context) -> AgentChangeDetail:
    return await context.commit(Rollback(agent_id, await _body(request, Restore)))
