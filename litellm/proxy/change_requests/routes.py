from collections.abc import Sequence
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, StrictBool, TypeAdapter, ValidationError
from starlette.routing import Match
from starlette.types import Scope

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LiteLLM_TeamTable, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposalStatus, ProposeRequest, Refusal, RollbackRequest
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.types.integrations.slack_alerting import AlertType

_T = TypeVar("_T")
_CHANGE_REQUESTS_FLAG: Final = TypeAdapter(bool)
_WITHDRAW_BODY: Final = TypeAdapter(dict[str, object])


def change_requests_enabled() -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    try:
        return _CHANGE_REQUESTS_FLAG.validate_python(current_general_settings().get("enable_change_requests", False))
    except ValidationError:
        return False


class _SwitchedRoute(APIRoute):
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child_scope = super().matches(scope)
        return (Match.NONE, {}) if match is not Match.NONE and not change_requests_enabled() else (match, child_scope)


router: Final = APIRouter(prefix="/v1/change_requests", route_class=_SwitchedRoute, tags=["Change Requests"])


class DecideRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deploy: StrictBool
    note: str | None = None


async def _caller(
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
) -> UserAPIKeyAuth:
    await check_feature_access_for_user(caller, "agents")
    return caller


Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(_caller)]


async def _team(team_id: str) -> LiteLLM_TeamTable | None:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        return await get_team_object(
            team_id, prisma_client, user_api_key_cache, proxy_logging_obj=proxy_logging_obj, check_db_only=True
        )
    except TeamNotFoundError:
        return None


async def _alert(alert_type: AlertType, proposal: Proposal) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    actor: Final = proposal.decided_by or proposal.created_by
    message: Final = (
        f"Change request {proposal.id} to {proposal.resource_type} {proposal.resource_id} "
        f"from team {proposal.team_id} was {proposal.status} by {actor}"
    )
    try:
        await proxy_logging_obj.slack_alerting_instance.send_alert(
            message=message,
            level="Medium",
            alert_type=alert_type,
            alerting_metadata={},
            # Slack groups digest entries by alert type, model, and upstream.
            request_model=proposal.id,
        )
    except Exception:  # noqa: BLE001  # delivery is best effort after the response
        verbose_proxy_logger.warning("Failed to send %s alert for change request %s", alert_type.value, proposal.id)


def team_admins_approve() -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    approvers: Final = current_general_settings().get("change_request_approvers")
    return isinstance(approvers, list) and "team_admin" in approvers


def _engine() -> ChangeRequests:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")
    return ChangeRequests(
        prisma_client,
        {"agent": AgentResource(prisma_client)},
        _team,
        team_admins_approve(),
    )


def _answer(result: _T | Refusal) -> _T:
    if isinstance(result, Refusal):
        raise HTTPException(status_code=result.status_code, detail=result.detail)
    return result


@router.post("")
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def propose(body: ProposeRequest, request: Request, caller: Caller, tasks: BackgroundTasks) -> Proposal:
    """Propose a change for another person to review. Omit resource_id to create an agent.
    The change field is required. To edit, send the changed fields. To delete, send change=null.
    For edits and deletions, send expected_version to require the version you reviewed."""
    proposal: Final = _answer(await _engine().propose(caller, body, str(request.base_url)))
    tasks.add_task(_alert, AlertType.change_request_proposed, proposal)
    return proposal


@router.get("")
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def list_change_requests(
    request: Request,
    caller: Caller,
    status: ProposalStatus | None = None,
    resource_id: str | None = None,
    mine: bool = False,
    before_version: Annotated[int | None, Query(ge=0, lt=2**31)] = None,
) -> Sequence[Proposal]:
    """List up to 100 requests, newest first. Use mine=true for your own.
    For history, proxy admins pass resource_id and page back with before_version (exclusive)."""
    if resource_id is not None:
        return _answer(
            await _engine().history(caller, resource_id, str(request.base_url), before_version=before_version)
        )
    if before_version is not None:
        raise HTTPException(400, "before_version requires resource_id")
    return await _engine().list(caller, status, str(request.base_url), mine=mine)


@router.post("/rollback", openapi_extra=route_category(RouteCategory.DATAPLANE_LOCAL))
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def rollback(body: RollbackRequest, request: Request, caller: Caller) -> Proposal:
    """Write a stored version of an agent back as its next version, for a proxy admin."""
    return _answer(await _engine().rollback(caller, body, str(request.base_url)))


@router.get("/{proposal_id}", openapi_extra=route_category(RouteCategory.DATAPLANE_LOCAL))
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def get_change_request(proposal_id: str, request: Request, caller: Caller) -> Proposal:
    """Read a proposal as its author or a proxy admin. When change_request_approvers lists team_admin, team admins
    can also read proposals to create agents for their team. Credentials are hidden."""
    return _answer(await _engine().get(caller, proposal_id, str(request.base_url)))


async def _empty_withdrawal(request: Request) -> bool:
    # Auth already parsed form streams. Starlette caches the form but not the raw bytes.
    if is_form_content_type(request.headers.get("content-type", "")):
        return not await request.form()
    body: Final = await request.body()
    try:
        return not body or not _WITHDRAW_BODY.validate_json(body)
    except ValidationError:
        return False


@router.post(
    "/{proposal_id}/withdraw",
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {"application/json": {"schema": {"type": "object", "maxProperties": 0}}},
        }
    },
)
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def withdraw(proposal_id: str, request: Request, caller: Caller) -> Proposal:
    """Withdraw your pending proposal. Omit the request body or send an empty JSON object."""
    if not await _empty_withdrawal(request):
        raise RequestValidationError(
            [{"type": "value_error", "loc": ("body",), "msg": "Omit the body or send an empty JSON object"}]
        )
    return _answer(await _engine().withdraw(caller, proposal_id, str(request.base_url)))


@router.post("/{proposal_id}/decide")
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def decide(
    proposal_id: str, body: DecideRequest, request: Request, caller: Caller, tasks: BackgroundTasks
) -> Proposal:
    """A different reviewer sets deploy=true to apply or false to reject. Stale changes return 409.
    Proxy admins can review any change. Opted-in team admins can review new agents for their own team."""
    engine: Final = _engine()
    decision: Final = (
        await engine.deploy(caller, proposal_id, str(request.base_url), note=body.note)
        if body.deploy
        else await engine.reject(caller, proposal_id, body.note, str(request.base_url))
    )
    proposal: Final = _answer(decision)
    tasks.add_task(_alert, AlertType.change_request_decided, proposal)
    return proposal
