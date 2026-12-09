import os
from collections.abc import Mapping, Sequence
from typing import Annotated, Final
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.budget_approval.models import (
    ApprovalDecisionInput,
    BudgetApprovalAuditRecord,
    BudgetApprovalQuota,
    KeyBudgetApprovalRequest,
)
from litellm.proxy.budget_approval.service import (
    KeyBudgetApprovalService,
    SlackInteractionPayload,
    verify_slack_signature,
)
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body

router: Final = APIRouter(prefix="/budget_approval", tags=["budget approval"])


class ApproveBudgetApprovalResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    request: KeyBudgetApprovalRequest
    audit_log_id: str | None = None


class SlackInteractionResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    replace_original: bool = True
    text: str
    blocks: tuple[Mapping[str, object], ...] = ()


_SLACK_INTERACTION_REQUEST_BODY: Final = {
    "requestBody": inline_request_body(
        SlackInteractionPayload,
        {
            "type": "block_actions",
            "user": {"id": "U0123456", "name": "team-lead"},
            "actions": [
                {
                    "action_id": "budget_approval_approve_50pct",
                    "value": '{"request_id": "req-123", "new_max_budget": 150.0}',
                }
            ],
        },
    )
}


def _get_service() -> KeyBudgetApprovalService:
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected")
    return KeyBudgetApprovalService(prisma_client=prisma_client, user_api_key_cache=user_api_key_cache)


@router.get("/quota", response_model=BudgetApprovalQuota)
async def get_budget_approval_quota(
    _auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> BudgetApprovalQuota:
    service: Final = _get_service()
    return await service.get_quota()


@router.get("/requests", response_model=list[KeyBudgetApprovalRequest])
async def list_budget_approval_requests(
    _auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    status: Annotated[str | None, Query()] = None,
    team_id: Annotated[str | None, Query()] = None,
    token: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> Sequence[KeyBudgetApprovalRequest]:
    service: Final = _get_service()
    return await service.list_requests(status=status, team_id=team_id, token=token, limit=limit)


@router.get("/requests/{request_id}", response_model=KeyBudgetApprovalRequest)
async def get_budget_approval_request(
    request_id: str,
    _auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> KeyBudgetApprovalRequest:
    service: Final = _get_service()
    item: Final = await service.get_request(request_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Budget approval request not found")
    return item


@router.get("/requests/{request_id}/chart.png")
async def get_budget_approval_chart(request_id: str) -> Response:
    service: Final = _get_service()
    png_bytes: Final = await service.get_chart_png(request_id)
    if png_bytes is None:
        raise HTTPException(status_code=404, detail="Usage chart not found")
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/requests/{request_id}/approve", response_model=ApproveBudgetApprovalResponse)
async def approve_budget_approval_request(
    request_id: str,
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    body: ApprovalDecisionInput | None = None,
) -> ApproveBudgetApprovalResponse:
    """Approve a pending virtual-key budget increase request, raise max_budget, evict cache, and write an audit log."""
    service: Final = _get_service()
    decision: Final = body or ApprovalDecisionInput()
    reviewer: Final = decision.reviewed_by or auth.user_id or auth.key_alias or "proxy_admin"
    try:
        updated, audit_id = await service.approve_request(
            request_id=request_id,
            reviewed_by=reviewer,
            new_max_budget=decision.new_max_budget,
            source=decision.source,
            review_notes=decision.review_notes,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ApproveBudgetApprovalResponse(request=updated, audit_log_id=audit_id)


@router.post("/requests/{request_id}/reject", response_model=KeyBudgetApprovalRequest)
async def reject_budget_approval_request(
    request_id: str,
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    body: ApprovalDecisionInput | None = None,
) -> KeyBudgetApprovalRequest:
    """Reject a pending virtual-key budget increase request without changing the key's max_budget."""
    service: Final = _get_service()
    decision: Final = body or ApprovalDecisionInput()
    reviewer: Final = decision.reviewed_by or auth.user_id or auth.key_alias or "proxy_admin"
    try:
        return await service.reject_request(
            request_id=request_id,
            reviewed_by=reviewer,
            source=decision.source,
            review_notes=decision.review_notes,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/slack/interactions",
    response_model=SlackInteractionResponse,
    openapi_extra=_SLACK_INTERACTION_REQUEST_BODY,
)
async def slack_budget_approval_interaction(request: Request) -> Mapping[str, object]:
    """Handle HMAC-verified Slack interactive Approve/Deny callbacks for virtual-key budget increase requests."""
    raw_body: Final = await request.body()
    signing_secret: Final = os.getenv("SLACK_SIGNING_SECRET", "").strip()
    if signing_secret:
        timestamp: Final = request.headers.get("X-Slack-Request-Timestamp", "")
        signature: Final = request.headers.get("X-Slack-Signature", "")
        if not verify_slack_signature(
            signing_secret=signing_secret,
            timestamp=timestamp,
            raw_body=raw_body,
            signature=signature,
        ):
            raise HTTPException(status_code=401, detail="Invalid Slack signature")

    content_type: Final = request.headers.get("content-type", "")
    payload: Final = _parse_slack_interaction_payload(raw_body=raw_body, content_type=content_type)

    service: Final = _get_service()
    try:
        return await service.handle_slack_interaction(payload)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _parse_slack_interaction_payload(*, raw_body: bytes, content_type: str) -> SlackInteractionPayload:
    if "application/x-www-form-urlencoded" in content_type:
        form: Final = parse_qs(raw_body.decode("utf-8"))
        payload_list: Final = form.get("payload", [])
        if not payload_list:
            raise HTTPException(status_code=400, detail="Missing Slack payload field")
        return SlackInteractionPayload.model_validate_json(payload_list[0])
    return SlackInteractionPayload.model_validate_json(raw_body)


@router.get("/audit_logs", response_model=list[BudgetApprovalAuditRecord])
async def list_budget_approval_audit_logs(
    _auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    token: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
) -> Sequence[BudgetApprovalAuditRecord]:
    service: Final = _get_service()
    return await service.list_budget_audit_logs(token=token, limit=limit)
