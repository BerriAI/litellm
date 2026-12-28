"""Where an agent platform reports what a person decided about one request."""

from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends

from litellm.proxy.agent_sessions.caller import Platform, caller_kind
from litellm.proxy.agent_sessions.dependencies import Caller, Sessions
from litellm.proxy.agent_sessions.errors import SessionRefusal, session_exception
from litellm.proxy.services.approvals import APPROVAL_LASTS
from litellm.repositories.agent_approval_repository import AgentApprovalRepository
from litellm.types.proxy.agent_approvals import DecideApprovalRequest, DecideApprovalResponse

router: Final = APIRouter(prefix="/v1/agent_approvals", tags=["agent sessions"])

_REPOSITORY: Final = AgentApprovalRepository()
_NOT_THIS_KEY: Final = SessionRefusal(
    "session_start_not_allowed", "Only an agent key that may start agent sessions can report a decision"
)
_GONE: Final = SessionRefusal(
    "approval_not_found", "No open question with this id. It may be used, answered with no, or too old"
)
_NOT_THEIRS: Final = SessionRefusal("person_not_allowed", "Only the person this request is for can decide")


def approval_repository() -> AgentApprovalRepository:
    return _REPOSITORY


Stored: TypeAlias = Annotated[AgentApprovalRepository, Depends(approval_repository)]


@router.post("/{approval_id}")
async def decide_agent_approval(
    approval_id: str, request: DecideApprovalRequest, caller: Caller, sessions: Sessions, stored: Stored
) -> DecideApprovalResponse:
    """Say what the person decided. After a yes, exactly the same request passes once within 15 minutes, in this
    session or a later one. After a no, it stays refused for 15 minutes. A yes can still be changed to a no."""
    kind: Final = caller_kind(caller)
    if not isinstance(kind, Platform):
        raise session_exception(_NOT_THIS_KEY)
    starter: Final = kind.starter
    asked: Final = await stored.find(approval_id, starter.agent_id)
    if asked is None or asked.team_id not in starter.act_for.teams:
        raise session_exception(_GONE)
    person: Final = await sessions.find_person(request.decided_by)
    if isinstance(person, SessionRefusal) or person.user_id != asked.user_id:
        raise session_exception(_NOT_THEIRS)
    decided: Final = await stored.decide(approval_id, starter.agent_id, request.decision, asked.user_id, APPROVAL_LASTS)
    if decided is None:
        raise session_exception(_GONE)
    return DecideApprovalResponse(
        approval_id=decided.approval_id, status=request.decision, expires_at=decided.expires_at
    )
