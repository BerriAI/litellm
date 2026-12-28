from datetime import datetime
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from litellm.types.proxy.agent_sessions import OnBehalfOf

ApprovalDecision: TypeAlias = Literal["approved", "denied"]


class DecideApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: ApprovalDecision
    decided_by: OnBehalfOf = Field(description="Who decided. It has to be the person the call is for")


class DecideApprovalResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    status: ApprovalDecision
    expires_at: datetime = Field(description="Until when the same request passes, once, or stays turned down")
