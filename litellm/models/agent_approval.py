from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ApprovalClaim(BaseModel):
    """What one try at a request found: an approval that is now spent, or an answer it has to live with."""

    model_config = ConfigDict(frozen=True)

    approval_id: str
    status: Literal["used", "pending", "denied"]


class AgentApproval(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    team_id: str
    user_id: str
    status: Literal["pending", "approved", "denied", "used"]
    expires_at: datetime
