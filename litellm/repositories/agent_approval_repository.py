from datetime import timedelta
from typing import Final

from litellm.models.agent_approval import AgentApproval, ApprovalClaim
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAgentApprovalRepository
from litellm.types.proxy.agent_approvals import ApprovalDecision


def _approvals() -> RustAgentApprovalRepository:
    return rust_database.required_repository(RustAgentApprovalRepository)


class AgentApprovalRepository:
    """The questions a person is asked before a risky service call, kept by the Rust repository on the database's
    own clock."""

    async def claim(
        self,
        new_id: str,
        *,
        agent_id: str,
        team_id: str,
        user_id: str,
        service_id: str,
        request_hash: str,
        waits: timedelta,
    ) -> ApprovalClaim:
        """Spends an approval on this request, or says what it still waits for."""
        claim: Final = await _approvals().claim(
            new_id,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
            service_id=service_id,
            request_hash=request_hash,
            waits=waits,
        )
        return ApprovalClaim.model_validate_json(claim)

    async def find(self, approval_id: str, agent_id: str) -> AgentApproval | None:
        return rust_database.decode(AgentApproval, await _approvals().find(approval_id, agent_id))

    async def decide(
        self, approval_id: str, agent_id: str, decision: ApprovalDecision, decided_by: str, lasts: timedelta
    ) -> AgentApproval | None:
        """``None`` when it can't be decided any more: it expired, was used, or was already turned down."""
        return rust_database.decode(
            AgentApproval, await _approvals().decide(approval_id, agent_id, decision, decided_by, lasts)
        )
