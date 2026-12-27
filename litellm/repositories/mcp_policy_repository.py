from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.models.mcp_policy import PolicyFingerprint, PolicySubject
from litellm.repositories import rows as database_rows

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


class MCPPolicyRepository:
    def __init__(self, prisma_client: "PrismaClient") -> None:
        self._prisma_client: Final = prisma_client

    async def get_fingerprint(self, subject: PolicySubject) -> PolicyFingerprint:
        rows: Final[Sequence[Mapping[str, object]]] = await database_rows.McpServerRowsRepository(
            self._prisma_client
        ).policy_fingerprint(subject.key_hash, subject.user_id, subject.pinned_team_id, subject.pinned_org_id)
        return PolicyFingerprint.model_validate(rows[0])
