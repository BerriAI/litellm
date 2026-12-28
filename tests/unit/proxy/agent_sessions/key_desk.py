from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import JsonValue

from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.proxy.agent_sessions import AgentSessionGrant


@dataclass(frozen=True)
class CreatedKey:
    token: str
    grant: AgentSessionGrant
    permissions: Mapping[str, JsonValue]
    expires_at: datetime
    max_budget: float | None

    def auth(self) -> UserAPIKeyAuth:
        """The key as the proxy reads it back when the token is used."""
        return UserAPIKeyAuth(
            api_key=self.token,
            key_type="agent_session",
            agent_id=self.grant.agent_id,
            team_id=self.grant.team_id,
            user_id=self.grant.user_id,
            permissions=dict(self.permissions),
        )


@dataclass
class KeyDesk:
    """The proxy's key writer and cache eviction, kept in memory."""

    created: list[CreatedKey] = field(default_factory=list)
    evicted: list[str] = field(default_factory=list)
    failure: Exception | None = None

    async def create(
        self,
        *,
        token: str,
        grant: AgentSessionGrant,
        permissions: Mapping[str, JsonValue],
        expires_at: datetime,
        max_budget: float | None,
        created_by: str,
    ) -> None:
        if self.failure is not None:
            raise self.failure
        self.created.append(CreatedKey(token, grant, permissions, expires_at, max_budget))

    async def evict(self, key_hashes: Sequence[str]) -> None:
        self.evicted.extend(key_hashes)
