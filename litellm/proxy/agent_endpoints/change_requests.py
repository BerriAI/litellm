"""The life of a proposed change to an agent: what a request may hold, who may make it, and what is stored."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_core import PydanticCustomError

from litellm.proxy.agent_endpoints.agent_destinations import refused_address
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, seal
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.agent_versions import LiveAgent, hold_live
from litellm.proxy.agent_endpoints.change_refusal import NOT_FOUND, Refused
from litellm.proxy.agent_endpoints.proposal_config import proposed
from litellm.proxy.agent_endpoints.team_grant import TeamIdentity, access_of_author

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

# The message of a validation error of this type is shown to the caller.
_EXPLAINED: Final = "explained"
_READ_ONLY: Final = Refused("read_only_agent", "Edit this agent in the proxy configuration.", "resource_id")
_INSERT: Final = (
    'INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, kind, made_from, team_id, team_created_at, status, '
    "created_by, config) VALUES ($1, $2, $3, $4, $5, $6::text::timestamptz, 'proposed', $7, $8) "
    "RETURNING id, resource_type, resource_id, team_id, kind, made_from, version, restored_from, status, "
    "created_by, created_at, decided_by, decided_at"
)


def _explained(message: str) -> PydanticCustomError:
    return PydanticCustomError(_EXPLAINED, "{reason}", {"reason": message})


def _storable(value: str) -> str:
    """Postgres cannot store a NUL character, so a request that holds one is a mistake and not an outage."""
    if "\x00" in value:
        raise _explained("Remove the NUL character.")
    return value


_Text: TypeAlias = Annotated[StrictStr, AfterValidator(_storable)]
_Version: TypeAlias = Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]


class Submit(BaseModel):
    """A member's change to an agent, or to a new one when ``resource_id`` is left out."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resource_type: Literal["agent"]
    team_id: _Text
    resource_id: _Text | None = None
    made_from: Annotated[_Version | None, Field(validate_default=True)] = None
    change: Mapping[str, object] = Field(repr=False)

    @field_validator("team_id")
    @classmethod
    def _named_team(cls, value: str) -> str:
        if not value.strip():
            raise _explained("Select a team.")
        return value

    @field_validator("resource_id")
    @classmethod
    def _named_agent(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise _explained("Select an agent.")
        return value

    @field_validator("made_from")
    @classmethod
    def _base_of_edit(cls, value: int | None, info: ValidationInfo) -> int | None:
        if info.data.get("resource_id") is None and value is not None:
            raise _explained("Creates have no base version.")
        if info.data.get("resource_id") is not None and value is None:
            raise _explained("Specify the version you reviewed.")
        return value


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentChangeSummary:
    id: str
    resource_type: Literal["agent"]
    resource_id: str
    team_id: str | None
    kind: Literal["proposal_create", "proposal_edit"]
    made_from: int | None
    version: int | None
    restored_from: int | None
    status: Literal["proposed", "withdrawn", "deployed", "rejected"]
    created_by: str
    created_at: AwareDatetime
    decided_by: str | None
    decided_at: AwareDatetime | None


_SUMMARY: Final = TypeAdapter(AgentChangeSummary)


def invalid_field(error: ValidationError) -> Refused:
    """The first thing wrong with a request body, without repeating what was sent there."""
    first: Final = error.errors(include_input=False)[0]
    name: Final = ".".join(map(str, first["loc"])) or "body"
    message: Final = first["msg"] if first["type"] == _EXPLAINED else "Check this field and try again."
    return Refused("invalid_field", message, name)


def _stale(current_version: int | None) -> Refused:
    message: Final = "This agent changed. Reload it and review the changes."
    return Refused("stale_version", message, current_version=current_version)


async def _base_of(client: PrismaClient, agent_id: str, made_from: int | None) -> LiveAgent | Refused:
    """The agent an edit is made to, as long as it is still at the version its author read."""
    # Commits whatever is answered: history that had to catch up stays caught up, so the next proposal can succeed.
    live: Final = await transaction(client, lambda tx: hold_live(tx, agent_id))
    if isinstance(live, Refused):
        return live
    if live is None:
        return _READ_ONLY if global_agent_registry.is_config_agent(agent_id) else NOT_FOUND
    return live if live.version == made_from else _stale(live.version)


async def _store(
    tx: PrismaTransaction,
    agent_id: str,
    base: LiveAgent | None,
    team: TeamIdentity,
    author: str,
    candidate: AgentSnapshot,
) -> AgentChangeSummary | Refused:
    if base is not None:
        live: Final = await hold_live(tx, agent_id)
        if live is None or live.version != base.version:
            return _stale(None if live is None else live.version)
    rows: Final = await tx.query_raw(
        _INSERT,
        str(uuid.uuid4()),
        agent_id,
        "proposal_create" if base is None else "proposal_edit",
        None if base is None else base.version,
        team.team_id,
        team.created_at.isoformat(),
        author,
        seal(candidate),
    )
    return _SUMMARY.validate_python(next(iter(rows)))


async def propose(
    client: PrismaClient, auth: UserAPIKeyAuth, request: Submit, *, proxy_url: str
) -> AgentChangeSummary | Refused:
    """Store a change for review. The live agent keeps its configuration.

    Never raises for a refusal. It reads the team and resolves new addresses outside any transaction.
    """
    creating: Final = request.resource_id is None
    agent_id: Final = request.resource_id or str(uuid.uuid4())
    team: Final = await access_of_author(client, auth, request.team_id, agent_id, creating=creating)
    if isinstance(team, Refused):
        return team
    base: Final = None if creating else await _base_of(client, agent_id, request.made_from)
    if isinstance(base, Refused):
        return base
    live: Final = None if base is None else base.snapshot
    candidate: Final = proposed(live, request.change, agent_id=agent_id, proxy_url=proxy_url)
    if isinstance(candidate, Refused):
        return candidate
    refused: Final = await refused_address(live, candidate)
    if refused is not None:
        return refused
    # The address check waits on the network, long enough for the author to lose the team or the agent.
    current: Final = await access_of_author(client, auth, request.team_id, agent_id, creating=creating)
    if isinstance(current, Refused):
        return current
    author: Final = str(auth.user_id)  # access_of_author refuses a key without a user
    return await transaction(client, lambda tx: _store(tx, agent_id, base, current, author, candidate))
