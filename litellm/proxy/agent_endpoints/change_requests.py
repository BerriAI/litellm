from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationInfo,
    field_validator,
)

from litellm.proxy.agent_endpoints import agent_history, proposal_config, team_grant
from litellm.proxy.agent_endpoints.agent_commit import read_live, transaction
from litellm.proxy.agent_endpoints.agent_destinations import check_resolution
from litellm.proxy.agent_endpoints.agent_history import Revision, Version
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, same_configuration
from litellm.proxy.agent_endpoints.change_refusal import Refused, explain, stale, storable
from litellm.proxy.agent_endpoints.change_views import NOT_FOUND, Actor, AgentChangeDetail, detail
from litellm.proxy.agent_endpoints.team_grant import TEAM_CHANGED, TeamAccess
from litellm.proxy.utils import PrismaClient

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.db.prisma_client import PrismaTransaction

_ALREADY_DECIDED: Final = Refused("already_decided", "This proposal has already been decided. Reload it.")
_REVIEW_REQUIRED: Final = Refused("review_required", "The reviewed configuration is no longer valid. Review it again.")
_WRONG_ACTOR: Final = Refused("wrong_actor", "Only the author can withdraw. A different full proxy admin must review.")

Text: TypeAlias = Annotated[StrictStr, AfterValidator(storable)]


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resource_type: Literal["agent"]
    team_id: Text
    resource_id: Text | None = None
    made_from: Annotated[Version | None, Field(validate_default=True)] = None
    change: Mapping[str, object] = Field(repr=False)

    @field_validator("team_id")
    @classmethod
    def _named_team(cls, value: str) -> str:
        if not value.strip():
            raise explain("Select a team.")
        return value

    @field_validator("resource_id")
    @classmethod
    def _named_agent(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise explain("Select an agent.")
        return value

    @field_validator("made_from")
    @classmethod
    def _base_of_edit(cls, value: int | None, info: ValidationInfo) -> int | None:
        if info.data.get("resource_id") is None and value is not None:
            raise explain("Creates have no base version.")
        if info.data.get("resource_id") is not None and value is None:
            raise explain("Specify the version you reviewed.")
        return value


@dataclass(frozen=True, slots=True)
class _Plan:
    agent_id: str
    made_from: int | None
    live: AgentSnapshot | None = field(repr=False)
    candidate: AgentSnapshot = field(repr=False)
    access: TeamAccess | None = field(repr=False, default=None)


_Prepare: TypeAlias = Callable[["PrismaTransaction"], Awaitable[_Plan | Refused]]


async def _resolved(client: PrismaClient, prepare: _Prepare) -> _Prepare | Refused:
    """``prepare`` again, once its new addresses have resolved. Refuses if anything moved in between.

    Resolving can take seconds, which is too long to hold the locks of a transaction.
    """
    plan: Final = await transaction(client, prepare)
    if isinstance(plan, Refused):
        return plan
    blocked: Final = await check_resolution(plan.live, plan.candidate)
    if blocked is not None:
        return blocked

    async def again(tx: PrismaTransaction) -> _Plan | Refused:
        current: Final = await prepare(tx)
        if isinstance(current, Refused):
            return current
        if current.access != plan.access:
            return TEAM_CHANGED
        return current if same_configuration(current.candidate, plan.candidate) else _REVIEW_REQUIRED

    return again


async def propose(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, request: Submit, *, proxy_url: str
) -> AgentChangeDetail | Refused:
    """Store a change for review. Nothing about the live agent moves."""
    creating: Final = request.resource_id is None
    agent_id: Final = request.resource_id or str(uuid.uuid4())

    async def prepare(tx: PrismaTransaction) -> _Plan | Refused:
        access: Final = await team_grant.access_of_author(
            tx, request.team_id, actor.user_id, agent_id, creating=creating
        )
        if isinstance(access, Refused):
            return access
        live: Final = None if creating else await read_live(tx, agent_id)
        if not creating and live is None:
            if registry.is_config_agent(agent_id):
                return Refused("read_only_agent", "Edit this agent in the proxy configuration.", "resource_id")
            return NOT_FOUND
        if live is not None and live.version != request.made_from:
            return stale(live.version)
        base: Final = None if live is None else live.snapshot()
        candidate: Final = (
            proposal_config.created(request.change, agent_id=agent_id, proxy_url=proxy_url)
            if base is None
            else proposal_config.edited(base, request.change, agent_id=agent_id, proxy_url=proxy_url)
        )
        if isinstance(candidate, Refused):
            return candidate
        return _Plan(agent_id, request.made_from, base, candidate, access)

    prepared: Final = await _resolved(client, prepare)
    if isinstance(prepared, Refused):
        return prepared

    async def save(tx: PrismaTransaction) -> AgentChangeDetail | Refused:
        plan: Final = await prepared(tx)
        if isinstance(plan, Refused):
            return plan
        if plan.access is None:
            return TEAM_CHANGED
        revision: Final = await agent_history.propose(
            tx,
            agent_id=plan.agent_id,
            made_from=plan.made_from,
            team=plan.access.team,
            author=actor.user_id,
            snapshot=plan.candidate,
        )
        return await detail(tx, actor, revision)

    return await transaction(client, save)


def _decidable(revision: Revision | None, actor: Actor, *, withdrawing: bool) -> Revision | Refused:
    if revision is None or not revision.is_proposal:
        return NOT_FOUND
    own: Final = revision.created_by == actor.user_id
    if not (own if withdrawing else actor.admin and not own):
        return _WRONG_ACTOR
    return revision if revision.status == "proposed" else _ALREADY_DECIDED


async def _close(
    client: PrismaClient, actor: Actor, proposal_id: str, status: Literal["rejected", "withdrawn"], note: str | None
) -> AgentChangeDetail | Refused:
    async def save(tx: PrismaTransaction) -> AgentChangeDetail | Refused:
        held: Final = await agent_history.hold(tx, proposal_id, author=actor.author_scope)
        pending: Final = _decidable(held, actor, withdrawing=status == "withdrawn")
        if isinstance(pending, Refused):
            return pending
        closed: Final = await agent_history.close(tx, proposal_id, status=status, actor=actor.user_id, note=note)
        return _ALREADY_DECIDED if closed is None else await detail(tx, actor, closed)

    return await transaction(client, save)


async def withdraw(client: PrismaClient, actor: Actor, proposal_id: str) -> AgentChangeDetail | Refused:
    return await _close(client, actor, proposal_id, "withdrawn", None)
