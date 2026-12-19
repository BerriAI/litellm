from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints import agent_commit, agent_history, proposal_config, team_grant
from litellm.proxy.agent_endpoints.agent_commit import Reviewed, Saved, read_live, transaction
from litellm.proxy.agent_endpoints.agent_destinations import check_destinations, check_resolution
from litellm.proxy.agent_endpoints.agent_history import Revision, TeamIdentity, Version
from litellm.proxy.agent_endpoints.agent_review import restored
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, same_configuration
from litellm.proxy.agent_endpoints.change_refusal import Refused, stale
from litellm.proxy.agent_endpoints.change_views import NOT_FOUND, Actor, AgentChangeDetail, detail
from litellm.proxy.agent_endpoints.team_grant import TEAM_CHANGED, TeamAccess
from litellm.proxy.utils import PrismaClient
from litellm.types.integrations.slack_alerting import AgentChangeEvent, AlertType

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.db.prisma_client import PrismaTransaction

_ALREADY_DECIDED: Final = Refused("already_decided", "This proposal has already been decided. Reload it.")
_REVIEW_REQUIRED: Final = Refused("review_required", "The reviewed configuration is no longer valid. Review it again.")
_WRONG_ACTOR: Final = Refused("wrong_actor", "Only the author can withdraw. A different full proxy admin must review.")
_INVALID_SOURCE: Final = Refused("invalid_source", "Select an earlier deployed configuration.", "version")
# The message of an error of this type is shown to the caller.
EXPLAINED: Final = "explained"


def _explain(message: str) -> PydanticCustomError:
    return PydanticCustomError(EXPLAINED, "{reason}", {"reason": message})


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resource_type: Literal["agent"]
    team_id: StrictStr
    resource_id: StrictStr | None = None
    made_from: Annotated[Version | None, Field(validate_default=True)] = None
    change: Mapping[str, object] = Field(repr=False)

    @field_validator("team_id")
    @classmethod
    def _named_team(cls, value: str) -> str:
        if not value.strip():
            raise _explain("Select a team.")
        return value

    @field_validator("resource_id")
    @classmethod
    def _named_agent(cls, value: str | None) -> str | None:
        if not (value or "").strip():
            raise _explain("Select an agent.")
        return value

    @field_validator("made_from")
    @classmethod
    def _base_of_edit(cls, value: int | None, info: ValidationInfo) -> int | None:
        if info.data.get("resource_id") is None and value is not None:
            raise _explain("Creates have no base version.")
        if info.data.get("resource_id") is not None and value is None:
            raise _explain("Specify the version you reviewed.")
        return value


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    deploy: StrictBool
    note: Annotated[StrictStr | None, Field(max_length=2000, validate_default=True)] = None

    @field_validator("note")
    @classmethod
    def _reason(cls, value: str | None, info: ValidationInfo) -> str | None:
        if info.data.get("deploy") is False and not (value or "").strip():
            raise _explain("Enter a reason for rejection.")
        return value


class Restore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Version
    expected_version: Version


@dataclass(frozen=True, slots=True)
class _Plan:
    agent_id: str
    made_from: int | None
    live: AgentSnapshot | None = field(repr=False)
    candidate: AgentSnapshot = field(repr=False)
    access: TeamAccess | None = field(repr=False, default=None)


@dataclass(frozen=True, slots=True)
class _Deployed:
    detail: AgentChangeDetail
    saved: Saved
    team_cache_keys: tuple[str, ...] = ()

    async def publish(self, client: PrismaClient, registry: AgentRegistry) -> AgentChangeDetail:
        await self.saved.publish(client, registry, team_cache_keys=self.team_cache_keys)
        return self.detail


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


def _needs_review(refusal: Refused) -> Refused:
    """A reviewer did not write the configuration, so a problem in it is not a mistake in their request."""
    return replace(refusal, code="review_required") if refusal.code == "invalid_field" else refusal


def _alert(change: AgentChangeDetail) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    try:
        event: Final = AgentChangeEvent(
            event=AlertType.agent_change_proposed if change.status == "proposed" else AlertType.agent_change_decided,
            proposal_id=uuid.UUID(change.id),
            status=change.status,
            version=change.version,
        )
        proxy_logging_obj.slack_alerting_instance.change_alerts.enqueue(event)
    except Exception as exc:  # noqa: BLE001  # the change is already saved, and an alert must not report it as failed
        verbose_proxy_logger.warning("Agent change alert unavailable: %s", type(exc).__name__)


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
        candidate: Final = (
            proposal_config.created(request.change, agent_id=agent_id, proxy_url=proxy_url)
            if live is None
            else proposal_config.edited(live.snapshot, request.change)
        )
        if isinstance(candidate, Refused):
            return candidate
        return _Plan(agent_id, request.made_from, None if live is None else live.snapshot, candidate, access)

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

    proposed: Final = await transaction(client, save)
    if not isinstance(proposed, Refused):
        _alert(proposed)
    return proposed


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

    decided: Final = await transaction(client, save)
    if not isinstance(decided, Refused):
        _alert(decided)
    return decided


async def withdraw(client: PrismaClient, actor: Actor, proposal_id: str) -> AgentChangeDetail | Refused:
    return await _close(client, actor, proposal_id, "withdrawn", None)


async def decide(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, proposal_id: str, decision: Decision
) -> AgentChangeDetail | Refused:
    """Reject a proposal, or deploy exactly the configuration it holds if its agent and team have not changed."""
    if not decision.deploy:
        return await _close(client, actor, proposal_id, "rejected", decision.note)
    deployed: Final = await _deploy(client, registry, actor, proposal_id, decision.note)
    if isinstance(deployed, Refused):
        return _needs_review(deployed)
    _alert(deployed.detail)
    return await deployed.publish(client, registry)


async def _deploy(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, proposal_id: str, note: str | None
) -> _Deployed | Refused:
    async def prepare(tx: PrismaTransaction) -> _Plan | Refused:
        found: Final = await agent_history.find(tx, proposal_id, author=actor.author_scope)
        revision: Final = _decidable(found, actor, withdrawing=False)
        if isinstance(revision, Refused):
            return revision
        if revision.team_id is None or revision.team_created_at is None:
            return TEAM_CHANGED
        team: Final = TeamIdentity(revision.team_id, revision.team_created_at)
        live: Final = await read_live(tx, revision.resource_id)
        current_version: Final = None if live is None else live.version
        if current_version != revision.made_from:
            return stale(current_version)
        access: Final = await team_grant.access_at_review(
            tx, team, revision.created_by, revision.resource_id, creating=live is None
        )
        if isinstance(access, Refused):
            return access
        base: Final = None if live is None else live.snapshot
        candidate: Final = revision.snapshot()
        plan: Final = _Plan(revision.resource_id, revision.made_from, base, candidate, access)
        return check_destinations(base, candidate) or plan

    prepared: Final = await _resolved(client, prepare)
    if isinstance(prepared, Refused):
        return prepared

    async def promote(tx: PrismaTransaction, version: int) -> Revision | Refused:
        promoted: Final = await agent_history.promote(
            tx, proposal_id, version=version, reviewer=actor.user_id, note=note
        )
        return promoted or _ALREADY_DECIDED

    async def save(tx: PrismaTransaction) -> _Deployed | Refused:
        # Held only now, so that a withdrawal does not wait while the addresses resolve.
        await agent_history.hold(tx, proposal_id, author=actor.author_scope)
        plan: Final = await prepared(tx)
        if isinstance(plan, Refused):
            return plan
        reviewed: Final = Reviewed(plan.agent_id, plan.made_from, plan.candidate)
        outcome: Final = await agent_commit.deploy(tx, registry, reviewed, actor.user_id, promote)
        if isinstance(outcome, Refused):
            return outcome
        saved, promoted = outcome
        granted: Final = (
            await team_grant.grant(tx, plan.access, plan.agent_id)
            if plan.made_from is None and plan.access is not None
            else ()
        )
        if isinstance(granted, Refused):
            return granted
        return _Deployed(await detail(tx, actor, promoted), saved, granted)

    return await transaction(client, save)


async def restore(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, agent_id: str, request: Restore
) -> AgentChangeDetail | Refused:
    """Bring back an earlier version's card and parameters as a new version, with the agent's current credentials."""
    if not actor.admin:
        return NOT_FOUND

    async def prepare(tx: PrismaTransaction) -> _Plan | Refused:
        live: Final = await read_live(tx, agent_id)
        if live is None:
            return NOT_FOUND
        if live.version != request.expected_version:
            return stale(live.version)
        if request.version >= live.version:
            return _INVALID_SOURCE
        source: Final = await agent_history.deployed(tx, agent_id, request.version)
        if source is None:
            return NOT_FOUND
        if source.kind == "delete":
            return _INVALID_SOURCE
        candidate: Final = restored(live.snapshot, source.snapshot())
        if isinstance(candidate, Refused):
            return candidate
        return _Plan(agent_id, live.version, live.snapshot, candidate)

    prepared: Final = await _resolved(client, prepare)
    if isinstance(prepared, Refused):
        return _needs_review(prepared)

    async def save(tx: PrismaTransaction) -> _Deployed | Refused:
        plan: Final = await prepared(tx)
        if plan == NOT_FOUND:
            return stale(None)  # it was there a moment ago, so someone has deleted it
        if isinstance(plan, Refused):
            return plan

        async def record(tx: PrismaTransaction, version: int) -> Revision:
            return await agent_history.record(
                tx,
                agent_id=agent_id,
                kind="rollback",
                version=version,
                actor=actor.user_id,
                snapshot=plan.candidate,
                restored_from=request.version,
            )

        reviewed: Final = Reviewed(agent_id, plan.made_from, plan.candidate)
        outcome: Final = await agent_commit.deploy(tx, registry, reviewed, actor.user_id, record)
        if isinstance(outcome, Refused):
            return outcome
        saved, revision = outcome
        return _Deployed(await detail(tx, actor, revision), saved)

    deployed: Final = await transaction(client, save)
    return _needs_review(deployed) if isinstance(deployed, Refused) else await deployed.publish(client, registry)
