from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.agent_revision import Refused, canonical_json_bytes, encrypt_snapshot
from litellm.proxy.agent_endpoints.change_request_commands import (
    ALREADY_DECIDED,
    REVIEW_REQUIRED,
    Prepared,
    Proposal,
    Resolve,
    Rollback,
)
from litellm.proxy.agent_endpoints.change_request_grants import TEAM_CHANGED, apply_create_grant
from litellm.proxy.agent_endpoints.change_request_reads import Actor, AgentChangeDetail, checked_row, detail, visible
from litellm.proxy.agent_endpoints.revision_policy import validate_changed_destinations
from litellm.proxy.agent_endpoints.store_transaction import run_in_store_transaction
from litellm.proxy.agent_endpoints.versioned_agent_store import Create, Patch, Written, apply_live, record_deployment
from litellm.proxy.utils import PrismaClient
from litellm.types.integrations.slack_alerting import AgentChangeEvent, AlertType

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

Command: TypeAlias = Proposal | Resolve | Rollback
_PROPOSE: Final = (
    'INSERT INTO "LiteLLM_AgentRevision" '
    "(id,resource_type,resource_id,team_id,team_generation,kind,made_from,status,created_by,config) "
    "VALUES ($1,'agent',$2,$3,$4,$5,$6,'proposed',$7,$8) RETURNING *"
)
_RESOLVE: Final = (
    'UPDATE "LiteLLM_AgentRevision" SET status=$2,version=$3,decided_by=$4,'
    "decided_at=GREATEST(clock_timestamp(), created_at),note=$5 "
    "WHERE id=$1 AND status='proposed' RETURNING *"
)


@dataclass(frozen=True, slots=True)
class _Outcome:
    detail: AgentChangeDetail
    write: Written | None = None
    team_keys: tuple[str, ...] = ()


async def get(client: PrismaClient, actor: Actor, revision_id: str) -> AgentChangeDetail | Refused:
    async def read(tx: PrismaTransaction) -> AgentChangeDetail | Refused:
        row: Final = await visible(tx, actor, revision_id)
        return row if isinstance(row, Refused) else await detail(tx, actor, row)

    return await run_in_store_transaction(client, read)


async def _insert(tx: PrismaTransaction, actor: Actor, prepared: Prepared) -> _Outcome | Refused:
    team: Final = prepared.team
    if team is None:
        return TEAM_CHANGED
    raw: Final = await tx.query_first(
        _PROPOSE,
        str(uuid.uuid4()),
        prepared.resource_id,
        team.team_id,
        team.team_generation,
        "proposal_create" if prepared.expected_version is None else "proposal_edit",
        prepared.expected_version,
        actor.user_id,
        encrypt_snapshot(prepared.candidate),
    )
    if raw is None:
        return Refused(503, "store_unavailable", "Could not save the proposal.")
    row: Final = checked_row(raw)
    return row if isinstance(row, Refused) else _Outcome(await detail(tx, actor, row))


async def _resolve(
    tx: PrismaTransaction,
    actor: Actor,
    command: Resolve,
    written: Written | None = None,
    team_keys: tuple[str, ...] = (),
) -> _Outcome | Refused:
    decision: Final = command.decision
    if written is None:
        pending: Final = await command.pending(tx, actor, lock=True)
        if isinstance(pending, Refused):
            return pending
        if decision is not None and decision.deploy:
            return REVIEW_REQUIRED
    status: Final = "deployed" if written else "withdrawn" if decision is None else "rejected"
    raw: Final = await tx.query_first(
        _RESOLVE,
        command.revision_id,
        status,
        written.version if written else None,
        actor.user_id,
        decision.note if decision else None,
    )
    if raw is None:
        return ALREADY_DECIDED
    row: Final = checked_row(raw)
    if isinstance(row, Refused):
        return row
    return _Outcome(await detail(tx, actor, row), written, team_keys)


async def _deploy(
    tx: PrismaTransaction, registry: AgentRegistry, actor: Actor, command: Resolve | Rollback, prepared: Prepared
) -> _Outcome | Refused:
    target, expected = prepared.resource_id, prepared.expected_version
    if expected is None and registry.has_configured_name(prepared.candidate.agent_name):
        return Refused(409, "name_conflict", "This agent name is already configured.")
    save: Final = (
        Create({"agent_name": prepared.candidate.agent_name}, target)
        if expected is None
        else Patch(target, {}, expected_version=expected)
    )
    written: Final = await apply_live(tx, registry, save, actor.user_id, prepared.candidate)
    if isinstance(written, Refused):
        return written
    if isinstance(command, Rollback):
        revision: Final = await record_deployment(tx, written, actor.user_id, restored_from=command.request.version)
        return _Outcome(await detail(tx, actor, revision), written)
    grants: Final = (
        await apply_create_grant(tx, prepared.team, target) if expected is None and prepared.team is not None else ()
    )
    if isinstance(grants, Refused):
        return grants
    return await _resolve(tx, actor, command, written, grants)


async def _guarded_write(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, command: Command
) -> _Outcome | Refused:
    if isinstance(command, Resolve) and (not command.decision or not command.decision.deploy):
        return await run_in_store_transaction(client, lambda tx: _resolve(tx, actor, command))
    plan: Final = await run_in_store_transaction(client, lambda tx: command.prepare(tx, actor, lock=False))
    if isinstance(plan, Refused):
        return plan
    error: Final = await validate_changed_destinations(plan.base, plan.candidate)
    if error:
        return error if isinstance(command, Proposal) or error.http_status == 503 else REVIEW_REQUIRED

    async def save(tx: PrismaTransaction) -> _Outcome | Refused:
        verified: Final = await command.prepare(tx, actor, lock=True)
        if isinstance(verified, Refused):
            return verified
        if plan.team != verified.team:
            return TEAM_CHANGED
        if plan != verified or canonical_json_bytes(plan.candidate) != canonical_json_bytes(verified.candidate):
            return REVIEW_REQUIRED
        if isinstance(command, Proposal):
            return await _insert(tx, actor, verified)
        return await _deploy(tx, registry, actor, command, verified)

    return await run_in_store_transaction(client, save)


def _notify(result: AgentChangeDetail) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    try:
        event: Final = AgentChangeEvent(
            event=AlertType.agent_change_proposed if result.status == "proposed" else AlertType.agent_change_decided,
            proposal_id=uuid.UUID(result.id),
            status=result.status,
            version=result.version,
        )
        proxy_logging_obj.slack_alerting_instance.change_alerts.enqueue(event)
    except Exception as exc:  # noqa: BLE001  # an alert cannot invalidate a committed write
        verbose_proxy_logger.warning("Agent change alert unavailable: %s", type(exc).__name__)


async def commit_change(
    client: PrismaClient, registry: AgentRegistry, actor: Actor, command: Command
) -> AgentChangeDetail | Refused:
    outcome: Final = await _guarded_write(client, registry, actor, command)
    if isinstance(outcome, Refused):
        return outcome
    if not isinstance(command, Rollback):
        _notify(outcome.detail)
    if outcome.write:
        await outcome.write.after_commit(client, registry, outcome.team_keys)
    return outcome.detail
