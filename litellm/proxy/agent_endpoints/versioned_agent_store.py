from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, NoReturn, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, AgentWriteEffects, ReviewedFields
from litellm.proxy.agent_endpoints.agent_revision import (
    ManagedAgentSnapshot,
    Refused,
    canonical_json_bytes,
    encrypt_snapshot,
)
from litellm.proxy.agent_endpoints.revision_shape import RevisionRow
from litellm.proxy.agent_endpoints.store_transaction import (
    DeployedRevisionWrite,
    PostCommitEffects,
    bump_agent_version,
    ensure_legacy_baseline,
    insert_deployed_revision,
    map_transaction_error,
    normalize_snapshot,
    project_agent_snapshot,
    require_version,
    run_in_store_transaction,
    run_post_commit,
)
from litellm.proxy.management_helpers.access_group_member_sync import drop_agent_from_access_groups
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_READ: Final = 'SELECT version, identity_managed, object_permission_id FROM "LiteLLM_AgentsTable" WHERE agent_id = $1'
_TAKEN: Final = (
    "SELECT 1 FROM \"LiteLLM_AgentRevision\" WHERE resource_type = 'agent' AND resource_id = $1 "
    'AND version IS NOT NULL UNION ALL SELECT 1 FROM "LiteLLM_RetiredAgent" WHERE original_agent_id = $1 LIMIT 1'
)
_LOCK_KEYS: Final = (
    'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE agent_id = $1 ORDER BY token COLLATE "C" FOR UPDATE'
)
_LOCK_PERMISSION: Final = 'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $1 FOR UPDATE'
_PAYLOAD: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class Create:
    agent: AgentConfig = field(repr=False)
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass(frozen=True, slots=True)
class Replace:
    agent_id: str
    agent: AgentConfig = field(repr=False)
    validate: Callable[[AgentResponse], None] | None = None


@dataclass(frozen=True, slots=True)
class Patch:
    agent_id: str
    agent: PatchAgentRequest = field(repr=False)
    prepare: Callable[[AgentResponse, PatchAgentRequest], Mapping[str, object] | None] | None = None
    expected_version: int | None = None


@dataclass(frozen=True, slots=True)
class Delete:
    agent_id: str


Command: TypeAlias = Create | Replace | Patch | Delete


@dataclass(frozen=True, slots=True)
class Written:
    agent_id: str
    made_from: int | None
    version: int
    result: AgentResponse | Mapping[str, object] = field(repr=False)
    effects: AgentWriteEffects

    def snapshot(self) -> ManagedAgentSnapshot | None:
        return project_agent_snapshot(self.result) if isinstance(self.result, AgentResponse) else None

    async def after_commit(
        self, client: PrismaClient, registry: AgentRegistry, team_keys: tuple[str, ...] = ()
    ) -> None:
        await run_post_commit(
            PostCommitEffects(self.effects, team_keys, (lambda: registry.apply_committed_agent(client, self.agent_id),))
        )


def stale(version: int | None) -> Refused:
    return Refused(
        409, "stale_version", "This agent changed. Reload it and review the changes.", current_version=version
    )


async def _advance(tx: PrismaTransaction, command: Replace | Patch | Delete) -> int | Refused:
    agent_id: Final = command.agent_id
    row: Final = await tx.query_first(_READ, agent_id)
    expected: Final = command.expected_version if isinstance(command, Patch) else None
    if row is None:
        return stale(None) if expected is not None else Refused(404, "not_found", "Agent not found.")
    version: Final = require_version(row, agent_id)
    if expected is not None and version != expected:
        return stale(version)
    if isinstance(command, Delete):
        if row["identity_managed"]:
            await tx.query_raw(_LOCK_KEYS, agent_id)
    elif command.agent.get("object_permission") is not None and row["object_permission_id"] is not None:
        await tx.query_raw(_LOCK_PERMISSION, row["object_permission_id"])
    advanced: Final = await bump_agent_version(tx, agent_id, version, version)
    if version == 0:
        preimage: Final = await tx.litellm_agentstable.find_unique(where={"agent_id": agent_id})
        if preimage is None:
            return stale(None)
        await ensure_legacy_baseline(tx, agent_id, preimage)
    return advanced


async def _mutate(
    tx: PrismaTransaction,
    registry: AgentRegistry,
    command: Command,
    actor: str,
    reviewed: ReviewedFields | None,
) -> Written | Refused:
    agent_id: Final = command.agent_id
    if isinstance(command, Create):
        if await tx.query_first(_TAKEN, agent_id):
            return Refused(409, "name_conflict", "The reserved agent ID is already in use.")
        created, create_effects = await registry.add_agent_in_transaction(
            command.agent, tx, actor, agent_id, reviewed=reviewed
        )
        version: Final = await bump_agent_version(tx, agent_id, 0)
        return Written(agent_id, None, version, created, create_effects)
    # Match the group -> token -> agent lock order used by access group writes.
    detached: Final = await drop_agent_from_access_groups(tx, agent_id) if isinstance(command, Delete) else ()
    advanced: Final = await _advance(tx, command)
    if isinstance(advanced, Refused):
        return advanced
    if isinstance(command, Delete):
        deleted, delete_effects = await registry.delete_agent_in_transaction(agent_id, tx, detached_groups=detached)
        return Written(agent_id, advanced - 1, advanced, deleted, delete_effects)
    updated, effects = (
        await registry.update_agent_in_transaction(agent_id, command.agent, tx, actor, validate=command.validate)
        if isinstance(command, Replace)
        else await registry.patch_agent_in_transaction(
            agent_id, command.agent, tx, actor, prepare=command.prepare, reviewed=reviewed
        )
    )
    return Written(agent_id, advanced - 1, advanced, updated, effects)


def _editable(snapshot: ManagedAgentSnapshot) -> ReviewedFields:
    fields: Final = _PAYLOAD.validate_json(canonical_json_bytes(snapshot))
    return ReviewedFields(
        json.dumps(fields["agent_card_params"] or {}),
        json.dumps(fields["litellm_params"]),
        json.dumps(fields["static_headers"] or {}),
        snapshot.extra_headers or (),
    )


async def apply_live(
    tx: PrismaTransaction,
    registry: AgentRegistry,
    command: Command,
    actor: str,
    reviewed: ManagedAgentSnapshot | None = None,
) -> Written | Refused:
    written: Final = await _mutate(tx, registry, command, actor, _editable(reviewed) if reviewed else None)
    if isinstance(written, Refused):
        return written
    if reviewed is not None:
        persisted: Final = written.snapshot()
        if persisted is None or canonical_json_bytes(persisted) != canonical_json_bytes(normalize_snapshot(reviewed)):
            return Refused(409, "review_required", "The saved configuration would differ. Submit it for review again.")
    return written


async def record_deployment(
    tx: PrismaTransaction, written: Written, actor: str, *, restored_from: int | None = None
) -> RevisionRow:
    snapshot: Final = written.snapshot()
    kind: Final = (
        "delete"
        if snapshot is None
        else "rollback"
        if restored_from is not None
        else ("admin_create" if written.made_from is None else "admin_edit")
    )
    return await insert_deployed_revision(
        tx,
        DeployedRevisionWrite(
            written.agent_id,
            kind,
            written.made_from,
            written.version,
            restored_from,
            actor,
            actor,
            encrypt_snapshot(snapshot) if snapshot is not None else None,
        ),
    )


def _admin_error(exc: Exception) -> Refused:
    if isinstance(exc, (HTTPException, ValueError)):
        raise exc
    return map_transaction_error(exc)


async def commit(
    prisma_client: PrismaClient, registry: AgentRegistry, command: Command, actor: str
) -> Written | Refused:
    async def save(tx: PrismaTransaction) -> Written | Refused:
        result: Final = await apply_live(tx, registry, command, actor)
        if isinstance(result, Written):
            await record_deployment(tx, result, actor)
        return result

    first: Final = await run_in_store_transaction(prisma_client, save, map_error=_admin_error)
    retry: Final = (
        isinstance(command, Patch)
        and command.expected_version is None
        and isinstance(first, Refused)
        and first.code == "stale_version"
    )
    outcome: Final = await run_in_store_transaction(prisma_client, save, map_error=_admin_error) if retry else first
    if isinstance(outcome, Written):
        await outcome.after_commit(prisma_client, registry)
    elif retry and outcome.code == "stale_version":
        return Refused(
            409, "save_conflict", "This agent changed again. Reload and retry.", current_version=outcome.current_version
        )
    return outcome


def raise_refusal(result: Refused) -> NoReturn:
    detail: Final = {
        "code": result.code,
        "message": result.message,
        **({"field": result.field} if result.field is not None else {}),
        **({"current_version": result.current_version} if result.current_version is not None else {}),
    }
    raise HTTPException(result.http_status, detail=detail)


async def save_agent(
    client: PrismaClient, registry: AgentRegistry, command: Create | Replace | Patch, actor: str
) -> AgentResponse:
    outcome: Final = await commit(client, registry, command, actor)
    if isinstance(outcome, Refused):
        raise_refusal(outcome)
    if not isinstance(outcome.result, AgentResponse):
        raise TypeError("Invalid agent write result")
    return outcome.result.model_copy(update={"version": outcome.version})
