import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypedDict, TypeVar, runtime_checkable

from fastapi import HTTPException
from httpx import TransportError
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.agent_endpoints.identity_store import evict_cached_bindings
from litellm.proxy.agent_endpoints.kill_switch import restore_kill_switch
from litellm.proxy.agent_endpoints.managed_identity import (
    IdentityHistoryEntry,
    managed_write_fields,
    raise_identity_failure,
)
from litellm.proxy.agent_endpoints.okta_identity import okta_issuers
from litellm.proxy.change_requests.agent_config import agent_config, unreadable_agent_config, unrestored_fields
from litellm.proxy.change_requests.agent_grant import (
    GrantTransaction,
    grant_agent_to_restricted_team,
    invalidate_team_grant,
)
from litellm.proxy.change_requests.types import SnapshotConfig
from litellm.proxy.change_requests.versions import (
    VERSION_FIELDS,
    DeployFailed,
    Version,
    VersionConflict,
    VersionTransaction,
    record_version,
    require_deploy,
    version_transaction,
)
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
from litellm.proxy.management_helpers.object_permission_utils import (
    prepare_object_permission_upsert,
)
from litellm.proxy.utils import PrismaClient, query_raw_rows
from litellm.repositories.base_repository import is_unique_violation
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    AgentsRepository,
    ObjectPermissionRepository,
    RetiredAgentIdentityRepository,
)
from litellm.types.agents import AgentConfig, AgentKillSwitchConfig, AgentResponse, PatchAgentRequest
from litellm.types.proxy.agent_identity import AgentIdentityFailure, OktaIdentityConfig, identity_config_model

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models
    from prisma.types import LiteLLM_AgentsTableInclude, LiteLLM_RetiredAgentIdentityWhereUniqueInput


class AgentObjectPermissionRecord(Protocol):
    def model_dump(self) -> dict[str, object]: ...

    def dict(self) -> dict[str, object]: ...


class AgentAlreadyDeleted(ValueError):
    """The agent was gone by the time the delete acquired the row lock."""


class AgentIdWhere(TypedDict):
    agent_id: ReadOnly[str]


class AgentRecordDump(TypedDict):
    agent_id: str
    agent_name: str
    litellm_params: dict[str, object] | None
    agent_card_params: dict[str, object]
    static_headers: dict[str, str] | None
    extra_headers: list[str] | None
    kill_switch: ReadOnly[AgentKillSwitchConfig | None]
    access_group_ids: ReadOnly[Sequence[str] | None]
    object_permission: dict[str, object] | None
    spend: float
    tpm_limit: int | None
    rpm_limit: int | None
    session_tpm_limit: int | None
    session_rpm_limit: int | None
    created_at: datetime
    updated_at: datetime
    created_by: str | None
    updated_by: str | None


class AgentRecord(Protocol):
    @property
    def agent_id(self) -> str: ...

    @property
    def agent_name(self) -> str: ...

    @property
    def litellm_params(self) -> Mapping[str, object] | None: ...

    @property
    def object_permission_id(self) -> str | None: ...

    @property
    def object_permission(self) -> AgentObjectPermissionRecord | None: ...

    @property
    def access_group_ids(self) -> Sequence[str] | None: ...

    @property
    def agent_access_groups(self) -> Sequence[str]: ...

    @property
    def kill_switch(self) -> Mapping[str, object] | None: ...

    @property
    def spend(self) -> float: ...

    @property
    def version(self) -> int: ...

    @property
    def updated_by(self) -> str: ...

    @property
    def updated_at(self) -> datetime: ...

    def model_dump(self) -> AgentRecordDump: ...

    def __iter__(self) -> Iterator[tuple[str, object]]: ...


class AgentTableClient(Protocol):
    async def create(
        self,
        data: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> AgentRecord: ...

    async def find_unique(
        self,
        where: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> AgentRecord | None: ...

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        order: Mapping[str, str] | None = None,
        include: Mapping[str, object] | None = None,
    ) -> Sequence[AgentRecord]: ...

    async def update(
        self,
        data: Mapping[str, object],
        where: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> AgentRecord | None: ...

    async def delete(
        self,
        where: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> AgentRecord | None: ...


def agents_table(prisma_client: PrismaClient, *, use_writer: bool = False) -> AgentTableClient:
    table: Final[AgentTableClient] = AgentsRepository(prisma_client, use_writer=use_writer).table  # pyright: ignore[reportAssignmentType]  # prisma rows type model_dump() as a plain dict, not AgentRecordDump
    return table


class VersionedAgentRow(Protocol):
    @property
    def agent_access_groups(self) -> Sequence[str]: ...

    @property
    def agent_id(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def updated_by(self) -> str: ...

    @property
    def updated_at(self) -> datetime: ...

    def model_dump(self) -> Mapping[str, object]: ...


_WrittenRow = TypeVar("_WrittenRow", bound=VersionedAgentRow | None)


AGENT_INCLUDE: Final["LiteLLM_AgentsTableInclude"] = {"object_permission": True, "identity": True}
_AGENT_WRITE_TIMEOUT: Final = timedelta(seconds=30)
_AGENT_LOCK_SQL: Final = 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = $1 FOR UPDATE'
_MANAGED_AGENT_KEYS: Final = (
    'SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = $1 '
    'AND EXISTS (SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = $1 AND identity_managed) '
    'ORDER BY token COLLATE "C"'
)


def _key_tokens(rows: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    return tuple(str(row["token"]) for row in rows)


@asynccontextmanager
async def _locked_agent_deletion(
    client: PrismaClient, agent_id: str
) -> AsyncGenerator[tuple["Prisma", tuple[str, ...]], None]:
    """Lock keys before the agent, like group removal and spend updates. Retry if a key arrived while waiting."""
    for _ in range(3):
        async with client.tx(timeout=_AGENT_WRITE_TIMEOUT) as tx:
            keys = await tx.query_raw(_MANAGED_AGENT_KEYS + " FOR UPDATE", agent_id)
            _ = await tx.query_raw(_AGENT_LOCK_SQL, agent_id)
            if keys == await tx.query_raw(_MANAGED_AGENT_KEYS, agent_id):
                yield tx, _key_tokens(keys)
                return
    raise HTTPException(status_code=409, detail="Agent keys changed concurrently. Retry the request.")


def agent_version(row: VersionedAgentRow) -> Version | None:
    agent: Final = _readable_agent(row.model_dump())
    if agent is None:
        return None
    config: Final = agent_config(agent, agent_access_groups=row.agent_access_groups)
    return Version(row.version, config, row.updated_by, row.updated_at)


def _grant_tx(tx: object) -> GrantTransaction:
    grants: Final[GrantTransaction] = tx  # pyright: ignore[reportAssignmentType]  # prisma's generated inputs are TypedDicts; the grant passes plain mappings
    return grants


class AgentDeploy(NamedTuple):
    proposal_id: str
    note: str | None = None
    decided_at: datetime | None = None
    grant_team_id: str | None = None
    team_reviewer: str | None = None


class AgentRollback(NamedTuple):
    version: int
    config: SnapshotConfig
    source_version: int


def agent_history_version(row: VersionedAgentRow, deploy: AgentDeploy | None = None) -> Version:
    version: Final = agent_version(row)
    if version is not None:
        return version
    if deploy is not None:
        raise HTTPException(
            409, f"Change request {deploy.proposal_id} was made against an agent this release cannot read"
        )
    return Version(row.version, unreadable_agent_config(row.model_dump()), row.updated_by, row.updated_at)


# interface-ok: every writer of agent config records its write through this one call
async def record_agent_version(
    tx: VersionTransaction,
    before: VersionedAgentRow | None,
    after: VersionedAgentRow | None,
    by: str,
    deploy: AgentDeploy | None = None,
    *,
    restored_from: int | None = None,
    restore_note: str | None = None,
) -> None:
    """Record an agent write as its next deployed version; rows must be read with AGENT_INCLUDE."""
    written: Final = after or before
    if written is None:
        return
    refusal: Final = await record_version(
        tx,
        "agent",
        written.agent_id,
        before=agent_history_version(before, deploy) if before is not None else None,
        after=agent_history_version(after, deploy) if after is not None else None,
        by=by,
        proposal_id=deploy.proposal_id if deploy else None,
        note=deploy.note if deploy else restore_note,
        decided_at=deploy.decided_at if deploy else None,
        restored_from=restored_from,
    )
    require_deploy(refusal)


def _prepared_version(agent: Mapping[str, object], row: AgentRecord | None) -> int | None:
    if row is None or {"identity", "execution_mode", "enabled", "object_permission"}.isdisjoint(agent):
        return None
    return row.version


async def _write_agent(
    prisma_client: PrismaClient,
    write: Callable[[AgentTableClient, AgentRecord | None], Awaitable[_WrittenRow]],
    *,
    agent_id: str | None,
    by: str,
    deploy: AgentDeploy | AgentRollback | None = None,
    permission_id: str | None = None,
    prepared_version: int | None = None,
) -> tuple[_WrittenRow, "prisma_models.LiteLLM_ResourceVersion | None"]:
    async with prisma_client.tx(timeout=_AGENT_WRITE_TIMEOUT) as tx:
        if isinstance(deploy, AgentRollback):
            await _lock_rollback_groups(tx, deploy)
        co_owners: Final = (
            await _lock_permission_owners(tx, permission_id, excluding=agent_id)
            if permission_id is not None and agent_id is not None
            else ()
        )
        table: Final[AgentTableClient] = tx.litellm_agentstable  # pyright: ignore[reportAssignmentType]  # prisma rows type model_dump() as a plain dict, not AgentRecordDump
        if agent_id is not None:
            _ = await tx.query_raw(_AGENT_LOCK_SQL, agent_id)
        before: Final = (
            await table.find_unique(where={"agent_id": agent_id}, include=AGENT_INCLUDE)
            if agent_id is not None
            else None
        )
        if agent_id is not None and before is None:
            raise _gone(agent_id, deploy, ValueError(f"Agent not found, passed agent_id={agent_id}"))
        if before is not None and prepared_version is not None and before.version != prepared_version:
            raise HTTPException(409, "Agent changed while preparing the update. Retry the request.")
        written: Final = await write(table, before)
        proposal: Final = deploy if isinstance(deploy, AgentDeploy) else None
        # Team deletion locks the team before clearing the proposal’s foreign key.
        grant: Final = (
            await grant_agent_to_restricted_team(
                _grant_tx(tx), proposal.grant_team_id, written.agent_id, proposal.proposal_id, proposal.team_reviewer
            )
            if written is not None and proposal is not None and proposal.grant_team_id is not None
            else None
        )
        grant_keys: Final = require_deploy(grant)
        if written is not None:
            if isinstance(deploy, AgentRollback):
                _require_restored(deploy, written)
            try:
                await record_agent_version(
                    version_transaction(tx),
                    before,
                    written,
                    by,
                    proposal,
                    restored_from=deploy.source_version if isinstance(deploy, AgentRollback) else None,
                    restore_note=(
                        "This snapshot omitted legacy agent groups. The current groups were kept."
                        if isinstance(deploy, AgentRollback) and "agent_access_groups" not in deploy.config
                        else None
                    ),
                )
                await _version_permission_owners(tx, co_owners, by)
            except VersionConflict as exc:
                raise HTTPException(status_code=500, detail="Failed to record agent version") from exc
        restored: Final = (
            await _restored_version(tx, written.agent_id, deploy.version)
            if isinstance(deploy, AgentRollback) and written is not None
            else None
        )
    await publish_config_change_for_object_type(AgentsRepository.table_name)
    if grant_keys is not None:
        await invalidate_team_grant(grant_keys)
    return written, restored


async def _restored_version(tx: "Prisma", agent_id: str, version: int) -> "prisma_models.LiteLLM_ResourceVersion":
    from prisma.models import LiteLLM_ResourceVersion

    rows: Final = await tx.query_raw(
        f"""SELECT {VERSION_FIELDS}
            FROM "LiteLLM_ResourceVersion" WHERE resource_type = 'agent' AND resource_id = $1 AND version = $2""",
        agent_id,
        version,
    )
    if not rows:
        raise DeployFailed(409, "The restored version is unavailable")
    return LiteLLM_ResourceVersion.model_validate(rows[0])


def _require_restored(rollback: AgentRollback, written: VersionedAgentRow) -> None:
    if written.version != rollback.version:
        raise HTTPException(409, "The agent changed during rollback")
    version: Final = agent_version(written)
    if version is None:
        raise HTTPException(409, "This release cannot read the restored agent")
    # Older snapshots did not capture legacy groups. Preserve the current grants in that case.
    expected: Final = {"agent_access_groups": version.config["agent_access_groups"], **rollback.config}
    unrestored: Final = unrestored_fields(expected, version.config)
    if unrestored:
        raise DeployFailed(
            409,
            f"The agent writer cannot restore this version exactly, so nothing was written: {', '.join(unrestored)}",
        )


def object_permission_table(
    prisma_client: PrismaClient,
) -> "TableActions[prisma_models.LiteLLM_ObjectPermissionTable]":
    table: Final[TableActions[prisma_models.LiteLLM_ObjectPermissionTable]] = ObjectPermissionRepository(
        prisma_client, use_writer=True
    ).table
    return table


class AgentPermissionWrite(TypedDict, total=False):
    create: ReadOnly[Mapping[str, object]]
    update: ReadOnly[Mapping[str, object]]


async def _permission_write(
    incoming: Mapping[str, object],
    existing_id: str | None,
    client: PrismaClient,
) -> AgentPermissionWrite | None:
    raw: Final = incoming.get("object_permission")
    if raw is None:
        return None
    permission: Final = _AGENT_PARAMS_ADAPTER.validate_python(raw)
    prepared: Final = await prepare_object_permission_upsert(
        permission, existing_id, WriterPinnedClient(client.writer_db)
    )
    if existing_id is None:
        created: Final[AgentPermissionWrite] = {"create": prepared.record}
        return created
    updated: Final[AgentPermissionWrite] = {"update": prepared.record}
    return updated


async def _managed_fields(
    incoming: Mapping[str, object],
    existing: AgentResponse | None,
    updated_by: str,
    client: PrismaClient,
) -> Mapping[str, object]:
    from litellm.proxy.proxy_server import litellm_jwtauth

    okta_orgs: Final = MappingProxyType({issuer: okta.org for issuer, okta in okta_issuers(litellm_jwtauth).items()})
    result: Final = managed_write_fields(incoming, existing, updated_by, okta_orgs)
    if isinstance(result, AgentIdentityFailure):
        raise_identity_failure(result, 400)
    history: Final = result.get("retired_identities")
    if history is None:
        return result
    history_results: Final = tuple(
        await asyncio.gather(*(_new_identity_history(entry, existing, client) for entry in history["create"]))
    )
    history_failure: Final = next(
        (history_result for history_result in history_results if isinstance(history_result, AgentIdentityFailure)), None
    )
    if history_failure is not None:
        raise_identity_failure(history_failure, 409)
    additions: Final = tuple(
        history_result
        for history_result in history_results
        if history_result is not None and not isinstance(history_result, AgentIdentityFailure)
    )
    return (
        {**result, "retired_identities": {"create": additions}}
        if additions
        else MappingProxyType({key: value for key, value in result.items() if key != "retired_identities"})
    )


async def _new_identity_history(
    entry: IdentityHistoryEntry, existing: AgentResponse | None, client: PrismaClient
) -> IdentityHistoryEntry | AgentIdentityFailure | None:
    where: Final[LiteLLM_RetiredAgentIdentityWhereUniqueInput] = {
        "provider_tenant_id_client_id": {
            "provider": entry["provider"],
            "tenant_id": entry["tenant_id"],
            "client_id": entry["client_id"],
        }
    }
    prior: Final = await RetiredAgentIdentityRepository(client, use_writer=True).table.find_unique(where=where)
    if prior is None:
        return entry
    if existing is None or prior.agent_id != existing.agent_id:
        provider: Final = "Okta" if entry["provider"] == "okta" else "Entra"
        return AgentIdentityFailure(message=f"{provider} application was already registered to another agent")
    return None


class _BoundIdentity(Protocol):
    @property
    def provider(self) -> str: ...
    @property
    def tenant_id(self) -> str: ...
    @property
    def client_id(self) -> str: ...


@runtime_checkable
class _HasWorkloadPrincipal(Protocol):
    @property
    def workload_principal_id(self) -> str | None: ...


def _binding_cache_keys(identity: _BoundIdentity) -> tuple[tuple[str, str, str], ...]:
    primary: Final = (identity.provider, identity.tenant_id, identity.client_id)
    if isinstance(identity, _HasWorkloadPrincipal) and identity.workload_principal_id:
        return (primary, (identity.provider, identity.tenant_id, identity.workload_principal_id))
    return (primary,)


async def _evict_cached_bindings(*identities: _BoundIdentity | None) -> None:
    from itertools import chain

    from litellm.proxy.proxy_server import user_api_key_cache

    keys: Final = tuple(
        chain.from_iterable(_binding_cache_keys(identity) for identity in identities if identity is not None)
    )
    await evict_cached_bindings(user_api_key_cache, keys)


async def _was_deleted(client: PrismaClient, agent_id: str) -> bool:
    rows: Final = await query_raw_rows(
        client.writer_db,
        'SELECT config IS NULL AS deleted FROM "LiteLLM_ResourceVersion" '
        "WHERE resource_type = 'agent' AND resource_id = $1 AND status = 'deployed' AND version IS NOT NULL "
        "ORDER BY version DESC LIMIT 1",
        agent_id,
    )
    return bool(rows) and rows[0]["deleted"] is True


def _registration_conflict(agent: Mapping[str, object], existing_identity: object = None) -> HTTPException:
    identity: Final = agent.get("identity") if agent.get("identity") is not None else existing_identity
    provider_name: Final[object] = getattr(identity, "provider", None)
    is_okta: Final = identity_config_model(identity) is OktaIdentityConfig or provider_name == "okta"
    provider: Final = "Okta" if is_okta else "Entra"
    return HTTPException(409, f"Agent name or {provider} application is already registered")


def _dump_agent_params(raw: Mapping[str, object]) -> dict[str, object]:
    model_dump: Final[Callable[[], dict[str, object]] | None] = getattr(raw, "model_dump", None)
    if model_dump is not None:
        return model_dump()
    return dict(raw) if raw else {}


_AGENT_PARAMS_MASKER: Final = SensitiveDataMasker()
_REDACT_AGENT_PARAMS_MAX_DEPTH: Final = 10
_AGENT_PARAMS_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
_AGENT_PARAMS_SEQUENCE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_EMPTY_LITELLM_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


def redact_sensitive_agent_litellm_params(litellm_params: object, _depth: int = 0) -> object:
    """
    Replace credential-bearing values in an agent's litellm_params with
    ``REDACTED_BY_LITELM_STRING`` while preserving non-secret keys (``model``,
    ``is_public``, rate-limit config). Used so list/get/create/update
    responses never echo a stored provider credential back to the caller.

    Handles a plain dict, a JSON-serialized string (some callers hold the
    in-memory registry's params that way), and ``None`` at the top level;
    anything else is passed through. Recursion depth is bounded to match the
    convention documented in ``tests/code_coverage_tests/recursive_detector.py``.
    """
    if litellm_params is None:
        return None
    if isinstance(litellm_params, str):
        if _depth >= _REDACT_AGENT_PARAMS_MAX_DEPTH:
            return REDACTED_BY_LITELM_STRING
        try:
            parsed_params: Final = _AGENT_PARAMS_ADAPTER.validate_json(litellm_params)
        except ValidationError:
            return REDACTED_BY_LITELM_STRING
        return json.dumps(_redact_agent_params_tree(parsed_params, _depth + 1))
    return _redact_agent_params_tree(litellm_params, _depth)


def _redact_agent_params_tree(value: object, _depth: int) -> object:
    """Structural recursion over an already-parsed litellm_params value: a
    dict redacts sensitive keys and recurses into the rest, a list redacts
    each element (so a secret nested inside a list of provider configs is
    still caught), and anything else -- including a plain string leaf, which
    must never be re-interpreted as a JSON blob -- passes through unchanged.
    """
    if _depth >= _REDACT_AGENT_PARAMS_MAX_DEPTH:
        return REDACTED_BY_LITELM_STRING
    if isinstance(value, list):
        typed_items: Final = _AGENT_PARAMS_SEQUENCE_ADAPTER.validate_python(value)
        return tuple(_redact_agent_params_tree(item, _depth + 1) for item in typed_items)
    if not isinstance(value, dict):
        return value
    typed_params: Final = _AGENT_PARAMS_ADAPTER.validate_python(value)
    return {
        key: (
            REDACTED_BY_LITELM_STRING
            if _AGENT_PARAMS_MASKER.is_sensitive_key(key)
            else _redact_agent_params_tree(nested_value, _depth + 1)
        )
        for key, nested_value in typed_params.items()
    }


def parse_agent_litellm_params(value: object) -> Mapping[str, object]:
    """Normalize a stored litellm_params column to a read-only mapping.

    The prisma Json column comes back as either an already-parsed dict or a
    JSON string depending on the read path, so handle both rather than
    assuming one. Only ever read from (merge-source lookups), never mutated
    or re-serialized directly, so a read-only view is enough here.
    """
    if isinstance(value, str):
        try:
            return _AGENT_PARAMS_ADAPTER.validate_json(value)
        except ValidationError:
            return _EMPTY_LITELLM_PARAMS
    if isinstance(value, Mapping):
        try:
            return _AGENT_PARAMS_ADAPTER.validate_python(value)
        except ValidationError:
            return _EMPTY_LITELLM_PARAMS
    return _EMPTY_LITELLM_PARAMS


_KILL_SWITCH_ADAPTER: Final[TypeAdapter[AgentKillSwitchConfig | None]] = TypeAdapter(AgentKillSwitchConfig | None)


def parse_agent_kill_switch(value: object) -> AgentKillSwitchConfig | None:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            return _KILL_SWITCH_ADAPTER.validate_json(value)
        return _KILL_SWITCH_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def serialize_agent_kill_switch(incoming: object, existing: object) -> str:
    """prisma-client-py drops ``None`` from update data, so a cleared kill switch is stored as the JSON literal
    ``null`` (read back as ``None``), the same convention ``memory_endpoints`` uses for ``Json?`` columns."""
    restored: Final = restore_kill_switch(
        _KILL_SWITCH_ADAPTER.validate_python(incoming), parse_agent_kill_switch(existing)
    )
    return safe_dumps(restored.model_dump() if restored is not None else None)


_MISSING_AGENT_PARAM: Final = object()
_RESTORE_AGENT_PARAMS_MAX_DEPTH: Final = 10


def _restore_redacted_nested_value(incoming_value: object, existing_value: object, _depth: int) -> object:
    """Recurse into a non-sensitively-named dict/list value so a secret
    nested underneath it (e.g. inside a list of per-provider configs) is
    still restored, not just top-level keys. Mirrors the shapes
    ``redact_sensitive_agent_litellm_params`` recurses into on read, so
    restore and redact stay symmetric.

    List elements are paired with the existing list by position: with no
    stable per-element identity in an arbitrary ``dict[str, object]`` schema,
    index is the same correspondence every other part of this restore (and
    the endpoints' existing full-replace-on-PUT semantics) already assumes.
    This correctly preserves a masked secret across an ordinary edit of that
    same entry's other fields; it does not protect against a caller who both
    reorders/resizes the list AND echoes back a masked marker in the same
    request, which is a known, narrow limitation (see LIT-6736 PR discussion)
    rather than a cross-entry credential leak in the common case.

    A value collapsed to the flat marker by the read side's depth cap is
    recovered wholesale from ``existing_value`` (rather than the marker
    string itself getting persisted) whenever ``existing_value`` isn't
    already that same flat marker. Depth-bounded like its read-side
    counterpart; a value at the cap is returned unchanged rather than
    corrupted.
    """
    if incoming_value == REDACTED_BY_LITELM_STRING and existing_value != REDACTED_BY_LITELM_STRING:
        return existing_value
    if _depth >= _RESTORE_AGENT_PARAMS_MAX_DEPTH:
        return incoming_value
    if isinstance(incoming_value, Mapping):
        typed_incoming_map: Final = _AGENT_PARAMS_ADAPTER.validate_python(incoming_value)
        existing_map: Final = (
            _AGENT_PARAMS_ADAPTER.validate_python(existing_value)
            if isinstance(existing_value, Mapping)
            else _EMPTY_LITELLM_PARAMS
        )
        return restore_redacted_litellm_params(typed_incoming_map, existing_map, _depth + 1)
    if isinstance(incoming_value, (list, tuple)):
        typed_incoming_seq: Final = _AGENT_PARAMS_SEQUENCE_ADAPTER.validate_python(incoming_value)
        existing_seq: Final = (
            _AGENT_PARAMS_SEQUENCE_ADAPTER.validate_python(existing_value)
            if isinstance(existing_value, (list, tuple))
            else ()
        )
        return tuple(
            _restore_redacted_nested_value(
                item,
                existing_seq[index] if index < len(existing_seq) else None,
                _depth + 1,
            )
            for index, item in enumerate(typed_incoming_seq)
        )
    return incoming_value


def _resolved_agent_param_value(
    key: str,
    incoming: Mapping[str, object],
    existing: Mapping[str, object],
    _depth: int,
) -> object:
    """The value ``key`` should end up with in a restored litellm_params, or
    ``_MISSING_AGENT_PARAM`` when it should be dropped entirely."""
    if key in incoming:
        value: Final = incoming[key]
        if _AGENT_PARAMS_MASKER.is_sensitive_key(key):
            return existing.get(key, _MISSING_AGENT_PARAM) if value == REDACTED_BY_LITELM_STRING else value
        return _restore_redacted_nested_value(value, existing.get(key), _depth)
    if _AGENT_PARAMS_MASKER.is_sensitive_key(key):
        return existing.get(key, _MISSING_AGENT_PARAM)
    return _MISSING_AGENT_PARAM


def _patched_access_group_ids(agent: PatchAgentRequest) -> Mapping[str, object]:
    if "access_group_ids" not in agent:
        return MappingProxyType({})
    return MappingProxyType({"access_group_ids": tuple(dict.fromkeys(agent.get("access_group_ids") or ()))})


def _restored_legacy_groups(deploy: AgentDeploy | AgentRollback | None) -> Mapping[str, object]:
    """Older snapshots omitted legacy groups. Keep the live grants when restoring one."""
    if not isinstance(deploy, AgentRollback) or "agent_access_groups" not in deploy.config:
        return MappingProxyType({})
    try:
        groups: Final = TypeAdapter(list[str]).validate_python(deploy.config["agent_access_groups"], strict=True)
    except ValidationError:
        raise HTTPException(409, "This release cannot restore the stored agent access groups") from None
    return MappingProxyType({"agent_access_groups": groups})


def _credential_fields(
    agent: AgentConfig | PatchAgentRequest,
    locked: AgentRecord | None,
    *,
    replace: bool = False,
    dump: Callable[[object], str] = safe_dumps,
) -> Mapping[str, object]:
    # An earlier read may predate a rotation that committed while we waited for the lock.
    switch: Final = (
        {"kill_switch": serialize_agent_kill_switch(agent.get("kill_switch"), locked.kill_switch if locked else None)}
        if replace or "kill_switch" in agent
        else {}
    )
    if not replace and "litellm_params" not in agent:
        return switch
    incoming: Final = _dump_agent_params(agent.get("litellm_params") or _EMPTY_LITELLM_PARAMS)
    existing: Final = parse_agent_litellm_params(locked.litellm_params if locked else None)
    return {**switch, "litellm_params": dump(restore_redacted_litellm_params(incoming, existing))}


def restore_redacted_litellm_params(
    incoming: Mapping[str, object],
    existing: Mapping[str, object],
    _depth: int = 0,
) -> dict[str, object]:
    """Restore the real credential behind any litellm_params value the caller
    echoed back as ``REDACTED_BY_LITELM_STRING``, and behind any sensitive key
    omitted entirely, so an edit to an unrelated field never overwrites (or
    silently drops) a stored provider credential -- the UI never has to
    read-and-resend a secret to keep it. Recurses into nested dicts and lists
    so a secret nested under a non-sensitively-named key is restored too.

    A sensitive key given a real (non-marker) value, including an explicit
    empty string, is treated as a deliberate update -- that's how a caller
    clears a credential. Non-sensitive keys always take the incoming value
    (recursed into), matching the endpoints' existing full-replace-on-PUT /
    merge-on-PATCH semantics for everything that isn't a secret.
    """
    all_keys: Final = frozenset(incoming) | frozenset(existing)
    return {
        key: value
        for key in all_keys
        if (value := _resolved_agent_param_value(key, incoming, existing, _depth)) is not _MISSING_AGENT_PARAM
    }


_GRANT_MIGRATION_ACTOR: Final = "system:agent-grant-migration"


async def _lock_rollback_groups(tx: "Prisma", rollback: AgentRollback) -> None:
    """Keep access groups from disappearing between validation and commit."""
    groups: Final = rollback.config.get("access_group_ids")
    if not groups:
        return
    if not isinstance(groups, list):
        raise HTTPException(409, "This release cannot restore the stored access groups")
    locked: Final = await tx.query_raw(
        'SELECT access_group_id FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = ANY($1::text[]) '
        "ORDER BY access_group_id FOR KEY SHARE",
        groups,
    )
    if len(locked) != len(groups):
        raise HTTPException(409, "This version refers to a deleted access group")


async def _check_rollback_grants(
    client: PrismaClient, agent_id: str, agent: PatchAgentRequest, deploy: AgentDeploy | AgentRollback | None
) -> None:
    """After a config edit only history remembers which grants the startup migration replaced."""
    if not isinstance(deploy, AgentRollback):
        return
    permission: Final = agent.get("object_permission")
    grants: Final = permission.get("agents") if permission else None
    if not grants:
        return
    retired: Final = await query_raw_rows(
        client.writer_db,
        """SELECT 1 FROM "LiteLLM_ResourceVersion" migrated
           JOIN "LiteLLM_ResourceVersion" previous
             ON previous.resource_type = migrated.resource_type AND previous.resource_id = migrated.resource_id
            AND previous.version = migrated.made_from
           WHERE migrated.resource_type = 'agent' AND migrated.resource_id = $1
             AND migrated.status = 'deployed' AND migrated.created_by = $2
             AND EXISTS (
                 SELECT FROM unnest($3::text[]) AS requested(id)
                 WHERE jsonb_exists(previous.config->'object_permission'->'agents', requested.id)
                   AND NOT COALESCE(jsonb_exists(migrated.config->'object_permission'->'agents', requested.id), false)
             ) LIMIT 1""",
        agent_id,
        _GRANT_MIGRATION_ACTOR,
        list(grants),
    )
    if retired:
        raise HTTPException(409, "This version contains migrated agent grants")


async def _lock_permission_owners(
    tx: "Prisma", permission_id: str, *, excluding: str | None = None
) -> Sequence[VersionedAgentRow]:
    """Lock every owner in the same order, including the agent the caller versions directly."""
    locked: Final = await tx.query_raw(
        'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE object_permission_id = $1 '
        'ORDER BY agent_id COLLATE "C" FOR UPDATE',
        permission_id,
    )
    if not locked or (excluding is not None and len(locked) == 1):
        return ()
    owners: Final = await tx.litellm_agentstable.find_many(
        where={"object_permission_id": permission_id}, include=AGENT_INCLUDE
    )
    return tuple(owner for owner in owners if owner.agent_id != excluding)


async def _version_permission_owners(tx: "Prisma", owners: Sequence[VersionedAgentRow], by: str) -> None:
    for owner in owners:
        written = await tx.litellm_agentstable.update(
            where={"agent_id": owner.agent_id},
            data={"version": {"increment": 1}, "updated_by": by},
            include=AGENT_INCLUDE,
        )
        if written is None:
            raise RuntimeError("Missing locked agent during permission update")
        await record_agent_version(version_transaction(tx), owner, written, by)


async def _migrate_agent_grant(
    client: PrismaClient, permission_id: str, original: Sequence[str], translated: Sequence[str]
) -> int:
    """A permission may belong to several agents. Lock all owners before changing their shared config."""
    async with client.tx(timeout=_AGENT_WRITE_TIMEOUT) as tx:
        owners: Final = await _lock_permission_owners(tx, permission_id)
        if not owners:
            return 0
        updated: Final = await tx.litellm_objectpermissiontable.update_many(
            where={"object_permission_id": permission_id, "agents": {"equals": list(original)}},
            data={"agents": list(translated)},
        )
        if not updated:
            return 0
        await _version_permission_owners(tx, owners, _GRANT_MIGRATION_ACTOR)
    await publish_config_change_for_object_type(AgentsRepository.table_name)
    return updated


class GrantMigrationResult(NamedTuple):
    rewritten: int
    missed: int


def _gone(agent_id: str, deploy: AgentDeploy | AgentRollback | None, otherwise: Exception) -> Exception:
    if deploy is None:
        return otherwise
    if isinstance(deploy, AgentRollback):
        return HTTPException(409, f"Agent {agent_id} was deleted during rollback")
    return HTTPException(409, f"Agent {agent_id} was deleted after it was proposed")


def _readable_agent(db_agent: Mapping[str, object]) -> AgentResponse | None:
    try:
        return AgentResponse.model_validate(db_agent)
    except ValidationError:
        verbose_proxy_logger.warning("Skipping agent %s that this version cannot read", db_agent.get("agent_id"))
        return None


async def current_agent(client: PrismaClient, key: str) -> AgentResponse | None:
    """Read the writer even when a peer cached a miss, an old name or a deleted row."""
    table: Final = agents_table(client, use_writer=True)
    row: Final = await table.find_unique(where={"agent_id": key}, include=AGENT_INCLUDE) or await table.find_unique(
        where={"agent_name": key}, include=AGENT_INCLUDE
    )
    return _readable_agent(row.model_dump()) if row is not None else None


class AgentRegistry:
    def __init__(self):
        self.agent_list: list[AgentResponse] = []
        self.config_agents: tuple[AgentConfig, ...] = ()
        self.config_agent_legacy_ids: Mapping[str, str] = MappingProxyType({})
        self.db_agent_names: frozenset[str] = frozenset()

    def reset_agent_list(self):
        self.agent_list = []
        self.db_agent_names = frozenset()

    def register_agent(self, agent_config: AgentResponse):
        self.agent_list.append(agent_config)

    def has_config_agent_name(self, name: str) -> bool:
        """Check configured names independently of the cached database agents."""
        return any(
            config.get("agent_name") == name and bool(config.get("agent_card_params")) for config in self.config_agents
        )

    def deregister_agent(self, agent_name: str):
        self.agent_list = [agent for agent in self.agent_list if agent.agent_name != agent_name]
        self.db_agent_names = self.db_agent_names.difference((agent_name,))

    def _evict_by_id(self, agent_id: str) -> None:
        # A peer may have renamed the agent and its old name may now belong to someone else.
        removed: Final = {agent.agent_name for agent in self.agent_list if agent.agent_id == agent_id}
        self.agent_list = [agent for agent in self.agent_list if agent.agent_id != agent_id]
        self.db_agent_names = self.db_agent_names.difference(removed)

    async def publish_deletion(self, agent_id: str) -> None:
        async with AGENT_RECONCILE_LOCK:
            self._evict_by_id(agent_id)

    async def apply_deploy(self, agent_id: str, prisma_client: PrismaClient) -> None:
        """Publish the writer's current row. Deploys can reach this lock in a different order than they committed."""
        from prisma.errors import PrismaError

        async with AGENT_RECONCILE_LOCK:
            try:
                current: Final = await agents_table(prisma_client, use_writer=True).find_unique(
                    where={"agent_id": agent_id}, include=AGENT_INCLUDE
                )
            except (PrismaError, TransportError, TimeoutError, ValidationError):
                verbose_proxy_logger.warning("Agent %s committed but could not be refreshed. Evicting it.", agent_id)
                return
            finally:
                self._evict_by_id(agent_id)
            if current is not None:
                self.register_agent_from_db(current.model_dump())

    def register_agent_from_db(self, db_agent: Mapping[str, object]) -> bool:
        name: Final = db_agent.get("agent_name")
        if isinstance(name, str):
            self.deregister_agent(agent_name=name)
            self.db_agent_names = self.db_agent_names.union((name,))
        readable: Final = _readable_agent(db_agent)
        if readable is None:
            return False
        self.register_agent(agent_config=readable)
        return True

    def get_agent_list(self, agent_names: Sequence[str] | None = None) -> tuple[AgentResponse, ...]:
        if agent_names is not None:
            return tuple(agent for agent in self.agent_list if agent.agent_name in agent_names)
        return tuple(self.agent_list)

    def get_public_agent_list(self) -> tuple[AgentResponse, ...]:
        public_agent_groups: Final = litellm.public_agent_groups
        if public_agent_groups is None:
            return ()
        return tuple(
            agent for agent in self.agent_list if not self.ids_for_agent(agent.agent_id).isdisjoint(public_agent_groups)
        )

    def _create_agent_id(self, agent_config: AgentConfig) -> str:
        return hashlib.sha256(agent_config["agent_name"].encode()).hexdigest()

    def _create_legacy_agent_id(self, agent_config: AgentConfig) -> str:
        return hashlib.sha256(json.dumps(agent_config, sort_keys=True).encode()).hexdigest()

    def ids_for_agent(self, agent_id: str) -> frozenset[str]:
        return frozenset(
            {agent_id, *(legacy for legacy, stable in self.config_agent_legacy_ids.items() if stable == agent_id)}
        )

    def stable_agent_id(self, agent_id: str) -> str:
        return self.config_agent_legacy_ids.get(agent_id, agent_id)

    def is_config_agent(self, agent_id: str) -> bool:
        agent: Final = self.get_agent_by_id(agent_id)
        return (
            agent is not None
            and agent.agent_name not in self.db_agent_names
            and agent.agent_id in self.config_agent_legacy_ids.values()
        )

    def load_agents_from_config(self, agent_config: Sequence[AgentConfig] | None = None):
        """
        Register the agents declared in config.yaml and remember them for later rebuilds.

        A config entry is skipped when its ``agent_name`` is already registered or reserved
        by a database row, so a database record always wins over a config entry that reuses
        its name and the registry never holds two agents under one name. Enforcing that here
        rather than in the caller keeps the guarantee independent of the order the two
        sources load in. Passing ``None`` leaves the remembered agents untouched; passing an
        empty sequence clears them.
        """
        if agent_config is None:
            return

        for agent_config_item in agent_config:
            if not isinstance(agent_config_item, dict):
                raise ValueError("agent_config must be a list of dictionaries")

        self.config_agents = tuple(agent_config)
        self.config_agent_legacy_ids = MappingProxyType(
            {
                self._create_legacy_agent_id(agent_config_item): self._create_agent_id(agent_config_item)
                for agent_config_item in agent_config
                if agent_config_item.get("agent_name") and agent_config_item.get("agent_card_params")
            }
        )

        for agent_config_item in agent_config:
            agent_name = agent_config_item.get("agent_name")
            agent_card_params = agent_config_item.get("agent_card_params")
            if not all([agent_name, agent_card_params]):
                continue

            if agent_name in self.db_agent_names or any(agent.agent_name == agent_name for agent in self.agent_list):
                continue

            # create a stable hash id for config item
            config_hash = self._create_agent_id(agent_config_item)

            self.register_agent(agent_config=AgentResponse(agent_id=config_hash, **agent_config_item))

    def load_agents_from_db_and_config(
        self,
        agent_config: Sequence[AgentConfig] | None = None,
        db_agents: Sequence[Mapping[str, object]] | None = None,
    ):
        """
        Rebuild the registry from the DB rows plus the agents declared in config.yaml.

        ``agent_config`` defaults to the agents remembered by the last
        ``load_agents_from_config`` call, so a periodic DB reload does not drop
        config-defined agents.

        The DB rows are registered first so that a config entry reusing one of their
        names is dropped by ``load_agents_from_config``, mirroring how config-declared
        MCP servers are unioned under the database registry. Name lookups and
        deregistration both address a single agent, so the registry must never hold two
        under one name.
        """
        self.reset_agent_list()

        for db_agent in db_agents or ():
            if not isinstance(db_agent, dict):
                raise ValueError("db_agents must be a list of dictionaries")
            if (readable := _readable_agent(db_agent)) is not None:
                self.register_agent(agent_config=readable)

        self.db_agent_names = frozenset(
            db_name for db_agent in db_agents or () if isinstance((db_name := db_agent.get("agent_name")), str)
        )
        self.load_agents_from_config(agent_config if agent_config is not None else self.config_agents)
        return self.agent_list

    async def migrate_legacy_grant_ids(self, client: PrismaClient) -> GrantMigrationResult:
        """
        Rewrite object_permission.agents rows holding a legacy full-entry hash to the
        stable name-derived id.

        Only the running proxy can do this: the legacy hash is computed from the
        resolved config entry (secrets included), so no SQL migration can know it.
        Persisting the stable id here is what keeps a grant alive across a later
        secret rotation, which re-mints the legacy hash and would otherwise orphan
        the stored value. Idempotent; runs of it after the first find no rows.

        Each write is a compare-and-swap against the agents array read above, so a
        grant edited concurrently is left untouched; the runtime alias keeps covering
        it and the next boot retries the rewrite.
        """
        legacy_ids: Final = tuple(legacy for legacy, stable in self.config_agent_legacy_ids.items() if legacy != stable)
        if not legacy_ids:
            return GrantMigrationResult(rewritten=0, missed=0)
        table: Final = object_permission_table(client)
        rows: Final = await table.find_many(where={"agents": {"has_some": legacy_ids}})
        updates: Final = tuple(
            (
                row.object_permission_id,
                tuple(row.agents or ()),
                tuple(dict.fromkeys(self.stable_agent_id(agent_id) for agent_id in row.agents or ())),
            )
            for row in rows
        )
        # Keep the direct compare-and-swap for grants that are not part of an agent's versioned config.
        counts: Final = await asyncio.gather(
            *(
                table.update_many(
                    where={
                        "object_permission_id": object_permission_id,
                        "agents": {"equals": snapshot_agents},
                        "agents_table": {"none": {}},
                    },
                    data={"agents": translated_agents},
                )
                for object_permission_id, snapshot_agents, translated_agents in updates
            )
        )
        agent_counts: Final = [
            await _migrate_agent_grant(client, *update) for count, update in zip(counts, updates) if not count
        ]
        rewritten: Final = sum(counts) + sum(agent_counts)
        return GrantMigrationResult(rewritten=rewritten, missed=len(updates) - rewritten)

    ###########################################################
    ########### DB management helpers for agents ###########
    ############################################################
    async def add_agent_to_db(
        self,
        agent: AgentConfig,
        prisma_client: PrismaClient,
        created_by: str,
        agent_id: str | None = None,
        deploy: AgentDeploy | None = None,
    ) -> AgentResponse:
        """
        Add an agent to the database.

        If ``agent_id`` is provided, it is used as the primary key for the new
        row (otherwise the DB generates a UUID). Callers pass an explicit ID
        when the agent_card_params must reference the agent's own URL before
        the row exists, e.g. the A2A merge in ``create_agent``.
        """
        try:
            agent_name: Final = agent.get("agent_name")

            # Serialize litellm_params. A create has no stored row to restore a
            # secret behind, so a sensitive key submitted as the redaction
            # marker (e.g. a stray client re-post) is dropped rather than
            # persisted as the literal placeholder string.
            litellm_params_obj: Final = agent.get("litellm_params", {})
            litellm_params_dict: Final = restore_redacted_litellm_params(
                _dump_agent_params(litellm_params_obj), _EMPTY_LITELLM_PARAMS
            )
            dump: Final = json.dumps if deploy is not None else safe_dumps
            litellm_params: Final[str] = dump(litellm_params_dict)

            # Serialize agent_card_params
            agent_card_params_obj: Final = agent.get("agent_card_params", {})
            agent_card_params_dict: Final[dict[str, object]] = _dump_agent_params(agent_card_params_obj)
            agent_card_params: Final[str] = dump(agent_card_params_dict)

            permission_write: Final = await _permission_write(agent, None, prisma_client)

            # Serialize static_headers
            static_headers_obj: Final = agent.get("static_headers")
            static_headers_val: Final[str | None] = safe_dumps(dict(static_headers_obj)) if static_headers_obj else None

            extra_headers_val: Final = agent.get("extra_headers")
            access_group_ids_val: Final = agent.get("access_group_ids")

            create_data: Final[dict[str, object]] = {
                "agent_name": agent_name,
                "litellm_params": litellm_params,
                "agent_card_params": agent_card_params,
                "kill_switch": serialize_agent_kill_switch(agent.get("kill_switch"), None),
                "created_by": created_by,
                "updated_by": created_by,
                "created_at": datetime.now(timezone.utc),
                "updated_at": datetime.now(timezone.utc),
            }
            if agent_id is not None:
                create_data["agent_id"] = agent_id
            if static_headers_val is not None:
                create_data["static_headers"] = static_headers_val
            if extra_headers_val is not None:
                create_data["extra_headers"] = extra_headers_val
            if access_group_ids_val is not None:
                create_data["access_group_ids"] = tuple(dict.fromkeys(access_group_ids_val))
            if permission_write is not None:
                create_data["object_permission"] = permission_write

            for rate_field in (
                "tpm_limit",
                "rpm_limit",
                "session_tpm_limit",
                "session_rpm_limit",
            ):
                _val = agent.get(rate_field)
                if _val is not None:
                    create_data[rate_field] = _val

            managed: Final = await _managed_fields(agent, None, created_by, prisma_client)
            created_agent, _ = await _write_agent(
                prisma_client,
                lambda table, _: table.create(data={**create_data, **managed, "version": 1}, include=AGENT_INCLUDE),
                agent_id=None,
                by=created_by,
                deploy=deploy,
            )

        except HTTPException as exc:
            if agent_id is None or exc.status_code != 500:
                raise
            if isinstance(exc.__cause__, VersionConflict) and await _was_deleted(prisma_client, agent_id):
                raise HTTPException(status_code=409, detail="Agent ID was deleted. Use a new agent ID.") from exc
            raise
        except Exception as e:
            if is_unique_violation(e):
                raise _registration_conflict(agent) from e
            raise
        else:
            written: Final = AgentResponse.model_validate(created_agent.model_dump())
            await _evict_cached_bindings(written.identity)
            return written

    async def delete_agent_from_db(
        self, agent_id: str, prisma_client: PrismaClient, deleted_by: str = "unknown", deploy: AgentDeploy | None = None
    ) -> Mapping[str, object]:
        """
        Delete an agent from the database
        """
        from prisma.types import (
            LiteLLM_AgentsTableWhereUniqueInput,
            LiteLLM_RetiredAgentCreateInput,
            LiteLLM_RetiredAgentUpsertInput,
            LiteLLM_RetiredAgentWhereUniqueInput,
        )

        where: Final[LiteLLM_AgentsTableWhereUniqueInput] = {"agent_id": agent_id}
        async with _locked_agent_deletion(prisma_client, agent_id) as (tx, locked_tokens):
            existing: Final = await tx.litellm_agentstable.find_unique(where=where, include=AGENT_INCLUDE)
            if existing is None:
                raise _gone(agent_id, deploy, AgentAlreadyDeleted(f"Agent not found, passed agent_id={agent_id}"))
            if existing.identity_managed:
                history_where: Final[LiteLLM_RetiredAgentWhereUniqueInput] = {"original_agent_id": agent_id}
                history_create: Final = LiteLLM_RetiredAgentCreateInput(original_agent_id=agent_id)
                history_data: Final[LiteLLM_RetiredAgentUpsertInput] = {"create": history_create, "update": {}}
                await tx.litellm_retiredagent.upsert(where=history_where, data=history_data)
                await tx.execute_raw(
                    'DELETE FROM "LiteLLM_VerificationToken" WHERE agent_id = $1 AND token = ANY($2::text[])',
                    agent_id,
                    list(locked_tokens),
                )
                # Never take new key locks after the agent lock. Roll back and retry in key order.
                if await tx.query_raw(_MANAGED_AGENT_KEYS + " LIMIT 1", agent_id):
                    raise HTTPException(status_code=409, detail="Agent keys changed concurrently. Retry the request.")
            await record_agent_version(version_transaction(tx), existing, None, deleted_by, deploy)
            deleted_agent: Final = await tx.litellm_agentstable.delete(where=where)
            if deleted_agent is None:
                raise _gone(agent_id, deploy, ValueError(f"Agent not found, passed agent_id={agent_id}"))
        await publish_config_change_for_object_type(AgentsRepository.table_name)
        await _evict_cached_bindings(existing.identity)
        return deleted_agent.model_dump(exclude={"version"})

    async def patch_agent_in_db(
        self,
        agent_id: str,
        agent: PatchAgentRequest,
        prisma_client: PrismaClient,
        updated_by: str,
        deploy: AgentDeploy | None = None,
    ) -> AgentResponse:
        patched, _ = await self.write_agent_patch(agent_id, agent, prisma_client, updated_by, deploy)
        return patched

    async def write_agent_patch(
        self,
        agent_id: str,
        agent: PatchAgentRequest,
        prisma_client: PrismaClient,
        updated_by: str,
        deploy: AgentDeploy | AgentRollback | None,
    ) -> tuple[AgentResponse, "prisma_models.LiteLLM_ResourceVersion | None"]:
        """
        Patch an agent in the database.

        Get the existing agent from the database and patch it with the new values.

        Args:
            agent_id: The ID of the agent to patch
            agent: The new agent values to patch
            prisma_client: The Prisma client to use
            updated_by: The user ID of the user who is patching the agent
            deploy: The proposal to mark deployed or the rollback version and config the write must match

        Returns:
            The patched agent
        """
        existing_record: Final = await agents_table(prisma_client, use_writer=True).find_unique(
            where={"agent_id": agent_id}, include=AGENT_INCLUDE
        )
        if existing_record is None:
            raise _gone(agent_id, deploy, Exception(f"Agent with ID {agent_id} not found"))
        try:
            update_data: Final[dict[str, object]] = {
                **_patched_access_group_ids(agent),
                **_restored_legacy_groups(deploy),
            }
            if agent.get("agent_name"):
                update_data["agent_name"] = agent.get("agent_name")
            # Snapshots are already JSON. Truncating deep values would make an exact restore impossible.
            dump: Final = json.dumps if deploy is not None else safe_dumps
            card: Final = agent.get("agent_card_params")
            if card or (isinstance(deploy, AgentRollback) and "agent_card_params" in agent):
                update_data["agent_card_params"] = dump(card or {})

            for rate_field in (
                "tpm_limit",
                "rpm_limit",
                "session_tpm_limit",
                "session_rpm_limit",
            ):
                if rate_field in agent:
                    update_data[rate_field] = agent.get(rate_field)
            if "static_headers" in agent:
                headers_value: Final = agent.get("static_headers")
                update_data["static_headers"] = safe_dumps(dict(headers_value) if headers_value is not None else {})
            if "extra_headers" in agent:
                extra_headers_value: Final = agent.get("extra_headers")
                update_data["extra_headers"] = extra_headers_value if extra_headers_value is not None else []
            await _check_rollback_grants(prisma_client, agent_id, agent, deploy)
            permission_write: Final = await _permission_write(
                agent, existing_record.object_permission_id, prisma_client
            )
            if permission_write is not None:
                update_data["object_permission"] = permission_write
            # Patch agent in DB
            previous: Final = AgentResponse.model_validate(existing_record.model_dump())
            patch_data: Final = {
                **update_data,
                **await _managed_fields(agent, previous, updated_by, prisma_client),
                "updated_by": updated_by,
                "updated_at": datetime.now(timezone.utc),
                "version": {"increment": 1},
            }
            patched_agent, restored = await _write_agent(
                prisma_client,
                lambda table, locked: table.update(
                    where={"agent_id": agent_id},
                    data={**patch_data, **_credential_fields(agent, locked, dump=dump)},
                    include=AGENT_INCLUDE,
                ),
                agent_id=agent_id,
                by=updated_by,
                prepared_version=_prepared_version(agent, existing_record),
                permission_id=existing_record.object_permission_id if permission_write is not None else None,
                deploy=deploy,
            )
            if patched_agent is None:
                raise _gone(agent_id, deploy, ValueError(f"Agent not found, passed agent_id={agent_id}"))
        except HTTPException:
            raise
        except Exception as e:
            if is_unique_violation(e):
                raise _registration_conflict(agent, getattr(existing_record, "identity", None)) from e
            raise
        else:
            written: Final = AgentResponse.model_validate(patched_agent.model_dump())
            await _evict_cached_bindings(previous.identity, written.identity)
            return written, restored

    async def update_agent_in_db(
        self,
        agent_id: str,
        agent: AgentConfig,
        prisma_client: PrismaClient,
        updated_by: str,
    ) -> AgentResponse:
        """
        Update an agent in the database
        """
        if "agent_card_params" not in agent:
            return await self.patch_agent_in_db(
                agent_id=agent_id,
                agent=PatchAgentRequest(**agent),
                prisma_client=prisma_client,
                updated_by=updated_by,
            )
        existing_row: Final = await agents_table(prisma_client, use_writer=True).find_unique(
            where={"agent_id": agent_id}, include=AGENT_INCLUDE
        )
        try:
            agent_name: Final = agent.get("agent_name")
            # Serialize agent_card_params
            agent_card_params_obj: Final = agent.get("agent_card_params", {})
            agent_card_params_dict: Final[dict[str, object]] = _dump_agent_params(agent_card_params_obj)
            agent_card_params: Final[str] = safe_dumps(agent_card_params_dict)

            # Serialize static_headers for update
            static_headers_obj_u: Final = agent.get("static_headers")
            static_headers_val_u: Final[str] = (
                safe_dumps(dict(static_headers_obj_u)) if static_headers_obj_u is not None else safe_dumps({})
            )
            extra_headers_val_u: Final = agent.get("extra_headers") or []
            access_group_ids_val_u: Final = tuple(dict.fromkeys(agent.get("access_group_ids") or ()))
            update_data: Final[dict[str, object]] = {
                "agent_name": agent_name,
                "agent_card_params": agent_card_params,
                "static_headers": static_headers_val_u,
                "extra_headers": extra_headers_val_u,
                "access_group_ids": access_group_ids_val_u,
                "updated_by": updated_by,
                "updated_at": datetime.now(timezone.utc),
            }

            for rate_field in (
                "tpm_limit",
                "rpm_limit",
                "session_tpm_limit",
                "session_rpm_limit",
            ):
                _val = agent.get(rate_field)
                if _val is not None:
                    update_data[rate_field] = _val

            permission_write: Final = await _permission_write(
                agent, existing_row.object_permission_id if existing_row is not None else None, prisma_client
            )
            if permission_write is not None:
                update_data["object_permission"] = permission_write

            previous: Final = AgentResponse.model_validate(existing_row.model_dump()) if existing_row else None
            replace_data: Final = {
                **update_data,
                **await _managed_fields(agent, previous, updated_by, prisma_client),
                "version": {"increment": 1},
            }
            updated_agent, _ = await _write_agent(
                prisma_client,
                lambda table, locked: table.update(
                    where={"agent_id": agent_id},
                    data={**replace_data, **_credential_fields(agent, locked, replace=True)},
                    include=AGENT_INCLUDE,
                ),
                agent_id=agent_id,
                by=updated_by,
                prepared_version=_prepared_version(agent, existing_row),
                permission_id=existing_row.object_permission_id
                if permission_write is not None and existing_row
                else None,
            )

            if updated_agent is None:
                raise ValueError(f"Agent not found, passed agent_id={agent_id}")
        except HTTPException:
            raise
        except Exception as e:
            if is_unique_violation(e):
                raise _registration_conflict(agent, getattr(existing_row, "identity", None)) from e
            raise
        else:
            written: Final = AgentResponse.model_validate(updated_agent.model_dump())
            await _evict_cached_bindings(previous.identity if previous else None, written.identity)
            return written

    @staticmethod
    async def get_all_agents_from_db(
        prisma_client: PrismaClient,
    ) -> list[dict[str, object]]:
        """
        Get all agents from the database
        """
        try:
            agents_from_db: Final = await agents_table(prisma_client).find_many(
                order={"created_at": "desc"},
                include={"object_permission": True, "identity": True},
            )

            agents: Final[list[dict[str, object]]] = []
            for agent in agents_from_db:
                agent_dict = dict(agent.model_dump())
                agent_dict.pop("version", None)
                # object_permission is eagerly loaded via include above
                if agent.object_permission is not None:
                    try:
                        agent_dict["object_permission"] = agent.object_permission.model_dump()
                    except Exception:
                        agent_dict["object_permission"] = agent.object_permission.dict()
                agents.append(agent_dict)

            return agents
        except Exception as e:
            raise Exception(f"Error getting agents from DB: {e}")

    def get_agent_by_id(
        self,
        agent_id: str,
    ) -> AgentResponse | None:
        """
        Get an agent by its ID from the database
        """
        try:
            for agent in self.agent_list:
                if agent.agent_id == agent_id:
                    return agent

            translated_id: Final = self.config_agent_legacy_ids.get(agent_id)
            if translated_id is None:
                return None

            for agent in self.agent_list:
                if agent.agent_id == translated_id:
                    return agent

            return None
        except Exception as e:
            raise Exception(f"Error getting agent from DB: {e}")

    def get_agent_by_name(self, agent_name: str) -> AgentResponse | None:
        """
        Get an agent by its name from the database
        """
        try:
            for agent in self.agent_list:
                if agent.agent_name == agent_name:
                    return agent

            return None
        except Exception as e:
            raise Exception(f"Error getting agent from DB: {e}")


async def check_create_name(registry: AgentRegistry, client: PrismaClient, name: str) -> AgentResponse | None:
    """Refuse a taken name or return the stale entry the new agent will replace."""
    cached: Final = registry.get_agent_by_name(agent_name=name)
    # A peer can still list a deleted agent. Only the writer knows who owns the name now.
    if registry.has_config_agent_name(name) or (
        cached is not None
        and await AgentsRepository(client, use_writer=True).table.count(where={"agent_name": name}, take=1)
    ):
        raise HTTPException(status_code=400, detail=f"Agent with name {name} already exists")
    return cached


global_agent_registry: Final = AgentRegistry()
AGENT_RECONCILE_LOCK: Final = asyncio.Lock()
