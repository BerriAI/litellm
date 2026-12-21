"""Database persistence and layered resolution for coding-agent policies."""

import json
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.proxy.agent_policies.engine import (
    JSON_MAPPING_ADAPTER,
    MergedPolicy,
    PolicyLayer,
    ScopeType,
    merge_policy_layers,
)
from litellm.repositories.table_repositories import AgentPolicyRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_STR_TUPLE_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_EMPTY_CONFIG: Final[Mapping[str, JsonValue]] = MappingProxyType({})


class StoredAgentPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_id: str
    scope_type: ScopeType
    scope_id: str
    config: Mapping[str, JsonValue]
    locked_keys: tuple[str, ...]
    created_at: datetime | None = None
    updated_at: datetime | None = None
    created_by: str | None = None
    updated_by: str | None = None


def _parse_config(raw: object) -> Mapping[str, JsonValue]:
    if isinstance(raw, str):
        return JSON_MAPPING_ADAPTER.validate_json(raw)
    if isinstance(raw, Mapping):
        return JSON_MAPPING_ADAPTER.validate_python(raw)
    return _EMPTY_CONFIG


def _to_stored(row: object) -> StoredAgentPolicy:
    scope_raw: Final = str(getattr(row, "scope_type", "global"))
    scope_type: Final[ScopeType] = scope_raw if scope_raw in ("global", "org", "team", "user") else "global"
    locked_raw: Final[object] = getattr(row, "locked_keys", ()) or ()
    locked_keys: Final = _STR_TUPLE_ADAPTER.validate_python(locked_raw)
    return StoredAgentPolicy(
        policy_id=str(getattr(row, "policy_id", "")),
        scope_type=scope_type,
        scope_id=str(getattr(row, "scope_id", "")),
        config=_parse_config(getattr(row, "config", {})),
        locked_keys=locked_keys,
        created_at=getattr(row, "created_at", None),
        updated_at=getattr(row, "updated_at", None),
        created_by=getattr(row, "created_by", None),
        updated_by=getattr(row, "updated_by", None),
    )


def _normalize_scope_id(scope_type: ScopeType, scope_id: str | None) -> str:
    if scope_type == "global":
        return ""
    return (scope_id or "").strip()


async def list_policies(
    prisma_client: "PrismaClient",
    *,
    scope_type: ScopeType | None = None,
) -> tuple[StoredAgentPolicy, ...]:
    where: Final = {"scope_type": scope_type} if scope_type is not None else {}
    rows: Final = await AgentPolicyRepository(prisma_client).table.find_many(where=where)
    return tuple(_to_stored(row) for row in rows)


async def get_policy(
    prisma_client: "PrismaClient",
    *,
    scope_type: ScopeType,
    scope_id: str = "",
    use_writer: bool = False,
) -> StoredAgentPolicy | None:
    normalized_id: Final = _normalize_scope_id(scope_type, scope_id)
    row: Final = await AgentPolicyRepository(prisma_client, use_writer=use_writer).table.find_unique(
        where={"scope_type_scope_id": {"scope_type": scope_type, "scope_id": normalized_id}}
    )
    return _to_stored(row) if row is not None else None


async def upsert_policy(
    prisma_client: "PrismaClient",
    *,
    scope_type: ScopeType,
    scope_id: str,
    config: Mapping[str, JsonValue],
    locked_keys: tuple[str, ...],
    actor: str | None = None,
) -> StoredAgentPolicy:
    normalized_id: Final = _normalize_scope_id(scope_type, scope_id)
    serialized_config: Final = json.dumps(dict(config))
    cleaned_locks: Final = list(dict.fromkeys(key.strip() for key in locked_keys if key.strip()))
    table: Final = AgentPolicyRepository(prisma_client, use_writer=True).table
    row: Final = await table.upsert(
        where={"scope_type_scope_id": {"scope_type": scope_type, "scope_id": normalized_id}},
        data={
            "create": {
                "scope_type": scope_type,
                "scope_id": normalized_id,
                "config": serialized_config,
                "locked_keys": cleaned_locks,
                "created_by": actor,
                "updated_by": actor,
            },
            "update": {
                "config": serialized_config,
                "locked_keys": cleaned_locks,
                "updated_by": actor,
            },
        },
    )
    return _to_stored(row)


async def delete_policy(
    prisma_client: "PrismaClient",
    *,
    scope_type: ScopeType,
    scope_id: str = "",
) -> bool:
    normalized_id: Final = _normalize_scope_id(scope_type, scope_id)
    existing: Final = await get_policy(prisma_client, scope_type=scope_type, scope_id=normalized_id, use_writer=True)
    if existing is None:
        return False
    await AgentPolicyRepository(prisma_client, use_writer=True).table.delete(
        where={"scope_type_scope_id": {"scope_type": scope_type, "scope_id": normalized_id}}
    )
    return True


def _legacy_global_layer(general_settings: Mapping[str, object]) -> PolicyLayer | None:
    raw: Final[object] = general_settings.get("claude_code_gateway_managed_settings")
    if not isinstance(raw, dict):
        return None
    validated: Final = JSON_MAPPING_ADAPTER.validate_python(raw)
    return PolicyLayer(
        scope_type="global",
        scope_id="config",
        config={"claude_code": dict(validated)},
        locked_keys=(),
    )


async def _db_layers(
    prisma_client: "PrismaClient | None",
    *,
    org_id: str | None,
    team_id: str | None,
    user_id: str | None,
) -> tuple[PolicyLayer, ...]:
    if prisma_client is None:
        return ()
    raw_candidates: Final[tuple[tuple[ScopeType, str] | None, ...]] = (
        ("global", ""),
        ("org", org_id) if org_id else None,
        ("team", team_id) if team_id else None,
        ("user", user_id) if user_id else None,
    )
    candidates: Final[tuple[tuple[ScopeType, str], ...]] = tuple(item for item in raw_candidates if item is not None)
    or_clauses: Final = [{"scope_type": st, "scope_id": sid} for st, sid in candidates]
    rows: Final = await AgentPolicyRepository(prisma_client).table.find_many(where={"OR": or_clauses})
    by_key: Final = {(stored.scope_type, stored.scope_id): stored for stored in (_to_stored(r) for r in rows)}
    return tuple(
        PolicyLayer(
            scope_type=by_key[key].scope_type,
            scope_id=by_key[key].scope_id,
            config=by_key[key].config,
            locked_keys=by_key[key].locked_keys,
        )
        for key in candidates
        if key in by_key
    )


async def resolve_effective_policy(
    *,
    prisma_client: "PrismaClient | None",
    general_settings: Mapping[str, object],
    org_id: str | None = None,
    team_id: str | None = None,
    user_id: str | None = None,
) -> MergedPolicy | None:
    legacy: Final = _legacy_global_layer(general_settings)
    db_layers: Final = await _db_layers(prisma_client, org_id=org_id, team_id=team_id, user_id=user_id)
    layers: Final = (*((legacy,) if legacy is not None else ()), *db_layers)
    if not layers:
        return None
    return merge_policy_layers(layers)
