from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import ClassVar, Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

DecisionSource: TypeAlias = Literal[
    "gateway", "key", "user", "team", "organization", "paused", "excluded", "optedOut", "unconfigured"
]
CollectionMode: TypeAlias = Literal["selected", "everyone", "paused"]
Scope: TypeAlias = Literal["key", "user", "team", "organization"]
CONFIG_NAME: Final = "lens_gateway_collection"


class CollectionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: CollectionMode | None = None
    message_content: bool | None = None


@dataclass(frozen=True, slots=True)
class LensSubject:
    key_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    org_id: str | None = None
    key_setting: bool | None = None
    team_setting: bool | None = None
    billing_team_id: str | None = None
    key_rule: bool | None = None
    team_rule: bool | None = None


class CollectionDecision(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool
    configured: bool = Field(default=True, exclude=True)
    organization_id: str | None = Field(default=None, exclude=True)
    source: DecisionSource
    message_content: bool | None = None

    def allows_export(self, *, legacy_callback: bool) -> bool:
        return self.enabled and not (legacy_callback and self.configured)


def resolve_collection(
    mode: CollectionMode | None,
    key: bool | None,
    user: bool | None,
    team: bool | None,
    organization: bool | None,
    excluded: bool = False,
    opted_out: bool = False,
) -> CollectionDecision:
    if excluded:
        return CollectionDecision(enabled=False, source="excluded")
    if opted_out:
        return CollectionDecision(enabled=False, source="optedOut")
    if mode == "paused":
        return CollectionDecision(enabled=False, source="paused")
    rules: Final[tuple[tuple[Scope, bool | None], ...]] = (
        ("key", key),
        ("user", user),
        ("team", team),
        ("organization", organization),
    )
    for source, value in rules:
        if value is not None:
            return CollectionDecision(enabled=value, source=source)
    return CollectionDecision(enabled=mode in (None, "everyone"), source="gateway")


class Writer(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True)
    idx: int
    organization_id: str | None = None
    message_content: bool | None = None
    mode: CollectionMode | None
    key_setting: bool | None
    user_setting: bool | None
    team_setting: bool | None
    org_setting: bool | None
    excluded: bool
    opted_out: bool

    def decision(self) -> CollectionDecision:
        return resolve_collection(
            self.mode,
            self.key_setting,
            self.user_setting,
            self.team_setting,
            self.org_setting,
            self.excluded,
            self.opted_out,
        ).model_copy(
            update={
                "message_content": self.message_content,
                "configured": self.mode is not None,
                "organization_id": self.organization_id,
            }
        )


_ROWS: Final = TypeAdapter(tuple[_Row, ...])


def _boolean(table: str, key: str = "lens_collection_enabled") -> str:
    field: Final = f"{table}.metadata->'{key}'"
    return f"CASE WHEN jsonb_typeof({field})='boolean' THEN ({field})::boolean END"


_DECISIONS: Final = f"""
SELECT s.idx, o.organization_id, c.param_value->>'mode' AS mode, (c.param_value->>'message_content')::boolean AS message_content,
 CASE WHEN k.token IS NULL THEN CASE WHEN c.param_value->>'mode' IS NOT NULL THEN s.key_rule ELSE s.key_setting END
      WHEN c.param_value->>'mode' IS NOT NULL THEN {_boolean("k")} ELSE {_boolean("k", "lens_enabled")} END AS key_setting,
 u.lens_collection_rule AS user_setting,
 CASE WHEN t.team_id IS NULL THEN CASE WHEN c.param_value->>'mode' IS NOT NULL THEN s.team_rule ELSE s.team_setting END
      WHEN c.param_value->>'mode' IS NOT NULL THEN {_boolean("t")} ELSE {_boolean("t", "lens_enabled")} END AS team_setting,
 o.lens_collection_rule AS org_setting,
 COALESCE(u.lens_admin_excluded, false) AS excluded, COALESCE(u.lens_self_opted_out, false) AS opted_out
FROM jsonb_to_recordset($1::jsonb) AS s(idx int, key_id text, user_id text, team_id text, org_id text,
                                         key_setting boolean, team_setting boolean, billing_team_id text,
                                         key_rule boolean, team_rule boolean)
LEFT JOIN "LiteLLM_Config" c ON c.param_name='lens_gateway_collection'
LEFT JOIN "LiteLLM_VerificationToken" k ON k.token=s.key_id
LEFT JOIN "LiteLLM_UserTable" u ON u.user_id=COALESCE(k.user_id,s.user_id)
LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id=COALESCE(s.billing_team_id,k.team_id,s.team_id)
LEFT JOIN "LiteLLM_OrganizationTable" o ON o.organization_id=CASE WHEN s.billing_team_id IS NOT NULL
 THEN t.organization_id ELSE COALESCE(k.organization_id,t.organization_id,s.org_id,u.organization_id) END
"""


async def collection_decisions(
    writer: Writer, subjects: Sequence[LensSubject], *, automatic: bool = False
) -> Mapping[LensSubject, CollectionDecision]:
    data: Final = json.dumps([{**asdict(subject), "idx": idx} for idx, subject in enumerate(subjects)])
    rows: Final = _ROWS.validate_python(await writer.query_raw(_DECISIONS, data))
    return {
        subjects[row.idx]: CollectionDecision(enabled=False, source="unconfigured")
        if automatic and row.mode is None
        else row.decision()
        for row in rows
    }


class Entity(Enum):
    key = ('"LiteLLM_VerificationToken"', "token", "COALESCE(key_alias, key_name, 'Unnamed key')")
    user = ('"LiteLLM_UserTable"', "user_id", "COALESCE(user_email, user_alias, user_id)")
    team = ('"LiteLLM_TeamTable"', "team_id", "COALESCE(team_alias, team_id)")
    organization = ('"LiteLLM_OrganizationTable"', "organization_id", "COALESCE(organization_alias, organization_id)")


class CollectionEntity(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Scope
    id: str
    name: str
    setting: bool | None
    user_id: str | None = None
    team_id: str | None = None
    org_id: str | None = None

    def subject(self) -> LensSubject:
        return LensSubject(self.id if self.kind == "key" else None, self.user_id, self.team_id, self.org_id)


_ENTITIES: Final = TypeAdapter(tuple[CollectionEntity, ...])


def _select_entity(entity: Entity, include_legacy_exclusions: bool) -> str:
    table, key, label = entity.value
    user: Final = "user_id" if entity in (Entity.key, Entity.user) else "NULL::text"
    team: Final = "team_id" if entity in (Entity.key, Entity.team) else "NULL::text"
    managed: Final = _boolean("e") if entity in (Entity.key, Entity.team) else "e.lens_collection_rule"
    setting: Final = (
        f"COALESCE({managed}, CASE WHEN e.metadata->'lens_enabled'='false'::jsonb THEN false END)"
        if include_legacy_exclusions and entity in (Entity.key, Entity.team)
        else managed
    )
    return f"""SELECT '{entity.name}' AS kind, {key} AS id, {label} AS name, {setting} AS setting,
            {user} AS user_id, {team} AS team_id, organization_id AS org_id FROM {table} e"""


async def find_entities(
    writer: Writer,
    query: str,
    *,
    rules_only: bool,
    offset: int,
    limit: int,
    kind: Scope | None = None,
    entity_id: str | None = None,
    owner_id: str | None = None,
    include_legacy_exclusions: bool = False,
) -> tuple[CollectionEntity, ...]:
    entities: Final = (Entity[kind],) if kind else tuple(Entity)
    if entity_id is not None:
        source: Final = " UNION ALL ".join(_select_entity(entity, include_legacy_exclusions) for entity in entities)
        return _ENTITIES.validate_python(
            await writer.query_raw(
                f"SELECT * FROM ({source}) e WHERE id=$1 AND ($2::text IS NULL OR user_id=$2)", entity_id, owner_id
            )
        )
    order: Final = 'lower(name) COLLATE "C", id'
    parts: Final = ("1",) if rules_only else ("1", "0")

    def scans(entity: Entity) -> str:
        return " UNION ALL ".join(
            f"""(SELECT * FROM ({_select_entity(entity, include_legacy_exclusions)}) e WHERE (CASE WHEN setting IS NULL THEN 0 ELSE 1 END)={present}
                 AND lower(name) COLLATE "C" LIKE lower($1) AND ($4::text IS NULL OR user_id=$4)
                 ORDER BY {order} LIMIT ($2::int + $3::int))"""
            for present in parts
        )

    source_pages: Final = " UNION ALL ".join(scans(entity) for entity in entities)
    prefix: Final = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    return _ENTITIES.validate_python(
        await writer.query_raw(
            f'SELECT * FROM ({source_pages}) entities ORDER BY lower(name) COLLATE "C", id, kind LIMIT $2 OFFSET $3',
            prefix,
            limit,
            offset,
            owner_id,
        )
    )


def _legacy_batch(entity: Entity) -> str:
    table, key, _ = entity.value
    return f"""pending_{entity.name} AS MATERIALIZED (
            SELECT {key} FROM {table} WHERE EXISTS (SELECT 1 FROM setup)
              AND metadata->'lens_enabled'='false'::jsonb AND NOT (metadata ? 'lens_collection_enabled')
            ORDER BY {key} LIMIT $2::int FOR UPDATE),
        copied_{entity.name} AS (
            UPDATE {table} t SET metadata=jsonb_set(t.metadata,'{{lens_collection_enabled}}','false')
            FROM pending_{entity.name} p WHERE t.{key}=p.{key} RETURNING 1)"""


_LEGACY_BATCH: Final = f"""WITH setup AS MATERIALIZED (
        SELECT 1 FROM "LiteLLM_Config" WHERE param_name=$1 AND param_value->>'mode' IS NULL FOR UPDATE),
        {_legacy_batch(Entity.key)}, {_legacy_batch(Entity.team)}
        SELECT (SELECT count(*) FROM copied_key) >= $2::int OR
               (SELECT count(*) FROM copied_team) >= $2::int AS has_more"""


async def preserve_legacy_batch(writer: Writer, limit: int = 250) -> bool:
    await writer.query_raw(
        """INSERT INTO "LiteLLM_Config" (param_name,param_value) VALUES ($1,'{}'::jsonb)
           ON CONFLICT (param_name) DO NOTHING""",
        CONFIG_NAME,
    )
    result: Final = await writer.query_raw(_LEGACY_BATCH, CONFIG_NAME, limit)
    return TypeAdapter(tuple[dict[str, bool], ...]).validate_python(result)[0]["has_more"]


async def activate_collection(writer: Writer, mode: CollectionMode) -> None:
    await writer.query_raw(
        """UPDATE "LiteLLM_Config" SET param_value=param_value || jsonb_build_object('mode',$2::text)
           WHERE param_name=$1 AND param_value->>'mode' IS NULL""",
        CONFIG_NAME,
        mode,
    )


async def write_rule(writer: Writer, kind: Scope, entity_id: str, enabled: bool | None) -> bool:
    table, key, _ = Entity[kind].value
    assignment: Final = (
        """metadata=CASE WHEN $2::boolean IS NULL AND metadata->'lens_enabled'='false'::jsonb
                 AND NOT EXISTS (SELECT 1 FROM "LiteLLM_Config" WHERE param_name='lens_gateway_collection'
                                  AND param_value->>'mode' IS NOT NULL)
                 THEN metadata-'lens_collection_enabled'-'lens_enabled'
               WHEN $2::boolean IS NULL THEN COALESCE(metadata,'{}'::jsonb)-'lens_collection_enabled'
               ELSE jsonb_set(COALESCE(metadata,'{}'::jsonb),'{lens_collection_enabled}',to_jsonb($2::boolean)) END"""
        if kind in ("key", "team")
        else "lens_collection_rule=$2::boolean"
    )
    updated: Final = await writer.query_raw(
        f"UPDATE {table} SET {assignment} WHERE {key}=$1 RETURNING TRUE AS updated",
        entity_id,
        enabled,
    )
    return bool(updated)


async def read_collection_settings(writer: Writer) -> CollectionSettings:
    rows: Final = TypeAdapter(tuple[dict[str, CollectionSettings], ...]).validate_python(
        await writer.query_raw('SELECT param_value FROM "LiteLLM_Config" WHERE param_name=$1', CONFIG_NAME)
    )
    return rows[0]["param_value"] if rows else CollectionSettings()


async def update_collection(writer: Writer, change: CollectionSettings) -> CollectionSettings:
    values: Final = await writer.query_raw(
        """INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ($1, $2::jsonb)
        ON CONFLICT (param_name) DO UPDATE SET param_value =
        COALESCE("LiteLLM_Config".param_value,'{}'::jsonb) || EXCLUDED.param_value
        RETURNING param_value""",
        CONFIG_NAME,
        change.model_dump_json(exclude_unset=True),
    )
    rows: Final = TypeAdapter(tuple[dict[str, CollectionSettings], ...]).validate_python(values)
    return rows[0]["param_value"]


class GatewayReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    config_name: ClassVar[str] = "lens_last_gateway_delivery"
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    start_ms: int = Field(ge=0)

    async def save(self, writer: Writer) -> None:
        await writer.query_raw(
            """INSERT INTO "LiteLLM_Config" (param_name,param_value) VALUES ($1,$2::jsonb)
               ON CONFLICT (param_name) DO UPDATE SET param_value = EXCLUDED.param_value
               WHERE ("LiteLLM_Config".param_value->>'start_ms')::bigint <= $3 RETURNING param_name""",
            self.config_name,
            self.model_dump_json(),
            self.start_ms,
        )
