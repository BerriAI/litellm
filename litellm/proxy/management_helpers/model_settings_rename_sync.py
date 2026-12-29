"""
Give a renamed deployment the per-model limits and saved fallbacks stored under its old name.

They store public model names, not ids. The old entries stay, because the old name can still be served by
another deployment, by a wildcard, or by a model renamed onto it next, and it must not lose its limits then.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import Final

from pydantic import JsonValue, TypeAdapter

from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_helpers.access_group_model_sync import raw_executor
from litellm.proxy.management_helpers.model_allowlist_rename_sync import TouchedRow, cache_keys_of
from litellm.proxy.utils import PrismaClient, invalidate_config_param
from litellm.repositories.config_repository import ROUTER_SETTINGS_PARAM, ConfigRepository

_LIMIT_FIELDS: Final = (
    "model_rpm_limit",
    "model_tpm_limit",
    "model_tpm_limit_counts_cached_tokens",
    "model_itpm_limit",
    "model_otpm_limit",
    "default_estimated_output_tokens_per_model",
)
_FALLBACK_FIELDS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_ROUTER_SETTINGS: Final = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True, slots=True)
class _LimitsTable:
    kind: str
    table: str
    id_column: str
    limit_columns: tuple[str, ...] = ()
    alias_sql: str = "NULL::text"


_LIMITS_TABLES: Final = (
    _LimitsTable("team", "LiteLLM_TeamTable", "team_id", ('"model_max_budget"',), alias_sql='"team_alias"'),
    _LimitsTable("key", "LiteLLM_VerificationToken", "token", ('"model_max_budget"',)),
    _LimitsTable("org", "LiteLLM_OrganizationTable", "organization_id"),
    _LimitsTable("project", "LiteLLM_ProjectTable", "project_id", ('"model_rpm_limit"', '"model_tpm_limit"')),
    _LimitsTable("user", "LiteLLM_UserTable", "user_id", ('"model_max_budget"',)),
)


def _needs_new_name(limits: str) -> str:
    return f"({limits} -> $1::text IS NOT NULL AND {limits} -> $2::text IS NULL)"


def _with_new_name(limits: str) -> str:
    return f"({limits} || jsonb_build_object($2::text, {limits} -> $1::text))"


_METADATA_LIMITS: Final = '("metadata" -> field.name)'
_FROM_METADATA_LIMITS: Final = (
    f"FROM unnest(string_to_array('{','.join(_LIMIT_FIELDS)}', ',')) AS field(name) "
    f"WHERE {_needs_new_name(_METADATA_LIMITS)}"
)


def _limits_sql(table: _LimitsTable) -> str:
    metadata: Final = (
        f"(SELECT jsonb_object_agg(field.name, {_with_new_name(_METADATA_LIMITS)}) {_FROM_METADATA_LIMITS})"
    )
    set_clause: Final = ", ".join(
        (
            f'"metadata" = COALESCE("metadata" || {metadata}, "metadata")',
            *(
                f"{column} = CASE WHEN {_needs_new_name(column)} THEN {_with_new_name(column)} ELSE {column} END"
                for column in table.limit_columns
            ),
        )
    )
    where_clause: Final = " OR ".join(
        (f"EXISTS (SELECT 1 {_FROM_METADATA_LIMITS})", *map(_needs_new_name, table.limit_columns))
    )
    return (
        f'WITH locked AS (SELECT "{table.id_column}" AS id FROM "{table.table}" WHERE {where_clause} '
        f'ORDER BY "{table.id_column}" COLLATE "C" FOR UPDATE) '
        f'UPDATE "{table.table}" SET {set_clause} WHERE "{table.id_column}" IN (SELECT id FROM locked) '
        f"RETURNING '{table.kind}' AS kind, \"{table.id_column}\" AS object_id, {table.alias_sql} AS team_alias"
    )


def _target_name(target: JsonValue) -> JsonValue:
    return target.get("model") if isinstance(target, dict) else target


def _targets_with_new_name(targets: JsonValue, old_name: str, new_name: str) -> JsonValue:
    if not isinstance(targets, list):
        return targets
    names: Final = tuple(map(_target_name, targets))
    if old_name not in names or new_name in names:
        return targets
    after_old: Final = names.index(old_name) + 1
    old_target: Final = targets[after_old - 1]
    new_target: Final = {**old_target, "model": new_name} if isinstance(old_target, dict) else new_name
    return [*targets[:after_old], new_target, *targets[after_old:]]


def _rules_with_new_name(rules: JsonValue, old_name: str, new_name: str) -> JsonValue:
    if not isinstance(rules, list):
        return rules
    chains: Final = tuple(rule for rule in rules if isinstance(rule, dict))
    old_chain: Final = next((named[old_name] for named in chains if old_name in named), None)
    kept: Final = [
        {
            model: targets if model == new_name else _targets_with_new_name(targets, old_name, new_name)
            for model, targets in rule.items()
        }
        if isinstance(rule, dict)
        else rule
        for rule in rules
    ]
    if not isinstance(old_chain, list) or any(new_name in named for named in chains):
        return kept
    new_chain: Final = [target for target in old_chain if _target_name(target) != new_name]
    return [*kept, {new_name: new_chain}] if new_chain else kept


def fallbacks_with_new_name(
    stored: object, old_name: str, new_name: str
) -> tuple[Mapping[str, JsonValue] | None, bool]:
    if not isinstance(stored, Mapping):
        return None, False
    settings: Final = _ROUTER_SETTINGS.validate_python(stored)
    updated: Final = {
        name: _rules_with_new_name(value, old_name, new_name) if name in _FALLBACK_FIELDS else value
        for name, value in settings.items()
    }
    return (None, False) if updated == settings else (updated, True)


async def sync_model_settings_for_renamed_model(
    prisma_client: PrismaClient, *, old_name: str, new_name: str, user_api_key_cache: UserApiKeyCache
) -> None:
    if old_name == new_name:
        return
    executor: Final = raw_executor(prisma_client)
    answers: Final = [await executor.query_raw(_limits_sql(table), old_name, new_name) for table in _LIMITS_TABLES]
    touched: Final = tuple(map(TouchedRow.model_validate, chain.from_iterable(answers)))
    await evict_and_broadcast(cache_keys_of(touched), user_api_key_cache)
    edit: Final = partial(fallbacks_with_new_name, old_name=old_name, new_name=new_name)
    if await ConfigRepository(prisma_client).edit_param(ROUTER_SETTINGS_PARAM, edit):
        await invalidate_config_param(ROUTER_SETTINGS_PARAM)
