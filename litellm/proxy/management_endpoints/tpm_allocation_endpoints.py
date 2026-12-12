from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.tpm_allocation import (
    ProviderTpmQuotaUpdateRequest,
    ProviderTpmQuotaUpdateResponse,
    TpmAllocationActivityResponse,
    TpmAllocationAlias,
    TpmAllocationDeployment,
    TpmAllocationFallback,
    TpmAllocationKeyEntry,
    TpmAllocationModelGroup,
    TpmAllocationSummary,
    TpmAllocationTeamEntry,
)

router: Final = APIRouter()

_DEFAULT_LOOKBACK_DAYS: Final = 7
_MAX_LOOKBACK_DAYS: Final = 90
_PROVIDER_QUOTA_CONFIG_TYPE: Final = "model_group_provider_tpm_quotas"

_KEY_USAGE_SQL: Final = """
    WITH minute_usage AS (
        SELECT
            api_key,
            COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS raw_model,
            date_trunc('minute', "startTime") AS minute_bucket,
            SUM(total_tokens)::double precision AS minute_tokens
        FROM "LiteLLM_SpendLogs"
        WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "startTime" < ($2::timestamptz AT TIME ZONE 'UTC')
          AND (status IS NULL OR status <> 'failure')
          AND total_tokens > 0
        GROUP BY api_key, raw_model, minute_bucket
    )
    SELECT
        api_key,
        raw_model,
        MAX(minute_tokens)::double precision AS peak_tpm,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY minute_tokens)::double precision AS median_tpm,
        AVG(minute_tokens)::double precision AS avg_tpm,
        SUM(minute_tokens)::bigint AS total_tokens,
        COUNT(*)::bigint AS active_minutes
    FROM minute_usage
    WHERE raw_model IS NOT NULL
    GROUP BY api_key, raw_model
"""

_GROUP_USAGE_SQL: Final = """
    WITH minute_usage AS (
        SELECT
            COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS raw_model,
            date_trunc('minute', "startTime") AS minute_bucket,
            SUM(total_tokens)::double precision AS minute_tokens
        FROM "LiteLLM_SpendLogs"
        WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "startTime" < ($2::timestamptz AT TIME ZONE 'UTC')
          AND (status IS NULL OR status <> 'failure')
          AND total_tokens > 0
        GROUP BY raw_model, minute_bucket
    )
    SELECT
        raw_model,
        MAX(minute_tokens)::double precision AS peak_tpm,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY minute_tokens)::double precision AS median_tpm
    FROM minute_usage
    WHERE raw_model IS NOT NULL
    GROUP BY raw_model
"""

_KEY_429_SQL: Final = """
    SELECT
        api_key,
        COALESCE(NULLIF(model_group, ''), NULLIF(model, '')) AS raw_model,
        COUNT(*)::bigint AS rate_limit_429_count
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
      AND "startTime" < ($2::timestamptz AT TIME ZONE 'UTC')
      AND status = 'failure'
      AND metadata->'error_information'->>'error_message' LIKE '%model_per_key%'
    GROUP BY api_key, raw_model
"""

_KEYS_SQL: Final = """
    SELECT
        token,
        key_alias,
        key_name,
        team_id,
        metadata,
        model_max_budget
    FROM "LiteLLM_VerificationToken"
    WHERE (expires IS NULL OR expires > NOW())
      AND (blocked IS NULL OR blocked = FALSE)
"""

_TEAMS_SQL: Final = """
    SELECT
        team_id,
        team_alias,
        metadata
    FROM "LiteLLM_TeamTable"
"""


class _KeyDbRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    token: str
    key_alias: str | None = None
    key_name: str | None = None
    team_id: str | None = None
    metadata: Mapping[str, JsonValue] | None = None
    model_max_budget: Mapping[str, JsonValue] | None = None


class _TeamDbRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    team_id: str
    team_alias: str | None = None
    metadata: Mapping[str, JsonValue] | None = None


class _KeyUsageRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    api_key: str
    raw_model: str
    peak_tpm: float = 0.0
    median_tpm: float = 0.0
    avg_tpm: float = 0.0
    total_tokens: int = 0
    active_minutes: int = 0


class _GroupUsageRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    raw_model: str
    peak_tpm: float = 0.0
    median_tpm: float = 0.0


class _Key429Row(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    api_key: str
    raw_model: str | None = None
    rate_limit_429_count: int = 0


@dataclass(frozen=True)
class _RouterTopology:
    deployments_by_group: Mapping[str, tuple[TpmAllocationDeployment, ...]]
    deployment_id_to_group: Mapping[str, str]
    alias_to_group: Mapping[str, str]
    aliases_by_group: Mapping[str, tuple[TpmAllocationAlias, ...]]
    fallbacks_by_group: Mapping[str, tuple[TpmAllocationFallback, ...]]


class _DeploymentParamsRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, from_attributes=True)
    model: str | None = None
    custom_llm_provider: str | None = None


class _DeploymentInfoRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, from_attributes=True)
    id: str | None = None


class _DeploymentRow(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, from_attributes=True)
    model_name: str
    model_info: _DeploymentInfoRow | None = None
    litellm_params: _DeploymentParamsRow | None = None


_KEY_DB_ROWS: Final = TypeAdapter(tuple[_KeyDbRow, ...])
_TEAM_DB_ROWS: Final = TypeAdapter(tuple[_TeamDbRow, ...])
_KEY_USAGE_ROWS: Final = TypeAdapter(tuple[_KeyUsageRow, ...])
_GROUP_USAGE_ROWS: Final = TypeAdapter(tuple[_GroupUsageRow, ...])
_KEY_429_ROWS: Final = TypeAdapter(tuple[_Key429Row, ...])
_QUOTA_MAP: Final = TypeAdapter(dict[str, int])
_DEPLOYMENT_ROW: Final = TypeAdapter(_DeploymentRow)
_FALLBACK_LIST: Final = TypeAdapter(tuple[Mapping[str, tuple[str, ...]], ...])


def _parse_date(value: str | None, fallback: date) -> date:
    if value is None:
        return fallback
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Dates must use YYYY-MM-DD") from exc


def _to_positive_int(value: JsonValue | None) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return None


def _extract_positive_int_limits(raw: JsonValue | None) -> Mapping[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    limits: Final[dict[str, int]] = {}  # mutable-ok: building validated limit map
    for model_key, value in raw.items():
        parsed = _to_positive_int(value)
        if parsed is not None:
            limits[model_key] = parsed
    return limits


def _extract_key_tpm_limits(
    metadata: Mapping[str, JsonValue] | None,
    model_max_budget: Mapping[str, JsonValue] | None,
) -> tuple[Mapping[str, int], Literal["key_metadata", "key_model_max_budget"]]:
    if metadata is not None:
        from_metadata: Final = _extract_positive_int_limits(metadata.get("model_tpm_limit"))
        if from_metadata:
            return from_metadata, "key_metadata"
    if model_max_budget is not None:
        from_budget: Final[dict[str, int]] = {}  # mutable-ok: building validated limit map
        for model_key, budget_entry in model_max_budget.items():
            if isinstance(budget_entry, Mapping):
                parsed = _to_positive_int(budget_entry.get("tpm_limit"))
                if parsed is not None:
                    from_budget[model_key] = parsed
        if from_budget:
            return from_budget, "key_model_max_budget"
    return {}, "key_metadata"


def _extract_deployments(
    model_list: Sequence[object],
) -> tuple[Mapping[str, tuple[TpmAllocationDeployment, ...]], Mapping[str, str]]:
    grouped: Final[dict[str, list[TpmAllocationDeployment]]] = defaultdict(list)  # mutable-ok: grouping
    id_to_group: Final[dict[str, str]] = {}  # mutable-ok: lookup builder
    for item in model_list:
        try:
            dep = _DEPLOYMENT_ROW.validate_python(item)
        except ValidationError:
            continue
        if not dep.model_name:
            continue
        dep_id_str = dep.model_info.id if dep.model_info and dep.model_info.id else ""
        litellm_model = dep.litellm_params.model if dep.litellm_params else None
        provider = dep.litellm_params.custom_llm_provider if dep.litellm_params else None
        if not provider and litellm_model and "/" in litellm_model:
            provider = litellm_model.split("/", 1)[0]
        grouped[dep.model_name].append(
            TpmAllocationDeployment(
                model_id=dep_id_str or dep.model_name,
                model_name=dep.model_name,
                provider=provider or None,
                litellm_model=litellm_model or None,
            )
        )
        if dep_id_str:
            id_to_group[dep_id_str] = dep.model_name
    return {k: tuple(v) for k, v in grouped.items()}, id_to_group


def _extract_aliases(
    llm_router: Router,
) -> tuple[Mapping[str, str], Mapping[str, tuple[TpmAllocationAlias, ...]]]:
    alias_to_group: Final[dict[str, str]] = {}  # mutable-ok: lookup builder
    aliases_by_group: Final[dict[str, list[TpmAllocationAlias]]] = defaultdict(list)  # mutable-ok: grouping
    raw_aliases: Final = llm_router.registry().aliases()
    for alias_name in raw_aliases:
        resolved_target = resolve_model_group_alias(raw_aliases, alias_name)
        if resolved_target:
            alias_to_group[alias_name] = resolved_target
            aliases_by_group[resolved_target].append(
                TpmAllocationAlias(
                    alias=alias_name,
                    target_model_group=resolved_target,
                    note=(
                        f"Alias '{alias_name}' shares '{resolved_target}' bucket unless a key sets "
                        f"an explicit limit on '{alias_name}', which creates a separate bucket."
                    ),
                )
            )
    return alias_to_group, {k: tuple(v) for k, v in aliases_by_group.items()}


def _as_object(value: object) -> object:
    return value


def _extract_fallbacks(llm_router: Router) -> Mapping[str, tuple[TpmAllocationFallback, ...]]:
    fallbacks_by_group: Final[dict[str, list[TpmAllocationFallback]]] = defaultdict(list)  # mutable-ok: grouping
    router_settings: Final = llm_router.settings()
    raw_sources: Final[tuple[tuple[object, Literal["general", "context_window", "content_policy"]], ...]] = (
        (_as_object(router_settings.fallbacks), "general"),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # untyped RouterSettings list
        (_as_object(router_settings.context_window_fallbacks), "context_window"),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # untyped RouterSettings list
        (_as_object(router_settings.content_policy_fallbacks), "content_policy"),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # untyped RouterSettings list
    )
    for entries, fb_type in raw_sources:
        if not entries:
            continue
        try:
            validated_entries = _FALLBACK_LIST.validate_python(entries)
        except ValidationError:
            continue
        for mapping in validated_entries:
            for source_group, targets in mapping.items():
                for target_group in targets:
                    fallbacks_by_group[source_group].append(
                        TpmAllocationFallback(
                            target_model_group=target_group,
                            fallback_type=fb_type,
                            note=(
                                f"Fallback to '{target_group}' draws from '{target_group}'s rate-limit bucket, "
                                f"not '{source_group}'."
                            ),
                        )
                    )
    return {k: tuple(v) for k, v in fallbacks_by_group.items()}


def _extract_router_topology(llm_router: Router | None) -> _RouterTopology:
    if llm_router is None:
        return _RouterTopology({}, {}, {}, {}, {})
    deployments_by_group, deployment_id_to_group = _extract_deployments(llm_router.registry().deployments() or ())
    alias_to_group, aliases_by_group = _extract_aliases(llm_router)
    fallbacks_by_group: Final = _extract_fallbacks(llm_router)
    return _RouterTopology(
        deployments_by_group=deployments_by_group,
        deployment_id_to_group=deployment_id_to_group,
        alias_to_group=alias_to_group,
        aliases_by_group=aliases_by_group,
        fallbacks_by_group=fallbacks_by_group,
    )


def _resolve_model_group(
    raw_name: str,
    deployment_id_to_group: Mapping[str, str],
    alias_to_group: Mapping[str, str],
) -> tuple[str, str | None]:
    if raw_name in deployment_id_to_group:
        dep_group: Final = deployment_id_to_group[raw_name]
        return (
            dep_group,
            f"Limit configured on deployment ID '{raw_name}'; calls by ID also count against group '{dep_group}'.",
        )
    if raw_name in alias_to_group:
        alias_group: Final = alias_to_group[raw_name]
        return (
            alias_group,
            f"Limit configured on alias '{raw_name}'; draws from a separate bucket from '{alias_group}'.",
        )
    return raw_name, None


def _round_pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 2)


def _index_key_usage(
    rows: Sequence[_KeyUsageRow],
    topology: _RouterTopology,
) -> Mapping[tuple[str, str], _KeyUsageRow]:
    indexed: Final[dict[tuple[str, str], _KeyUsageRow]] = {}  # mutable-ok: aggregating by resolved group
    for urow in rows:
        resolved_group, _ = _resolve_model_group(
            urow.raw_model, topology.deployment_id_to_group, topology.alias_to_group
        )
        pair = (urow.api_key, resolved_group)
        existing = indexed.get(pair)
        if existing is None:
            indexed[pair] = urow
        else:
            total_minutes = max(1, existing.active_minutes + urow.active_minutes)
            indexed[pair] = _KeyUsageRow(
                api_key=urow.api_key,
                raw_model=resolved_group,
                peak_tpm=max(existing.peak_tpm, urow.peak_tpm),
                median_tpm=max(existing.median_tpm, urow.median_tpm),
                avg_tpm=(existing.avg_tpm * existing.active_minutes + urow.avg_tpm * urow.active_minutes)
                / total_minutes,
                total_tokens=existing.total_tokens + urow.total_tokens,
                active_minutes=existing.active_minutes + urow.active_minutes,
            )
    return indexed


def _index_group_usage(
    rows: Sequence[_GroupUsageRow],
    topology: _RouterTopology,
) -> Mapping[str, _GroupUsageRow]:
    indexed: Final[dict[str, _GroupUsageRow]] = {}  # mutable-ok: aggregating by resolved group
    for grow in rows:
        resolved_group, _ = _resolve_model_group(
            grow.raw_model, topology.deployment_id_to_group, topology.alias_to_group
        )
        existing = indexed.get(resolved_group)
        if existing is None:
            indexed[resolved_group] = grow
        else:
            indexed[resolved_group] = _GroupUsageRow(
                raw_model=resolved_group,
                peak_tpm=max(existing.peak_tpm, grow.peak_tpm),
                median_tpm=max(existing.median_tpm, grow.median_tpm),
            )
    return indexed


def _index_429_counts(
    rows: Sequence[_Key429Row],
    topology: _RouterTopology,
) -> Mapping[tuple[str, str], int]:
    counts: Final[dict[tuple[str, str], int]] = defaultdict(int)  # mutable-ok: summing 429s
    for erow in rows:
        if not erow.raw_model:
            continue
        resolved_group, _ = _resolve_model_group(
            erow.raw_model, topology.deployment_id_to_group, topology.alias_to_group
        )
        counts[(erow.api_key, resolved_group)] += erow.rate_limit_429_count
    return counts


def _build_keys_by_group(
    key_rows: Sequence[_KeyDbRow],
    team_alias_by_id: Mapping[str, str | None],
    key_usage_by_group: Mapping[tuple[str, str], _KeyUsageRow],
    key_429_by_group: Mapping[tuple[str, str], int],
    topology: _RouterTopology,
    underutilized_threshold_pct: float,
) -> Mapping[str, tuple[TpmAllocationKeyEntry, ...]]:
    grouped: Final[dict[str, list[TpmAllocationKeyEntry]]] = defaultdict(list)  # mutable-ok: grouping
    for krow in key_rows:
        limits, source = _extract_key_tpm_limits(krow.metadata, krow.model_max_budget)
        for limit_key, tpm_limit in limits.items():
            resolved_group, bucket_note = _resolve_model_group(
                limit_key, topology.deployment_id_to_group, topology.alias_to_group
            )
            usage = key_usage_by_group.get((krow.token, resolved_group))
            peak_tpm = round(usage.peak_tpm, 2) if usage else 0.0
            median_tpm = round(usage.median_tpm, 2) if usage else 0.0
            avg_tpm = round(usage.avg_tpm, 2) if usage else 0.0
            peak_util = _round_pct(peak_tpm, float(tpm_limit))
            grouped[resolved_group].append(
                TpmAllocationKeyEntry(
                    api_key=krow.token,
                    key_alias=krow.key_alias,
                    key_name=krow.key_name,
                    team_id=krow.team_id,
                    team_alias=team_alias_by_id.get(krow.team_id) if krow.team_id else None,
                    tpm_limit=tpm_limit,
                    limit_source=source,
                    limit_key=limit_key,
                    bucket_note=bucket_note,
                    peak_tpm=peak_tpm,
                    median_tpm=median_tpm,
                    avg_tpm=avg_tpm,
                    total_tokens=usage.total_tokens if usage else 0,
                    active_minutes=usage.active_minutes if usage else 0,
                    peak_utilization_pct=peak_util,
                    median_utilization_pct=_round_pct(median_tpm, float(tpm_limit)),
                    rate_limit_429_count=key_429_by_group.get((krow.token, resolved_group), 0),
                    is_underutilized=peak_util < underutilized_threshold_pct,
                )
            )
    return {
        group_name: tuple(
            sorted(
                entries,
                key=lambda item: (-item.rate_limit_429_count, -item.peak_utilization_pct, -item.tpm_limit),
            )
        )
        for group_name, entries in grouped.items()
    }


def _build_teams_by_group(
    team_rows: Sequence[_TeamDbRow],
    topology: _RouterTopology,
) -> Mapping[str, tuple[TpmAllocationTeamEntry, ...]]:
    grouped: Final[dict[str, list[TpmAllocationTeamEntry]]] = defaultdict(list)  # mutable-ok: grouping
    for trow in team_rows:
        if trow.metadata is None:
            continue
        for limit_key, tpm_limit in _extract_positive_int_limits(trow.metadata.get("model_tpm_limit")).items():
            resolved_group, bucket_note = _resolve_model_group(
                limit_key, topology.deployment_id_to_group, topology.alias_to_group
            )
            grouped[resolved_group].append(
                TpmAllocationTeamEntry(
                    team_id=trow.team_id,
                    team_alias=trow.team_alias,
                    tpm_limit=tpm_limit,
                    limit_key=limit_key,
                    bucket_note=bucket_note,
                )
            )
    return {
        group_name: tuple(sorted(entries, key=lambda item: (-item.tpm_limit, item.team_id)))
        for group_name, entries in grouped.items()
    }


async def _load_provider_quotas() -> Mapping[str, int]:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return {}
    record: Final = await prisma_client.db.litellm_configoverrides.find_unique(
        where={"config_type": _PROVIDER_QUOTA_CONFIG_TYPE}
    )
    if record is None or record.config_value is None:
        return {}
    try:
        return _QUOTA_MAP.validate_python(record.config_value)
    except ValidationError:
        return {}


@router.get(
    "/tpm-allocation/activity",
    tags=["tpm allocation"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=TpmAllocationActivityResponse,
)
async def get_tpm_allocation_activity(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[str | None, Query(description="YYYY-MM-DD (UTC), defaults to 7 days ago")] = None,
    end_date: Annotated[str | None, Query(description="YYYY-MM-DD (UTC), defaults to today")] = None,
    model_group: Annotated[str | None, Query(description="Optional model group filter")] = None,
    underutilized_threshold_pct: Annotated[
        float,
        Query(ge=0.0, le=100.0, description="Keys with peak TPM below this % of limit are flagged underutilized"),
    ] = 20.0,
) -> TpmAllocationActivityResponse:
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Only proxy admins can view TPM allocation activity")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    end_day: Final = _parse_date(end_date, datetime.now(timezone.utc).date())
    start_day: Final = _parse_date(start_date, end_day - timedelta(days=_DEFAULT_LOOKBACK_DAYS - 1))
    if start_day > end_day or (end_day - start_day).days >= _MAX_LOOKBACK_DAYS:
        raise HTTPException(status_code=400, detail=f"Date range must be between 1 and {_MAX_LOOKBACK_DAYS} days")

    start_ts: Final = datetime(start_day.year, start_day.month, start_day.day, tzinfo=timezone.utc)
    end_ts: Final = datetime(end_day.year, end_day.month, end_day.day, tzinfo=timezone.utc) + timedelta(days=1)

    topology: Final = _extract_router_topology(llm_router)
    key_rows: Final = _KEY_DB_ROWS.validate_python(await prisma_client.db.query_raw(_KEYS_SQL))
    team_rows: Final = _TEAM_DB_ROWS.validate_python(await prisma_client.db.query_raw(_TEAMS_SQL))
    key_usage_by_group: Final = _index_key_usage(
        _KEY_USAGE_ROWS.validate_python(await prisma_client.db.query_raw(_KEY_USAGE_SQL, start_ts, end_ts)),
        topology,
    )
    group_usage_by_group: Final = _index_group_usage(
        _GROUP_USAGE_ROWS.validate_python(await prisma_client.db.query_raw(_GROUP_USAGE_SQL, start_ts, end_ts)),
        topology,
    )
    key_429_by_group: Final = _index_429_counts(
        _KEY_429_ROWS.validate_python(await prisma_client.db.query_raw(_KEY_429_SQL, start_ts, end_ts)),
        topology,
    )
    provider_quotas: Final = await _load_provider_quotas()
    team_alias_by_id: Final = {row.team_id: row.team_alias for row in team_rows}

    keys_by_group: Final = _build_keys_by_group(
        key_rows,
        team_alias_by_id,
        key_usage_by_group,
        key_429_by_group,
        topology,
        underutilized_threshold_pct,
    )
    teams_by_group: Final = _build_teams_by_group(team_rows, topology)

    all_groups: Final = sorted(
        set(topology.deployments_by_group.keys())
        | set(keys_by_group.keys())
        | set(teams_by_group.keys())
        | set(provider_quotas.keys())
        | set(group_usage_by_group.keys())
    )

    filtered_groups: Final = (
        tuple(g for g in all_groups if g == model_group) if model_group is not None else tuple(all_groups)
    )
    entries: Final = tuple(
        sorted(
            (
                _build_model_group_entry(
                    group_name,
                    topology,
                    keys_by_group.get(group_name, ()),
                    teams_by_group.get(group_name, ()),
                    provider_quotas.get(group_name),
                    group_usage_by_group.get(group_name),
                )
                for group_name in filtered_groups
            ),
            key=lambda item: (
                -item.total_429_count,
                -item.total_granted_tpm,
                -item.peak_tpm,
                item.model_group,
            ),
        )
    )

    summary: Final = TpmAllocationSummary(
        total_model_groups=len(entries),
        total_granted_tpm=sum(g.total_granted_tpm for g in entries),
        total_provider_quota=sum(g.provider_tpm_quota for g in entries if g.provider_tpm_quota is not None),
        over_allocated_groups=sum(
            1 for g in entries if g.provider_tpm_quota is not None and g.total_granted_tpm > g.provider_tpm_quota
        ),
        total_429_count=sum(g.total_429_count for g in entries),
        underutilized_key_count=sum(g.underutilized_key_count for g in entries),
    )

    return TpmAllocationActivityResponse(
        start_date=start_day.isoformat(),
        end_date=end_day.isoformat(),
        underutilized_threshold_pct=underutilized_threshold_pct,
        summary=summary,
        model_groups=entries,
    )


def _build_model_group_entry(
    group_name: str,
    topology: _RouterTopology,
    group_keys: tuple[TpmAllocationKeyEntry, ...],
    group_teams: tuple[TpmAllocationTeamEntry, ...],
    quota: int | None,
    group_usage: _GroupUsageRow | None,
) -> TpmAllocationModelGroup:
    granted_key_tpm: Final = sum(k.tpm_limit for k in group_keys)
    granted_team_tpm: Final = sum(t.tpm_limit for t in group_teams)
    total_granted_tpm: Final = granted_key_tpm + granted_team_tpm
    peak_tpm: Final = round(group_usage.peak_tpm, 2) if group_usage else 0.0
    median_tpm: Final = round(group_usage.median_tpm, 2) if group_usage else 0.0
    return TpmAllocationModelGroup(
        model_group=group_name,
        deployments=topology.deployments_by_group.get(group_name, ()),
        aliases=topology.aliases_by_group.get(group_name, ()),
        fallbacks=topology.fallbacks_by_group.get(group_name, ()),
        provider_tpm_quota=quota,
        granted_key_tpm=granted_key_tpm,
        granted_team_tpm=granted_team_tpm,
        total_granted_tpm=total_granted_tpm,
        granted_vs_quota_pct=_round_pct(float(total_granted_tpm), float(quota)) if quota is not None else None,
        peak_tpm=peak_tpm,
        median_tpm=median_tpm,
        used_vs_quota_pct=_round_pct(peak_tpm, float(quota)) if quota is not None else None,
        total_429_count=sum(k.rate_limit_429_count for k in group_keys),
        underutilized_key_count=sum(1 for k in group_keys if k.is_underutilized),
        keys=group_keys,
        teams=group_teams,
    )


@router.put(
    "/tpm-allocation/provider-quota",
    tags=["tpm allocation"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ProviderTpmQuotaUpdateResponse,
)
async def update_provider_tpm_quota(
    data: ProviderTpmQuotaUpdateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ProviderTpmQuotaUpdateResponse:
    from prisma import Json

    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can update provider TPM quotas")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    existing: Final = await _load_provider_quotas()
    updated: Final[dict[str, int]] = dict(existing)  # mutable-ok: updating persisted quota map
    if data.provider_tpm_quota is None:
        updated.pop(data.model_group, None)
    else:
        updated[data.model_group] = data.provider_tpm_quota

    await prisma_client.db.litellm_configoverrides.upsert(
        where={"config_type": _PROVIDER_QUOTA_CONFIG_TYPE},
        data={
            "create": {"config_type": _PROVIDER_QUOTA_CONFIG_TYPE, "config_value": Json(updated)},
            "update": {"config_value": Json(updated)},
        },
    )
    return ProviderTpmQuotaUpdateResponse(
        model_group=data.model_group,
        provider_tpm_quota=data.provider_tpm_quota,
    )
