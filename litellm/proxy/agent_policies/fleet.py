"""Bounded fleet fetch-state tracking and rollout status for coding-agent policies."""

import asyncio
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_policies import service
from litellm.proxy.agent_policies.engine import ScopeType, extract_claude_code_settings
from litellm.repositories.table_repositories import AgentPolicyFetchStateRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

FleetRolloutState: TypeAlias = Literal["on_latest", "stale", "never_fetched"]

_UNCHANGED_304_DEBOUNCE_SECONDS: Final[float] = 15.0 * 60.0
_MAX_CACHE_ENTRIES: Final[int] = 10_000
_MAX_ORG_TEAMS: Final[int] = 1_000
_STR_TUPLE_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])

_FetchCacheKey: TypeAlias = tuple[str, str]
_FetchCacheVal: TypeAlias = tuple[str, float]
_ScopeTuple: TypeAlias = tuple[str | None, str | None, str | None]

# Maps (key_hash, harness) -> (last_policy_checksum, last_write_monotonic_ts)
_FETCH_STATE_WRITE_CACHE: Final[dict[_FetchCacheKey, _FetchCacheVal]] = {}  # mutable-ok: bounded 15-min debounce cache
_BACKGROUND_TASKS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: tracks live background asyncio tasks


class FleetItemStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    key_hash: str
    key_alias: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    org_id: str | None = None
    fetched_checksum: str | None = None
    expected_checksum: str | None = None
    layers_applied: tuple[str, ...] = ()
    last_status_code: int | None = None
    last_fetched_at: datetime | None = None
    status: FleetRolloutState


class FleetStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_type: ScopeType
    scope_id: str
    harness: str
    current_checksum: str | None = None
    targeted: int
    on_latest: int
    stale: int
    never_fetched: int
    items: tuple[FleetItemStatus, ...]


def fetch_state_key_hash(token: str) -> str:
    """Derive the canonical fetch-state key identifier matching `_safe_key_hash`."""
    return "sha256:" + hashlib.sha256(token.encode("utf-8")).hexdigest()


def compute_harness_checksum(settings: Mapping[str, object]) -> str:
    canonical: Final = json.dumps(dict(settings), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def reset_fetch_state_cache() -> None:
    _FETCH_STATE_WRITE_CACHE.clear()


def should_skip_fetch_state_write(
    *,
    key_hash: str,
    harness: str,
    policy_checksum: str,
    status_code: int,
    now_monotonic: float | None = None,
) -> bool:
    if status_code != 304:
        return False
    now: Final = time.monotonic() if now_monotonic is None else now_monotonic
    cached: Final = _FETCH_STATE_WRITE_CACHE.get((key_hash, harness))
    if cached is None:
        return False
    cached_checksum, last_written_at = cached
    return cached_checksum == policy_checksum and (now - last_written_at) < _UNCHANGED_304_DEBOUNCE_SECONDS


def _mark_fetch_state_written(
    *,
    key_hash: str,
    harness: str,
    policy_checksum: str,
    now_monotonic: float | None = None,
) -> None:
    if len(_FETCH_STATE_WRITE_CACHE) >= _MAX_CACHE_ENTRIES:
        _FETCH_STATE_WRITE_CACHE.clear()
    now: Final = time.monotonic() if now_monotonic is None else now_monotonic
    _FETCH_STATE_WRITE_CACHE[(key_hash, harness)] = (policy_checksum, now)


async def record_fetch_state(
    prisma_client: "PrismaClient | None",
    *,
    key_hash: str | None,
    harness: str,
    policy_checksum: str,
    layers_applied: tuple[str, ...],
    status_code: int,
    key_alias: str | None = None,
    user_id: str | None = None,
    team_id: str | None = None,
    org_id: str | None = None,
) -> bool:
    """Persist bounded per-(key_hash, harness) fetch state. Returns True if a DB upsert ran."""
    if prisma_client is None or not key_hash:
        return False
    if should_skip_fetch_state_write(
        key_hash=key_hash,
        harness=harness,
        policy_checksum=policy_checksum,
        status_code=status_code,
    ):
        return False

    now_utc: Final = datetime.now(timezone.utc)
    layers_list: Final = list(layers_applied)
    from prisma.errors import PrismaError

    try:
        table: Final = AgentPolicyFetchStateRepository(prisma_client, use_writer=True).table
        await table.upsert(
            where={"key_hash_harness": {"key_hash": key_hash, "harness": harness}},
            data={
                "create": {
                    "key_hash": key_hash,
                    "harness": harness,
                    "key_alias": key_alias,
                    "user_id": user_id,
                    "team_id": team_id,
                    "org_id": org_id,
                    "policy_checksum": policy_checksum,
                    "layers_applied": layers_list,
                    "last_status_code": status_code,
                    "last_fetched_at": now_utc,
                },
                "update": {
                    "key_alias": key_alias,
                    "user_id": user_id,
                    "team_id": team_id,
                    "org_id": org_id,
                    "policy_checksum": policy_checksum,
                    "layers_applied": layers_list,
                    "last_status_code": status_code,
                    "last_fetched_at": now_utc,
                },
            },
        )
    except (PrismaError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        verbose_proxy_logger.warning("Failed to record agent policy fetch state: %s", exc)
        return False
    else:
        _mark_fetch_state_written(
            key_hash=key_hash,
            harness=harness,
            policy_checksum=policy_checksum,
        )
        return True


def schedule_fetch_state_write(
    prisma_client: "PrismaClient | None",
    *,
    key_hash: str | None,
    harness: str,
    policy_checksum: str,
    layers_applied: tuple[str, ...],
    status_code: int,
    key_alias: str | None = None,
    user_id: str | None = None,
    team_id: str | None = None,
    org_id: str | None = None,
) -> None:
    """Schedule a non-blocking background fetch-state upsert without adding request latency."""
    if prisma_client is None or not key_hash:
        return
    if should_skip_fetch_state_write(
        key_hash=key_hash,
        harness=harness,
        policy_checksum=policy_checksum,
        status_code=status_code,
    ):
        return

    async def _runner() -> None:
        await record_fetch_state(
            prisma_client,
            key_hash=key_hash,
            harness=harness,
            policy_checksum=policy_checksum,
            layers_applied=layers_applied,
            status_code=status_code,
            key_alias=key_alias,
            user_id=user_id,
            team_id=team_id,
            org_id=org_id,
        )

    try:
        task: Final = asyncio.create_task(_runner())
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
    except RuntimeError:
        return


def _token_scope_filter(scope_type: ScopeType, scope_id: str) -> Mapping[str, object]:
    if scope_type == "team" and scope_id:
        return {"team_id": scope_id}
    if scope_type == "org" and scope_id:
        return {"organization_id": scope_id}
    if scope_type == "user" and scope_id:
        return {"user_id": scope_id}
    return {}


async def _resolve_checksum_uncached(
    *,
    prisma_client: "PrismaClient",
    general_settings: Mapping[str, object],
    org_id: str | None,
    team_id: str | None,
    user_id: str | None,
) -> str | None:
    merged: Final = await service.resolve_effective_policy(
        prisma_client=prisma_client,
        general_settings=general_settings,
        org_id=org_id,
        team_id=team_id,
        user_id=user_id,
    )
    settings: Final = extract_claude_code_settings(merged) if merged is not None else None
    return compute_harness_checksum(settings) if settings is not None else None


def _classify_item(fetched_checksum: str | None, expected_checksum: str | None) -> FleetRolloutState:
    if fetched_checksum is None:
        return "never_fetched"
    if expected_checksum is not None and fetched_checksum == expected_checksum:
        return "on_latest"
    return "stale"


def _is_token_active(tok: object, now_utc: datetime) -> bool:
    if bool(getattr(tok, "blocked", False)):
        return False
    expires: Final[object] = getattr(tok, "expires", None)
    if isinstance(expires, datetime):
        exp_utc: Final = expires if expires.tzinfo is not None else expires.replace(tzinfo=timezone.utc)
        if exp_utc <= now_utc:
            return False
    elif isinstance(expires, str) and expires.strip():
        try:
            parsed: Final = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        except ValueError:
            return True
        parsed_utc: Final = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        if parsed_utc <= now_utc:
            return False
    return True


@runtime_checkable
class _FindManyTable(Protocol):
    async def find_many(
        self,
        *,
        where: Mapping[str, object] | None = None,
        take: int | None = None,
    ) -> Sequence[object]: ...


def _get_find_many_table(prisma_client: "PrismaClient", attr: str) -> _FindManyTable | None:
    candidate: Final[object] = getattr(prisma_client.db, attr, None)
    if isinstance(candidate, _FindManyTable):
        return candidate
    return None


async def _load_team_org_map(
    prisma_client: "PrismaClient",
    team_ids: Sequence[str],
) -> Mapping[str, str]:
    if not team_ids:
        return {}
    team_table: Final = _get_find_many_table(prisma_client, "litellm_teamtable")
    if team_table is None:
        return {}
    unique_ids: Final = sorted(set(team_ids))
    rows: Final[Sequence[object]] = await team_table.find_many(
        where={"team_id": {"in": unique_ids}},  # bounded-ok: at most limit + 1 distinct team IDs (<= 501)
    )
    return {
        str(tid): str(oid)
        for row in rows
        if (tid := getattr(row, "team_id", None)) and (oid := getattr(row, "organization_id", None))
    }


async def _load_org_team_ids(
    prisma_client: "PrismaClient",
    org_id: str,
) -> tuple[str, ...]:
    if not org_id:
        return ()
    team_table: Final = _get_find_many_table(prisma_client, "litellm_teamtable")
    if team_table is None:
        return ()
    rows: Final[Sequence[object]] = await team_table.find_many(
        where={"organization_id": org_id},
        take=_MAX_ORG_TEAMS,
    )
    return tuple(str(tid) for row in rows if (tid := getattr(row, "team_id", None)))


async def _load_active_tokens(
    *,
    prisma_client: "PrismaClient",
    scope_type: ScopeType,
    normalized_id: str,
    org_team_ids: tuple[str, ...],
    effective_now: datetime,
    limit: int,
) -> tuple[object, ...]:
    verification_table: Final = _get_find_many_table(prisma_client, "litellm_verificationtoken")
    if verification_table is None:
        return ()
    base_clauses: Final[tuple[Mapping[str, object], ...]] = (
        {"OR": [{"blocked": None}, {"blocked": False}]},
        {"OR": [{"expires": None}, {"expires": {"gt": effective_now}}]},
    )
    token_where: Final[Mapping[str, object]] = (
        {
            "AND": [
                *base_clauses,
                {
                    "OR": [
                        {"organization_id": normalized_id},
                        {
                            "organization_id": None,
                            "team_id": {"in": list(org_team_ids)},  # bounded-ok: capped by _MAX_ORG_TEAMS (1000)
                        },
                    ]
                },
            ]
        }
        if scope_type == "org" and normalized_id and org_team_ids
        else {
            **_token_scope_filter(scope_type, normalized_id),
            "AND": list(base_clauses),
        }
    )
    found_tokens: Final[Sequence[object]] = await verification_table.find_many(where=token_where, take=limit)
    return tuple(tok for tok in found_tokens if _is_token_active(tok, effective_now))[:limit]


async def get_fleet_status(
    prisma_client: "PrismaClient",
    *,
    general_settings: Mapping[str, object],
    scope_type: ScopeType = "global",
    scope_id: str = "",
    harness: str = "claude_code",
    limit: int = 200,
    now_utc: datetime | None = None,
) -> FleetStatusResponse:
    normalized_id: Final = "" if scope_type == "global" else scope_id.strip()
    effective_now: Final = datetime.now(timezone.utc) if now_utc is None else now_utc
    checksum_cache: Final[dict[_ScopeTuple, str | None]] = {}  # mutable-ok: per-request memoization cache

    async def _resolve_checksum(
        org_id: str | None,
        team_id: str | None,
        user_id: str | None,
    ) -> str | None:
        cache_key: Final = (org_id, team_id, user_id)
        if cache_key in checksum_cache:
            return checksum_cache[cache_key]
        checksum: Final = await _resolve_checksum_uncached(
            prisma_client=prisma_client,
            general_settings=general_settings,
            org_id=org_id,
            team_id=team_id,
            user_id=user_id,
        )
        checksum_cache[cache_key] = checksum
        return checksum

    org_team_ids: Final[tuple[str, ...]] = (
        await _load_org_team_ids(prisma_client, normalized_id) if scope_type == "org" and normalized_id else ()
    )
    token_rows: Final[tuple[object, ...]] = await _load_active_tokens(
        prisma_client=prisma_client,
        scope_type=scope_type,
        normalized_id=normalized_id,
        org_team_ids=org_team_ids,
        effective_now=effective_now,
        limit=limit,
    )

    extra_team_ids: Final[tuple[str, ...]] = (normalized_id,) if scope_type == "team" and normalized_id else ()
    team_ids_to_resolve: Final[tuple[str, ...]] = (
        tuple(
            str(tid)
            for tok in token_rows
            if not getattr(tok, "organization_id", None) and (tid := getattr(tok, "team_id", None))
        )
        + extra_team_ids
    )
    team_org_map: Final = await _load_team_org_map(prisma_client, team_ids_to_resolve)

    scope_org_id: Final[str | None] = (
        normalized_id
        if scope_type == "org" and normalized_id
        else (team_org_map.get(normalized_id) if scope_type == "team" and normalized_id else None)
    )
    current_checksum: Final = await _resolve_checksum(
        org_id=scope_org_id,
        team_id=normalized_id if scope_type == "team" else None,
        user_id=normalized_id if scope_type == "user" else None,
    )

    selected_hashes: Final[tuple[str, ...]] = tuple(
        fetch_state_key_hash(str(getattr(tok, "token", "") or "")) for tok in token_rows if getattr(tok, "token", None)
    )

    fetch_rows: Final[Sequence[object]] = (
        await AgentPolicyFetchStateRepository(prisma_client).table.find_many(
            where={
                "harness": harness,
                "key_hash": {"in": list(selected_hashes)},  # bounded-ok: bounded by fleet query limit (<= 500)
            },
        )
        if selected_hashes
        else ()
    )
    fetch_by_hash: Final[Mapping[str, object]] = {str(getattr(row, "key_hash", "")): row for row in fetch_rows}

    async def _build_item(tok: object) -> FleetItemStatus:
        token_id: Final = str(getattr(tok, "token", "") or "")
        state: Final = fetch_by_hash.get(fetch_state_key_hash(token_id))
        tok_org: Final = getattr(tok, "organization_id", None)
        tok_team: Final = getattr(tok, "team_id", None)
        tok_user: Final = getattr(tok, "user_id", None)
        effective_org: Final[str | None] = (
            str(tok_org) if tok_org else (team_org_map.get(str(tok_team)) if tok_team else None)
        )
        expected: Final = await _resolve_checksum(
            org_id=effective_org,
            team_id=str(tok_team) if tok_team else None,
            user_id=str(tok_user) if tok_user else None,
        )
        fetched_checksum: Final = str(getattr(state, "policy_checksum", "")) if state is not None else None
        raw_layers: Final[object] = getattr(state, "layers_applied", ()) if state is not None else ()
        layers: Final = _STR_TUPLE_ADAPTER.validate_python(raw_layers or ())
        status: Final = _classify_item(fetched_checksum, expected)
        return FleetItemStatus(
            key_hash=token_id,
            key_alias=getattr(tok, "key_alias", None) or (getattr(state, "key_alias", None) if state else None),
            user_id=str(tok_user) if tok_user else None,
            team_id=str(tok_team) if tok_team else None,
            org_id=effective_org,
            fetched_checksum=fetched_checksum,
            expected_checksum=expected,
            layers_applied=layers,
            last_status_code=getattr(state, "last_status_code", None) if state is not None else None,
            last_fetched_at=getattr(state, "last_fetched_at", None) if state is not None else None,
            status=status,
        )

    valid_tokens: Final[tuple[object, ...]] = tuple(tok for tok in token_rows if getattr(tok, "token", None))
    items: Final[tuple[FleetItemStatus, ...]] = tuple([await _build_item(tok) for tok in valid_tokens])

    on_latest: Final = sum(1 for item in items if item.status == "on_latest")
    stale: Final = sum(1 for item in items if item.status == "stale")
    never_fetched: Final = sum(1 for item in items if item.status == "never_fetched")

    return FleetStatusResponse(
        scope_type=scope_type,
        scope_id=normalized_id,
        harness=harness,
        current_checksum=current_checksum,
        targeted=len(items),
        on_latest=on_latest,
        stale=stale,
        never_fetched=never_fetched,
        items=items,
    )
