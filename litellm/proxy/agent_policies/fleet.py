"""Bounded fleet fetch-state tracking and rollout status for coding-agent policies."""

import asyncio
import hashlib
import json
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_policies import service
from litellm.proxy.agent_policies.engine import ScopeType, extract_claude_code_settings
from litellm.repositories.table_repositories import AgentPolicyFetchStateRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

FleetRolloutState = Literal["on_latest", "stale", "never_fetched"]

_UNCHANGED_304_DEBOUNCE_SECONDS: Final[float] = 15.0 * 60.0
_MAX_CACHE_ENTRIES: Final[int] = 10_000
_STR_TUPLE_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])

# Maps (key_hash, harness) -> (last_policy_checksum, last_write_monotonic_ts)
_FETCH_STATE_WRITE_CACHE: dict[tuple[str, str], tuple[str, float]] = {}
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()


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
        _mark_fetch_state_written(
            key_hash=key_hash,
            harness=harness,
            policy_checksum=policy_checksum,
        )
        return True
    except Exception as exc:
        verbose_proxy_logger.warning("Failed to record agent policy fetch state: %s", exc)
        return False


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


def _scope_filter(scope_type: ScopeType, scope_id: str) -> dict[str, object]:
    if scope_type == "team" and scope_id:
        return {"team_id": scope_id}
    if scope_type == "org" and scope_id:
        return {"org_id": scope_id}
    if scope_type == "user" and scope_id:
        return {"user_id": scope_id}
    return {}


def _token_scope_filter(scope_type: ScopeType, scope_id: str) -> dict[str, object]:
    if scope_type == "team" and scope_id:
        return {"team_id": scope_id}
    if scope_type == "org" and scope_id:
        return {"organization_id": scope_id}
    if scope_type == "user" and scope_id:
        return {"user_id": scope_id}
    return {}


async def _resolve_checksum_for_tuple(
    *,
    prisma_client: "PrismaClient",
    general_settings: Mapping[str, object],
    org_id: str | None,
    team_id: str | None,
    user_id: str | None,
    cache: dict[tuple[str | None, str | None, str | None], str | None],
) -> str | None:
    cache_key: Final = (org_id, team_id, user_id)
    if cache_key in cache:
        return cache[cache_key]
    merged: Final = await service.resolve_effective_policy(
        prisma_client=prisma_client,
        general_settings=general_settings,
        org_id=org_id,
        team_id=team_id,
        user_id=user_id,
    )
    settings: Final = extract_claude_code_settings(merged) if merged is not None else None
    checksum: Final = compute_harness_checksum(settings) if settings is not None else None
    cache[cache_key] = checksum
    return checksum


def _classify_item(fetched_checksum: str | None, expected_checksum: str | None) -> FleetRolloutState:
    if fetched_checksum is None:
        return "never_fetched"
    if expected_checksum is not None and fetched_checksum == expected_checksum:
        return "on_latest"
    return "stale"


async def get_fleet_status(
    prisma_client: "PrismaClient",
    *,
    general_settings: Mapping[str, object],
    scope_type: ScopeType = "global",
    scope_id: str = "",
    harness: str = "claude_code",
    limit: int = 200,
) -> FleetStatusResponse:
    normalized_id: Final = "" if scope_type == "global" else scope_id.strip()
    checksum_cache: dict[tuple[str | None, str | None, str | None], str | None] = {}

    current_checksum: Final = await _resolve_checksum_for_tuple(
        prisma_client=prisma_client,
        general_settings=general_settings,
        org_id=normalized_id if scope_type == "org" else None,
        team_id=normalized_id if scope_type == "team" else None,
        user_id=normalized_id if scope_type == "user" else None,
        cache=checksum_cache,
    )

    fetch_where: dict[str, object] = {"harness": harness}
    fetch_where.update(_scope_filter(scope_type, normalized_id))
    fetch_rows: Final = await AgentPolicyFetchStateRepository(prisma_client).table.find_many(
        where=fetch_where,
        take=limit,
    )
    fetch_by_hash: Final = {str(getattr(row, "key_hash", "")): row for row in fetch_rows}

    token_rows: list[object] = []
    verification_table: Final[object] = getattr(prisma_client.db, "litellm_verificationtoken", None)
    if verification_table is not None and hasattr(verification_table, "find_many"):
        token_where: Final = _token_scope_filter(scope_type, normalized_id)
        found_tokens = await verification_table.find_many(where=token_where, take=limit)
        if isinstance(found_tokens, list):
            token_rows = found_tokens

    items: list[FleetItemStatus] = []
    seen_hashes: set[str] = set()

    for tok in token_rows:
        key_hash = str(getattr(tok, "token", "") or "")
        if not key_hash:
            continue
        seen_hashes.add(key_hash)
        state = fetch_by_hash.get(key_hash)
        tok_org = getattr(tok, "organization_id", None)
        tok_team = getattr(tok, "team_id", None)
        tok_user = getattr(tok, "user_id", None)
        expected = await _resolve_checksum_for_tuple(
            prisma_client=prisma_client,
            general_settings=general_settings,
            org_id=str(tok_org) if tok_org else None,
            team_id=str(tok_team) if tok_team else None,
            user_id=str(tok_user) if tok_user else None,
            cache=checksum_cache,
        )
        fetched_checksum = str(getattr(state, "policy_checksum", "")) if state is not None else None
        raw_layers: object = getattr(state, "layers_applied", ()) if state is not None else ()
        layers = _STR_TUPLE_ADAPTER.validate_python(raw_layers or ())
        status = _classify_item(fetched_checksum, expected)
        items.append(
            FleetItemStatus(
                key_hash=key_hash,
                key_alias=getattr(tok, "key_alias", None) or (getattr(state, "key_alias", None) if state else None),
                user_id=str(tok_user) if tok_user else None,
                team_id=str(tok_team) if tok_team else None,
                org_id=str(tok_org) if tok_org else None,
                fetched_checksum=fetched_checksum,
                expected_checksum=expected,
                layers_applied=layers,
                last_status_code=getattr(state, "last_status_code", None) if state is not None else None,
                last_fetched_at=getattr(state, "last_fetched_at", None) if state is not None else None,
                status=status,
            )
        )

    for key_hash, state in fetch_by_hash.items():
        if not key_hash or key_hash in seen_hashes:
            continue
        state_org = getattr(state, "org_id", None)
        state_team = getattr(state, "team_id", None)
        state_user = getattr(state, "user_id", None)
        expected = await _resolve_checksum_for_tuple(
            prisma_client=prisma_client,
            general_settings=general_settings,
            org_id=str(state_org) if state_org else None,
            team_id=str(state_team) if state_team else None,
            user_id=str(state_user) if state_user else None,
            cache=checksum_cache,
        )
        fetched_checksum = str(getattr(state, "policy_checksum", ""))
        raw_layers_extra: object = getattr(state, "layers_applied", ()) or ()
        layers = _STR_TUPLE_ADAPTER.validate_python(raw_layers_extra)
        status = _classify_item(fetched_checksum, expected)
        items.append(
            FleetItemStatus(
                key_hash=key_hash,
                key_alias=getattr(state, "key_alias", None),
                user_id=str(state_user) if state_user else None,
                team_id=str(state_team) if state_team else None,
                org_id=str(state_org) if state_org else None,
                fetched_checksum=fetched_checksum,
                expected_checksum=expected,
                layers_applied=layers,
                last_status_code=getattr(state, "last_status_code", None),
                last_fetched_at=getattr(state, "last_fetched_at", None),
                status=status,
            )
        )

    on_latest = sum(1 for item in items if item.status == "on_latest")
    stale = sum(1 for item in items if item.status == "stale")
    never_fetched = sum(1 for item in items if item.status == "never_fetched")

    return FleetStatusResponse(
        scope_type=scope_type,
        scope_id=normalized_id,
        harness=harness,
        current_checksum=current_checksum,
        targeted=len(items),
        on_latest=on_latest,
        stale=stale,
        never_fetched=never_fetched,
        items=tuple(items),
    )
