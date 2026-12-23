"""
Enqueued-token accounting for batch submissions.

Opt-in via admin-set ``batch_enqueued_token_limit`` in key or team metadata, a
per-model ``model_batch_enqueued_token_limit`` in team or project metadata, or a
``batch_enqueued_token_limit`` pool in a model_list entry's ``model_info`` shared by
every caller of that model group: batch submissions reserve their estimated token
count against a long-lived enqueued-token allowance, and the reservation is
refunded when the batch reaches a terminal state (completed, failed, expired, or
cancelled).
"""

import asyncio
import functools
import itertools
import logging
import math
import operator
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol, TypeAlias

from pydantic import ConfigDict, Field, StrictInt, TypeAdapter, ValidationError

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import log_redis_failure
from litellm.constants import (
    BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
    BATCH_ENQUEUED_TOKEN_TTL_SECONDS,
    MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
)
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.proxy._types import UserAPIKeyAuth
from litellm.redis.stores.rate_limits import RATE_LIMITS_TARGET
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.proxy.utils import InternalUsageCache as _InternalUsageCache

    Span = _Span
    InternalUsageCache = _InternalUsageCache

BATCH_ENQUEUED_REFUND_STATUSES: Final[frozenset[str]] = frozenset(
    {"completed", "complete", "failed", "expired", "cancelled", "cancelling"}
)

ScopeKey: TypeAlias = Literal["api_key", "team", "project_model", "team_model", "model"]
ModelScopeKey: TypeAlias = Literal["project_model", "team_model", "model"]
_RecordField: TypeAlias = Literal["scopes", "project_scopes", "model_scopes"]

RESERVE_ENQUEUED_TOKENS_SCRIPT: Final = """
local amount = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current + amount > limit then
    return {0, current}
end
local updated = redis.call('INCRBY', KEYS[1], amount)
redis.call('EXPIRE', KEYS[1], ttl)
return {1, updated}
"""

REFUND_ENQUEUED_TOKENS_SCRIPT: Final = """
local updated = redis.call('DECRBY', KEYS[1], tonumber(ARGV[1]))
if updated <= 0 then
    redis.call('DEL', KEYS[1])
end
return 1
"""

RESERVE_EXPIRING_ENQUEUED_TOKENS_SCRIPT: Final = """
local charge = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local function charge_of(member)
    return tonumber(string.match(member, '^(%d+):'))
end
local expired = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local total = redis.call('GET', KEYS[2])
local current = 0
if total and redis.call('EXISTS', KEYS[1]) == 1 then
    current = tonumber(total)
    for _, member in ipairs(expired) do
        current = current - charge_of(member)
    end
else
    for _, member in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
        current = current + charge_of(member)
    end
end
if current + charge > limit then
    redis.call('SET', KEYS[2], current, 'EX', ttl)
    return {0, current}
end
redis.call('ZADD', KEYS[1], now + ttl, ARGV[5])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('SET', KEYS[2], current + charge, 'EX', ttl)
return {1, current + charge}
"""

RELEASE_ENQUEUED_TOKENS_SCRIPT: Final = """
if redis.call('ZREM', KEYS[1], ARGV[1]) == 1 and redis.call('EXISTS', KEYS[2]) == 1 then
    if redis.call('DECRBY', KEYS[2], tonumber(string.match(ARGV[1], '^(%d+):'))) <= 0 then
        redis.call('DEL', KEYS[2])
    end
end
return 1
"""

SAVE_RESERVATION_SCRIPT: Final = """
redis.call('SET', KEYS[1], ARGV[1], 'EX', tonumber(ARGV[2]))
return 1
"""

POP_RESERVATION_SCRIPT: Final = """
local value = redis.call('GET', KEYS[1])
if value and value ~= '' then
    redis.call('SET', KEYS[1], '', 'EX', tonumber(ARGV[1]))
end
return value
"""


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenScope:
    key: ScopeKey
    value: str
    limit: int
    tokens: int | None = None

    def charge(self, batch_tokens: int) -> int:
        return batch_tokens if self.tokens is None else self.tokens


ReservationBackend: TypeAlias = Literal["redis", "memory"]


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenReservation:
    tokens: int
    scopes: tuple[BatchEnqueuedTokenScope, ...]
    backend: ReservationBackend = "redis"
    owner: str = ""
    reservation_id: str = ""
    reserved_at_monotonic: float = field(default_factory=time.monotonic, compare=False)


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenOverLimit:
    scope: BatchEnqueuedTokenScope
    enqueued: int


BatchEnqueuedTokenOutcome: TypeAlias = BatchEnqueuedTokenReservation | BatchEnqueuedTokenOverLimit


def _record_field(key: ScopeKey) -> _RecordField:
    match key:
        case "api_key" | "team":
            return "scopes"
        case "project_model":
            return "project_scopes"
        case "team_model" | "model":
            return "model_scopes"


def _expires_one_by_one(scope: BatchEnqueuedTokenScope) -> bool:
    return _record_field(scope.key) == "model_scopes"


def _reservation_member(scope: BatchEnqueuedTokenScope, tokens: int, reservation_id: str) -> str:
    return f"{scope.charge(tokens)}:{reservation_id}"


def _member_charge(member: str) -> int:
    return int(member.partition(":")[0])


@dataclass(frozen=True, slots=True)
class _StoredReservation:
    """A reservation record as stored, with newer scope kinds in their own trailing fields.

    Pods validate ``scopes`` and ``project_scopes`` against the scope keys they know, so a pod that
    predates a kind ignores the field holding it and still refunds the rest.
    """

    tokens: int
    scopes: tuple[BatchEnqueuedTokenScope, ...]
    backend: ReservationBackend = "redis"
    owner: str = ""
    project_scopes: tuple[BatchEnqueuedTokenScope, ...] = ()
    model_scopes: tuple[BatchEnqueuedTokenScope, ...] = ()
    reservation_id: str = ""

    @classmethod
    def of(cls, reservation: BatchEnqueuedTokenReservation) -> "_StoredReservation":
        return cls(
            tokens=reservation.tokens,
            scopes=_scopes_in(reservation, "scopes"),
            backend=reservation.backend,
            owner=reservation.owner,
            project_scopes=_scopes_in(reservation, "project_scopes"),
            model_scopes=_scopes_in(reservation, "model_scopes"),
            reservation_id=reservation.reservation_id,
        )

    def restored(self) -> BatchEnqueuedTokenReservation:
        return BatchEnqueuedTokenReservation(
            tokens=self.tokens,
            scopes=(*self.scopes, *self.project_scopes, *self.model_scopes),
            backend=self.backend,
            owner=self.owner,
            reservation_id=self.reservation_id,
        )


def _scopes_in(
    reservation: BatchEnqueuedTokenReservation, record_field: _RecordField
) -> tuple[BatchEnqueuedTokenScope, ...]:
    return tuple(scope for scope in reservation.scopes if _record_field(scope.key) == record_field)


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenLimits:
    key_and_team_scopes: tuple[BatchEnqueuedTokenScope, ...]
    pools: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenPlan:
    scopes: tuple[BatchEnqueuedTokenScope, ...]
    lifts_all: bool
    project_covers_batch: bool


@dataclass(frozen=True, slots=True)
class BatchEnqueuedTokenOvercommit:
    group: str
    allocated: int
    pool: int


_LIMIT_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, Field(gt=0)])
_MODEL_LIMITS_ADAPTER: Final[TypeAdapter[Mapping[str, int]]] = TypeAdapter(
    Mapping[str, Annotated[StrictInt, Field(gt=0)]]
)
_NO_MODEL_LIMITS: Final[Mapping[str, int]] = MappingProxyType({})
NO_BATCH_ENQUEUED_TOKEN_POOLS: Final[Mapping[str, int]] = _NO_MODEL_LIMITS
_RESERVE_RESULT_ADAPTER: Final = TypeAdapter(tuple[int, int])
_POPPED_VALUE_ADAPTER: Final[TypeAdapter[str | bytes | None]] = TypeAdapter(str | bytes | None)
_STORED_COUNTER_ADAPTER: Final[TypeAdapter[int | None]] = TypeAdapter(int | None)
_LOCAL_RESERVATIONS_ADAPTER: Final[TypeAdapter[tuple[tuple[str, float], ...] | None]] = TypeAdapter(
    tuple[tuple[str, float], ...] | None
)
_RESERVATION_ADAPTER: Final = TypeAdapter(_StoredReservation)
_LOCAL_RECORD_ADAPTER: Final = TypeAdapter(object)


class _ScriptRunner(Protocol):
    def __call__(self, keys: Sequence[str], args: Sequence[str | bytes | int | float]) -> Awaitable[object]: ...


@dataclass(frozen=True, slots=True)
class _AllowanceScripts:
    reserve: _ScriptRunner
    refund: _ScriptRunner
    reserve_expiring: _ScriptRunner
    release: _ScriptRunner


def _read_metadata_limit(metadata: Mapping[str, object] | None) -> int | None:
    if not metadata:
        return None
    raw: Final = metadata.get(BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY)
    if raw is None:
        return None
    try:
        return _LIMIT_ADAPTER.validate_python(raw)
    except ValidationError:
        verbose_proxy_logger.warning(
            "Ignoring invalid %s value %r; expected a positive integer",
            BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
            raw,
        )
        return None


def resolve_batch_enqueued_token_scopes(
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[BatchEnqueuedTokenScope, ...]:
    key_limit: Final = _read_metadata_limit(user_api_key_dict.metadata)
    team_limit: Final = _read_metadata_limit(user_api_key_dict.team_metadata)
    candidates: Final = (
        BatchEnqueuedTokenScope(key="api_key", value=user_api_key_dict.api_key, limit=key_limit)
        if key_limit is not None and user_api_key_dict.api_key
        else None,
        BatchEnqueuedTokenScope(key="team", value=user_api_key_dict.team_id, limit=team_limit)
        if team_limit is not None and user_api_key_dict.team_id
        else None,
    )
    return tuple(scope for scope in candidates if scope is not None)


def parse_model_batch_enqueued_token_limits(raw: object) -> Mapping[str, int]:
    if raw is None:
        return _NO_MODEL_LIMITS
    try:
        return MappingProxyType(_MODEL_LIMITS_ADAPTER.validate_python(raw))
    except ValidationError:
        verbose_proxy_logger.warning(
            "Ignoring invalid %s value %r; expected a mapping of model name to positive integer",
            MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
            raw,
        )
        return _NO_MODEL_LIMITS


def stored_model_batch_enqueued_token_limits(metadata: Mapping[str, object] | None) -> Mapping[str, int]:
    return parse_model_batch_enqueued_token_limits(
        (metadata or _NO_MODEL_LIMITS).get(MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY)
    )


def _read_project_model_limits(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, int]:
    if not user_api_key_dict.project_id:
        return _NO_MODEL_LIMITS
    return stored_model_batch_enqueued_token_limits(user_api_key_dict.project_metadata)


def _read_team_model_limits(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, int]:
    if not user_api_key_dict.team_id:
        return _NO_MODEL_LIMITS
    return stored_model_batch_enqueued_token_limits(user_api_key_dict.team_metadata)


def model_batch_enqueued_token_limits_are_valid(metadata: Mapping[str, object] | None) -> bool:
    raw: Final = (metadata or _NO_MODEL_LIMITS).get(MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY)
    if raw is None:
        return True
    try:
        _MODEL_LIMITS_ADAPTER.validate_python(raw)
    except ValidationError:
        return False
    return True


class _PooledDeploymentView(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, protected_namespaces=())

    model_name: str
    model_info: Mapping[str, object] | None = None


def _deployment_pool(deployment: object) -> tuple[str, int] | None:
    try:
        view: Final = _PooledDeploymentView.model_validate(deployment)
    except ValidationError:
        return None
    pool: Final = _read_metadata_limit(view.model_info)
    return None if pool is None else (view.model_name, pool)


def model_batch_enqueued_token_pools(deployments: Iterable[object]) -> Mapping[str, int]:
    """Each model group's shared enqueued-token pool, the smallest any of its deployments sets."""
    pools: Final = tuple(pool for pool in map(_deployment_pool, deployments) if pool is not None)
    return MappingProxyType(dict(sorted(pools, key=operator.itemgetter(1), reverse=True)))


def batch_enqueued_token_limits_apply(user_api_key_dict: UserAPIKeyAuth, limits: BatchEnqueuedTokenLimits) -> bool:
    return (
        bool(limits.key_and_team_scopes)
        or bool(limits.pools)
        or bool(_read_project_model_limits(user_api_key_dict))
        or bool(_read_team_model_limits(user_api_key_dict))
    )


_DATED_SNAPSHOT_SUFFIX: Final = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def _tightest_limit_by_group(limits: Mapping[str, int], model_group_of: Callable[[str], str]) -> Mapping[str, int]:
    resolved: Final = tuple((model_group_of(name), limit) for name, limit in limits.items())
    return MappingProxyType({group: min(limit for g, limit in resolved if g == group) for group, _ in resolved})


def _model_groups(
    model: str, model_group_of: Callable[[str], str], counted_models: Callable[[str], tuple[str, ...]]
) -> frozenset[str]:
    names: Final = (*counted_models(model), _DATED_SNAPSHOT_SUFFIX.sub("", model))
    return frozenset(model_group_of(candidate) for candidate in names)


def _serving_group(model: str, pool_group_of: Callable[[str], str]) -> frozenset[str]:
    return frozenset((pool_group_of(model),))


def _limited_model_charges(
    limits: Mapping[str, int],
    tokens_by_model: Mapping[str, int],
    model_group_of: Callable[[str], str],
    groups_of: Callable[[str], frozenset[str]],
) -> Iterator[tuple[str, int, int]]:
    group_limits: Final = _tightest_limit_by_group(limits, model_group_of)
    return itertools.chain.from_iterable(
        ((group, group_limits[group], tokens) for group in groups_of(model) if group in group_limits)
        for model, tokens in tokens_by_model.items()
    )


def _limits_every_model(
    limits: Mapping[str, int],
    models: Iterable[str],
    model_group_of: Callable[[str], str],
    counted_models: Callable[[str], tuple[str, ...]],
) -> bool:
    group_limits: Final = _tightest_limit_by_group(limits, model_group_of)
    return all(
        not group_limits.keys().isdisjoint(_model_groups(model, model_group_of, counted_models)) for model in models
    )


def project_limits_every_model(
    user_api_key_dict: UserAPIKeyAuth,
    models: Iterable[str],
    model_group_of: Callable[[str], str],
    counted_models: Callable[[str], tuple[str, ...]] = expand_model_latest_alias,
) -> bool:
    return _limits_every_model(_read_project_model_limits(user_api_key_dict), models, model_group_of, counted_models)


def resolve_model_batch_enqueued_token_scopes(
    key: ModelScopeKey,
    owner_id: str | None,
    limits: Mapping[str, int],
    row_tokens_by_model: Mapping[str, int],
    routing_model: str | None,
    batch_tokens: int,
    model_group_of: Callable[[str], str],
    row_groups_of: Callable[[str], frozenset[str]],
    routing_groups_of: Callable[[str], frozenset[str]],
) -> tuple[BatchEnqueuedTokenScope, ...]:
    """One scope per limited model group a batch touches, under the tightest limit keyed by any of its names.

    The routing model is charged the whole batch, because rows run on it whatever model they name, and
    every other model a row names is charged that row's tokens, so neither can hide behind the other.
    A scope is the owner's share of the group, or the group's own pool when there is no owner.
    """
    row_charges: Final = tuple(_limited_model_charges(limits, row_tokens_by_model, model_group_of, row_groups_of))
    routing_charges: Final = tuple(
        _limited_model_charges(
            limits,
            MappingProxyType({routing_model: batch_tokens}) if routing_model else _NO_MODEL_LIMITS,
            model_group_of,
            routing_groups_of,
        )
    )
    charges: Final = (*row_charges, *routing_charges)
    groups: Final = sorted(frozenset(group for group, _, _ in charges))
    return tuple(
        BatchEnqueuedTokenScope(
            key=key,
            value=group if owner_id is None else f"{owner_id}:{group}",
            limit=min(limit for charge_group, limit, _ in charges if charge_group == group),
            tokens=max(
                sum(tokens for charge_group, _, tokens in row_charges if charge_group == group),
                max((tokens for charge_group, _, tokens in routing_charges if charge_group == group), default=0),
            ),
        )
        for group in groups
    )


def resolve_project_model_batch_enqueued_token_scopes(
    user_api_key_dict: UserAPIKeyAuth,
    row_tokens_by_model: Mapping[str, int],
    routing_model: str | None,
    batch_tokens: int,
    model_group_of: Callable[[str], str],
    counted_models: Callable[[str], tuple[str, ...]] = expand_model_latest_alias,
) -> tuple[BatchEnqueuedTokenScope, ...]:
    return resolve_model_batch_enqueued_token_scopes(
        "project_model",
        user_api_key_dict.project_id,
        _read_project_model_limits(user_api_key_dict),
        row_tokens_by_model=row_tokens_by_model,
        routing_model=routing_model,
        batch_tokens=batch_tokens,
        model_group_of=model_group_of,
        row_groups_of=functools.partial(
            _model_groups, model_group_of=model_group_of, counted_models=expand_model_latest_alias
        ),
        routing_groups_of=functools.partial(
            _model_groups, model_group_of=model_group_of, counted_models=counted_models
        ),
    )


def plan_batch_enqueued_tokens(
    user_api_key_dict: UserAPIKeyAuth,
    limits: BatchEnqueuedTokenLimits,
    row_tokens_by_model: Mapping[str, int],
    row_tokens_by_serving_model: Mapping[str, int],
    routing_model: str | None,
    batch_tokens: int,
    model_group_of: Callable[[str], str],
    pool_group_of: Callable[[str], str],
    counted_models: Callable[[str], tuple[str, ...]] = expand_model_latest_alias,
) -> BatchEnqueuedTokenPlan:
    """The scopes a batch reserves, and which per-minute counters they stand in for.

    Only a key or team-wide limit replaces every per-minute counter, and a team allocation only caps the team's
    batches. A project allocation on the routing model and every model the rows name replaces the per-minute ones but
    keeps the daily ones, and a model group's pool replaces nothing, since it is shared by every caller of the group.
    Rows draw from the pool of the model that serves them, which differs from the model a row names once a
    model-routed upload rewrote it to the deployment's model, and a model only a wildcard route serves draws from that
    route's pool. A row draws only from the pool of the one group serving it, never from a pool its date-stripped or
    latest-alias name would resolve to, since a named entry wins over a wildcard route. Only the routing model
    follows the operator's mapping of a latest alias, since a row reaches the provider under the name it carries.
    """
    lifts_all: Final = bool(limits.key_and_team_scopes)
    return BatchEnqueuedTokenPlan(
        scopes=(
            *limits.key_and_team_scopes,
            *resolve_project_model_batch_enqueued_token_scopes(
                user_api_key_dict,
                row_tokens_by_model=row_tokens_by_model,
                routing_model=routing_model,
                batch_tokens=batch_tokens,
                model_group_of=model_group_of,
                counted_models=counted_models,
            ),
            *resolve_model_batch_enqueued_token_scopes(
                "team_model",
                user_api_key_dict.team_id,
                _read_team_model_limits(user_api_key_dict),
                row_tokens_by_model=row_tokens_by_model,
                routing_model=routing_model,
                batch_tokens=batch_tokens,
                model_group_of=model_group_of,
                row_groups_of=functools.partial(
                    _model_groups, model_group_of=model_group_of, counted_models=expand_model_latest_alias
                ),
                routing_groups_of=functools.partial(
                    _model_groups, model_group_of=model_group_of, counted_models=counted_models
                ),
            ),
            *resolve_model_batch_enqueued_token_scopes(
                "model",
                None,
                limits.pools,
                row_tokens_by_model=row_tokens_by_serving_model,
                routing_model=routing_model,
                batch_tokens=batch_tokens,
                model_group_of=pool_group_of,
                row_groups_of=functools.partial(_serving_group, pool_group_of=pool_group_of),
                routing_groups_of=functools.partial(_serving_group, pool_group_of=pool_group_of),
            ),
        ),
        lifts_all=lifts_all,
        project_covers_batch=not lifts_all
        and routing_model is not None
        and project_limits_every_model(user_api_key_dict, (routing_model,), model_group_of, counted_models)
        and project_limits_every_model(user_api_key_dict, row_tokens_by_model, model_group_of),
    )


def _allocation_by_pool(
    limits: Mapping[str, int], model_group_of: Callable[[str], str], pool_group_of: Callable[[str], str]
) -> Mapping[str, int]:
    pooled: Final = tuple(
        (pool_group_of(group), limit) for group, limit in _tightest_limit_by_group(limits, model_group_of).items()
    )
    return MappingProxyType({pool: sum(limit for p, limit in pooled if p == pool) for pool, _ in pooled})


def batch_enqueued_token_pools_raised(
    requested: Mapping[str, int],
    stored: Mapping[str, int],
    pools: Mapping[str, int],
    model_group_of: Callable[[str], str],
    pool_group_of: Callable[[str], str],
) -> tuple[str, ...]:
    """The pools this request allocates more from than the owner's stored allocations do."""
    requested_by_pool: Final = _allocation_by_pool(requested, model_group_of, pool_group_of)
    stored_by_pool: Final = _allocation_by_pool(stored, model_group_of, pool_group_of)
    pools_by_group: Final = _tightest_limit_by_group(pools, pool_group_of)
    return tuple(
        sorted(
            pool
            for pool, allocation in requested_by_pool.items()
            if pool in pools_by_group and allocation > stored_by_pool.get(pool, 0)
        )
    )


def batch_enqueued_token_overcommits(
    requested: Mapping[str, int],
    stored: Mapping[str, int],
    others: Iterable[Mapping[str, int]],
    pools: Mapping[str, int],
    model_group_of: Callable[[str], str],
    pool_group_of: Callable[[str], str],
) -> tuple[BatchEnqueuedTokenOvercommit, ...]:
    """The pools whose allocations would sum past them once this request is saved.

    An owner's allocations on every model group drawing from one pool add up, and only pools the request
    adds to or raises are checked, so an allocation that is already over its pool can always be lowered or removed.
    """
    requested_by_pool: Final = _allocation_by_pool(requested, model_group_of, pool_group_of)
    pools_by_group: Final = _tightest_limit_by_group(pools, pool_group_of)
    others_by_pool: Final = tuple(_allocation_by_pool(other, model_group_of, pool_group_of) for other in others)
    raised: Final = batch_enqueued_token_pools_raised(requested, stored, pools, model_group_of, pool_group_of)
    allocated: Final = (
        (pool, requested_by_pool[pool] + sum(other.get(pool, 0) for other in others_by_pool)) for pool in raised
    )
    return tuple(
        BatchEnqueuedTokenOvercommit(group=pool, allocated=total, pool=pools_by_group[pool])
        for pool, total in allocated
        if total > pools_by_group[pool]
    )


def canonical_provider_batch_id(batch_id: str) -> str:
    from litellm.proxy.openai_files_endpoints.common_utils import (
        get_batch_id_from_unified_batch_id,
        get_original_file_id,
        is_base64_encoded_unified_file_id,  # pyright: ignore[reportPrivateUsage]  # canonical unified-id decoder has no public wrapper
    )

    decoded: Final = is_base64_encoded_unified_file_id(batch_id)
    if isinstance(decoded, str):
        if "llm_batch_id" in decoded or "generic_response_id" in decoded:
            return get_batch_id_from_unified_batch_id(decoded)
        return decoded
    return get_original_file_id(batch_id)


class _BatchResponseView(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    status: str
    object: Literal["batch"]


def batch_response_view(response: object) -> _BatchResponseView | None:
    try:
        return _BatchResponseView.model_validate(response, from_attributes=True)
    except ValidationError:
        return None


class BatchEnqueuedTokenStore:
    """Tracks enqueued batch tokens per scope, plus per-batch reservation records for refunds.

    Allowances and records live in Redis when Redis is configured, through Lua
    scripts issued one scope at a time whose keys share one hash slot (Redis
    Cluster safe: no cross-slot commands), with an over-limit or failing scope
    rolling back the scopes reserved before it; otherwise a single-process
    in-memory fallback guarded by one asyncio lock is used. Reservations
    remember which backend granted them, and in-memory grants also remember the
    granting worker, so a refund never debits allowances the grant did not
    charge.

    Each reservation on a model pool or a team allocation expires on its own
    ``BATCH_ENQUEUED_TOKEN_TTL_SECONDS`` after it was made, however many later
    batches reserve on that scope, so a crash between submission and the
    terminal-state refund can never leak those tokens forever, and refunding a
    reservation twice releases only its own tokens. A running total beside each
    scope's reservations keeps a reserve from reading every open reservation,
    and is rebuilt from them when Redis evicts it. Key, team and project
    allowances keep one counter per scope, shared with pods that predate
    per-reservation expiry, which expires that long after its latest reserve, so
    tokens a missed refund leaves there come back once the scope goes that long
    without a reservation. Reservation records expire no later than the
    reservations they would refund, so a stale record can never debit an
    allowance re-granted after its counter expired.
    """

    def __init__(
        self,
        internal_usage_cache: "InternalUsageCache",
        monotonic: Callable[[], float] = time.monotonic,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.internal_usage_cache = internal_usage_cache
        self._monotonic: Final = monotonic
        self._clock: Final = clock
        self._lock = asyncio.Lock()
        self._owner_token = uuid.uuid4().hex
        redis_cache: Final = internal_usage_cache.dual_cache.redis_cache
        self._allowance_scripts: Final = (
            None
            if redis_cache is None
            else _AllowanceScripts(
                reserve=redis_cache.async_register_script(RESERVE_ENQUEUED_TOKENS_SCRIPT),
                refund=redis_cache.async_register_script(REFUND_ENQUEUED_TOKENS_SCRIPT),
                reserve_expiring=redis_cache.async_register_script(RESERVE_EXPIRING_ENQUEUED_TOKENS_SCRIPT),
                release=redis_cache.async_register_script(RELEASE_ENQUEUED_TOKENS_SCRIPT),
            )
        )
        self._save_script: _ScriptRunner | None = (
            redis_cache.async_register_script(SAVE_RESERVATION_SCRIPT) if redis_cache is not None else None
        )
        self._pop_script: _ScriptRunner | None = (
            redis_cache.async_register_script(POP_RESERVATION_SCRIPT) if redis_cache is not None else None
        )

    @staticmethod
    def _counter_key(scope: BatchEnqueuedTokenScope) -> str:
        return f"batch_enqueued_tokens:{scope.key}:{scope.value}"

    @staticmethod
    def _reservations_key(scope: BatchEnqueuedTokenScope) -> str:
        return f"batch_enqueued_reservations:{{{scope.key}:{scope.value}}}"

    @staticmethod
    def _reserved_tokens_key(scope: BatchEnqueuedTokenScope) -> str:
        return f"batch_enqueued_reserved_tokens:{{{scope.key}:{scope.value}}}"

    @staticmethod
    def _record_key(batch_id: str) -> str:
        return f"batch_enqueued_token_reservation:{batch_id}"

    @with_service_target(RATE_LIMITS_TARGET)
    async def reserve(
        self,
        tokens: int,
        scopes: tuple[BatchEnqueuedTokenScope, ...],
        litellm_parent_otel_span: "Span | None" = None,
    ) -> BatchEnqueuedTokenOutcome:
        if tokens <= 0 or not scopes:
            return BatchEnqueuedTokenReservation(tokens=max(tokens, 0), scopes=scopes)
        pending: Final = BatchEnqueuedTokenReservation(
            tokens=tokens, scopes=scopes, reservation_id=uuid.uuid4().hex, reserved_at_monotonic=self._monotonic()
        )
        scripts: Final = self._allowance_scripts
        if scripts is not None:
            try:
                return await self._reserve_via_redis(scripts, pending)
            except Exception as e:  # noqa: BLE001  # any Redis failure must fall back to the in-memory counters
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    "Redis enqueued-token reserve failed, falling back to in-memory",
                    e,
                )
        return await self._reserve_in_memory(pending, span=litellm_parent_otel_span)

    async def _reserve_via_redis(
        self, scripts: _AllowanceScripts, pending: BatchEnqueuedTokenReservation
    ) -> BatchEnqueuedTokenOutcome:
        now: Final = self._clock()
        for index, scope in enumerate(pending.scopes):
            result = await self._run_reserve_script(scripts, pending, scope=scope, index=index, now=now)
            if result[0] != 1:
                await self._rollback_partial_reserve(scripts, pending, reserved=pending.scopes[:index])
                return BatchEnqueuedTokenOverLimit(scope=scope, enqueued=result[1])
        return pending

    async def _run_reserve_script(
        self,
        scripts: _AllowanceScripts,
        pending: BatchEnqueuedTokenReservation,
        scope: BatchEnqueuedTokenScope,
        index: int,
        now: float,
    ) -> tuple[int, int]:
        charge: Final = scope.charge(pending.tokens)
        try:
            raw_result: Final = await (
                scripts.reserve_expiring(
                    (self._reservations_key(scope), self._reserved_tokens_key(scope)),
                    (
                        charge,
                        BATCH_ENQUEUED_TOKEN_TTL_SECONDS,
                        scope.limit,
                        now,
                        _reservation_member(scope, pending.tokens, pending.reservation_id),
                    ),
                )
                if _expires_one_by_one(scope)
                else scripts.reserve(
                    (self._counter_key(scope),), (charge, BATCH_ENQUEUED_TOKEN_TTL_SECONDS, scope.limit)
                )
            )
            return _RESERVE_RESULT_ADAPTER.validate_python(raw_result)
        except Exception:
            await self._rollback_partial_reserve(scripts, pending, reserved=pending.scopes[:index])
            raise

    async def _rollback_partial_reserve(
        self,
        scripts: _AllowanceScripts,
        pending: BatchEnqueuedTokenReservation,
        reserved: tuple[BatchEnqueuedTokenScope, ...],
    ) -> None:
        try:
            await self._refund_via_redis(scripts, pending, scopes=reserved)
        except Exception as e:  # noqa: BLE001  # best-effort rollback: the leak is TTL-bounded and only tightens the allowance
            verbose_proxy_logger.warning(
                "Rollback of partially reserved enqueued tokens failed; leaked increments expire with the TTL: %s",
                str(e),
            )

    async def _refund_via_redis(
        self,
        scripts: _AllowanceScripts,
        reservation: BatchEnqueuedTokenReservation,
        scopes: tuple[BatchEnqueuedTokenScope, ...],
    ) -> None:
        for scope in scopes:
            await (
                scripts.release(
                    (self._reservations_key(scope), self._reserved_tokens_key(scope)),
                    (_reservation_member(scope, reservation.tokens, reservation.reservation_id),),
                )
                if _expires_one_by_one(scope)
                else scripts.refund((self._counter_key(scope),), (scope.charge(reservation.tokens),))
            )

    async def _reserve_in_memory(
        self, pending: BatchEnqueuedTokenReservation, span: "Span | None"
    ) -> BatchEnqueuedTokenOutcome:
        now: Final = self._clock()
        async with self._lock:
            currents: Final = tuple([await self._local_enqueued(scope, now, span) for scope in pending.scopes])
            for scope, current in zip(pending.scopes, currents):
                if current + scope.charge(pending.tokens) > scope.limit:
                    return BatchEnqueuedTokenOverLimit(scope=scope, enqueued=current)
            for scope, current in zip(pending.scopes, currents):
                await self._charge_local(scope, pending, current=current, now=now, span=span)
        return replace(pending, backend="memory", owner=self._owner_token)

    @with_service_target(RATE_LIMITS_TARGET)
    async def refund(
        self,
        reservation: BatchEnqueuedTokenReservation,
        litellm_parent_otel_span: "Span | None" = None,
    ) -> None:
        if reservation.tokens <= 0 or not reservation.scopes:
            return
        if reservation.backend == "redis":
            await self._refund_redis_reservation(reservation)
            return
        if reservation.owner != self._owner_token:
            verbose_proxy_logger.warning(
                "Skipping enqueued-token refund granted in another worker's memory; its counters expire with the TTL"
            )
            return
        now: Final = self._clock()
        async with self._lock:
            for scope in reservation.scopes:
                await self._release_local(scope, reservation, now=now, span=litellm_parent_otel_span)

    async def _refund_redis_reservation(self, reservation: BatchEnqueuedTokenReservation) -> None:
        scripts: Final = self._allowance_scripts
        if scripts is None:
            verbose_proxy_logger.warning(
                "No Redis client for a Redis-granted enqueued-token refund; leaked increments expire with the TTL"
            )
            return
        try:
            await self._refund_via_redis(scripts, reservation, scopes=reservation.scopes)
        except Exception as e:  # noqa: BLE001  # best-effort refund: the leak is TTL-bounded and only tightens the allowance
            verbose_proxy_logger.warning(
                "Redis enqueued-token refund failed; leaked increments expire with the TTL: %s", str(e)
            )

    @with_service_target(RATE_LIMITS_TARGET)
    async def save_reservation(
        self,
        batch_id: str,
        reservation: BatchEnqueuedTokenReservation,
        litellm_parent_otel_span: "Span | None" = None,
    ) -> None:
        serialized: Final = _RESERVATION_ADAPTER.dump_json(_StoredReservation.of(reservation)).decode("utf-8")
        elapsed: Final = self._monotonic() - reservation.reserved_at_monotonic
        ttl: Final = max(1, BATCH_ENQUEUED_TOKEN_TTL_SECONDS - math.ceil(elapsed))
        if self._save_script is not None:
            try:
                await self._save_script(
                    (self._record_key(batch_id),),
                    (serialized, ttl),
                )
            except Exception as e:  # noqa: BLE001  # any Redis failure must fall back to the in-memory record
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    "Redis enqueued-token reservation save failed, falling back to in-memory",
                    e,
                )
            else:
                return
        await self.internal_usage_cache.async_set_cache(
            key=self._record_key(batch_id),
            value=serialized,
            ttl=ttl,
            litellm_parent_otel_span=litellm_parent_otel_span,
            local_only=True,
        )

    @with_service_target(RATE_LIMITS_TARGET)
    async def pop_reservation(
        self,
        batch_id: str,
        litellm_parent_otel_span: "Span | None" = None,
    ) -> BatchEnqueuedTokenReservation | None:
        redis_raw: Final = await self._pop_redis_record(batch_id)
        if redis_raw is not None and not redis_raw:
            # The Redis pop tombstones popped records in place, so a hit on the empty
            # tombstone means the batch was already refunded elsewhere; a local copy
            # left behind by a save that raised after landing must not refund again.
            await self._pop_local_record(batch_id, litellm_parent_otel_span)
            return None
        raw: Final = (
            redis_raw if redis_raw is not None else await self._pop_local_record(batch_id, litellm_parent_otel_span)
        )
        if raw is None:
            return None
        try:
            if isinstance(raw, (str, bytes)):
                return _RESERVATION_ADAPTER.validate_json(raw).restored()
            return _RESERVATION_ADAPTER.validate_python(raw).restored()
        except ValidationError:
            verbose_proxy_logger.warning("Discarding malformed enqueued-token reservation record for %s", batch_id)
            return None

    async def _pop_redis_record(self, batch_id: str) -> str | bytes | None:
        pop_script: Final = self._pop_script
        if pop_script is None:
            return None
        try:
            return _POPPED_VALUE_ADAPTER.validate_python(
                await pop_script((self._record_key(batch_id),), (BATCH_ENQUEUED_TOKEN_TTL_SECONDS,))
            )
        except Exception as e:  # noqa: BLE001  # any Redis failure must fall back to the in-memory record
            log_redis_failure(
                verbose_proxy_logger,
                logging.WARNING,
                "Redis enqueued-token reservation pop failed, falling back to in-memory",
                e,
            )
            return None

    async def _pop_local_record(self, batch_id: str, span: "Span | None") -> object:
        async with self._lock:
            stored: Final = _LOCAL_RECORD_ADAPTER.validate_python(
                await self.internal_usage_cache.async_get_cache(
                    key=self._record_key(batch_id),
                    litellm_parent_otel_span=span,
                    local_only=True,
                )
            )
            if stored is None:
                return None
            self.internal_usage_cache.dual_cache.in_memory_cache.delete_cache(key=self._record_key(batch_id))
        return stored

    async def _local_enqueued(self, scope: BatchEnqueuedTokenScope, now: float, span: "Span | None") -> int:
        if _expires_one_by_one(scope):
            return sum(_member_charge(member) for member, _ in await self._live_local_reservations(scope, now, span))
        return await self._get_local_counter(scope, span)

    async def _charge_local(
        self,
        scope: BatchEnqueuedTokenScope,
        reservation: BatchEnqueuedTokenReservation,
        current: int,
        now: float,
        span: "Span | None",
    ) -> None:
        if not _expires_one_by_one(scope):
            await self._set_local_counter(scope, current + scope.charge(reservation.tokens), span)
            return
        member: Final = _reservation_member(scope, reservation.tokens, reservation.reservation_id)
        await self.internal_usage_cache.async_set_cache(
            key=self._reservations_key(scope),
            value=(
                *await self._live_local_reservations(scope, now, span),
                (member, now + BATCH_ENQUEUED_TOKEN_TTL_SECONDS),
            ),
            ttl=BATCH_ENQUEUED_TOKEN_TTL_SECONDS,
            litellm_parent_otel_span=span,
            local_only=True,
            replace_ttl=True,
        )

    async def _release_local(
        self,
        scope: BatchEnqueuedTokenScope,
        reservation: BatchEnqueuedTokenReservation,
        now: float,
        span: "Span | None",
    ) -> None:
        if _expires_one_by_one(scope):
            member: Final = _reservation_member(scope, reservation.tokens, reservation.reservation_id)
            live: Final = await self._live_local_reservations(scope, now, span)
            await self._store_local_reservations(scope, tuple(entry for entry in live if entry[0] != member), span)
            return
        remaining: Final = await self._get_local_counter(scope, span) - scope.charge(reservation.tokens)
        if remaining <= 0:
            self.internal_usage_cache.dual_cache.in_memory_cache.delete_cache(key=self._counter_key(scope))
            return
        await self._set_local_counter(scope, remaining, span)

    async def _live_local_reservations(
        self, scope: BatchEnqueuedTokenScope, now: float, span: "Span | None"
    ) -> tuple[tuple[str, float], ...]:
        stored: Final = _LOCAL_RESERVATIONS_ADAPTER.validate_python(
            await self.internal_usage_cache.async_get_cache(
                key=self._reservations_key(scope),
                litellm_parent_otel_span=span,
                local_only=True,
            )
        )
        return tuple(entry for entry in stored or () if entry[1] > now)

    async def _store_local_reservations(
        self, scope: BatchEnqueuedTokenScope, entries: tuple[tuple[str, float], ...], span: "Span | None"
    ) -> None:
        if not entries:
            self.internal_usage_cache.dual_cache.in_memory_cache.delete_cache(key=self._reservations_key(scope))
            return
        await self.internal_usage_cache.async_set_cache(
            key=self._reservations_key(scope),
            value=entries,
            ttl=BATCH_ENQUEUED_TOKEN_TTL_SECONDS,
            litellm_parent_otel_span=span,
            local_only=True,
        )

    async def _get_local_counter(self, scope: BatchEnqueuedTokenScope, span: "Span | None") -> int:
        return (
            _STORED_COUNTER_ADAPTER.validate_python(
                await self.internal_usage_cache.async_get_cache(
                    key=self._counter_key(scope),
                    litellm_parent_otel_span=span,
                    local_only=True,
                )
            )
            or 0
        )

    async def _set_local_counter(self, scope: BatchEnqueuedTokenScope, value: int, span: "Span | None") -> None:
        await self.internal_usage_cache.async_set_cache(
            key=self._counter_key(scope),
            value=value,
            ttl=BATCH_ENQUEUED_TOKEN_TTL_SECONDS,
            litellm_parent_otel_span=span,
            local_only=True,
        )
