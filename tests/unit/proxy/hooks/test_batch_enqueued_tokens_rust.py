"""
LIT-5273: enqueued-token accounting for batch submissions.

Covers the ``BatchEnqueuedTokenStore`` (reserve / refund / reservation
records), the metadata-driven scope resolution, and the batch-id and
response-shape helpers the v3 limiter's post-call hooks rely on.
"""

import uuid
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Final

import pytest

from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_counted_models
from litellm.proxy.hooks.batch_enqueued_tokens import (
    BatchEnqueuedTokenOverLimit,
    BatchEnqueuedTokenReservation,
    BatchEnqueuedTokenScope,
    BatchEnqueuedTokenStore,
)
from litellm.proxy.utils import InternalUsageCache
from tests._support.rust_parallel_request_limiter import PROXY_MaxParallelRequestsHandler_v3


@pytest.fixture
def memory_store() -> BatchEnqueuedTokenStore:
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache(default_in_memory_ttl=60))
    )
    return limiter.batch_enqueued_token_store


def _scope(limit: int, key: str = "api_key") -> BatchEnqueuedTokenScope:
    return BatchEnqueuedTokenScope(key=key, value=f"{key}-{uuid.uuid4().hex}", limit=limit)


@pytest.mark.asyncio
async def test_reserve_rejects_once_allowance_is_exhausted(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    scope = _scope(limit=100)
    first = await store.reserve(tokens=80, scopes=(scope,))
    assert isinstance(first, BatchEnqueuedTokenReservation)
    second = await store.reserve(tokens=30, scopes=(scope,))
    assert second == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=80)
    third = await store.reserve(tokens=20, scopes=(scope,))
    assert isinstance(third, BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_reserve_is_all_or_nothing_across_scopes(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    key_scope = _scope(limit=100, key="api_key")
    team_scope = _scope(limit=50, key="team")
    over = await store.reserve(tokens=60, scopes=(key_scope, team_scope))
    assert over == BatchEnqueuedTokenOverLimit(scope=team_scope, enqueued=0)
    exact_fit = await store.reserve(tokens=50, scopes=(key_scope, team_scope))
    assert isinstance(exact_fit, BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_refund_restores_allowance_and_never_goes_negative(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    scope = _scope(limit=100)
    reservation = await store.reserve(tokens=30, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    await store.refund(reservation)
    await store.refund(reservation)
    refill = await store.reserve(tokens=100, scopes=(scope,))
    assert isinstance(refill, BatchEnqueuedTokenReservation)
    assert isinstance(await store.reserve(tokens=1, scopes=(scope,)), BatchEnqueuedTokenOverLimit)


@pytest.mark.asyncio
async def test_reservation_record_roundtrip_pops_exactly_once(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    scope = _scope(limit=100)
    reservation = await store.reserve(tokens=40, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    await store.save_reservation("batch_abc", reservation)
    assert await store.pop_reservation("batch_abc") == reservation
    assert await store.pop_reservation("batch_abc") is None
    assert await store.pop_reservation("batch_never_saved") is None


@pytest.mark.asyncio
async def test_zero_token_reserve_charges_nothing(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    scope = _scope(limit=100)
    empty = await store.reserve(tokens=0, scopes=(scope,))
    assert empty == BatchEnqueuedTokenReservation(tokens=0, scopes=(scope,))
    full = await store.reserve(tokens=100, scopes=(scope,))
    assert isinstance(full, BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_in_memory_project_model_scope_is_charged_and_refunded_its_own_tokens(
    memory_store: BatchEnqueuedTokenStore,
):
    store: Final = memory_store
    key_scope: Final = _scope(limit=1000, key="api_key")
    model_scope: Final = BatchEnqueuedTokenScope(
        key="project_model", value=f"project-{uuid.uuid4().hex}:gpt-5.5", limit=40, tokens=30
    )
    reservation: Final = await store.reserve(tokens=100, scopes=(key_scope, model_scope))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    blocked: Final = BatchEnqueuedTokenScope(key="project_model", value=model_scope.value, limit=40, tokens=20)
    assert await store.reserve(tokens=1, scopes=(blocked,)) == BatchEnqueuedTokenOverLimit(scope=blocked, enqueued=30)

    await store.refund(reservation)
    full: Final = BatchEnqueuedTokenScope(key="project_model", value=model_scope.value, limit=40, tokens=40)
    assert isinstance(await store.reserve(tokens=1, scopes=(full,)), BatchEnqueuedTokenReservation)
    assert isinstance(await store.reserve(tokens=900, scopes=(key_scope,)), BatchEnqueuedTokenReservation)
    assert isinstance(await store.reserve(tokens=101, scopes=(key_scope,)), BatchEnqueuedTokenOverLimit)


@pytest.mark.asyncio
async def test_in_memory_project_model_scope_is_charged_its_own_tokens_and_refunded_after_a_round_trip(
    memory_store: BatchEnqueuedTokenStore,
):
    store: Final = memory_store
    key_scope: Final = _scope(limit=1000, key="api_key")
    model_scope: Final = BatchEnqueuedTokenScope(
        key="project_model", value=f"project-{uuid.uuid4().hex}:gpt-5.5", limit=40, tokens=30
    )
    reservation: Final = await store.reserve(tokens=100, scopes=(model_scope, key_scope))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)

    await store.save_reservation("batch_project_model", reservation)
    popped: Final = await store.pop_reservation("batch_project_model")
    assert popped == BatchEnqueuedTokenReservation(
        tokens=100,
        scopes=(key_scope, model_scope),
        backend="memory",
        owner=reservation.owner,
        reservation_id=reservation.reservation_id,
    )
    await store.refund(popped)
    assert isinstance(await store.reserve(tokens=1000, scopes=(key_scope,)), BatchEnqueuedTokenReservation)
    full: Final = BatchEnqueuedTokenScope(key="project_model", value=model_scope.value, limit=40, tokens=40)
    assert isinstance(await store.reserve(tokens=1, scopes=(full,)), BatchEnqueuedTokenReservation)


class _SingleKeyRedisFake:
    """Emulates the Redis script path one single-key call at a time, recording every call."""

    def __init__(
        self,
        fail_reserve_keys: frozenset[str] = frozenset(),
        fail_refund_keys: frozenset[str] = frozenset(),
        fail_save_keys: frozenset[str] = frozenset(),
        raise_after_landing_save_keys: frozenset[str] = frozenset(),
    ) -> None:
        self.script_calls: tuple[tuple[str, tuple[str, ...]], ...] = ()
        self.save_ttls: tuple[int, ...] = ()
        self.counters: Mapping[str, int] = MappingProxyType({})
        self.records: Mapping[str, str] = MappingProxyType({})
        self.fail_reserve_keys = fail_reserve_keys
        self.fail_refund_keys = fail_refund_keys
        self.fail_save_keys = fail_save_keys
        self.raise_after_landing_save_keys = raise_after_landing_save_keys

    def async_register_script(self, script: str):
        kind: Final = (
            "reserve"
            if "INCRBY" in script
            else "refund"
            if "DECRBY" in script
            else "pop"
            if "GET" in script
            else "save"
        )

        async def run(keys: Sequence[str], args: Sequence[str | bytes | int | float]) -> object:
            self.script_calls = (*self.script_calls, (kind, tuple(keys)))
            return self._run(kind, tuple(keys), tuple(args))

        return run

    def _run(self, kind: str, keys: tuple[str, ...], args: tuple[str | bytes | int | float, ...]) -> object:
        if kind == "reserve":
            if keys[0] in self.fail_reserve_keys:
                raise ConnectionError(f"simulated redis failure for {keys[0]}")
            amount, limit = int(args[0]), int(args[2])
            current: Final = self.counters.get(keys[0], 0)
            if current + amount > limit:
                return (0, current)
            self.counters = MappingProxyType({**self.counters, keys[0]: current + amount})
            return (1, current + amount)
        if kind == "refund":
            if keys[0] in self.fail_refund_keys:
                raise ConnectionError(f"simulated redis failure for {keys[0]}")
            remaining: Final = self.counters.get(keys[0], 0) - int(args[0])
            self.counters = MappingProxyType(
                {key: value for key, value in self.counters.items() if key != keys[0]}
                if remaining <= 0
                else {**self.counters, keys[0]: remaining}
            )
            return 1
        if kind == "save":
            if keys[0] in self.fail_save_keys:
                raise ConnectionError(f"simulated redis failure for {keys[0]}")
            self.records = MappingProxyType({**self.records, keys[0]: str(args[0])})
            self.save_ttls = (*self.save_ttls, int(args[1]))
            if keys[0] in self.raise_after_landing_save_keys:
                raise TimeoutError(f"simulated redis timeout after landing for {keys[0]}")
            return 1
        if kind == "pop":
            popped: Final = self.records.get(keys[0])
            if popped:
                self.records = MappingProxyType({**self.records, keys[0]: ""})
            return popped
        raise AssertionError(f"unexpected {kind} script call for keys {keys}")


@pytest.mark.asyncio
async def test_memory_refund_skips_reservations_granted_by_another_worker(memory_store: BatchEnqueuedTokenStore):
    store = memory_store
    scope = _scope(limit=100)
    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    assert reservation.backend == "memory"
    assert reservation.owner

    foreign: Final = BatchEnqueuedTokenReservation(
        tokens=60, scopes=reservation.scopes, backend="memory", owner="another-worker"
    )
    await store.refund(foreign)
    assert await store.reserve(tokens=50, scopes=(scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=60)

    await store.refund(reservation)
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenReservation)


class _OpenBreakerRedis:
    def async_register_script(self, script: str):
        async def refused(keys: Sequence[str], args: Sequence[str | bytes | int | float]) -> object:
            raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")

        return refused


def _counted_batch(
    monkeypatch: pytest.MonkeyPatch,
    row_model: str = "gpt-4o",
    total_tokens: int = 600,
    serving_model: str | None = None,
) -> None:
    from litellm.proxy.hooks.batch_rate_limiter import BatchFileUsage, PROXY_BatchRateLimiter

    row_models: Final = (row_model,) if serving_model is None else (serving_model, row_model)

    async def counted(*_: object, **__: object) -> BatchFileUsage:
        return BatchFileUsage(
            total_tokens=total_tokens,
            request_count=6,
            output_tokens=100,
            per_model_usage={row_models: {"total_tokens": total_tokens, "output_tokens": 100}},
        )

    monkeypatch.setattr(PROXY_BatchRateLimiter, "count_input_file_usage", counted)


def _project_batch_auth(cap: int, **limits: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=f"project-batch-{uuid.uuid4().hex}",
        project_id=f"project-{uuid.uuid4().hex}",
        project_metadata={"model_batch_enqueued_token_limit": {"gpt-4o": cap}},
        **limits,  # pyright: ignore[reportArgumentType]  # pydantic fields by keyword
    )


async def _submit_batch(
    handler: PROXY_MaxParallelRequestsHandler_v3, auth: UserAPIKeyAuth, model: str = "gpt-4o"
) -> object:
    return await handler.async_pre_call_hook(
        auth,
        DualCache(),
        {"model": model, "input_file_id": "file-abc", "endpoint": "/v1/chat/completions"},
        "acreate_batch",
    )


async def _enqueued_on(handler: PROXY_MaxParallelRequestsHandler_v3, probe: BatchEnqueuedTokenScope) -> int:
    outcome: Final = await handler.batch_enqueued_token_store.reserve(tokens=10**15, scopes=(probe,))
    assert isinstance(outcome, BatchEnqueuedTokenOverLimit)
    return outcome.enqueued


async def _project_enqueued(handler: PROXY_MaxParallelRequestsHandler_v3, auth: UserAPIKeyAuth) -> int:
    return await _enqueued_on(
        handler, BatchEnqueuedTokenScope(key="project_model", value=f"{auth.project_id}:gpt-4o", limit=1)
    )


async def _pool_enqueued(handler: PROXY_MaxParallelRequestsHandler_v3) -> int:
    return await _enqueued_on(handler, BatchEnqueuedTokenScope(key="model", value="gpt-4o", limit=1))


def _native_handler() -> PROXY_MaxParallelRequestsHandler_v3:
    return PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache(default_in_memory_ttl=60))
    )


def _no_wildcard_route(_: str) -> None:
    return None


def _pooled_native_handler(
    pools: Mapping[str, int], wildcard_route: Callable[[str], str | None] = _no_wildcard_route
) -> PROXY_MaxParallelRequestsHandler_v3:
    from litellm.proxy.hooks.batch_rate_limiter import PROXY_BatchRateLimiter

    handler: Final = _native_handler()
    handler.batch_limiter = PROXY_BatchRateLimiter(
        internal_usage_cache=handler.internal_usage_cache,
        parallel_request_limiter=handler,
        time_provider=handler.time_provider,
        model_batch_enqueued_token_pools=lambda: pools,
        wildcard_route=wildcard_route,
    )
    return handler


def _team_batch_auth(team_id: str, model_limits: Mapping[str, int] | None = None, **limits: int) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=f"team-batch-{uuid.uuid4().hex}",
        team_id=team_id,
        team_metadata=None if model_limits is None else {"model_batch_enqueued_token_limit": model_limits},
        **limits,
    )


@pytest.mark.asyncio
async def test_a_project_cap_on_the_routing_model_refuses_the_batch_that_would_exceed_it(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    _counted_batch(monkeypatch)
    handler: Final = _native_handler()
    auth: Final = _project_batch_auth(1000)

    await _submit_batch(handler, auth)
    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, auth)

    assert exc.value.status_code == 429
    assert f"project_model: {auth.project_id}:gpt-4o" in str(exc.value.detail)
    assert "Batch requires 600 tokens but only 400 enqueued tokens remaining out of 1000" in str(exc.value.detail)
    assert await _project_enqueued(handler, auth) == 600


@pytest.mark.asyncio
async def test_a_project_cap_covering_every_model_lifts_the_per_minute_limits(monkeypatch: pytest.MonkeyPatch):
    _counted_batch(monkeypatch)
    handler: Final = _native_handler()
    auth: Final = _project_batch_auth(10_000, rpm_limit=1, tpm_limit=10)

    await _submit_batch(handler, auth)
    await _submit_batch(handler, auth)

    assert await _project_enqueued(handler, auth) == 1200


@pytest.mark.asyncio
async def test_a_row_model_outside_the_project_cap_keeps_the_per_minute_limits_and_refunds_the_reservation(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    _counted_batch(monkeypatch, row_model="gpt-4o-mini")
    handler: Final = _native_handler()
    auth: Final = _project_batch_auth(10_000, rpm_limit=1)

    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, auth)

    assert exc.value.status_code == 429
    assert await _project_enqueued(handler, auth) == 0


@pytest.mark.asyncio
async def test_a_project_cap_keeps_the_daily_token_cap_and_refunds_the_reservation_it_rejects(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    _counted_batch(monkeypatch)
    handler: Final = _native_handler()
    auth: Final = _project_batch_auth(10_000, tpd_limit=1000)

    await _submit_batch(handler, auth)
    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, auth)

    assert exc.value.status_code == 429
    assert await _project_enqueued(handler, auth) == 600


@pytest.mark.asyncio
async def test_teams_share_a_models_pool_so_a_second_teams_batch_waits_for_the_first_to_be_refunded(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    from tests._support.rust_parallel_request_limiter import get_request_stash

    _counted_batch(monkeypatch)
    handler: Final = _pooled_native_handler(MappingProxyType({"gpt-4o": 1000}))

    await _submit_batch(handler, _team_batch_auth("team-a"))
    stash: Final = get_request_stash()
    assert stash is not None and stash.batch_enqueued_reservation is not None
    first: Final = stash.batch_enqueued_reservation
    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, _team_batch_auth("team-b"))

    assert exc.value.status_code == 429
    assert "Batch enqueued token limit exceeded for model: gpt-4o." in str(exc.value.detail)
    assert "Batch requires 600 tokens but only 400 enqueued tokens remaining out of 1000" in str(exc.value.detail)
    await handler.batch_enqueued_token_store.refund(first)
    await _submit_batch(handler, _team_batch_auth("team-b"))
    assert await _pool_enqueued(handler) == 600


@pytest.mark.asyncio
async def test_models_only_a_wildcard_route_serves_share_that_routes_pool(monkeypatch: pytest.MonkeyPatch):
    from starlette.exceptions import HTTPException

    from litellm import Router
    from litellm.proxy.hooks.batch_rate_limiter import wildcard_route_of

    router: Final = Router(
        model_list=[{"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "sk-wildcard"}}]
    )
    _counted_batch(monkeypatch, row_model="openai/gpt-5.5")
    handler: Final = _pooled_native_handler(
        MappingProxyType({"openai/*": 1000}), wildcard_route=partial(wildcard_route_of, router)
    )

    await _submit_batch(handler, _team_batch_auth("team-a"), model="openai/gpt-5.5")
    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, _team_batch_auth("team-b"), model="openai/gpt-5.4-nano")

    assert exc.value.status_code == 429
    assert "Batch requires 600 tokens but only 400 enqueued tokens remaining out of 1000" in str(exc.value.detail)
    assert await _enqueued_on(handler, BatchEnqueuedTokenScope(key="model", value="openai/*", limit=1)) == 600


@pytest.mark.asyncio
async def test_rows_a_model_routed_upload_rewrote_draw_only_from_the_pool_of_the_model_serving_them(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm import Router
    from litellm.proxy.hooks.batch_rate_limiter import wildcard_route_of

    router: Final = Router(
        model_list=[
            {"model_name": "batch-gpt", "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-alias"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "sk-wildcard"}},
        ]
    )
    _counted_batch(monkeypatch, row_model="gpt-5.4-mini", serving_model="batch-gpt")
    handler: Final = _pooled_native_handler(
        MappingProxyType({"batch-gpt": 1000, "openai/*": 1000}), wildcard_route=partial(wildcard_route_of, router)
    )

    await _submit_batch(handler, _team_batch_auth("team-a"), model="batch-gpt")

    assert await _enqueued_on(handler, BatchEnqueuedTokenScope(key="model", value="batch-gpt", limit=1)) == 600
    assert await _enqueued_on(handler, BatchEnqueuedTokenScope(key="model", value="openai/*", limit=1)) == 0


@pytest.mark.asyncio
async def test_a_pool_only_batch_still_hits_the_per_minute_counters_and_its_pool_reservation_is_refunded(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    _counted_batch(monkeypatch)
    handler: Final = _pooled_native_handler(MappingProxyType({"gpt-4o": 10_000}))

    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, _team_batch_auth("team-a", rpm_limit=1, tpm_limit=10))

    assert exc.value.status_code == 429
    assert "Batch enqueued token limit" not in str(exc.value.detail)
    assert await _pool_enqueued(handler) == 0


@pytest.mark.asyncio
async def test_pooled_team_allocations_on_every_model_the_batch_runs_keep_the_per_minute_limits_and_refund_the_reservation(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.exceptions import HTTPException

    _counted_batch(monkeypatch)
    handler: Final = _pooled_native_handler(MappingProxyType({"gpt-4o": 10_000}))
    auth: Final = _team_batch_auth("team-a", {"gpt-4o": 10_000}, rpm_limit=1, tpm_limit=10, tpd_limit=10)

    with pytest.raises(HTTPException) as exc:
        await _submit_batch(handler, auth)

    assert exc.value.status_code == 429
    assert "Batch enqueued token limit" not in str(exc.value.detail)
    assert await _pool_enqueued(handler) == 0


@pytest.mark.asyncio
async def test_a_team_wide_enqueued_token_limit_lifts_the_per_minute_and_daily_counters(
    monkeypatch: pytest.MonkeyPatch,
):
    _counted_batch(monkeypatch)
    handler: Final = _pooled_native_handler(MappingProxyType({"gpt-4o": 10_000}))
    auth: Final = UserAPIKeyAuth(
        api_key=f"team-batch-{uuid.uuid4().hex}",
        team_id="team-a",
        team_metadata={"batch_enqueued_token_limit": 10_000, "model_batch_enqueued_token_limit": {"gpt-4o": 10_000}},
        rpm_limit=1,
        tpm_limit=10,
        tpd_limit=10,
    )

    await _submit_batch(handler, auth)
    await _submit_batch(handler, auth)

    assert await _pool_enqueued(handler) == 1200


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", ("rewritten on upload", "as written"))
@pytest.mark.parametrize("mapping", ("router model_group_alias", "the caller's team model", "nothing"))
async def test_a_batch_for_a_latest_name_draws_on_its_cost_map_models_project_cap_unless_a_mapping_serves_its_rows(
    monkeypatch: pytest.MonkeyPatch, mapping: str, rows: str
):
    from litellm.proxy.hooks.batch_rate_limiter import PROXY_BatchRateLimiter
    from litellm.router import Router

    alias, target = next(iter(get_model_latest_aliases()["openai"].items()))
    elsewhere: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-sonnet-latest']}"
    other_model: Final = {"model_name": "ours", "litellm_params": {"model": elsewhere, "api_key": "k"}}
    team_model: Final = {
        **other_model,
        "model_name": "ours_team-1",
        "model_info": {"team_id": "team-1", "team_public_model_name": alias},
    }
    router: Final = Router(
        model_list=[other_model, team_model] if mapping == "the caller's team model" else [other_model],
        model_group_alias={alias: "ours"} if mapping == "router model_group_alias" else {},
    )
    if rows == "as written":
        _counted_batch(monkeypatch, row_model=alias)
    else:
        _counted_batch(monkeypatch, row_model=elsewhere.split("/", 1)[1], serving_model=alias)
    handler: Final = _native_handler()
    handler.batch_limiter = PROXY_BatchRateLimiter(
        internal_usage_cache=handler.internal_usage_cache,
        parallel_request_limiter=handler,
        time_provider=handler.time_provider,
        latest_alias_counted_models=lambda model, team_id: latest_alias_counted_models(model, router, team_id),
    )
    auth: Final = UserAPIKeyAuth(
        api_key=f"project-batch-{uuid.uuid4().hex}",
        team_id="team-1",
        project_id=f"project-{uuid.uuid4().hex}",
        project_metadata={"model_batch_enqueued_token_limit": {target: 10_000}},
    )

    await _submit_batch(handler, auth, alias)

    on_target: Final = BatchEnqueuedTokenScope(key="project_model", value=f"{auth.project_id}:{target}", limit=1)
    assert await _enqueued_on(handler, on_target) == (600 if mapping == "nothing" or rows == "as written" else 0)
