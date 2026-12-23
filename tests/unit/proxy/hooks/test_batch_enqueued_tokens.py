"""
LIT-5273: enqueued-token accounting for batch submissions.

Covers the ``BatchEnqueuedTokenStore`` (reserve / refund / reservation
records), the metadata-driven scope resolution, and the batch-id and
response-shape helpers the v3 limiter's post-call hooks rely on.
"""

import base64
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal, TypeAlias

import pytest
from pydantic import TypeAdapter

from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import BATCH_ENQUEUED_TOKEN_TTL_SECONDS
from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_counted_models
from litellm.proxy.hooks.batch_enqueued_tokens import (
    NO_BATCH_ENQUEUED_TOKEN_POOLS,
    BatchEnqueuedTokenLimits,
    BatchEnqueuedTokenOvercommit,
    BatchEnqueuedTokenOverLimit,
    BatchEnqueuedTokenReservation,
    BatchEnqueuedTokenScope,
    BatchEnqueuedTokenStore,
    batch_enqueued_token_limits_apply,
    batch_enqueued_token_overcommits,
    batch_response_view,
    canonical_provider_batch_id,
    model_batch_enqueued_token_pools,
    plan_batch_enqueued_tokens,
    project_limits_every_model,
    resolve_batch_enqueued_token_scopes,
    resolve_project_model_batch_enqueued_token_scopes,
)
from litellm.proxy.utils import InternalUsageCache
from litellm.router import Router


_NO_KEY_TEAM_OR_POOL_LIMITS: Final = BatchEnqueuedTokenLimits((), NO_BATCH_ENQUEUED_TOKEN_POOLS)


def _in_memory_store() -> BatchEnqueuedTokenStore:
    return BatchEnqueuedTokenStore(internal_usage_cache=InternalUsageCache(DualCache(default_in_memory_ttl=60)))


def _scope(limit: int, key: str = "api_key") -> BatchEnqueuedTokenScope:
    return BatchEnqueuedTokenScope(key=key, value=f"{key}-{uuid.uuid4().hex}", limit=limit)


def test_scope_resolution_reads_key_and_team_metadata():
    user = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"batch_enqueued_token_limit": 100},
        team_id="team-1",
        team_metadata={"batch_enqueued_token_limit": "150"},
    )
    scopes = resolve_batch_enqueued_token_scopes(user)
    assert scopes == (
        BatchEnqueuedTokenScope(key="api_key", value="hashed-key", limit=100),
        BatchEnqueuedTokenScope(key="team", value="team-1", limit=150),
    )


def test_scope_resolution_returns_empty_without_opt_in():
    assert resolve_batch_enqueued_token_scopes(UserAPIKeyAuth(api_key="k")) == ()
    assert resolve_batch_enqueued_token_scopes(UserAPIKeyAuth(api_key="k", metadata={}, team_metadata=None)) == ()


@pytest.mark.parametrize("bad_value", ["not-a-number", 0, -5, None, [1000]])
def test_scope_resolution_ignores_invalid_limits(bad_value):
    user = UserAPIKeyAuth(api_key="k", metadata={"batch_enqueued_token_limit": bad_value})
    assert resolve_batch_enqueued_token_scopes(user) == ()


def test_scope_resolution_skips_team_scope_without_team_id():
    user = UserAPIKeyAuth(api_key="k", team_metadata={"batch_enqueued_token_limit": 100})
    assert resolve_batch_enqueued_token_scopes(user) == ()


def _project_user(model_limits: object, project_id: str | None = "project-1") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="hashed-jwt-abc",
        team_id="shared-team",
        project_id=project_id,
        project_metadata={"model_batch_enqueued_token_limit": model_limits},
    )


def test_project_model_scopes_charge_each_limited_row_model_only_its_own_tokens():
    scopes: Final = resolve_project_model_batch_enqueued_token_scopes(
        _project_user({"gpt-5.5": 100, "claude-opus-5-5": 50}),
        row_tokens_by_model={"gpt-5.5": 80, "unlimited-model": 999},
        routing_model="unlimited-model",
        batch_tokens=1079,
        model_group_of=lambda model: model,
    )
    assert scopes == (BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=100, tokens=80),)


def test_project_model_scopes_charge_the_routing_model_the_whole_batch_whatever_rows_name():
    scopes: Final = resolve_project_model_batch_enqueued_token_scopes(
        _project_user({"capped-deployment": 100}),
        row_tokens_by_model={"unlisted-model": 400},
        routing_model="capped-deployment",
        batch_tokens=500,
        model_group_of=lambda model: model,
    )
    assert scopes == (
        BatchEnqueuedTokenScope(key="project_model", value="project-1:capped-deployment", limit=100, tokens=500),
    )


def test_project_model_scopes_charge_rows_of_the_routing_group_once():
    groups: Final = MappingProxyType({"mini-alias": "gpt-mini", "gpt-mini": "gpt-mini"})
    scopes: Final = resolve_project_model_batch_enqueued_token_scopes(
        _project_user({"gpt-mini": 100}),
        row_tokens_by_model={"mini-alias": 30},
        routing_model="gpt-mini",
        batch_tokens=30,
        model_group_of=groups.__getitem__,
    )
    assert scopes == (BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-mini", limit=100, tokens=30),)


def test_project_model_scopes_share_one_counter_per_model_group_under_the_tightest_limit():
    groups: Final = MappingProxyType(
        {"gpt-latest": "gpt-5.5", "gpt-5.5": "gpt-5.5", "mini": "gpt-mini", "gpt-mini": "gpt-mini"}
    )
    scopes: Final = resolve_project_model_batch_enqueued_token_scopes(
        _project_user({"gpt-latest": 100, "gpt-5.5": 70, "gpt-mini": 40}),
        row_tokens_by_model={"gpt-latest": 30, "gpt-5.5": 20, "mini": 5},
        routing_model=None,
        batch_tokens=55,
        model_group_of=groups.__getitem__,
    )
    assert scopes == (
        BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=70, tokens=50),
        BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-mini", limit=40, tokens=5),
    )


@pytest.mark.parametrize("named_model", ["gpt-latest", "gpt-5.5"], ids=["only an alias", "only the group"])
def test_project_model_scope_takes_its_groups_tightest_limit_whichever_name_the_batch_uses(named_model: str) -> None:
    groups: Final = MappingProxyType({"gpt-latest": "gpt-5.5", "gpt-pinned": "gpt-5.5", "gpt-5.5": "gpt-5.5"})
    scopes: Final = resolve_project_model_batch_enqueued_token_scopes(
        _project_user({"gpt-latest": 100, "gpt-5.5": 70, "gpt-pinned": 60}),
        row_tokens_by_model={named_model: 30},
        routing_model=named_model,
        batch_tokens=30,
        model_group_of=groups.__getitem__,
    )
    assert scopes == (BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=60, tokens=30),)


@pytest.mark.parametrize(
    "user",
    [
        _project_user(100),
        _project_user({"gpt-5.5": 0}),
        _project_user({"gpt-5.5": "lots"}),
        _project_user(["gpt-5.5"]),
        _project_user({"gpt-5.5": True}),
        _project_user({"gpt-5.5": "100"}),
        _project_user({"gpt-5.5": 100.0}),
        _project_user({"gpt-5.5": 100}, project_id=None),
        UserAPIKeyAuth(api_key="k", project_id="project-1"),
    ],
    ids=["scalar", "zero", "non-numeric", "list", "boolean", "numeric string", "float", "no project id", "no metadata"],
)
def test_project_model_scopes_ignore_unusable_limits(user):
    assert not batch_enqueued_token_limits_apply(user, _NO_KEY_TEAM_OR_POOL_LIMITS)
    assert (
        resolve_project_model_batch_enqueued_token_scopes(
            user, row_tokens_by_model={"gpt-5.5": 10}, routing_model="gpt-5.5", batch_tokens=10, model_group_of=str
        )
        == ()
    )


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        (("gpt-5.5",), True),
        (("gpt-latest",), True),
        (("unlisted-model",), False),
        (("gpt-5.5", "unlisted-model"), False),
    ],
    ids=["limited model", "alias of a limited group", "unlisted model", "one of the models is unlisted"],
)
def test_project_limits_every_model_only_when_each_model_has_a_limit(models, expected):
    groups: Final = MappingProxyType({"gpt-latest": "gpt-5.5"})
    assert (
        project_limits_every_model(
            _project_user({"gpt-5.5": 100}), models, model_group_of=lambda name: groups.get(name, name)
        )
        is expected
    )


def test_a_latest_alias_is_charged_under_the_project_limit_of_its_target():
    alias, target = next(iter(get_model_latest_aliases()["openai"].items()))
    user: Final = _project_user({target: 100})

    assert project_limits_every_model(user, (alias,), model_group_of=str)
    assert resolve_project_model_batch_enqueued_token_scopes(
        user, row_tokens_by_model={alias: 40}, routing_model=alias, batch_tokens=40, model_group_of=str
    ) == (BatchEnqueuedTokenScope(key="project_model", value=f"project-1:{target}", limit=100, tokens=40),)


def test_a_dated_snapshot_row_is_charged_under_the_project_limit_of_its_base_model():
    user: Final = _project_user({"gpt-5.5": 100, "gpt-5.5-2026-04-23": 60})

    assert project_limits_every_model(_project_user({"gpt-5.5": 100}), ("gpt-5.5-2026-04-23",), model_group_of=str)
    assert resolve_project_model_batch_enqueued_token_scopes(
        user,
        row_tokens_by_model={"gpt-5.5-2026-04-23": 40},
        routing_model="gpt-5.4-nano",
        batch_tokens=40,
        model_group_of=str,
    ) == (
        BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=100, tokens=40),
        BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5-2026-04-23", limit=60, tokens=40),
    )


def test_project_model_limits_are_detected_before_the_batch_file_is_read():
    assert batch_enqueued_token_limits_apply(_project_user({"gpt-5.5": 100}), _NO_KEY_TEAM_OR_POOL_LIMITS)


def _team_user(team_id: str, model_limits: Mapping[str, int] | None = None) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=f"hashed-{team_id}",
        team_id=team_id,
        team_metadata=None if model_limits is None else {"model_batch_enqueued_token_limit": model_limits},
    )


@pytest.mark.parametrize(
    ("user", "pools"),
    [
        (_team_user("team-1", {"gpt-5.5": 100}), NO_BATCH_ENQUEUED_TOKEN_POOLS),
        (UserAPIKeyAuth(api_key="k"), MappingProxyType({"gpt-5.5": 2000})),
    ],
    ids=["team allocation", "pool only"],
)
def test_a_team_allocation_or_a_model_pool_is_detected_before_the_batch_file_is_read(user, pools):
    assert batch_enqueued_token_limits_apply(user, BatchEnqueuedTokenLimits((), pools))
    assert not batch_enqueued_token_limits_apply(user.model_copy(update={"team_id": None}), _NO_KEY_TEAM_OR_POOL_LIMITS)


@pytest.mark.parametrize("pool_order", [(5000, 2000), (2000, 5000)], ids=["larger first", "smaller first"])
def test_a_model_groups_pool_is_the_smallest_its_deployments_set(pool_order):
    from litellm import Router

    router: Final = Router(
        model_list=[
            *(
                {
                    "model_name": "gpt-5.5",
                    "litellm_params": {"model": "openai/gpt-5.5", "api_key": "sk-fake"},
                    "model_info": {"id": f"gpt-{pool}", "batch_enqueued_token_limit": pool},
                }
                for pool in pool_order
            ),
            {
                "model_name": "gpt-5.5",
                "litellm_params": {"model": "openai/gpt-5.5", "api_key": "sk-fake"},
                "model_info": {"id": "gpt-unpooled"},
            },
            {
                "model_name": "gpt-5.4-nano",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "sk-fake"},
            },
        ]
    )

    assert model_batch_enqueued_token_pools(router.registry().all()) == {"gpt-5.5": 2000}


def test_an_unparseable_pool_is_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        pools: Final = model_batch_enqueued_token_pools(
            (
                {"model_name": "gpt-5.5", "model_info": {"batch_enqueued_token_limit": "lots"}},
                {"model_name": "claude-opus-5-5", "model_info": {"batch_enqueued_token_limit": 0}},
                {"model_name": "gpt-5.4-nano", "model_info": {"batch_enqueued_token_limit": 300}},
                "not a deployment",
            )
        )

    assert pools == {"gpt-5.4-nano": 300}
    assert any("lots" in record.getMessage() for record in caplog.records)


def _gpt_latest_alias(name: str) -> str:
    return "gpt-5.5" if name == "gpt-latest" else name


def _openai_wildcard(name: str) -> str:
    return "openai/*" if name.startswith("openai/") else name


def test_teams_share_one_pool_scope_while_each_team_allocation_is_its_own():
    limits: Final = BatchEnqueuedTokenLimits((), MappingProxyType({"gpt-5.5": 2000}))

    def scopes_for(user: UserAPIKeyAuth) -> tuple[BatchEnqueuedTokenScope, ...]:
        return plan_batch_enqueued_tokens(
            user,
            limits,
            row_tokens_by_model={"gpt-latest": 30},
            row_tokens_by_serving_model={"gpt-latest": 30},
            routing_model="gpt-5.5",
            batch_tokens=30,
            model_group_of=_gpt_latest_alias,
            pool_group_of=_gpt_latest_alias,
        ).scopes

    pool: Final = BatchEnqueuedTokenScope(key="model", value="gpt-5.5", limit=2000, tokens=30)
    assert scopes_for(_team_user("team-1", {"gpt-latest": 500})) == (
        BatchEnqueuedTokenScope(key="team_model", value="team-1:gpt-5.5", limit=500, tokens=30),
        pool,
    )
    assert scopes_for(_team_user("team-2")) == (pool,)


def test_rows_rewritten_to_the_deployments_model_draw_from_the_pool_of_the_model_serving_them():
    plan: Final = plan_batch_enqueued_tokens(
        UserAPIKeyAuth(api_key="k"),
        BatchEnqueuedTokenLimits((), MappingProxyType({"batch-gpt": 2000, "openai/*": 2000})),
        row_tokens_by_model={"openai/gpt-5.4-mini": 30},
        row_tokens_by_serving_model={"batch-gpt": 30},
        routing_model="batch-gpt",
        batch_tokens=30,
        model_group_of=str,
        pool_group_of=_openai_wildcard,
    )
    assert plan.scopes == (BatchEnqueuedTokenScope(key="model", value="batch-gpt", limit=2000, tokens=30),)


def _named_snapshot_beside_openai_wildcard(name: str) -> str:
    return name if name == "openai/gpt-5.5-2026-04-23" else _openai_wildcard(name)


@pytest.mark.parametrize(
    ("named_pools", "expected"),
    [
        ({}, ()),
        (
            {"openai/gpt-5.5-2026-04-23": 3000},
            (BatchEnqueuedTokenScope(key="model", value="openai/gpt-5.5-2026-04-23", limit=3000, tokens=30),),
        ),
    ],
    ids=["named entry without a pool", "named entry with its own pool"],
)
def test_a_batch_a_named_snapshot_entry_serves_never_draws_from_the_wildcard_pool_its_short_name_falls_under(
    named_pools, expected
):
    plan: Final = plan_batch_enqueued_tokens(
        UserAPIKeyAuth(api_key="k"),
        BatchEnqueuedTokenLimits((), MappingProxyType({"openai/*": 2000, **named_pools})),
        row_tokens_by_model={"openai/gpt-5.5-2026-04-23": 30},
        row_tokens_by_serving_model={"openai/gpt-5.5-2026-04-23": 30},
        routing_model="openai/gpt-5.5-2026-04-23",
        batch_tokens=30,
        model_group_of=str,
        pool_group_of=_named_snapshot_beside_openai_wildcard,
    )
    assert plan.scopes == expected


@pytest.mark.parametrize(
    ("key_and_team_scopes", "lifts_all"),
    [
        ((), False),
        ((BatchEnqueuedTokenScope(key="team", value="team-1", limit=10**6),), True),
    ],
    ids=["team allocations on every pooled model the batch runs", "a team-wide limit"],
)
def test_only_a_key_or_team_wide_limit_lifts_the_per_minute_counters(key_and_team_scopes, lifts_all):
    plan: Final = plan_batch_enqueued_tokens(
        _team_user("team-1", {"gpt-5.5": 1000, "gpt-5.4-nano": 1000}),
        BatchEnqueuedTokenLimits(key_and_team_scopes, MappingProxyType({"gpt-5.5": 2000, "gpt-5.4-nano": 2000})),
        row_tokens_by_model={"gpt-5.4-nano": 20},
        row_tokens_by_serving_model={"gpt-5.4-nano": 20},
        routing_model="gpt-5.5",
        batch_tokens=30,
        model_group_of=str,
        pool_group_of=str,
    )
    assert plan.lifts_all is lifts_all
    assert plan.project_covers_batch is False


@pytest.mark.parametrize(
    ("row_tokens_by_model", "project_covers_batch"),
    [({"batch-pool-gpt": 30}, True), ({"gpt-5.4-mini": 30}, False)],
    ids=["rows name the model group", "a model-routed upload rewrote the rows to the deployment's model"],
)
def test_a_project_allocation_covers_a_batch_only_when_it_covers_the_models_its_rows_name(
    row_tokens_by_model, project_covers_batch
):
    plan: Final = plan_batch_enqueued_tokens(
        _project_user({"batch-pool-gpt": 1000}),
        BatchEnqueuedTokenLimits((), MappingProxyType({})),
        row_tokens_by_model=row_tokens_by_model,
        row_tokens_by_serving_model={"batch-pool-gpt": 30},
        routing_model="batch-pool-gpt",
        batch_tokens=30,
        model_group_of=str,
        pool_group_of=str,
    )
    assert plan.project_covers_batch is project_covers_batch


def test_a_model_pool_alone_never_lifts_the_per_minute_counters():
    plan: Final = plan_batch_enqueued_tokens(
        UserAPIKeyAuth(api_key="k"),
        BatchEnqueuedTokenLimits((), MappingProxyType({"gpt-5.5": 2000})),
        row_tokens_by_model={"gpt-5.5": 30},
        row_tokens_by_serving_model={"gpt-5.5": 30},
        routing_model="gpt-5.5",
        batch_tokens=30,
        model_group_of=str,
        pool_group_of=str,
    )
    assert plan.scopes == (BatchEnqueuedTokenScope(key="model", value="gpt-5.5", limit=2000, tokens=30),)
    assert plan.lifts_all is False
    assert plan.project_covers_batch is False


def test_models_only_a_wildcard_route_serves_share_that_routes_pool_but_keep_their_own_team_allocations():
    plan: Final = plan_batch_enqueued_tokens(
        _team_user("team-1", {"openai/gpt-5.5": 500}),
        BatchEnqueuedTokenLimits((), MappingProxyType({"openai/*": 2000})),
        row_tokens_by_model={"openai/gpt-5.5": 30, "openai/gpt-5.4-nano": 20},
        row_tokens_by_serving_model={"openai/gpt-5.5": 30, "openai/gpt-5.4-nano": 20},
        routing_model="openai/gpt-5.5",
        batch_tokens=50,
        model_group_of=str,
        pool_group_of=_openai_wildcard,
    )
    assert plan.scopes == (
        BatchEnqueuedTokenScope(key="team_model", value="team-1:openai/gpt-5.5", limit=500, tokens=50),
        BatchEnqueuedTokenScope(key="model", value="openai/*", limit=2000, tokens=50),
    )


_POOLS: Final = MappingProxyType({"gpt-5.5": 2000})
_ALIASES: Final = MappingProxyType({"gpt-latest": "gpt-5.5"})


@pytest.mark.parametrize(
    ("requested", "stored", "others", "expected"),
    [
        ({"gpt-5.5": 1000}, {}, ({"gpt-5.5": 1500},), (BatchEnqueuedTokenOvercommit("gpt-5.5", 2500, 2000),)),
        ({"gpt-5.5": 500}, {}, ({"gpt-5.5": 1500},), ()),
        (
            {"gpt-5.5": 600},
            {"gpt-5.5": 400},
            ({"gpt-5.5": 1500},),
            (BatchEnqueuedTokenOvercommit("gpt-5.5", 2100, 2000),),
        ),
        ({"gpt-5.5": 800}, {"gpt-5.5": 1000}, ({"gpt-5.5": 1500},), ()),
        ({}, {"gpt-5.5": 1000}, ({"gpt-5.5": 1500},), ()),
        ({"gpt-latest": 1000}, {}, ({"gpt-5.5": 1500},), (BatchEnqueuedTokenOvercommit("gpt-5.5", 2500, 2000),)),
        (
            {"gpt-5.5": 1000},
            {},
            ({"gpt-latest": 900}, {"gpt-5.5": 200}),
            (BatchEnqueuedTokenOvercommit("gpt-5.5", 2100, 2000),),
        ),
        ({"gpt-5.4-nano": 10**9}, {}, ({"gpt-5.4-nano": 10**9},), ()),
    ],
    ids=[
        "adding pushes the sum over the pool",
        "adding fills the pool exactly",
        "raising pushes the sum over the pool",
        "lowering an overcommitted allocation",
        "removing an overcommitted allocation",
        "an alias of the pooled group",
        "every other owner counts, under any of the group's names",
        "a group with no pool",
    ],
)
def test_allocations_may_not_be_added_or_raised_past_their_models_pool(requested, stored, others, expected):
    assert (
        batch_enqueued_token_overcommits(
            requested,
            stored,
            others,
            _POOLS,
            model_group_of=lambda name: _ALIASES.get(name, name),
            pool_group_of=lambda name: _ALIASES.get(name, name),
        )
        == expected
    )


@pytest.mark.parametrize(
    ("requested", "others", "expected"),
    [
        (
            {"openai/gpt-5.5": 600, "openai/gpt-5.4-nano": 300},
            ({"openai/gpt-5.5": 200},),
            (BatchEnqueuedTokenOvercommit("openai/*", 1100, 1000),),
        ),
        ({"openai/gpt-5.5": 600, "openai/gpt-5.4-nano": 500}, (), (BatchEnqueuedTokenOvercommit("openai/*", 1100, 1000),)),
        ({"openai/gpt-5.5": 600, "openai/gpt-5.4-nano": 300}, ({"openai/gpt-5.4-nano": 100},), ()),
    ],
    ids=["across owners", "within one owner", "filling the pool exactly"],
)
def test_allocations_on_every_model_a_wildcard_route_serves_add_up_against_its_pool(requested, others, expected):
    assert (
        batch_enqueued_token_overcommits(
            requested,
            {},
            others,
            MappingProxyType({"openai/*": 1000}),
            model_group_of=str,
            pool_group_of=_openai_wildcard,
        )
        == expected
    )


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
        self.sorted_sets: Mapping[str, Mapping[str, float]] = MappingProxyType({})
        self.records: Mapping[str, str] = MappingProxyType({})
        self.fail_reserve_keys = fail_reserve_keys
        self.fail_refund_keys = fail_refund_keys
        self.fail_save_keys = fail_save_keys
        self.raise_after_landing_save_keys = raise_after_landing_save_keys

    def async_register_script(self, script: str):
        kind: Final = (
            "reserve_expiring"
            if "ZADD" in script
            else "release"
            if "ZREM" in script
            else "reserve"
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

    def _store_sorted_set(self, key: str, members: Mapping[str, float]) -> None:
        self.sorted_sets = MappingProxyType(
            {
                **{held: value for held, value in self.sorted_sets.items() if held != key},
                **({key: members} if members else {}),
            }
        )

    def _run(self, kind: str, keys: tuple[str, ...], args: tuple[str | bytes | int | float, ...]) -> object:
        if kind == "reserve_expiring":
            if keys[0] in self.fail_reserve_keys:
                raise ConnectionError(f"simulated redis failure for {keys[0]}")
            charge, ttl, limit, now, member = int(args[0]), int(args[1]), int(args[2]), float(args[3]), str(args[4])
            live: Final = {held: expiry for held, expiry in self.sorted_sets.get(keys[0], {}).items() if expiry > now}
            enqueued: Final = sum(int(held.partition(":")[0]) for held in live)
            if enqueued + charge > limit:
                self._store_sorted_set(keys[0], live)
                return (0, enqueued)
            self._store_sorted_set(keys[0], {**live, member: now + ttl})
            return (1, enqueued + charge)
        if kind == "release":
            if keys[0] in self.fail_refund_keys:
                raise ConnectionError(f"simulated redis failure for {keys[0]}")
            self._store_sorted_set(
                keys[0], {held: expiry for held, expiry in self.sorted_sets.get(keys[0], {}).items() if held != args[0]}
            )
            return 1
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
async def test_redis_reserve_issues_single_key_calls_and_rolls_back_on_over_limit():
    fake = _SingleKeyRedisFake()
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )
    key_scope = _scope(limit=100, key="api_key")
    team_scope = _scope(limit=50, key="team")

    over = await store.reserve(tokens=60, scopes=(key_scope, team_scope))
    assert over == BatchEnqueuedTokenOverLimit(scope=team_scope, enqueued=0)
    assert tuple(kind for kind, _ in fake.script_calls) == ("reserve", "reserve", "refund")
    assert not fake.counters

    fits = await store.reserve(tokens=50, scopes=(key_scope, team_scope))
    assert isinstance(fits, BatchEnqueuedTokenReservation)
    await store.refund(fits)
    assert not fake.counters
    assert all(len(keys) == 1 for _, keys in fake.script_calls)


@pytest.mark.asyncio
async def test_project_model_scope_is_charged_its_own_tokens_and_refunded_after_a_round_trip():
    fake: Final = _SingleKeyRedisFake()
    store: Final = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )
    key_scope: Final = _scope(limit=1000, key="api_key")
    model_scope: Final = BatchEnqueuedTokenScope(
        key="project_model", value=f"project-{uuid.uuid4().hex}:gpt-5.5", limit=40, tokens=30
    )
    key_counter: Final = f"batch_enqueued_tokens:api_key:{key_scope.value}"
    model_counter: Final = f"batch_enqueued_tokens:project_model:{model_scope.value}"

    reservation: Final = await store.reserve(tokens=100, scopes=(key_scope, model_scope))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    assert fake.counters == {key_counter: 100, model_counter: 30}

    over: Final = await store.reserve(
        tokens=100,
        scopes=(key_scope, BatchEnqueuedTokenScope(key="project_model", value=model_scope.value, limit=40, tokens=20)),
    )
    assert isinstance(over, BatchEnqueuedTokenOverLimit)
    assert over.enqueued == 30
    assert fake.counters == {key_counter: 100, model_counter: 30}

    await store.save_reservation("batch_project_model", reservation)
    popped: Final = await store.pop_reservation("batch_project_model")
    assert popped == reservation
    await store.refund(popped)
    assert not fake.counters


@dataclass(frozen=True, slots=True)
class _ScopeBeforeProjectScopes:
    key: Literal["api_key", "team"]
    value: str
    limit: int


@dataclass(frozen=True, slots=True)
class _ReservationBeforeProjectScopes:
    tokens: int
    scopes: tuple[_ScopeBeforeProjectScopes, ...]


@pytest.mark.asyncio
async def test_a_pod_that_predates_project_scopes_still_reads_the_key_and_team_scopes_of_a_saved_record():
    fake: Final = _SingleKeyRedisFake()
    store: Final = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )
    key_scope: Final = _scope(limit=1000, key="api_key")
    model_scope: Final = BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=40, tokens=30)
    reservation: Final = await store.reserve(tokens=100, scopes=(key_scope, model_scope))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)

    await store.save_reservation("batch_mixed_versions", reservation)

    (record,) = fake.records.values()
    assert TypeAdapter(_ReservationBeforeProjectScopes).validate_json(record) == _ReservationBeforeProjectScopes(
        tokens=100, scopes=(_ScopeBeforeProjectScopes(key="api_key", value=key_scope.value, limit=1000),)
    )


_SCOPE_KEYS_BEFORE_MODEL_SCOPES: TypeAlias = Literal["api_key", "team", "project_model"]


@dataclass(frozen=True, slots=True)
class _ScopeBeforeModelScopes:
    key: _SCOPE_KEYS_BEFORE_MODEL_SCOPES
    value: str
    limit: int
    tokens: int | None = None


@dataclass(frozen=True, slots=True)
class _ReservationBeforeModelScopes:
    tokens: int
    scopes: tuple[_ScopeBeforeModelScopes, ...]
    project_scopes: tuple[_ScopeBeforeModelScopes, ...] = ()


def _redis_store(fake: _SingleKeyRedisFake) -> BatchEnqueuedTokenStore:
    return BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )


def _scopes_of_every_kind() -> tuple[BatchEnqueuedTokenScope, ...]:
    suffix: Final = uuid.uuid4().hex
    return (
        BatchEnqueuedTokenScope(key="team", value=f"team-{suffix}", limit=1000),
        BatchEnqueuedTokenScope(key="project_model", value=f"project-{suffix}:gpt-5.5", limit=500, tokens=40),
        BatchEnqueuedTokenScope(key="team_model", value=f"team-{suffix}:gpt-5.5", limit=500, tokens=40),
        BatchEnqueuedTokenScope(key="model", value=f"gpt-5.5-{suffix}", limit=2000, tokens=40),
    )


@pytest.mark.asyncio
async def test_a_saved_record_keeps_model_scopes_in_their_own_field_and_refunds_them_after_a_round_trip():
    fake: Final = _SingleKeyRedisFake()
    store: Final = _redis_store(fake)
    team, project_model, team_model, pool = _scopes_of_every_kind()
    reservation: Final = await store.reserve(tokens=100, scopes=(team, project_model, team_model, pool))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)

    await store.save_reservation("batch_model_scopes", reservation)

    (record,) = fake.records.values()
    saved: Final = TypeAdapter(Mapping[str, object]).validate_json(record)
    scope_keys: Final = TypeAdapter(tuple[Mapping[str, object], ...])
    assert [scope["key"] for scope in scope_keys.validate_python(saved["scopes"])] == ["team"]
    assert [scope["key"] for scope in scope_keys.validate_python(saved["project_scopes"])] == ["project_model"]
    assert [scope["key"] for scope in scope_keys.validate_python(saved["model_scopes"])] == ["team_model", "model"]

    popped: Final = await store.pop_reservation("batch_model_scopes")
    assert popped == reservation
    await store.refund(popped)
    assert not fake.counters
    assert not fake.sorted_sets


@pytest.mark.asyncio
async def test_a_pod_that_predates_model_scopes_still_reads_the_other_scopes_of_a_saved_record():
    fake: Final = _SingleKeyRedisFake()
    store: Final = _redis_store(fake)
    team, project_model, team_model, pool = _scopes_of_every_kind()
    reservation: Final = await store.reserve(tokens=100, scopes=(team, project_model, team_model, pool))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)

    await store.save_reservation("batch_mixed_versions", reservation)

    (record,) = fake.records.values()
    assert TypeAdapter(_ReservationBeforeModelScopes).validate_json(record) == _ReservationBeforeModelScopes(
        tokens=100,
        scopes=(_ScopeBeforeModelScopes(key="team", value=team.value, limit=1000),),
        project_scopes=(_ScopeBeforeModelScopes(key="project_model", value=project_model.value, limit=500, tokens=40),),
    )


@pytest.mark.asyncio
async def test_a_record_saved_before_model_scopes_still_restores():
    store: Final = _in_memory_store()
    record: Final = (
        '{"tokens": 50, "scopes": [{"key": "team", "value": "team-1", "limit": 100, "tokens": null}],'
        ' "backend": "memory", "owner": "", "project_scopes":'
        ' [{"key": "project_model", "value": "project-1:gpt-5.5", "limit": 60, "tokens": 30}]}'
    )
    store.internal_usage_cache.dual_cache.in_memory_cache.set_cache(
        key="batch_enqueued_token_reservation:batch_before_model_scopes", value=record
    )

    assert await store.pop_reservation("batch_before_model_scopes") == BatchEnqueuedTokenReservation(
        tokens=50,
        scopes=(
            BatchEnqueuedTokenScope(key="team", value="team-1", limit=100),
            BatchEnqueuedTokenScope(key="project_model", value="project-1:gpt-5.5", limit=60, tokens=30),
        ),
        backend="memory",
    )


@pytest.mark.asyncio
async def test_in_memory_project_model_scope_is_charged_and_refunded_its_own_tokens():
    store: Final = _in_memory_store()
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
async def test_partial_redis_reserve_failure_rolls_back_and_grants_in_memory():
    key_scope = _scope(limit=100, key="api_key")
    team_scope = _scope(limit=50, key="team")
    fake = _SingleKeyRedisFake(fail_reserve_keys=frozenset({f"batch_enqueued_tokens:team:{team_scope.value}"}))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )

    outcome = await store.reserve(tokens=10, scopes=(key_scope, team_scope))
    assert isinstance(outcome, BatchEnqueuedTokenReservation)
    assert outcome.backend == "memory"
    assert tuple(kind for kind, _ in fake.script_calls) == ("reserve", "reserve", "refund")
    assert not fake.counters

    await store.refund(outcome)
    assert tuple(kind for kind, _ in fake.script_calls) == ("reserve", "reserve", "refund")

    refilled = await store.reserve(tokens=50, scopes=(team_scope,))
    assert isinstance(refilled, BatchEnqueuedTokenReservation)
    assert refilled.backend == "memory"


@pytest.mark.asyncio
async def test_over_limit_verdict_survives_a_failing_rollback():
    key_scope = _scope(limit=100, key="api_key")
    team_scope = _scope(limit=5, key="team")
    key_counter: Final = f"batch_enqueued_tokens:api_key:{key_scope.value}"
    fake = _SingleKeyRedisFake(fail_refund_keys=frozenset({key_counter}))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )

    outcome = await store.reserve(tokens=10, scopes=(key_scope, team_scope))
    assert outcome == BatchEnqueuedTokenOverLimit(scope=team_scope, enqueued=0)
    assert fake.counters == {key_counter: 10}


@pytest.mark.asyncio
async def test_pop_falls_back_to_local_record_when_redis_pop_finds_nothing():
    scope = _scope(limit=100)
    record_key: Final = "batch_enqueued_token_reservation:batch_local_record"
    fake = _SingleKeyRedisFake(fail_save_keys=frozenset({record_key}))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )

    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    await store.save_reservation("batch_local_record", reservation)
    assert not fake.records

    popped = await store.pop_reservation("batch_local_record")
    assert popped == reservation
    await store.refund(popped)
    assert not fake.counters
    assert await store.pop_reservation("batch_local_record") is None


@pytest.mark.asyncio
async def test_local_ghost_left_by_landed_save_never_refunds_twice():
    scope = _scope(limit=100)
    record_key: Final = "batch_enqueued_token_reservation:batch_ghost"
    fake = _SingleKeyRedisFake(raise_after_landing_save_keys=frozenset({record_key}))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )

    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    await store.save_reservation("batch_ghost", reservation)
    assert fake.records[record_key]

    first = await store.pop_reservation("batch_ghost")
    assert first == reservation
    await store.refund(first)
    assert not fake.counters
    assert fake.records[record_key] == ""

    assert await store.pop_reservation("batch_ghost") is None
    assert (
        await store.internal_usage_cache.async_get_cache(key=record_key, litellm_parent_otel_span=None, local_only=True)
        is None
    )
    assert await store.pop_reservation("batch_ghost") is None
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenReservation)
    assert fake.counters[f"batch_enqueued_tokens:{scope.key}:{scope.value}"] == 100


@pytest.mark.asyncio
async def test_record_ttl_shrinks_by_elapsed_time_so_stale_records_never_outlive_their_counters():
    scope = _scope(limit=100)
    fake = _SingleKeyRedisFake()
    ticks = iter((1_000.0, 1_030.5))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60)),
        monotonic=lambda: next(ticks),
    )
    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    assert reservation.reserved_at_monotonic == 1_000.0
    await store.save_reservation("batch_ttl_clamp", reservation)
    assert fake.save_ttls == (BATCH_ENQUEUED_TOKEN_TTL_SECONDS - 31,)
    assert await store.pop_reservation("batch_ttl_clamp") == reservation


@pytest.mark.asyncio
async def test_failed_redis_refund_leaves_local_counters_untouched():
    scope = _scope(limit=100)
    counter_key: Final = f"batch_enqueued_tokens:api_key:{scope.value}"
    fake = _SingleKeyRedisFake(fail_refund_keys=frozenset({counter_key}))
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=fake, default_in_memory_ttl=60))
    )

    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    assert reservation.backend == "redis"
    store.internal_usage_cache.dual_cache.in_memory_cache.set_cache(key=counter_key, value=45)

    await store.refund(reservation)
    assert store.internal_usage_cache.dual_cache.in_memory_cache.get_cache(key=counter_key) == 45
    assert fake.counters == {counter_key: 60}


@pytest.mark.asyncio
async def test_pop_reservation_defaults_legacy_records_to_redis_backend():
    store = _in_memory_store()
    legacy = '{"tokens": 5, "scopes": [{"key": "api_key", "value": "k", "limit": 10}]}'
    store.internal_usage_cache.dual_cache.in_memory_cache.set_cache(
        key="batch_enqueued_token_reservation:batch_legacy", value=legacy
    )
    popped = await store.pop_reservation("batch_legacy")
    assert popped == BatchEnqueuedTokenReservation(
        tokens=5, scopes=(BatchEnqueuedTokenScope(key="api_key", value="k", limit=10),), backend="redis"
    )


def test_canonical_provider_batch_id_passes_raw_ids_through():
    assert canonical_provider_batch_id("batch_abc123") == "batch_abc123"


def test_canonical_provider_batch_id_decodes_unified_batch_ids():
    unified = "litellm_proxy;model_id:m-1;llm_batch_id:batch_prov_9;llm_output_file_id:file-9"
    encoded = base64.urlsafe_b64encode(unified.encode()).decode().rstrip("=")
    assert canonical_provider_batch_id(encoded) == "batch_prov_9"


def test_canonical_provider_batch_id_decodes_model_embedded_ids():
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    encoded = encode_file_id_with_model(file_id="batch_prov_7", model="my-alias", id_type="batch")
    assert canonical_provider_batch_id(encoded) == "batch_prov_7"


def test_batch_response_view_accepts_batch_objects_only():
    batch = SimpleNamespace(id="batch_1", status="completed", object="batch")
    view = batch_response_view(batch)
    assert view is not None and view.id == "batch_1" and view.status == "completed"
    assert batch_response_view({"id": "chatcmpl-1", "object": "chat.completion"}) is None
    assert batch_response_view(None) is None
    assert batch_response_view("batch_1") is None


class _OpenBreakerRedis:
    def async_register_script(self, script: str):
        async def refused(keys: Sequence[str], args: Sequence[str | bytes | int | float]) -> object:
            raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")

        return refused


@pytest.mark.asyncio
async def test_an_open_circuit_breaker_keeps_reservations_in_memory_without_a_warning(caplog):
    scope = _scope(limit=100)
    store = BatchEnqueuedTokenStore(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=_OpenBreakerRedis(), default_in_memory_ttl=60))  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    )

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        reservation = await store.reserve(tokens=60, scopes=(scope,))
        assert isinstance(reservation, BatchEnqueuedTokenReservation)
        assert reservation.backend == "memory"
        await store.save_reservation("batch_quiet", reservation)
        assert await store.pop_reservation("batch_quiet") == reservation

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert sum("circuit breaker is open" in record.getMessage() for record in caplog.records) == 3


_ELSEWHERE: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-sonnet-latest']}"
_OTHER_MODEL: Final = {"model_name": "ours", "litellm_params": {"model": _ELSEWHERE, "api_key": "k"}}


def _router_for_latest_alias(mapping: str, alias: str, target: str) -> Router | None:
    match mapping:
        case "router model_group_alias":
            return Router(model_list=[_OTHER_MODEL], model_group_alias={alias: "ours"})
        case "routing group":
            return Router(
                model_list=[_OTHER_MODEL],
                routing_groups=[{"group_name": alias, "models": ["ours"], "routing_strategy": "simple-shuffle"}],
            )
        case "the caller's team model" | "another team's team model":
            team_id: Final = "team-1" if mapping == "the caller's team model" else "team-2"
            return Router(
                model_list=[
                    _OTHER_MODEL,
                    {
                        **_OTHER_MODEL,
                        "model_name": f"ours_{team_id}",
                        "model_info": {"team_id": team_id, "team_public_model_name": alias},
                    },
                ]
            )
        case "config model named after it":
            return Router(model_list=[{**_OTHER_MODEL, "model_name": alias}])
        case "nothing":
            return Router(model_list=[_OTHER_MODEL])
        case "config model on the versioned model":
            return Router(model_list=[{"model_name": alias, "litellm_params": {"model": f"openai/{target}"}}])
        case _:
            return None


_MAPPED_ELSEWHERE: Final = (
    "router model_group_alias",
    "routing group",
    "the caller's team model",
    "config model named after it",
)


@pytest.mark.parametrize(
    "mapping",
    _MAPPED_ELSEWHERE + ("nothing", "config model on the versioned model", "another team's team model", "no router"),
)
def test_a_latest_name_draws_on_its_cost_map_models_batch_allocations_only_when_nothing_maps_it_elsewhere(
    mapping: str,
) -> None:
    alias, target = next(iter(get_model_latest_aliases()["openai"].items()))
    router: Final = _router_for_latest_alias(mapping, alias, target)
    rewritten_row_model: Final = _ELSEWHERE.split("/", 1)[1]
    allocation: Final = {"model_batch_enqueued_token_limit": {target: 100, rewritten_row_model: 1000}}
    user: Final = UserAPIKeyAuth(
        api_key="k", team_id="team-1", project_id="project-1", project_metadata=allocation, team_metadata=allocation
    )
    plan: Final = plan_batch_enqueued_tokens(
        user,
        _NO_KEY_TEAM_OR_POOL_LIMITS,
        row_tokens_by_model={rewritten_row_model: 40},
        row_tokens_by_serving_model={alias: 40},
        routing_model=alias,
        batch_tokens=40,
        model_group_of=str,
        pool_group_of=str,
        counted_models=lambda model: latest_alias_counted_models(model, router, user.team_id),
    )
    mapped: Final = mapping in _MAPPED_ELSEWHERE
    charged: Final = ((rewritten_row_model, 1000),) if mapped else ((rewritten_row_model, 1000), (target, 100))
    assert plan.scopes == (
        *(BatchEnqueuedTokenScope("project_model", f"project-1:{model}", limit, 40) for model, limit in charged),
        *(BatchEnqueuedTokenScope("team_model", f"team-1:{model}", limit, 40) for model, limit in charged),
    )
    assert plan.project_covers_batch is not mapped


@pytest.mark.parametrize("mapping", _MAPPED_ELSEWHERE)
def test_a_row_naming_a_latest_name_draws_on_its_cost_map_models_allocations_when_a_mapping_routes_the_batch(
    mapping: str,
) -> None:
    alias, target = next(iter(get_model_latest_aliases()["openai"].items()))
    router: Final = _router_for_latest_alias(mapping, alias, target)
    allocation: Final = {"model_batch_enqueued_token_limit": {target: 100}}
    user: Final = UserAPIKeyAuth(
        api_key="k", team_id="team-1", project_id="project-1", project_metadata=allocation, team_metadata=allocation
    )
    plan: Final = plan_batch_enqueued_tokens(
        user,
        _NO_KEY_TEAM_OR_POOL_LIMITS,
        row_tokens_by_model={alias: 30},
        row_tokens_by_serving_model={alias: 30},
        routing_model=alias,
        batch_tokens=40,
        model_group_of=str,
        pool_group_of=str,
        counted_models=lambda model: latest_alias_counted_models(model, router, user.team_id),
    )
    assert plan.scopes == (
        BatchEnqueuedTokenScope(key="project_model", value=f"project-1:{target}", limit=100, tokens=30),
        BatchEnqueuedTokenScope(key="team_model", value=f"team-1:{target}", limit=100, tokens=30),
    )
    assert plan.project_covers_batch is False
