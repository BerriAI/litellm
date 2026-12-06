from datetime import datetime, timezone
from typing import Final

import pytest
from fastapi import HTTPException

import litellm.proxy.proxy_server as ps
from litellm.proxy.spend_tracking.budget_scopes import (
    ScopeMatch,
    ScopePolicy,
    read_scope_counter,
    scope_counters,
    validated_scope_match,
)
from litellm.repositories.budget_scope_repository import BudgetScopeRepository, ToolSpend
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters


def test_per_member_budget_counters_use_distinct_keys_and_a_member_override_replaces_the_default() -> None:
    default: Final = ScopePolicy(
        scope_id="default",
        budget_id="budget",
        match=ScopeMatch(team_id=("team",), ai_tool=("claude-code", "codex")),
        group_by=("user_id",),
        max_budget=5,
        budget_duration="1d",
    )
    override: Final = default.model_copy(
        update={
            "scope_id": "override",
            "match": default.match.model_copy(update={"user_id": ("alice",)}),
            "group_by": (),
        }
    )
    now: Final = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)
    alice: Final = scope_counters((default, override), "team", None, "alice", "claude-code", now)
    bob: Final = scope_counters((default, override), "team", None, "bob", "codex", now)
    charlie: Final = scope_counters((default, override), "team", None, "charlie", "claude-code", now)
    assert tuple(counter.counter_key for counter in alice) == ("spend:scope:override::1d@2026-12-03",)
    assert tuple(counter.counter_key for counter in bob) == ("spend:scope:default:bob:1d@2026-12-03",)
    assert tuple(counter.counter_key for counter in charlie) == ("spend:scope:default:charlie:1d@2026-12-03",)


@pytest.mark.parametrize("dimension", ["tags", "end_user", "key"])
def test_v1_explains_which_dimension_is_unsupported(dimension: str) -> None:
    with pytest.raises(ValueError, match=f"^Unsupported budget scope dimensions: {dimension}\\. Use team_id, "):
        validated_scope_match({dimension: ("value",)})


def _policy(scope_id: str, match: ScopeMatch) -> ScopePolicy:
    return ScopePolicy(
        scope_id=scope_id, budget_id="budget", match=match, group_by=(), max_budget=5, budget_duration="1mo"
    )


def test_a_claude_code_and_codex_pool_charges_one_counter_and_leaves_cursor_alone() -> None:
    pool: Final = _policy("pool", ScopeMatch(team_id=("team",), ai_tool=("claude-code", "codex")))
    now: Final = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)
    claude: Final = scope_counters((pool,), "team", None, "alice", "claude-code", now)
    codex: Final = scope_counters((pool,), "team", None, "bob", "codex", now)
    assert tuple(counter.counter_key for counter in claude) == ("spend:scope:pool::1mo@2026-12-01",)
    assert claude == codex
    assert scope_counters((pool,), "team", None, "alice", "cursor", now) == ()


def test_an_org_team_tool_scope_only_matches_requests_in_that_org_team_and_tool() -> None:
    scope: Final = _policy("org", ScopeMatch(org_id=("acme",), team_id=("platform",), ai_tool=("claude-code",)))
    now: Final = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)
    assert len(scope_counters((scope,), "platform", "acme", "alice", "claude-code", now)) == 1
    assert scope_counters((scope,), "platform", "other-org", "alice", "claude-code", now) == ()
    assert scope_counters((scope,), "platform", None, "alice", "claude-code", now) == ()
    assert scope_counters((scope,), "other-team", "acme", "alice", "claude-code", now) == ()
    assert scope_counters((scope,), "platform", "acme", "alice", "codex", now) == ()


def test_a_new_budget_window_uses_a_new_counter() -> None:
    pool: Final = _policy("pool", ScopeMatch(team_id=("team",), ai_tool=("codex",)))
    december: Final = scope_counters(
        (pool,), "team", None, None, "codex", datetime(2026, 12, 31, 23, tzinfo=timezone.utc)
    )
    january: Final = scope_counters((pool,), "team", None, None, "codex", datetime(2027, 1, 1, 0, tzinfo=timezone.utc))
    assert december[0].counter_key == "spend:scope:pool::1mo@2026-12-01"
    assert january[0].counter_key == "spend:scope:pool::1mo@2027-01-01"


def test_a_scope_without_an_ai_tool_charges_requests_from_any_tool_and_from_no_tool() -> None:
    team_wide: Final = _policy("team-wide", ScopeMatch(team_id=("team",)))
    claude_only: Final = _policy("claude", ScopeMatch(team_id=("team",), ai_tool=("claude-code",)))
    now: Final = datetime(2026, 12, 3, 15, tzinfo=timezone.utc)

    def charged(tool: str | None, team: str = "team") -> tuple[str, ...]:
        counters: Final = scope_counters((team_wide, claude_only), team, None, "alice", tool, now)
        return tuple(counter.entity_id for counter in counters)

    assert charged(None) == ("team-wide:",)
    assert charged("cursor") == ("team-wide:",)
    assert charged("claude-code") == ("team-wide:", "claude:")
    assert charged(None, team="other") == ()


def test_a_scope_needs_a_team_or_one_user_but_not_an_ai_tool() -> None:
    assert validated_scope_match({"team_id": ("team",)}) == ScopeMatch(team_id=("team",))
    assert validated_scope_match({"user_id": ("alice",)}) == ScopeMatch(user_id=("alice",))
    with pytest.raises(ValueError, match=r"Budget scopes require team_id, or one user_id"):
        validated_scope_match({"ai_tool": ("claude-code",)})
    with pytest.raises(ValueError, match=r"one organization, one team, or one user\."):
        validated_scope_match({"user_id": ("alice", "bob")})


async def _cold_counter(monkeypatch: pytest.MonkeyPatch, daily: tuple[ToolSpend, ...] | Exception) -> float:
    policy: Final = _policy("pool", ScopeMatch(team_id=("team",), ai_tool=("codex",)))
    counter: Final = scope_counters(
        (policy,), "team", None, "alice", "codex", datetime(2026, 12, 3, 15, tzinfo=timezone.utc)
    )[0]

    async def find(_self: BudgetScopeRepository, _scope_id: str) -> ScopePolicy:
        return policy

    async def scope_spend(_self: BudgetScopeRepository, *_args: object, **_filters: object) -> tuple[ToolSpend, ...]:
        if isinstance(daily, Exception):
            raise daily
        return daily

    spend: Final = FakeSpendCounters(redis={})
    monkeypatch.setattr(ps, "spend_counter_store", spend.store())
    monkeypatch.setattr(BudgetScopeRepository, "find", find)
    monkeypatch.setattr(BudgetScopeRepository, "scope_spend", scope_spend)
    read: Final = await read_scope_counter(counter)
    assert spend.redis == {counter.counter_key: read}
    return read


@pytest.mark.asyncio
async def test_a_counter_redis_lost_is_rebuilt_from_the_daily_spend_of_its_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts: Final = {"total_requests": 1, "successful_requests": 1, "failed_requests": 0, "total_tokens": 9}
    daily: Final = (
        ToolSpend(ai_tool="codex", user_id="alice", spend=1.5, **counts),
        ToolSpend(ai_tool="codex", user_id="bob", spend=2.0, **counts),
    )
    assert await _cold_counter(monkeypatch, daily) == 3.5


@pytest.mark.asyncio
async def test_a_request_is_refused_while_the_daily_spend_of_a_lost_counter_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(HTTPException) as refused:
        await _cold_counter(monkeypatch, ConnectionError("database is down"))
    assert refused.value.status_code == 503
