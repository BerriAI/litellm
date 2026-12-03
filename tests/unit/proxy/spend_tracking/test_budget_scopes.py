from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.proxy.spend_tracking.budget_scopes import ScopeMatch, ScopePolicy, scope_counters, scope_match_error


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
    assert scope_match_error({dimension: ("value",)}) == (
        f"Unsupported budget scope dimensions: {dimension}. Use team_id, ai_tool, org_id, or user_id."
    )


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
