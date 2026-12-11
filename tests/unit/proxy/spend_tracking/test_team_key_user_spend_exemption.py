"""Regression tests for team-key exemption from personal user spend accumulation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock

import pytest

import litellm
import litellm.proxy.proxy_server as ps
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.models.team import LiteLLM_TeamTable, LiteLLM_TeamTableCachedObj
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import Litellm_EntityType, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.spend_tracking.carried_budget_state import carry_committed_budget_spend
from litellm.proxy.spend_tracking.spend_counter_batch import (
    admission_counter_keys,
    is_team_key_exempt_from_user_budget,
    post_call_counter_keys,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import SpendCounterStore, user_window_counter
from tests.unit.proxy.spend_counters_ledger_twin import force_ledger_windows, rust_memory_store
from tests.unit.redis.stores.auth_cache_double import FakeAuthCache, shared_cache
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

TEAM_TOKEN: Final = UserAPIKeyAuth(token="hashed-team", team_id="team-1", user_id="user-1", org_id="org-1")
PERSONAL_TOKEN: Final = UserAPIKeyAuth(token="hashed-personal", team_id=None, user_id="user-1", org_id=None)
_WINDOW_RESET: Final = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)


def _set_toggle(monkeypatch: pytest.MonkeyPatch, value: bool | None) -> None:
    if value is None:
        monkeypatch.delitem(ps.general_settings, "apply_user_budget_to_team_keys", raising=False)
    else:
        monkeypatch.setitem(ps.general_settings, "apply_user_budget_to_team_keys", value)


@pytest.mark.parametrize(
    ("team_id", "toggle", "expected"),
    [
        ("team-1", None, True),
        ("team-1", False, True),
        ("team-1", True, False),
        (None, None, False),
        ("", None, False),
        (123, None, False),
    ],
)
def test_is_team_key_exempt_from_user_budget(
    monkeypatch: pytest.MonkeyPatch, team_id: object, toggle: bool | None, expected: bool
) -> None:
    _set_toggle(monkeypatch, toggle)
    assert is_team_key_exempt_from_user_budget(team_id) is expected


@pytest.mark.parametrize(
    ("token", "toggle", "expect_user_counter"),
    [
        (TEAM_TOKEN, None, False),
        (TEAM_TOKEN, False, False),
        (TEAM_TOKEN, True, True),
        (PERSONAL_TOKEN, None, True),
    ],
)
def test_admission_and_post_call_counter_keys_gate_user_counter(
    monkeypatch: pytest.MonkeyPatch,
    token: UserAPIKeyAuth,
    toggle: bool | None,
    expect_user_counter: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)

    admission: Final = admission_counter_keys(token, end_user_id="eu-1")
    post_call: Final = post_call_counter_keys(
        token=token.token,
        team_id=token.team_id,
        user_id=token.user_id,
        org_id=token.org_id,
        end_user_id="eu-1",
        tags=None,
        model_access_groups=None,
    )

    assert ("spend:user:user-1" in admission) is expect_user_counter
    assert ("spend:user:user-1" in post_call) is expect_user_counter
    if token.team_id is not None:
        assert "spend:team:team-1" in admission
        assert "spend:team_member:user-1:team-1" in admission
        assert "spend:team:team-1" in post_call
        assert "spend:team_member:user-1:team-1" in post_call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_spend"),
    [
        ("team-1", None, False),
        ("team-1", False, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_legacy_increment_spend_counters_gates_user_lifetime_and_window_counters(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    toggle: bool | None,
    expect_user_spend: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)
    monkeypatch.setitem(ps.general_settings, "use_spend_logs_ledger", False)
    user_win_key: Final = user_window_counter("user-1", "7d")
    spend: Final = FakeSpendCounters(
        redis={
            "spend:key:hashed": 0.0,
            "spend:team:team-1": 0.0,
            "spend:team_member:user-1:team-1": 0.0,
            "spend:user:user-1": 0.0,
            user_win_key: 0.0,
        }
    )
    monkeypatch.setattr(ps, "spend_counter_store", spend.store())
    user_cache: Final = UserApiKeyCache()
    user_cache.set_cache(
        key=AuthObject.user("user-1"),
        value=LiteLLM_UserTable(
            user_id="user-1",
            spend=0.0,
            budget_limits=[
                {
                    "budget_duration": "7d",
                    "max_budget": 10.0,
                    "spend": 0.0,
                    "reset_at": _WINDOW_RESET.isoformat(),
                }
            ],
        ),
    )
    monkeypatch.setattr(ps, "user_api_key_cache", user_cache)
    monkeypatch.setattr(ps, "prisma_client", None)

    await ps.increment_spend_counters(
        token="hashed",
        team_id=team_id,
        user_id="user-1",
        response_cost=2.5,
    )

    assert spend.redis["spend:key:hashed"] == pytest.approx(2.5)
    assert spend.redis["spend:user:user-1"] == pytest.approx(2.5 if expect_user_spend else 0.0)
    assert spend.redis[user_win_key] == pytest.approx(2.5 if expect_user_spend else 0.0)
    if team_id is not None:
        assert spend.redis["spend:team:team-1"] == pytest.approx(2.5)
        assert spend.redis["spend:team_member:user-1:team-1"] == pytest.approx(2.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_spend"),
    [
        ("team-1", None, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_rust_ledger_increment_spend_counters_gates_user_lifetime_and_window_counters(
    monkeypatch: pytest.MonkeyPatch,
    native_budgets_on: None,
    team_id: str | None,
    toggle: bool | None,
    expect_user_spend: bool,
) -> None:
    _ = native_budgets_on
    force_ledger_windows(monkeypatch)
    _set_toggle(monkeypatch, toggle)
    user_win_key: Final = user_window_counter("user-1", "7d")
    store: Final[SpendCounterStore] = rust_memory_store(
        monkeypatch,
        {
            "spend:key:hashed": 0.0,
            "spend:team:team-1": 0.0,
            "spend:team_member:user-1:team-1": 0.0,
            "spend:user:user-1": 0.0,
            user_win_key: 0.0,
        }
    )
    monkeypatch.setattr(ps, "spend_counter_store", store)
    user_cache: Final = UserApiKeyCache()
    user_cache.set_cache(
        key=AuthObject.user("user-1"),
        value=LiteLLM_UserTable(
            user_id="user-1",
            spend=0.0,
            budget_limits=[
                {
                    "budget_duration": "7d",
                    "max_budget": 10.0,
                    "spend": 0.0,
                    "reset_at": _WINDOW_RESET.isoformat(),
                }
            ],
        ),
    )
    monkeypatch.setattr(ps, "user_api_key_cache", user_cache)
    monkeypatch.setattr(ps, "prisma_client", None)

    await ps.increment_spend_counters(
        token="hashed",
        team_id=team_id,
        user_id="user-1",
        response_cost=2.5,
    )

    assert store.get_local("spend:key:hashed") == pytest.approx(2.5)
    assert store.get_local("spend:user:user-1") == pytest.approx(2.5 if expect_user_spend else 0.0)
    assert store.get_local(user_win_key) == pytest.approx(2.5 if expect_user_spend else 0.0)
    if team_id is not None:
        assert store.get_local("spend:team:team-1") == pytest.approx(2.5)
        assert store.get_local("spend:team_member:user-1:team-1") == pytest.approx(2.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_window"),
    [
        ("team-1", None, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_accounting_window_keys_omits_user_windows_for_exempt_team_keys(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    toggle: bool | None,
    expect_user_window: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)
    user_cache: Final = UserApiKeyCache()
    user_cache.set_cache(
        key=AuthObject.user("user-1"),
        value=LiteLLM_UserTable(
            user_id="user-1",
            spend=0.0,
            budget_limits=[
                {
                    "budget_duration": "7d",
                    "max_budget": 10.0,
                    "spend": 0.0,
                    "reset_at": _WINDOW_RESET.isoformat(),
                }
            ],
        ),
    )
    user_cache.set_cache(
        key=AuthObject.team("team-1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="team-1",
            spend=0.0,
            budget_limits=[
                {
                    "budget_duration": "7d",
                    "max_budget": 100.0,
                    "spend": 0.0,
                    "reset_at": _WINDOW_RESET.isoformat(),
                }
            ],
        ),
    )
    monkeypatch.setattr(ps, "user_api_key_cache", user_cache)
    monkeypatch.setattr(ps, "prisma_client", None)

    windows: Final = await ps.accounting_window_keys(
        token=None,
        team_id=team_id,
        user_id="user-1",
    )
    entity_types: Final = {row["entity_type"] for row in windows}

    assert ("user" in entity_types) is expect_user_window
    if team_id is not None:
        assert "team" in entity_types


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_cache_bumped"),
    [
        ("team-1", None, False),
        ("team-1", False, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_update_cache_skips_user_spend_for_exempt_team_keys(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    toggle: bool | None,
    expect_user_cache_bumped: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)
    fake_auth: Final = FakeAuthCache()
    cache, _ = shared_cache(fake_auth)
    cache.set_cache(key=AuthObject.user("user-1"), value=LiteLLM_UserTable(user_id="user-1", spend=1.0))
    cache.set_cache(
        key=AuthObject.team("team-1"),
        value=LiteLLM_TeamTableCachedObj(team_id="team-1", spend=2.0),
    )
    cache.set_cache(
        key=AuthObject.end_user("eu-1"),
        value=LiteLLM_EndUserTable(user_id="eu-1", spend=3.0, blocked=False),
    )
    monkeypatch.setattr(ps, "user_api_key_cache", cache)

    await ps.update_cache(
        token=None,
        user_id="user-1",
        end_user_id="eu-1",
        response_cost=4.0,
        team_id=team_id,
        parent_otel_span=None,
    )

    user_row: Final = cache.get_cache(key=AuthObject.user("user-1"), model_type=LiteLLM_UserTable)
    assert isinstance(user_row, LiteLLM_UserTable)
    assert user_row.spend == pytest.approx(5.0 if expect_user_cache_bumped else 1.0)
    end_user_row: Final = cache.get_cache(key=AuthObject.end_user("eu-1"), model_type=LiteLLM_EndUserTable)
    assert isinstance(end_user_row, LiteLLM_EndUserTable)
    assert end_user_row.spend == pytest.approx(7.0)
    if team_id is not None:
        team_row: Final = cache.get_cache(key=AuthObject.team("team-1"), model_type=LiteLLM_TeamTableCachedObj)
        assert isinstance(team_row, LiteLLM_TeamTableCachedObj)
        assert team_row.spend == pytest.approx(6.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_db_update"),
    [
        ("team-1", None, False),
        ("team-1", False, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_update_user_db_skips_user_row_for_exempt_team_keys_while_keeping_proxy_budget_and_end_user(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    toggle: bool | None,
    expect_user_db_update: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)
    monkeypatch.setattr(litellm, "max_budget", 100.0)
    writer: Final = DBSpendUpdateWriter()
    prisma_client: Final = MagicMock()

    await writer._update_user_db(
        response_cost=3.5,
        user_id="user-1",
        prisma_client=prisma_client,
        litellm_proxy_budget_name="litellm-proxy-budget",
        end_user_id="eu-1",
        team_id=team_id,
    )

    queued: Final = await writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    queued_pairs: Final = {(item["entity_type"], item["entity_id"]) for item in queued}

    assert ((Litellm_EntityType.USER, "user-1") in queued_pairs) is expect_user_db_update
    assert (Litellm_EntityType.USER, "litellm-proxy-budget") in queued_pairs
    assert (Litellm_EntityType.END_USER, "eu-1") in queued_pairs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "toggle", "expect_user_committed_key"),
    [
        ("team-1", None, False),
        ("team-1", True, True),
        (None, None, True),
    ],
)
async def test_carry_committed_budget_spend_omits_user_counter_for_exempt_team_keys(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    toggle: bool | None,
    expect_user_committed_key: bool,
) -> None:
    _set_toggle(monkeypatch, toggle)
    token: Final = UserAPIKeyAuth(token="hashed-key", team_id=team_id, user_id="user-1", max_budget=50.0)
    team_obj: Final = LiteLLM_TeamTable(team_id=team_id, max_budget=100.0) if team_id is not None else None
    user_obj: Final = LiteLLM_UserTable(user_id="user-1", max_budget=25.0)

    await carry_committed_budget_spend(
        valid_token=token,
        team_object=team_obj,
        user_object=user_obj,
        end_user_object=None,
        read_committed=None,
    )

    assert token.committed_budget_spend is not None
    tracked: Final = set(token.committed_budget_spend.counter_keys.tracked())
    assert ("spend:user:user-1" in tracked) is expect_user_committed_key
    if team_id is not None:
        assert "spend:team:team-1" in tracked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toggle", "expect_personal_only_filter"),
    [
        (None, True),
        (False, True),
        (True, False),
    ],
)
async def test_user_window_seed_and_reseed_from_spend_logs_exclude_team_keys_by_default(
    monkeypatch: pytest.MonkeyPatch,
    toggle: bool | None,
    expect_personal_only_filter: bool,
) -> None:
    from unittest.mock import AsyncMock

    from litellm.proxy.db.budget_window_spend_writer import spend_logs_seed_totals
    from litellm.proxy.db.spend_counter_reseed import SpendCounterReseed

    _set_toggle(monkeypatch, toggle)

    captured_sql: list[str] = []

    async def fake_query(query: str, *args: object) -> tuple[dict[str, float], ...]:
        _ = args
        captured_sql.append(query)
        return ({"total": 1.0, "before_batch": 1.0},)

    await spend_logs_seed_totals(
        prisma_client=MagicMock(),
        entity_type="user",
        entity_id="user-1",
        window_start=_WINDOW_RESET,
        batch_started_at=_WINDOW_RESET,
        query=fake_query,
    )
    assert len(captured_sql) == 1
    assert ("team_id IS NULL OR team_id = ''" in captured_sql[0]) is expect_personal_only_filter

    captured_where: list[dict[str, object]] = []

    async def fake_group_by(**kwargs: object) -> list[dict[str, object]]:
        where_arg = kwargs["where"]
        assert isinstance(where_arg, dict)
        captured_where.append(where_arg)
        return [{"_sum": {"spend": 1.0}}]

    fake_prisma: Final = MagicMock()
    fake_prisma.db.litellm_spendlogs.group_by = AsyncMock(side_effect=fake_group_by)

    result: Final = await SpendCounterReseed.window_from_spend_logs(
        prisma_client=fake_prisma,
        entity_type="User",
        entity_id="user-1",
        window_start=_WINDOW_RESET,
    )
    assert result == pytest.approx(1.0)
    assert len(captured_where) == 1
    if expect_personal_only_filter:
        assert captured_where[0].get("OR") == [{"team_id": None}, {"team_id": ""}]
    else:
        assert "OR" not in captured_where[0]
