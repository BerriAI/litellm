from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Tuple

import pytest

from litellm.repositories.unit_of_work import (
    budget_cascade_unit_of_work,
    customer_spend_reset_unit_of_work,
    enduser_spend_reset_unit_of_work,
    spend_reset_unit_of_work,
)

pytestmark = pytest.mark.usefixtures("row_stores")


class FakeBatchTable:
    def __init__(self, table_name: str, calls: List[Tuple[str, Dict[str, Any], Dict[str, Any]]]):
        self._table_name = table_name
        self._calls = calls

    def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> None:
        self._calls.append((self._table_name, dict(where), dict(data)))

    def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> None:
        self._calls.append((f"{self._table_name}.update_many", dict(where), dict(data)))


class FakeBatch:
    @property
    def client(self) -> SimpleNamespace:
        return SimpleNamespace(db=SimpleNamespace(batch_=lambda: self))

    def __init__(self):
        self.calls: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        self.commit_count = 0
        self.litellm_verificationtoken = FakeBatchTable("litellm_verificationtoken", self.calls)
        self.litellm_usertable = FakeBatchTable("litellm_usertable", self.calls)
        self.litellm_teamtable = FakeBatchTable("litellm_teamtable", self.calls)
        self.litellm_budgettable = FakeBatchTable("litellm_budgettable", self.calls)
        self.litellm_teammembership = FakeBatchTable("litellm_teammembership", self.calls)
        self.litellm_organizationtable = FakeBatchTable("litellm_organizationtable", self.calls)
        self.litellm_tagtable = FakeBatchTable("litellm_tagtable", self.calls)
        self.litellm_modelaccessgroupbudgettable = FakeBatchTable("litellm_modelaccessgroupbudgettable", self.calls)
        self.litellm_projecttable = FakeBatchTable("litellm_projecttable", self.calls)
        self.litellm_endusertable = FakeBatchTable("litellm_endusertable", self.calls)
        self.litellm_customerorganizationtable = FakeBatchTable("litellm_customerorganizationtable", self.calls)
        self.litellm_customerteamtable = FakeBatchTable("litellm_customerteamtable", self.calls)
        self.litellm_customermembertable = FakeBatchTable("litellm_customermembertable", self.calls)

    def execute_raw(self, query: str, *args: object) -> None:
        self.calls.append(("execute_raw", {"query": query}, {"args": args}))

    async def commit(self) -> None:
        self.commit_count += 1


async def test_updates_across_tables_share_one_batch_and_commit_once():
    batch = FakeBatch()
    reset_at = datetime(2026, 8, 3, 12, 0, tzinfo=timezone.utc)

    async with spend_reset_unit_of_work(batch.client) as uow:
        uow.keys.queue_spend_reset(
            token="tok-1",
            budget_reset_at=reset_at,
            spend_decrement=1.5,
            expected_reset_at=None,
            expected_max_budget=50.0,
            expected_budget_duration="30d",
        )
        uow.users.queue_spend_reset(
            user_id="user-1",
            budget_reset_at=reset_at,
            spend_decrement=2.5,
            expected_reset_at=None,
            expected_max_budget=None,
            expected_budget_duration=None,
        )
        uow.teams.queue_spend_reset(
            team_id="team-1",
            budget_reset_at=None,
            spend_decrement=0.0,
            expected_reset_at=None,
            expected_max_budget=None,
            expected_budget_duration=None,
        )
        assert batch.commit_count == 0

    assert batch.commit_count == 1
    assert [(where, data["spend"], data["budget_reset_at"]) for _, where, data in batch.calls] == [
        ({"token": "tok-1", "budget_reset_at": None}, {"decrement": 1.5}, reset_at),
        ({"user_id": "user-1", "budget_reset_at": None}, {"decrement": 2.5}, reset_at),
        ({"team_id": "team-1", "budget_reset_at": None, "budget_duration": None}, {"decrement": 0.0}, None),
    ]


async def test_raising_inside_block_skips_commit():
    batch = FakeBatch()

    async def _blow_up_mid_transaction():
        async with spend_reset_unit_of_work(batch.client) as uow:
            uow.keys.queue_spend_reset(
                token="tok-1",
                budget_reset_at=None,
                spend_decrement=0.0,
                expected_reset_at=None,
                expected_max_budget=None,
                expected_budget_duration=None,
            )
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await _blow_up_mid_transaction()

    assert batch.commit_count == 0


async def test_empty_block_still_commits_the_batch():
    batch = FakeBatch()

    async with spend_reset_unit_of_work(batch.client):
        pass

    assert batch.commit_count == 1
    assert batch.calls == []


async def test_budget_cascade_dependents_and_window_advance_share_one_batch():
    batch = FakeBatch()
    reset_at = datetime(2026, 8, 3, 12, 0, tzinfo=timezone.utc)
    async with budget_cascade_unit_of_work(batch.client, ("budget-1",)) as uow:
        uow.team_memberships.queue_resets(("budget-1",), {})
        uow.keys.queue_resets(("budget-1",), {})
        uow.organizations.queue_resets(("budget-1",), {})
        uow.tags.queue_resets(("budget-1",), {})
        uow.model_access_groups.queue_resets(("budget-1",), {})
        uow.projects.queue_resets(("budget-1",), {})
        uow.customer_organizations.queue_resets(("budget-1",), {})
        uow.budgets.queue_window_advance(budget_id="budget-1", budget_reset_at=reset_at)
        assert batch.commit_count == 0
    assert batch.commit_count == 1
    assert {name for name, _, data in batch.calls if data.get("spend") == 0} == {
        "litellm_teammembership.update_many",
        "litellm_verificationtoken.update_many",
        "litellm_organizationtable.update_many",
        "litellm_tagtable.update_many",
        "litellm_modelaccessgroupbudgettable.update_many",
        "litellm_projecttable.update_many",
        "litellm_customerorganizationtable.update_many",
    }
    assert [data for _, _, data in batch.calls if "budget_reset_at" in data] == [
        {"budget_reset_at": reset_at, "budget_reset_count": {"increment": 1}}
    ]


async def test_enduser_page_commits_on_its_own_batch():
    """One tier can gate millions of end users, so a page of them lands in its
    own transaction instead of riding the cascade's."""
    batch = FakeBatch()
    window = "tier-1:4"
    not_reset_in_window = {"OR": [{"spend_reset_window": None}, {"spend_reset_window": {"not": window}}]}

    async with enduser_spend_reset_unit_of_work(batch.client) as writes:
        writes.queue_page(("enduser-1", "enduser-2"), None, window)
        writes.queue_page(("enduser-3",), 5.0, window)
        assert batch.commit_count == 0

    assert batch.commit_count == 1
    assert batch.calls == [
        (
            "litellm_endusertable.update_many",
            {"AND": [{"user_id": {"in": ["enduser-1", "enduser-2"]}, "spend": {"gt": 0}}, not_reset_in_window]},
            {"spend": 0, "spend_reset_window": window},
        ),
        (
            "litellm_endusertable.update_many",
            {"AND": [{"user_id": {"in": ["enduser-3"]}, "spend": {"gt": 0, "lte": 5.0}}, not_reset_in_window]},
            {"spend": 0, "spend_reset_window": window},
        ),
        (
            "litellm_endusertable.update_many",
            {"AND": [{"user_id": {"in": ["enduser-3"]}, "spend": {"gt": 5.0}}, not_reset_in_window]},
            {"spend": {"decrement": 5.0}, "spend_reset_window": window},
        ),
    ]


async def test_budget_cascade_raising_inside_block_skips_commit():
    """A failure part-way through must leave budget_reset_at where it was, so
    the tier is still due on the next tick."""
    batch = FakeBatch()

    async def _blow_up_mid_transaction():
        async with budget_cascade_unit_of_work(batch.client, ("budget-1",)) as uow:
            uow.team_memberships.queue_resets(("budget-1",), {})
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await _blow_up_mid_transaction()

    assert batch.commit_count == 0


async def test_customer_page_resets_commit_on_their_own_batch_against_the_named_table():
    """A page of customer members or teams lands in its own commit, apart from the
    budget cascade, so a statement never grows with the rows a template governs.
    Like an end-user page, it stamps the window it closes and skips rows already stamped."""
    batch = FakeBatch()
    window = "tier-1:4"
    not_reset_in_window = {"OR": [{"spend_reset_window": None}, {"spend_reset_window": {"not": window}}]}
    async with customer_spend_reset_unit_of_work(batch.client, "litellm_customermembertable") as writes:
        writes.queue_page(("m-1",), 10.0, window)
        assert batch.commit_count == 0

    assert batch.commit_count == 1
    assert batch.calls == [
        (
            "litellm_customermembertable.update_many",
            {"AND": [{"customer_member_id": {"in": ["m-1"]}, "spend": {"gt": 0, "lte": 10.0}}, not_reset_in_window]},
            {"spend": 0, "spend_reset_window": window},
        ),
        (
            "litellm_customermembertable.update_many",
            {"AND": [{"customer_member_id": {"in": ["m-1"]}, "spend": {"gt": 10.0}}, not_reset_in_window]},
            {"spend": {"decrement": 10.0}, "spend_reset_window": window},
        ),
    ]
