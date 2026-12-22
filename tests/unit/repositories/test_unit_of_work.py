from dataclasses import fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Tuple

import pytest

from litellm.repositories.unit_of_work import (
    LinkedSpendResetWrites,
    SpendResetWrites,
    budget_cascade_unit_of_work,
    customer_spend_reset_unit_of_work,
    enduser_spend_reset_unit_of_work,
    spend_reset_unit_of_work,
)


class FakeBatchTable:
    def __init__(self, table_name: str, calls: List[Tuple[str, Dict[str, Any], Dict[str, Any]]]):
        self._table_name = table_name
        self._calls = calls

    def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> None:
        self._calls.append((self._table_name, dict(where), dict(data)))

    def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> None:
        self._calls.append((f"{self._table_name}.update_many", dict(where), dict(data)))


class FakeBatch:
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

    async with spend_reset_unit_of_work(lambda: batch) as uow:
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
    assert [
        call[2]["args"][:4] + (call[2]["args"][5], call[2]["args"][7])
        for call in batch.calls
        if call[0] == "execute_raw"
    ] == [
        ("tok-1", "2026-08-03T12:00:00.000000", "1.5", None, "50.0", "30d"),
        ("user-1", "2026-08-03T12:00:00.000000", "2.5", None, None, None),
    ]
    assert [call for call in batch.calls if call[0] != "execute_raw"] == [
        (
            "litellm_teamtable.update_many",
            {"team_id": "team-1", "budget_reset_at": None, "budget_duration": None},
            {"spend": {"decrement": 0.0}, "budget_reset_at": None},
        ),
    ]


async def test_raising_inside_block_skips_commit():
    batch = FakeBatch()

    async def _blow_up_mid_transaction():
        async with spend_reset_unit_of_work(lambda: batch) as uow:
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

    async with spend_reset_unit_of_work(lambda: batch):
        pass

    assert batch.commit_count == 1
    assert batch.calls == []


async def test_budget_cascade_dependents_and_window_advance_share_one_batch():
    batch = FakeBatch()
    reset_at = datetime(2026, 8, 3, 12, 0, tzinfo=timezone.utc)
    linked = {"budget_id": {"in": ["budget-1"]}}

    async with budget_cascade_unit_of_work(lambda: batch) as uow:
        uow.team_memberships.queue_spend_zero(where=linked)
        uow.keys.queue_spend_zero(where=linked)
        uow.organizations.queue_spend_zero(where=linked)
        uow.tags.queue_spend_zero(where=linked)
        uow.model_access_groups.queue_spend_zero(where=linked)
        uow.projects.queue_spend_zero(where=linked)
        uow.budgets.queue_window_advance(budget_id="budget-1", budget_reset_at=reset_at)
        assert batch.commit_count == 0

    assert batch.commit_count == 1
    assert batch.calls == [
        ("litellm_teammembership.update_many", linked, {"spend": 0}),
        ("litellm_verificationtoken.update_many", linked, {"spend": 0}),
        ("litellm_organizationtable.update_many", linked, {"spend": 0}),
        ("litellm_tagtable.update_many", linked, {"spend": 0}),
        ("litellm_modelaccessgroupbudgettable.update_many", linked, {"spend": 0}),
        ("litellm_projecttable.update_many", linked, {"spend": 0}),
        (
            "litellm_budgettable.update_many",
            {"budget_id": "budget-1"},
            {"budget_reset_at": reset_at, "budget_reset_count": {"increment": 1}},
        ),
    ]


async def test_enduser_page_commits_on_its_own_batch():
    """One tier can gate millions of end users, so a page of them lands in its
    own transaction instead of riding the cascade's."""
    batch = FakeBatch()
    window = "tier-1:4"
    not_reset_in_window = {"OR": [{"spend_reset_window": None}, {"spend_reset_window": {"not": window}}]}

    async with enduser_spend_reset_unit_of_work(lambda: batch) as uow:
        uow.resets.queue_spend_zero(
            where={"user_id": {"in": ["enduser-1", "enduser-2"]}, "spend": {"gt": 0}}, window=window
        )
        uow.resets.queue_spend_decrement(
            where={"user_id": {"in": ["enduser-3"]}, "spend": {"gt": 5.0}}, amount=5.0, window=window
        )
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
            {"AND": [{"user_id": {"in": ["enduser-3"]}, "spend": {"gt": 5.0}}, not_reset_in_window]},
            {"spend": {"decrement": 5.0}, "spend_reset_window": window},
        ),
    ]


async def test_linked_and_end_user_lifetime_repairs_are_queued_ahead_of_their_resets():
    cascade_batch = FakeBatch()
    async with budget_cascade_unit_of_work(lambda: cascade_batch) as cascade:
        cascade.lifetime.queue_linked_repair(["budget-1"])
        cascade.organizations.queue_spend_zero(where={"budget_id": "budget-1"})
    assert cascade_batch.calls[-1][0] == "litellm_organizationtable.update_many"
    repairs = cascade_batch.calls[:-1]
    assert repairs and all(call[0] == "execute_raw" and call[2] == {"args": (["budget-1"],)} for call in repairs)

    page_batch = FakeBatch()
    async with enduser_spend_reset_unit_of_work(lambda: page_batch) as page:
        page.lifetime.queue_end_user_repair(["enduser-1"])
        page.resets.queue_spend_zero(where={"user_id": {"in": ["enduser-1"]}}, window=None)
    assert [call[0] for call in page_batch.calls] == ["execute_raw", "litellm_endusertable.update_many"]
    assert page_batch.calls[0][2] == {"args": (["enduser-1"],)}


async def test_budget_window_advance_tolerates_a_tier_deleted_mid_chunk():
    """A tier deleted between the read and the commit must not abort the batch:
    ``update`` raises P2025 on a missing row and takes every other write in the
    chunk down with it, while ``update_many`` just matches nothing."""
    batch = FakeBatch()

    async with budget_cascade_unit_of_work(lambda: batch) as uow:
        uow.budgets.queue_window_advance(budget_id="budget-1", budget_reset_at=datetime.now(timezone.utc))

    assert [call[0] for call in batch.calls] == ["litellm_budgettable.update_many"]


async def test_every_cascade_dependent_writes_to_its_own_table_on_the_one_batch():
    """Walks the dataclass instead of naming tables, so a dependent added to
    BudgetCascadeUnitOfWork later cannot go uncovered.

    The named test above only proves the tables it lists, and an unbound
    dependent surfaces as an AttributeError from whichever tests happen to
    open a cascade. This pins the real contract: every field writes, each to a
    distinct table, all on the same batch.
    """
    reset_at = datetime(2026, 8, 3, 12, 0, tzinfo=timezone.utc)
    batches: List[FakeBatch] = []

    def _new_batch() -> FakeBatch:
        # Fresh per call like db.batch_(), unlike the `lambda: batch` above: a
        # second transaction would otherwise alias onto the first and hide.
        batches.append(FakeBatch())
        return batches[-1]

    async with budget_cascade_unit_of_work(_new_batch) as uow:
        uow.row_locks.queue_row_locks(["budget-1"])
        writes = [getattr(uow, field.name) for field in fields(uow) if field.name not in ("row_locks", "lifetime")]
        for write in writes:
            if isinstance(write, SpendResetWrites):
                write.queue_spend_zero(where={"budget_id": "budget-1"})
            else:
                write.queue_window_advance(budget_id="budget-1", budget_reset_at=reset_at)

    assert len(batches) == 1, "the cascade must open exactly one transaction"
    batch = batches[0]
    table_writes = [call for call in batch.calls if call[0] != "execute_raw"]
    assert len(table_writes) == len(writes), "a dependent bound to a batch of its own would not land here"
    assert len({call[0] for call in table_writes}) == len(writes), "two dependents share one table"
    assert [call[0] for call in batch.calls].count("execute_raw") > 0, "the row locks share the cascade's batch"
    assert batch.commit_count == 1


async def test_budget_cascade_raising_inside_block_skips_commit():
    """A failure part-way through must leave budget_reset_at where it was, so
    the tier is still due on the next tick."""
    batch = FakeBatch()

    async def _blow_up_mid_transaction():
        async with budget_cascade_unit_of_work(lambda: batch) as uow:
            uow.team_memberships.queue_spend_zero(where={"budget_id": {"in": ["budget-1"]}})
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await _blow_up_mid_transaction()

    assert batch.commit_count == 0


async def test_membership_total_spend_repair_is_queued_on_the_cascade_batch_ahead_of_the_reset():
    batch = FakeBatch()

    async with budget_cascade_unit_of_work(lambda: batch) as uow:
        uow.team_memberships.queue_total_spend_repair(["budget-1", "budget-2"])
        uow.team_memberships.queue_spend_zero(where={"budget_id": "budget-1"})
        assert batch.commit_count == 0

    assert batch.commit_count == 1
    repair, reset = batch.calls
    assert repair[0] == "execute_raw"
    assert repair[2] == {"args": (["budget-1", "budget-2"],)}
    assert reset == ("litellm_teammembership.update_many", {"budget_id": "budget-1"}, {"spend": 0})


@pytest.mark.asyncio
async def test_customer_page_resets_commit_on_their_own_batch_against_the_named_table():
    """A page of customer members or teams lands in its own commit, apart from the
    budget cascade, so a statement never grows with the rows a template governs.
    Like an end-user page, it stamps the window it closes and skips rows already stamped."""
    batch = FakeBatch()
    window = "tier-1:4"
    not_reset_in_window = {"OR": [{"spend_reset_window": None}, {"spend_reset_window": {"not": window}}]}
    async with customer_spend_reset_unit_of_work(lambda: batch, "litellm_customermembertable") as writes:
        writes.queue_spend_zero(
            where={"customer_member_id": {"in": ["m-1"]}, "spend": {"gt": 0, "lte": 10.0}}, window=window
        )
        writes.queue_spend_decrement(
            where={"customer_member_id": {"in": ["m-1"]}, "spend": {"gt": 10.0}}, amount=10.0, window=window
        )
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


@pytest.mark.asyncio
async def test_budget_cascade_no_longer_writes_customer_teams_or_members():
    """Their resets moved to the paged walk, so the cascade's transaction neither locks nor touches those tables."""
    batch = FakeBatch()
    async with budget_cascade_unit_of_work(lambda: batch) as uow:
        uow.row_locks.queue_row_locks(["budget-1"])
        assert not hasattr(uow, "customer_members") and not hasattr(uow, "customer_teams")

    locked_tables = [call[1]["query"].split('"')[1] for call in batch.calls if call[0] == "execute_raw"]
    assert "LiteLLM_CustomerOrganizationTable" in locked_tables
    assert "LiteLLM_CustomerTeamTable" not in locked_tables and "LiteLLM_CustomerMemberTable" not in locked_tables
