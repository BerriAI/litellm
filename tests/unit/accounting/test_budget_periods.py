import json
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import TypeAdapter

from litellm.accounting.budget_periods import (
    ProjectedDelivery,
    add_lifetime_spend,
    closed_customers,
    current_period_starts,
    current_window_starts,
    open_window_charges,
    served_at,
    split_closed_periods,
)
from litellm.accounting.delivery_projection import sum_contributions
from litellm.accounting.projection import Contribution, project
from litellm.accounting.snapshot import build_accounting_payload
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.utils import ModelResponse, Usage

_PERIOD_START: Final = datetime(2026, 11, 2, tzinfo=timezone.utc)
_KEY: Final = ("LiteLLM_VerificationToken", (("token", "key"),))
_TEAM: Final = ("LiteLLM_TeamTable", (("team_id", "team"),))
_CUSTOMER: Final = ("LiteLLM_EndUserTable", (("user_id", "customer"),))


def _delivery(served: datetime | None, spend: float, key: str = "key") -> ProjectedDelivery:
    row: Final = {
        "request_id": f"request-{spend}-{key}",
        "startTime": _PERIOD_START.isoformat(),
        "api_key": key,
        "team_id": "team",
        "spend": spend,
        "metadata": {"accounting_entities": {"api_key": key, "team_id": "team", "end_user": "customer"}},
    }
    return ProjectedDelivery(served, project(row))


_WINDOW: Final = (("entity_type", "key"), ("entity_id", "key"), ("window_duration", "1d"))


def _window_delivery(served: datetime | None, stamped: datetime) -> ProjectedDelivery:
    row: Final = {
        "request_id": f"request-{stamped.isoformat()}",
        "startTime": _PERIOD_START.isoformat(),
        "api_key": "key",
        "spend": 0.25,
        "metadata": {
            "accounting_entities": {"api_key": "key"},
            "accounting_windows": [
                {
                    "entity_type": "key",
                    "entity_id": "key",
                    "window_duration": "1d",
                    "window_start": stamped.isoformat(),
                    "reset_at": (stamped + timedelta(days=1)).isoformat(),
                }
            ],
        },
    }
    return ProjectedDelivery(served, project(row))


def _transaction(
    clocks: Mapping[str, tuple[Mapping[str, object], ...]],
    tiers: tuple[Mapping[str, object], ...] = (),
) -> MagicMock:
    async def query(statement: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if statement.lstrip().startswith("INSERT"):
            created: Final = TypeAdapter(tuple[dict[str, str], ...]).validate_json(str(args[0]))
            return tuple(
                {"k0": row["user_id"], "budget_period_start": row["budget_period_start"], "never_reset": True}
                for row in created
            )
        if "AS charge(user_id, token)" in statement:
            return tiers
        first_table: Final = re.search(r'"(LiteLLM_\w+)"', statement)
        return clocks.get(first_table.group(1), ()) if first_table else ()

    transaction: Final = MagicMock()
    transaction.query_raw = AsyncMock(side_effect=query)
    return transaction


def _spend(contributions: tuple[Contribution, ...]) -> Mapping[tuple[str, tuple[tuple[str, str], ...]], float]:
    return {(item.table, item.key): float(dict(item.increments).get("spend", 0)) for item in contributions}


@pytest.mark.parametrize(
    ("served", "closed"),
    [
        (_PERIOD_START - timedelta(microseconds=1), True),
        (_PERIOD_START, False),
        (_PERIOD_START + timedelta(hours=1), False),
        (None, False),
    ],
    ids=["before-the-period", "at-its-start", "inside-it", "unknown-time"],
)
def test_only_a_charge_served_before_its_entitys_period_start_leaves_that_entitys_period_spend(
    served: datetime | None, closed: bool
) -> None:
    delivery: Final = _delivery(served, 0.25)

    charges: Final = split_closed_periods((delivery,), {_KEY: _PERIOD_START})

    current: Final = _spend(charges.current)
    assert current[_KEY] == (0 if closed else 0.25)
    assert current[_TEAM] == 0.25, "an entity without a budget period keeps every charge"
    assert _spend(charges.closed) == ({_KEY: 0.25} if closed else {})
    unchanged: Final = tuple(
        item for item in delivery.contributions if item.table not in (_KEY[0], _TEAM[0], _CUSTOMER[0])
    )
    assert unchanged and all(item in charges.current for item in unchanged), "daily rows keep every charge"


def test_each_delivery_is_judged_by_its_own_served_time() -> None:
    late: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)
    current: Final = _delivery(_PERIOD_START + timedelta(hours=1), 0.5)

    charges: Final = split_closed_periods((late, current), {_KEY: _PERIOD_START, _TEAM: _PERIOD_START})

    totals: Final = _spend(sum_contributions(charges.current))
    assert (totals[_KEY], totals[_TEAM]) == (0.5, 0.5)
    assert _spend(sum_contributions(charges.closed)) == {_KEY: 0.25, _TEAM: 0.25}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "endTime": "2026-11-02T00:00:10+00:00"},
            datetime(2026, 11, 2, 0, 0, 10, tzinfo=timezone.utc),
        ),
        (
            {"startTime": "2026-11-01T23:57:00+00:00", "request_duration_ms": 300000},
            datetime(2026, 11, 2, 0, 2, tzinfo=timezone.utc),
        ),
        ({"startTime": "2026-11-01T23:59:50+00:00"}, datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc)),
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "request_duration_ms": "unknown"},
            datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc),
        ),
        (
            {"startTime": "2026-11-01T23:59:50+00:00", "request_duration_ms": -5000},
            datetime(2026, 11, 1, 23, 59, 50, tzinfo=timezone.utc),
        ),
        ({"endTime": "2026-11-02T08:00:00+08:00"}, datetime(2026, 11, 2, tzinfo=timezone.utc)),
        ({"endTime": "2026-11-02T00:00:10"}, datetime(2026, 11, 2, 0, 0, 10, tzinfo=timezone.utc)),
        ({"endTime": "not a time"}, None),
        ({}, None),
    ],
    ids=[
        "request-end",
        "start-plus-duration",
        "start-without-duration",
        "unparseable-duration",
        "negative-duration",
        "other-offset",
        "naive-is-utc",
        "unparseable",
        "missing",
    ],
)
def test_a_charge_is_served_when_its_request_ended(row: Mapping[str, object], expected: datetime | None) -> None:
    assert served_at(row) == expected


def test_a_stored_charge_whose_request_has_no_duration_is_served_when_its_request_ended() -> None:
    ended: Final = _PERIOD_START + timedelta(seconds=10)
    payload: Final = get_logging_payload(
        kwargs={
            "model": "served-model",
            "custom_llm_provider": "openai",
            "call_type": "acompletion",
            "litellm_call_id": "served-request",
            "litellm_params": {"metadata": {"user_api_key": "key", "status": "success"}},
        },
        response_obj=ModelResponse(
            id="served-request", model="served-model", usage=Usage(prompt_tokens=10, completion_tokens=5)
        ),
        start_time=datetime(2026, 11, 1, 23, 59, 50),
        end_time=ended,
    )
    accounting: Final = build_accounting_payload(
        {**payload, "spend": 0.5}, entities={}, model_access_groups=(), windows=(), router=lambda: None
    )
    stored: Final = TypeAdapter(dict[str, object]).validate_json(json.dumps(accounting, default=str))
    assert payload["request_duration_ms"] is None
    assert served_at(stored) == ended


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorded_start", "team_start"),
    [
        (_PERIOD_START, _PERIOD_START),
        (_PERIOD_START.replace(tzinfo=None), _PERIOD_START),
        (datetime(2026, 11, 2, 8, tzinfo=timezone(timedelta(hours=8))), _PERIOD_START),
        (None, None),
    ],
    ids=["recorded-reset", "naive-is-utc", "other-offset", "never-reset"],
)
async def test_a_period_starts_where_the_locked_row_records_its_last_reset(
    recorded_start: datetime | None, team_start: datetime | None
) -> None:
    transaction: Final = _transaction(
        {
            "LiteLLM_VerificationToken": ({"k0": "key", "budget_period_start": _PERIOD_START},),
            "LiteLLM_TeamTable": ({"k0": "team", "budget_period_start": recorded_start},),
        }
    )

    starts: Final = await current_period_starts(transaction, (_delivery(None, 0.25),), False, None)

    assert starts.entities == ({_KEY: _PERIOD_START, _TEAM: team_start} if team_start else {_KEY: _PERIOD_START})


@pytest.mark.asyncio
async def test_with_rollover_on_a_charge_served_before_the_recorded_reset_still_counts_in_the_period() -> None:
    transaction: Final = _transaction(
        {"LiteLLM_VerificationToken": ({"k0": "key", "budget_period_start": _PERIOD_START},)}
    )
    delivery: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)

    starts: Final = await current_period_starts(transaction, (delivery,), True, None)

    assert _spend(split_closed_periods((delivery,), starts.entities).current)[_KEY] == 0.25



def _tier(budget_id: str, period_start: datetime | None) -> Mapping[str, object]:
    return {
        "user_id": "customer",
        "budget_id": budget_id,
        "budget_duration": "1d",
        "budget_reset_at": datetime.now(timezone.utc) + timedelta(days=1),
        "budget_period_start": period_start,
    }


def _created_customers(transaction: MagicMock) -> list[object]:
    return [
        json.loads(str(call.args[1]))
        for call in transaction.query_raw.await_args_list
        if str(call.args[0]).lstrip().startswith("INSERT")
    ]


@pytest.mark.asyncio
async def test_a_customer_with_no_row_is_created_in_the_latest_period_of_the_tiers_that_reset_it() -> None:
    """A customer's row is created by its first delivered charge, so no reset saw it. Each key tier that charged it
    resets it, so its period is the one the latest of their resets started."""
    transaction: Final = _transaction(
        {}, (_tier("first", _PERIOD_START - timedelta(days=1)), _tier("second", _PERIOD_START))
    )
    deliveries: Final = (
        _delivery(_PERIOD_START - timedelta(hours=1), 0.25, "first-key"),
        _delivery(_PERIOD_START + timedelta(hours=1), 0.5, "second-key"),
    )

    starts: Final = await current_period_starts(transaction, deliveries, False, None)
    charges: Final = split_closed_periods(deliveries, starts.entities)

    assert starts.entities[_CUSTOMER] == _PERIOD_START
    assert _created_customers(transaction) == [
        [{"user_id": "customer", "budget_period_start": _PERIOD_START.replace(tzinfo=None).isoformat()}]
    ]
    assert sum(float(dict(item.increments)["spend"]) for item in charges.current if item.table == _CUSTOMER[0]) == 0.5
    assert closed_customers(charges, starts.never_reset_customers) == ("customer",)


@pytest.mark.parametrize(
    ("rows", "tiers"),
    [
        (({"k0": "customer", "budget_period_start": None, "uncharged": False},), (_tier("default", _PERIOD_START),)),
        ((), (_tier("default", None),)),
        ((), ()),
    ],
    ids=["charged-row-without-a-start", "tier-never-reset", "no-tier"],
)
@pytest.mark.asyncio
async def test_a_late_customer_charge_counts_when_neither_its_row_nor_a_new_rows_tier_records_a_reset(
    rows: tuple[Mapping[str, object], ...], tiers: tuple[Mapping[str, object], ...]
) -> None:
    """A charged row keeps its own start even without one, since a row moved onto the tier keeps the period its own
    last reset started, and a row created on a tier that never reset has no closed period."""
    transaction: Final = _transaction({"LiteLLM_EndUserTable": rows}, tiers)
    delivery: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)

    starts: Final = await current_period_starts(transaction, (delivery,), False, "default")
    charges: Final = split_closed_periods((delivery,), starts.entities)

    assert _CUSTOMER not in starts.entities
    assert _created_customers(transaction) == []
    assert _spend(charges.current)[_CUSTOMER] == 0.25
    assert closed_customers(charges, starts.never_reset_customers) == ()


@pytest.mark.asyncio
async def test_a_customer_an_admin_created_that_nothing_has_charged_starts_in_its_tiers_current_period() -> None:
    """Nothing reset the row, which has no budget of its own, so its first charge is judged like the first charge
    of a customer its delivery creates."""
    transaction: Final = _transaction(
        {"LiteLLM_EndUserTable": ({"k0": "customer", "budget_period_start": None, "uncharged": True},)},
        (_tier("key-tier", _PERIOD_START),),
    )
    delivery: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)

    starts: Final = await current_period_starts(transaction, (delivery,), False, None)
    charges: Final = split_closed_periods((delivery,), starts.entities)

    assert starts.entities[_CUSTOMER] == _PERIOD_START
    assert _created_customers(transaction) == [
        [{"user_id": "customer", "budget_period_start": _PERIOD_START.replace(tzinfo=None).isoformat()}]
    ]
    assert _spend(charges.current)[_CUSTOMER] == 0
    assert closed_customers(charges, starts.never_reset_customers) == ("customer",)



@pytest.mark.parametrize(
    ("never_reset", "dropped"),
    [(False, ()), (True, ("customer",))],
    ids=["row-a-reset-wrote", "row-created-after-the-reset"],
)
@pytest.mark.asyncio
async def test_only_a_customer_whose_row_no_reset_wrote_has_its_counter_dropped_for_a_charge_kept_out_of_its_period(
    never_reset: bool, dropped: tuple[str, ...]
) -> None:
    """A reset dropped the counter of every row it wrote, so that counter holds only charges served after it, which
    a late charge from the closed period must not take with it."""
    transaction: Final = _transaction(
        {
            "LiteLLM_EndUserTable": (
                {"k0": "customer", "budget_period_start": _PERIOD_START, "uncharged": False, "never_reset": never_reset},
            )
        }
    )
    delivery: Final = _delivery(_PERIOD_START - timedelta(hours=1), 0.25)

    starts: Final = await current_period_starts(transaction, (delivery,), False, None)
    charges: Final = split_closed_periods((delivery,), starts.entities)

    assert _spend(charges.current)[_CUSTOMER] == 0
    assert closed_customers(charges, starts.never_reset_customers) == dropped


@pytest.mark.asyncio
async def test_a_charge_kept_out_of_its_period_still_adds_to_the_key_and_team_member_lifetime_spend() -> None:
    row: Final = {
        "request_id": "request",
        "startTime": _PERIOD_START.isoformat(),
        "api_key": "key",
        "user": "user",
        "team_id": "team",
        "spend": 0.25,
        "metadata": {"accounting_entities": {"api_key": "key", "user": "user", "team_id": "team"}},
    }
    delivery: Final = ProjectedDelivery(_PERIOD_START - timedelta(hours=1), project(row))
    starts: Final = {(item.table, item.key): _PERIOD_START for item in delivery.contributions}
    transaction: Final = MagicMock()
    transaction.execute_raw = AsyncMock()

    await add_lifetime_spend(transaction, sum_contributions(split_closed_periods((delivery,), starts).closed))

    assert [json.loads(call.args[1]) for call in transaction.execute_raw.await_args_list] == [
        [{"token": "key", "cost": 0.25}],
        [{"team_id": "team", "user_id": "user", "cost": 0.25}],
    ]


_CLOSED_WINDOW: Final = _PERIOD_START - timedelta(days=1)
_NEXT_WINDOW: Final = _PERIOD_START + timedelta(days=1)


@pytest.mark.parametrize(
    ("served", "stamped", "counted_in"),
    [
        (_PERIOD_START - timedelta(microseconds=1), _CLOSED_WINDOW, None),
        (_PERIOD_START - timedelta(microseconds=1), _PERIOD_START, None),
        (_PERIOD_START, _CLOSED_WINDOW, (_PERIOD_START, None)),
        (_PERIOD_START + timedelta(seconds=30), _CLOSED_WINDOW, (_PERIOD_START, None)),
        (_PERIOD_START + timedelta(seconds=30), _PERIOD_START, (_PERIOD_START, _NEXT_WINDOW)),
        (_NEXT_WINDOW + timedelta(seconds=30), _NEXT_WINDOW, (_NEXT_WINDOW, _NEXT_WINDOW + timedelta(days=1))),
        (None, _CLOSED_WINDOW, (_CLOSED_WINDOW, _PERIOD_START)),
    ],
    ids=[
        "served-before-the-window",
        "served-before-the-window-stamped-with-it",
        "served-at-its-start-stamped-with-the-closed-one",
        "served-inside-it-stamped-with-the-closed-one",
        "served-inside-it",
        "served-in-a-window-the-row-has-not-rolled-to",
        "unknown-time",
    ],
)
def test_a_window_charge_counts_in_the_window_it_was_served_in(
    served: datetime | None, stamped: datetime, counted_in: tuple[datetime, datetime | None] | None
) -> None:
    charges: Final = open_window_charges((_window_delivery(served, stamped),), {_WINDOW: _PERIOD_START})

    assert [
        (dict(item.values)["window_start"], dict(item.values)["reset_at"], dict(item.increments)["spend"])
        for item in charges
    ] == (
        []
        if counted_in is None
        else [(counted_in[0].isoformat(), counted_in[1] and counted_in[1].isoformat(), 0.25)]
    )


def test_a_window_charge_without_a_row_keeps_its_stamp_and_entity_charges_are_left_out() -> None:
    delivery: Final = _window_delivery(_PERIOD_START + timedelta(seconds=30), _CLOSED_WINDOW)

    charges: Final = open_window_charges((delivery,), {})

    assert charges == tuple(item for item in delivery.contributions if item.table == "LiteLLM_BudgetWindowSpend")
    assert len(charges) == 1


@pytest.mark.asyncio
async def test_a_window_starts_where_its_row_holds_it_now_read_as_utc() -> None:
    transaction: Final = _transaction(
        {
            "LiteLLM_BudgetWindowSpend": (
                {"entity_type": "key", "entity_id": "key", "window_duration": "1d", "window_start": datetime(2026, 11, 2)},
            )
        }
    )

    starts: Final = await current_window_starts(transaction, (_window_delivery(None, _CLOSED_WINDOW),))

    assert starts == {_WINDOW: _PERIOD_START}


@pytest.mark.asyncio
async def test_a_batch_without_window_charges_reads_no_window_rows() -> None:
    transaction: Final = _transaction({})

    starts: Final = await current_window_starts(transaction, (_delivery(None, 0.25),))

    assert starts == {}
    transaction.query_raw.assert_not_awaited()
