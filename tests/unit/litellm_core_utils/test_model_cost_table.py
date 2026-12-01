from datetime import datetime, timedelta, timezone
from typing import Final

import pytest

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.cost_calculator import cost_per_token
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.litellm_core_utils.llm_cost_calc.utils import generic_cost_per_token
from litellm.litellm_core_utils.model_cost_table import VersionCached, changed_in_place, priced_now, publish, write
from litellm.litellm_core_utils.per_call_pricing import per_call_model_info
from litellm.types.utils import Usage

pytestmark = pytest.mark.usefixtures("local_model_cost_map")


_MODEL: Final = "lit-table-model"


def _row(price: float) -> dict[str, object]:
    return {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": price, "output_cost_per_token": price}


def _billed() -> float:
    prompt, completion = cost_per_token(
        model=_MODEL, custom_llm_provider="openai", prompt_tokens=1, completion_tokens=0
    )
    return prompt + completion


def test_a_published_table_is_read_in_place_of_what_was_cached_for_the_one_before() -> None:
    publish({**litellm.model_cost, _MODEL: _row(1.0)})
    assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == 1.0
    assert _billed() == 1.0

    publish({**litellm.model_cost, _MODEL: _row(2.0)})

    assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == 2.0
    assert _billed() == 2.0


def test_rows_written_into_the_live_table_replace_a_cached_value_of_the_same_size() -> None:
    publish({**litellm.model_cost, _MODEL: _row(1.0)})
    assert _billed() == 1.0

    write(litellm.model_cost, {_MODEL: _row(3.0)})

    assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == 3.0
    assert _billed() == 3.0


def test_a_provider_changed_in_place_regroups_the_key_once_the_change_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "gpt-4o" not in model_cost_inputs.keys_in(litellm.model_cost, "lit-moved")

    monkeypatch.setitem(litellm.model_cost["gpt-4o"], "litellm_provider", "lit-moved")
    changed_in_place()

    assert model_cost_inputs.keys_in(litellm.model_cost, "lit-moved") == ["gpt-4o"]
    assert "gpt-4o" not in model_cost_inputs.keys_in(litellm.model_cost, "openai")


_SWITCH: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)
_PROMO: Final = 1.0
_REGULAR: Final = 2.0


def _scheduled_row(effective_at: str = "2026-12-01", **written: object) -> dict[str, object]:
    return {
        **_row(_PROMO),
        "scheduled_pricing": [
            {"effective_at": effective_at, "input_cost_per_token": _REGULAR, "output_cost_per_token": _REGULAR}
        ],
        **written,
    }


@pytest.mark.parametrize(
    ("effective_at", "billed_at", "expected"),
    [
        pytest.param("2026-12-01", _SWITCH - timedelta(seconds=1), _PROMO, id="the second before a bare date"),
        pytest.param("2026-12-01", _SWITCH, _REGULAR, id="a bare date starts at midnight UTC"),
        pytest.param("2026-12-01T00:00:00-08:00", _SWITCH + timedelta(hours=7), _PROMO, id="before a Pacific midnight"),
        pytest.param("2026-12-01T00:00:00-08:00", _SWITCH + timedelta(hours=8), _REGULAR, id="at a Pacific midnight"),
    ],
)
def test_a_scheduled_price_is_billed_and_shown_from_its_effective_moment(
    effective_at: str, billed_at: datetime, expected: float
) -> None:
    publish({**litellm.model_cost, _MODEL: _scheduled_row(effective_at)})

    with pinned_billing_time(billed_at):
        assert _billed() == expected
        assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == expected
        assert litellm.get_model_info(_MODEL)["output_cost_per_token"] == expected


@pytest.mark.parametrize(
    "current_time",
    [
        pytest.param(_SWITCH + timedelta(hours=1), id="with_an_offset"),
        pytest.param((_SWITCH + timedelta(hours=1)).replace(tzinfo=None), id="naive_read_as_utc"),
    ],
)
def test_a_call_given_its_own_billing_time_is_priced_at_that_time_not_the_pinned_one(current_time: datetime) -> None:
    publish({**litellm.model_cost, _MODEL: _scheduled_row()})

    with pinned_billing_time(_SWITCH - timedelta(hours=1)):
        prompt, completion = generic_cost_per_token(
            model=_MODEL,
            usage=Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1),
            custom_llm_provider="openai",
            current_time=current_time,
        )

    assert prompt + completion == _REGULAR


def test_a_request_price_override_keeps_the_deployment_rates_it_does_not_set_on_their_schedule() -> None:
    deployment_id: Final = "lit-table-deployment"
    publish(
        {
            **litellm.model_cost,
            deployment_id: {
                **_row(1.0),
                "cache_read_input_token_cost": 0.25,
                "scheduled_pricing": [{"effective_at": "2026-12-01", "cache_read_input_token_cost": 0.5}],
            },
        }
    )
    call: Final = {"metadata": {"model_info": {"id": deployment_id}}, "input_cost_per_token": 3.0}

    with pinned_billing_time(_SWITCH - timedelta(hours=1)):
        before: Final = per_call_model_info(_MODEL, "openai", call, "chat")
    with pinned_billing_time(_SWITCH + timedelta(hours=1)):
        after: Final = per_call_model_info(_MODEL, "openai", call, "chat")

    assert before is not None and after is not None
    assert (before["input_cost_per_token"], before["cache_read_input_token_cost"]) == (3.0, 0.25)
    assert (after["input_cost_per_token"], after["cache_read_input_token_cost"]) == (3.0, 0.5)


def test_a_rate_the_deployment_schedule_removed_is_not_refilled_from_the_cost_map_row() -> None:
    deployment_id: Final = "lit-table-deployment"
    publish(
        {
            **litellm.model_cost,
            _MODEL: {**_row(1.0), "cache_read_input_token_cost": 0.75},
            deployment_id: {
                **_row(1.0),
                "cache_read_input_token_cost": 0.25,
                "scheduled_pricing": [
                    {"effective_at": "2026-12-01", "cache_read_input_token_cost": None, "input_cost_per_token": None}
                ],
            },
        }
    )
    call: Final = {"metadata": {"model_info": {"id": deployment_id}}, "output_cost_per_token": 3.0}

    with pinned_billing_time(_SWITCH + timedelta(hours=1)):
        after: Final = per_call_model_info(_MODEL, "openai", call, "chat")

    assert after is not None
    assert after.get("cache_read_input_token_cost") is None
    assert (after["input_cost_per_token"], after["output_cost_per_token"]) == (None, 3.0)


def test_a_price_read_before_the_switch_is_not_served_after_it() -> None:
    publish({**litellm.model_cost, _MODEL: _scheduled_row()})
    with pinned_billing_time(_SWITCH - timedelta(hours=1)):
        assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == _PROMO
        assert _billed() == _PROMO

    with pinned_billing_time(_SWITCH + timedelta(hours=1)):
        assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == _REGULAR
        assert _billed() == _REGULAR

    with pinned_billing_time(_SWITCH - timedelta(hours=1)):
        assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == _PROMO
        assert _billed() == _PROMO


def test_every_entry_in_effect_applies_oldest_first_whatever_order_they_are_written_in() -> None:
    restored: Final = {"effective_at": "2027-01-01", "input_cost_per_token": 3.0}
    row: Final = _scheduled_row()
    publish({**litellm.model_cost, _MODEL: {**row, "scheduled_pricing": [restored, *row["scheduled_pricing"]]}})  # pyright: ignore[reportGeneralTypeIssues]  # the list written just above

    with pinned_billing_time(datetime(2027, 1, 1, tzinfo=timezone.utc)):
        info: Final = litellm.get_model_info(_MODEL)
        assert (info["input_cost_per_token"], info["output_cost_per_token"]) == (3.0, _REGULAR)
        assert _billed() == 3.0


def test_a_price_the_customer_registered_wins_over_the_schedule_of_the_cost_map() -> None:
    publish({**litellm.model_cost, _MODEL: _scheduled_row()})
    litellm.register_model({_MODEL: {"input_cost_per_token": 7.0}})

    with pinned_billing_time(_SWITCH):
        info: Final = litellm.get_model_info(_MODEL)
        assert (info["input_cost_per_token"], info["output_cost_per_token"]) == (7.0, _REGULAR)
        assert _billed() == 7.0


def test_a_schedule_the_customer_registered_changes_the_prices_registered_with_it() -> None:
    publish({**litellm.model_cost, _MODEL: _row(5.0)})
    litellm.register_model({_MODEL: _scheduled_row()})

    with pinned_billing_time(_SWITCH):
        assert litellm.get_model_info(_MODEL)["input_cost_per_token"] == _REGULAR
        assert _billed() == _REGULAR


def test_a_row_without_a_schedule_is_handed_back_as_it_is() -> None:
    row: Final = _row(1.0)

    assert priced_now(row) is row


def test_a_scheduled_row_is_resolved_once_an_hour() -> None:
    row: Final = _scheduled_row()
    hour: Final = _SWITCH - timedelta(days=1)
    with pinned_billing_time(hour):
        before: Final = priced_now(row)
    with pinned_billing_time(hour + timedelta(minutes=59, seconds=59)):
        assert priced_now(row) is before
    with pinned_billing_time(hour + timedelta(hours=1)):
        assert priced_now(row) is not before

    with pinned_billing_time(_SWITCH):
        assert priced_now(row)["input_cost_per_token"] == _REGULAR


def test_a_switch_inside_an_hour_is_read_by_the_next_hour() -> None:
    row: Final = {
        **_row(_PROMO),
        "scheduled_pricing": [{"effective_at": "2026-12-01T00:30:00Z", "input_cost_per_token": _REGULAR}],
    }

    with pinned_billing_time(_SWITCH + timedelta(minutes=10)):
        assert priced_now(row)["input_cost_per_token"] == _PROMO
    with pinned_billing_time(_SWITCH + timedelta(minutes=45)):
        assert priced_now(row)["input_cost_per_token"] == _PROMO
    with pinned_billing_time(_SWITCH + timedelta(hours=1)):
        assert priced_now(row)["input_cost_per_token"] == _REGULAR


def test_only_a_lookup_that_read_a_scheduled_row_is_computed_again_the_next_hour() -> None:
    rows: Final = {"scheduled": _scheduled_row(), "plain": _row(1.0)}
    computed: Final[list[str]] = []  # mutable-ok: records each computation the cache lets through

    @VersionCached
    def price(name: str) -> object:
        computed.append(name)
        return priced_now(rows[name])["input_cost_per_token"]

    hour: Final = _SWITCH - timedelta(hours=1)
    with pinned_billing_time(hour):
        first: Final = (price("scheduled"), price("plain"))
    with pinned_billing_time(hour + timedelta(minutes=59)):
        same_hour: Final = (price("scheduled"), price("plain"))
    with pinned_billing_time(_SWITCH):
        next_hour: Final = (price("scheduled"), price("plain"))

    assert (first, same_hour, next_hour) == ((_PROMO, 1.0), (_PROMO, 1.0), (_REGULAR, 1.0))
    assert computed == ["scheduled", "plain", "scheduled"]


def test_a_null_in_the_schedule_withdraws_only_the_price_it_names() -> None:
    row: Final = {
        **_row(_PROMO),
        "max_tokens": None,
        "cache_read_input_token_cost": 0.5,
        "scheduled_pricing": [{"effective_at": "2026-12-01", "cache_read_input_token_cost": None}],
    }

    with pinned_billing_time(_SWITCH - timedelta(seconds=1)):
        assert priced_now(row) == row
    with pinned_billing_time(_SWITCH):
        assert priced_now(row) == {key: value for key, value in row.items() if key != "cache_read_input_token_cost"}
