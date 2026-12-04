from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
import time_machine

import litellm
from litellm.cost_calculator import cost_per_token
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.litellm_core_utils.model_cost_table import changed_in_place, publish, write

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


def _scheduled_row(*schedule: dict[str, object]) -> dict[str, object]:
    return {**_row(_PROMO), "scheduled_pricing": list(schedule)}


def _shown() -> object:
    return litellm.get_model_info(_MODEL)["input_cost_per_token"]


@pytest.mark.parametrize(
    ("provider", "effective_at", "now", "price"),
    [
        pytest.param("mistral", "2026-12-01", _SWITCH - timedelta(hours=1), _PROMO, id="the_hour_before_a_date"),
        pytest.param("mistral", "2026-12-01", _SWITCH, _REGULAR, id="at_midnight_utc_of_a_date"),
        pytest.param("openai", "2026-12-01", _SWITCH + timedelta(hours=7), _PROMO, id="before_pacific_midnight"),
        pytest.param("openai", "2026-12-01", _SWITCH + timedelta(hours=8), _REGULAR, id="at_pacific_standard_midnight"),
        pytest.param(
            "gemini", "2026-07-01", datetime(2026, 7, 1, 6, tzinfo=timezone.utc), _PROMO, id="before_daylight_midnight"
        ),
        pytest.param(
            "gemini", "2026-07-01", datetime(2026, 7, 1, 7, tzinfo=timezone.utc), _REGULAR, id="at_daylight_midnight"
        ),
        pytest.param(
            "vertex_ai-language-models", "2026-12-01", _SWITCH + timedelta(hours=7), _PROMO, id="a_vertex_family_date"
        ),
        pytest.param(
            "openai",
            "2027-03-14",
            datetime(2027, 3, 14, 7, tzinfo=timezone.utc),
            _PROMO,
            id="before_the_day_daylight_time_starts",
        ),
        pytest.param(
            "openai",
            "2027-03-14",
            datetime(2027, 3, 14, 8, tzinfo=timezone.utc),
            _REGULAR,
            id="at_the_day_daylight_time_starts",
        ),
        pytest.param(
            "openai",
            "2027-03-15",
            datetime(2027, 3, 15, 6, tzinfo=timezone.utc),
            _PROMO,
            id="before_the_day_after_daylight_time_starts",
        ),
        pytest.param(
            "openai",
            "2027-03-15",
            datetime(2027, 3, 15, 7, tzinfo=timezone.utc),
            _REGULAR,
            id="at_the_day_after_daylight_time_starts",
        ),
        pytest.param(
            "openai",
            "2027-11-07",
            datetime(2027, 11, 7, 6, tzinfo=timezone.utc),
            _PROMO,
            id="before_the_day_daylight_time_ends",
        ),
        pytest.param(
            "openai",
            "2027-11-07",
            datetime(2027, 11, 7, 7, tzinfo=timezone.utc),
            _REGULAR,
            id="at_the_day_daylight_time_ends",
        ),
        pytest.param(
            "openai",
            "2027-11-08",
            datetime(2027, 11, 8, 7, tzinfo=timezone.utc),
            _PROMO,
            id="before_the_day_after_daylight_time_ends",
        ),
        pytest.param(
            "openai",
            "2027-11-08",
            datetime(2027, 11, 8, 8, tzinfo=timezone.utc),
            _REGULAR,
            id="at_the_day_after_daylight_time_ends",
        ),
        pytest.param("openai", "2026-12-01T00:00:00Z", _SWITCH, _REGULAR, id="a_utc_time_on_a_pacific_provider"),
        pytest.param("openai", "2026-12-01 00:00:00", _SWITCH, _REGULAR, id="a_time_written_after_a_space"),
        pytest.param(
            "openai", "2026-11-30T16:00:00-08:00", _SWITCH - timedelta(hours=1), _PROMO, id="before_an_offset_time"
        ),
        pytest.param("openai", "2026-11-30T16:00:00-08:00", _SWITCH, _REGULAR, id="at_an_offset_time"),
        pytest.param("openai", "next tuesday", _SWITCH + timedelta(days=365), _PROMO, id="a_date_that_cannot_be_read"),
        pytest.param("openai", "2026-02-30", _SWITCH + timedelta(days=365), _PROMO, id="a_day_the_month_lacks"),
    ],
)
def test_a_scheduled_price_is_billed_and_shown_once_its_time_has_passed(
    provider: str, effective_at: str, now: datetime, price: float
) -> None:
    row: Final = _scheduled_row({"effective_at": effective_at, "input_cost_per_token": _REGULAR})
    publish({**litellm.model_cost, _MODEL: {**row, "litellm_provider": provider}})

    with time_machine.travel(now, tick=False):
        billed, _ = cost_per_token(model=_MODEL, custom_llm_provider=provider, prompt_tokens=1, completion_tokens=0)
        assert (billed, _shown()) == (price, price)


def test_a_price_read_before_the_switch_is_replaced_after_it() -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row({"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": _REGULAR}),
        }
    )

    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        before: Final = (_billed(), _shown())
    with time_machine.travel(_SWITCH, tick=False):
        after: Final = (_billed(), _shown())

    assert (before, after) == ((_PROMO, _PROMO), (_REGULAR, _REGULAR))
    assert litellm.model_cost[_MODEL]["input_cost_per_token"] == _REGULAR


def test_a_switch_inside_an_hour_is_applied_by_the_first_lookup_of_the_next_hour() -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row({"effective_at": "2026-11-30T23:30:00Z", "input_cost_per_token": _REGULAR}),
        }
    )

    with time_machine.travel(_SWITCH - timedelta(minutes=50), tick=False):
        early: Final = _billed()
    with time_machine.travel(_SWITCH - timedelta(minutes=10), tick=False):
        same_hour: Final = _billed()
    with time_machine.travel(_SWITCH, tick=False):
        next_hour: Final = _billed()

    assert (early, same_hour, next_hour) == (_PROMO, _PROMO, _REGULAR)


def test_every_due_entry_applies_oldest_first_whatever_order_they_are_written_in() -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": "2026-12-01T00:00:00Z",
                    "input_cost_per_token": _REGULAR,
                    "output_cost_per_token": 5.0,
                },
                {
                    "effective_at": "2026-11-01T00:00:00Z",
                    "input_cost_per_token": 9.0,
                    "cache_read_input_token_cost": 0.5,
                },
                {"effective_at": "2027-01-01T00:00:00Z", "input_cost_per_token": 7.0},
            ),
        }
    )

    with time_machine.travel(_SWITCH, tick=False):
        info: Final = litellm.get_model_info(_MODEL)

    assert (info["input_cost_per_token"], info["output_cost_per_token"], info["cache_read_input_token_cost"]) == (
        _REGULAR,
        5.0,
        0.5,
    )


def test_a_null_in_the_schedule_removes_only_the_price_it_names() -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row({"effective_at": "2026-12-01T00:00:00Z", "cache_read_input_token_cost": None}),
                "cache_read_input_token_cost": 0.5,
            },
        }
    )

    with time_machine.travel(_SWITCH, tick=False):
        info: Final = litellm.get_model_info(_MODEL)

    assert (info["input_cost_per_token"], info.get("cache_read_input_token_cost")) == (_PROMO, None)
    assert "cache_read_input_token_cost" not in litellm.model_cost[_MODEL]


def test_a_price_the_customer_registered_wins_over_the_schedule_of_the_cost_map() -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": "2026-12-01T00:00:00Z",
                    "input_cost_per_token": _REGULAR,
                    "output_cost_per_token": _REGULAR,
                }
            ),
        }
    )
    litellm.register_model({_MODEL: {"litellm_provider": "openai", "input_cost_per_token": 4.0}})

    with time_machine.travel(_SWITCH, tick=False):
        info: Final = litellm.get_model_info(_MODEL)

    assert (info["input_cost_per_token"], info["output_cost_per_token"]) == (4.0, _REGULAR)


def test_a_schedule_the_customer_registered_changes_the_prices_registered_with_it() -> None:
    litellm.register_model(
        {_MODEL: _scheduled_row({"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": _REGULAR})}
    )

    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        before: Final = _billed()
    with time_machine.travel(_SWITCH, tick=False):
        after: Final = _billed()

    assert (before, after) == (_PROMO, _REGULAR)
