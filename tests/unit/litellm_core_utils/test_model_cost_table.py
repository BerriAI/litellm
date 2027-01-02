from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from threading import Event, Thread, current_thread
from typing import Final

import pytest
import time_machine

import litellm
from litellm.constants import RUNTIME_MODEL_INFO_LATE_ANSWER_MAX_RUNNING
from litellm.cost.dispatch import cost_per_token
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs
from litellm.litellm_core_utils.model_cost_table import (
    AnsweredLate,
    FailedLookup,
    LookupUnanswered,
    VersionCached,
    changed_in_place,
    priced_as_of,
    publish,
    write,
)
from litellm.types.utils import CompletionTokensDetailsWrapper, Usage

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
    ("effective_at", "now", "price"),
    [
        pytest.param("2026-12-01T00:00:00Z", _SWITCH - timedelta(hours=1), _PROMO, id="the_hour_before_a_zulu_time"),
        pytest.param("2026-12-01", _SWITCH + timedelta(days=365), _PROMO, id="a_date_with_no_time"),
        pytest.param("2026-11-30T16:00:00-08:00", _SWITCH - timedelta(hours=1), _PROMO, id="before_an_offset_time"),
        pytest.param("2026-11-30T16:00:00-08:00", _SWITCH, _REGULAR, id="at_an_offset_time"),
        pytest.param("2026-12-01T00:00:00Z", _SWITCH, _REGULAR, id="at_a_zulu_time"),
        pytest.param("next tuesday", _SWITCH + timedelta(days=365), _PROMO, id="a_date_that_cannot_be_read"),
    ],
)
def test_a_scheduled_price_is_billed_and_shown_once_its_time_has_passed(
    effective_at: str, now: datetime, price: float
) -> None:
    publish(
        {**litellm.model_cost, _MODEL: _scheduled_row({"effective_at": effective_at, "input_cost_per_token": _REGULAR})}
    )

    with time_machine.travel(now, tick=False):
        assert (_billed(), _shown()) == (price, price)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        pytest.param(
            _SWITCH - timedelta(hours=1),
            {"input_cost_per_token": _PROMO, "cache_read_input_token_cost": _PROMO},
            id="before-the-switch",
        ),
        pytest.param(_SWITCH, {"input_cost_per_token": _REGULAR}, id="at-the-switch"),
        pytest.param(_SWITCH + timedelta(days=365), {"input_cost_per_token": 3.0}, id="after-a-later-switch"),
    ],
)
def test_a_row_priced_as_of_a_moment_carries_only_the_scheduled_prices_due_by_then(
    now: datetime, expected: Mapping[str, float]
) -> None:
    row: Final = {
        **_row(_PROMO),
        "cache_read_input_token_cost": _PROMO,
        "scheduled_pricing": [
            {
                "effective_at": "2026-12-01T00:00:00Z",
                "input_cost_per_token": _REGULAR,
                "cache_read_input_token_cost": None,
            },
            {"effective_at": "2027-06-01T00:00:00Z", "input_cost_per_token": 3.0},
        ],
    }

    priced: Final = priced_as_of(row, now)

    assert {
        field: priced[field] for field in ("input_cost_per_token", "cache_read_input_token_cost") if field in priced
    } == expected
    assert (row["input_cost_per_token"], row["cache_read_input_token_cost"]) == (_PROMO, _PROMO)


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


@pytest.mark.parametrize(
    ("registration", "expected"),
    [
        pytest.param({}, (4.0, 6.0), id="catalog-only"),
        pytest.param({"input_cost_per_token": 7.0}, (7.0, 6.0), id="registered-input"),
        pytest.param({"output_cost_per_token": 8.0}, (4.0, 8.0), id="registered-output"),
    ],
)
def test_catalog_schedule_tiers_keep_registered_flat_prices(
    registration: Mapping[str, float], expected: tuple[float, float]
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": "2026-12-01T00:00:00Z",
                    "tiered_pricing": [{"range": [0, 100], "input_cost_per_token": 4.0, "output_cost_per_token": 6.0}],
                },
            ),
        }
    )
    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        litellm.register_model({_MODEL: dict(registration)})
        before: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai")

    with time_machine.travel(_SWITCH, tick=False):
        after: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai")

    assert before == (
        registration.get("input_cost_per_token", _PROMO),
        registration.get("output_cost_per_token", _PROMO),
    )
    assert after == expected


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


@pytest.mark.parametrize(
    ("registration", "expected"),
    [
        pytest.param({"input_cost_per_token": 7.0}, (7.0, 6.0), id="registered-input"),
        pytest.param({"output_cost_per_token": 8.0}, (4.0, 8.0), id="registered-output"),
        pytest.param(
            {"input_cost_per_token": 7.0, "input_cost_per_token_priority": 11.0},
            (11.0, 6.0),
            id="registered-priority",
        ),
    ],
)
def test_catalog_schedule_removes_expired_priority_rates(
    registration: Mapping[str, float], expected: tuple[float, float]
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_row(1.0),
                "input_cost_per_token_priority": 9.0,
                "output_cost_per_token_priority": 10.0,
                "scheduled_pricing": [
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "input_cost_per_token": 4.0,
                        "output_cost_per_token": 6.0,
                        "input_cost_per_token_priority": None,
                        "output_cost_per_token_priority": None,
                    },
                ],
            },
        }
    )
    with time_machine.travel(_SWITCH - timedelta(seconds=1), tick=False):
        litellm.register_model({_MODEL: dict(registration)})
        before: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")
    with time_machine.travel(_SWITCH, tick=False):
        after: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")

    assert before == (registration.get("input_cost_per_token_priority", 9.0), 10.0)
    assert after == expected


@pytest.mark.parametrize("service_tier", ["priority", "flex"])
def test_late_flat_registration_replaces_an_active_scheduled_variant(service_tier: str) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_row(1.0),
                "scheduled_pricing": [
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        f"input_cost_per_token_{service_tier}": 4.0,
                        f"output_cost_per_token_{service_tier}": 6.0,
                    },
                ],
            },
        }
    )
    with time_machine.travel(_SWITCH, tick=False):
        before: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier=service_tier)
        litellm.register_model({_MODEL: {"input_cost_per_token": 7.0}})
        after: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier=service_tier)

    assert (before, after) == ((4.0, 6.0), (7.0, 6.0))


@pytest.mark.parametrize(
    ("window_rates", "registration", "before", "inside"),
    [
        pytest.param(
            {"input_cost_per_token": 7.0, "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0},
            (9.0, 10.0),
            (7.0, 4.0),
            id="input",
        ),
        pytest.param(
            {"input_cost_per_token": 3.0, "output_cost_per_token": 4.0},
            {"output_cost_per_token": 0.0},
            (9.0, 10.0),
            (3.0, 0.0),
            id="zero-output",
        ),
        pytest.param(
            {"input_cost_per_token": 3.0, "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0, "input_cost_per_token_priority": 11.0},
            (11.0, 10.0),
            (7.0, 4.0),
            id="registered-priority",
        ),
        pytest.param(
            {"output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0, "input_cost_per_token_priority": 11.0},
            (11.0, 10.0),
            (11.0, 4.0),
            id="window-omits-input",
        ),
        pytest.param(
            {"input_cost_per_token": None, "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0, "input_cost_per_token_priority": 11.0},
            (11.0, 10.0),
            (11.0, 4.0),
            id="window-input-unset",
        ),
        pytest.param(
            {"input_cost_per_token": False, "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0},
            (9.0, 10.0),
            (9.0, 4.0),
            id="window-input-boolean",
        ),
        pytest.param(
            {"input_cost_per_token": 3.0, "output_cost_per_token": "unknown"},
            {"output_cost_per_token": 7.0},
            (9.0, 10.0),
            (3.0, 10.0),
            id="window-output-unreadable",
        ),
        pytest.param(
            {"input_cost_per_token": " 0.0 ", "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0},
            (9.0, 10.0),
            (7.0, 4.0),
            id="window-input-numeric-string-zero",
        ),
        pytest.param(
            {"input_cost_per_token": -1.0, "output_cost_per_token": 4.0},
            {"input_cost_per_token": 7.0},
            (9.0, 10.0),
            (9.0, 4.0),
            id="window-input-negative",
        ),
        pytest.param(
            {"input_cost_per_token": 4.0, "output_cost_per_token": 4.0},
            {"input_cost_per_token": -1.0},
            (9.0, 10.0),
            (4.0, 4.0),
            id="registered-input-negative",
        ),
    ],
)
def test_scheduled_off_peak_rates_keep_registered_flat_prices(
    window_rates: Mapping[str, object],
    registration: Mapping[str, float],
    before: tuple[float, float],
    inside: tuple[float, float],
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "off_peak_pricing": {"hours_utc": "00:00-01:00", **window_rates},
                    }
                ),
                "input_cost_per_token_priority": 9.0,
                "output_cost_per_token_priority": 10.0,
            },
        }
    )
    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        litellm.register_model({_MODEL: dict(registration)})
        before_schedule: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")
    with time_machine.travel(_SWITCH, tick=False):
        during_window: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")
    with time_machine.travel(_SWITCH + timedelta(hours=1), tick=False):
        after_window: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")

    assert (before_schedule, during_window, after_window) == (before, inside, before)


@pytest.mark.parametrize("registered_input", [-1.0, False, "unknown"])
def test_invalid_registered_input_does_not_mask_a_scheduled_token_tier(registered_input: object) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": _SWITCH.isoformat(),
                    "tiered_pricing": [{"range": [0, 100], "input_cost_per_token": 4.0, "output_cost_per_token": 6.0}],
                }
            ),
        }
    )
    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        litellm.register_model({_MODEL: {"input_cost_per_token": registered_input}})
    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(
            _MODEL, Usage(prompt_tokens=1, completion_tokens=1), "openai", current_time=_SWITCH
        )

    assert billed == (4.0, 6.0)


@pytest.mark.parametrize("registration_hour", [-1, 0], ids=["early-registration", "late-registration"])
@pytest.mark.parametrize(
    "tier_rates",
    [
        pytest.param({}, id="no-input"),
        pytest.param({"input_cost_per_token": None}, id="null-input"),
        pytest.param({"input_cost_per_token": False}, id="boolean-input"),
    ],
)
def test_registered_flat_input_does_not_activate_an_output_only_tier(
    tier_rates: Mapping[str, object], registration_hour: int
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": _SWITCH.isoformat(),
                        "tiered_pricing": [
                            {"range": [0, 100], "output_cost_per_token": 6.0, **tier_rates},
                            {"range": "invalid", "input_cost_per_token": 4.0},
                        ],
                    }
                ),
                "output_cost_per_token": 2.0,
            },
        }
    )
    with time_machine.travel(_SWITCH + timedelta(hours=registration_hour), tick=False):
        litellm.register_model({_MODEL: {"input_cost_per_token": 7.0}})
    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(
            _MODEL, Usage(prompt_tokens=1, completion_tokens=1), "openai", current_time=_SWITCH
        )

    assert billed == (7.0, 2.0)


@pytest.mark.parametrize(
    "lower_input",
    [
        pytest.param({}, id="no-input"),
        pytest.param({"input_cost_per_token": False}, id="invalid-input"),
    ],
)
@pytest.mark.parametrize("prompt_tokens", [2, 3], ids=["at-boundary", "above-boundary"])
def test_registered_flat_input_applies_below_the_first_priced_tier(
    lower_input: Mapping[str, object], prompt_tokens: int
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": _SWITCH.isoformat(),
                    "tiered_pricing": [
                        {"range": [0, 2], **lower_input},
                        {"range": [2, 100], "input_cost_per_token": "0"},
                    ],
                }
            ),
        }
    )
    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        litellm.register_model({_MODEL: {"input_cost_per_token": 7.0}})
    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(
            _MODEL, Usage(prompt_tokens=prompt_tokens), "openai", current_time=_SWITCH
        )

    assert billed == (7.0 * prompt_tokens, 0.0)


@pytest.mark.parametrize(("service_tier", "expected_reasoning"), [(None, 4.0), ("priority", 5.0)])
@pytest.mark.parametrize(
    ("lower_output", "middle_output", "upper_output", "prompt_tokens", "expected_input", "expected_text"),
    [
        pytest.param({}, {"output_cost_per_token": 2.0}, {}, 2, 2.0, 9.0, id="higher-tier-starts-after-boundary"),
        pytest.param({}, {"output_cost_per_token": 2.0}, {}, 3, 12.0, 0.0, id="middle-tier-prices-output"),
        pytest.param({"output_cost_per_token": "0"}, {}, {}, 2, 2.0, 0.0, id="lower-tier-prices-output-at-zero"),
        pytest.param({"output_cost_per_token": 3.0}, {}, {}, 3, 12.0, 0.0, id="inherits-output-from-lower-tier"),
        pytest.param({}, {"output_cost_per_token": 0.0}, {}, 5, 30.0, 0.0, id="inherits-zero-from-middle-tier"),
        pytest.param(
            {},
            {"output_cost_per_token": 2.0},
            {"output_cost_per_token": False},
            5,
            30.0,
            0.0,
            id="invalid-upper-tier-output-keeps-inherited-rate",
        ),
        pytest.param({}, {}, {}, 5, 30.0, 9.0, id="input-only-tiers"),
        pytest.param({}, {"output_cost_per_token": False}, {}, 3, 12.0, 9.0, id="invalid-tier-output"),
    ],
)
def test_scheduled_token_tier_keeps_zero_text_only_when_replacing_billable_output(
    service_tier: str | None,
    expected_reasoning: float,
    lower_output: Mapping[str, object],
    middle_output: Mapping[str, object],
    upper_output: Mapping[str, object],
    prompt_tokens: int,
    expected_input: float,
    expected_text: float,
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": _SWITCH.isoformat(),
                        "tiered_pricing": [
                            {"range": [0, 2], "input_cost_per_token": 1.0, **lower_output},
                            {"range": [2, 4], "input_cost_per_token": 4.0, **middle_output},
                            {"range": [4, 100], "input_cost_per_token": 6.0, **upper_output},
                        ],
                    }
                ),
                "output_cost_per_image_token": 9.0,
            },
        }
    )
    with time_machine.travel(_SWITCH - timedelta(hours=1), tick=False):
        litellm.register_model(
            {
                _MODEL: {
                    "output_cost_per_token": 0.0,
                    "output_cost_per_reasoning_token": 4.0,
                    "output_cost_per_reasoning_token_priority": 5.0,
                }
            }
        )
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=2,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=1),
    )
    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(_MODEL, usage, "openai", service_tier=service_tier, current_time=_SWITCH)

    assert billed == (expected_input, expected_text + expected_reasoning)


@pytest.mark.parametrize(("window_reasoning_rate", "expected"), [(3.0, 8.0), ("unknown", 9.0)])
def test_scheduled_off_peak_reasoning_replaces_only_a_valid_window_rate(
    window_reasoning_rate: object, expected: float
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "off_peak_pricing": {
                            "hours_utc": "00:00-01:00",
                            "output_cost_per_reasoning_token": window_reasoning_rate,
                        },
                    }
                ),
                "output_cost_per_reasoning_token_priority": 9.0,
            },
        }
    )
    litellm.register_model({_MODEL: {"output_cost_per_token": 8.0}})
    usage: Final = Usage(
        prompt_tokens=1,
        completion_tokens=1,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=1),
    )

    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(_MODEL, usage, "openai", service_tier="priority", current_time=_SWITCH)

    assert billed == (1.0, expected)


@pytest.mark.parametrize(
    "scheduled_rates",
    [
        pytest.param({"tiered_pricing": [{"range": [0, 100], "input_cost_per_token": 1.0}]}, id="input-only-tier"),
        pytest.param(
            {
                "tiered_pricing": [
                    {"range": [0, 100], "input_cost_per_token": 1.0, "output_cost_per_reasoning_token": 3.0}
                ]
            },
            id="reasoning-tier",
        ),
        pytest.param(
            {"off_peak_pricing": {"hours_utc": "00:00-01:00", "output_cost_per_reasoning_token": 3.0}}, id="off-peak"
        ),
    ],
)
@pytest.mark.parametrize("reasoning_rate", [4.0, 0.0])
@pytest.mark.parametrize("service_tier", [None, "priority"])
def test_scheduled_rates_preserve_registered_reasoning(
    scheduled_rates: Mapping[str, object], reasoning_rate: float, service_tier: str | None
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row({"effective_at": "2026-12-01T00:00:00Z", **scheduled_rates}),
        }
    )
    litellm.register_model(
        {
            _MODEL: {
                "output_cost_per_token": 8.0,
                "output_cost_per_reasoning_token": reasoning_rate,
                "output_cost_per_reasoning_token_priority": 5.0,
            }
        }
    )
    usage: Final = Usage(
        prompt_tokens=1,
        completion_tokens=2,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=1),
    )

    with time_machine.travel(_SWITCH, tick=False):
        billed: Final = generic_cost_per_token(_MODEL, usage, "openai", service_tier=service_tier, current_time=_SWITCH)

    expected_reasoning: Final = 5.0 if service_tier == "priority" else reasoning_rate
    assert billed == (1.0, 8.0 + expected_reasoning)


@pytest.mark.parametrize("service_tier", ["priority", "flex"])
@pytest.mark.parametrize("register_exact_rate", [False, True])
def test_window_reasoning_uses_only_registered_service_tier_rates(service_tier: str, register_exact_rate: bool) -> None:
    exact_reasoning: Final = f"output_cost_per_reasoning_token_{service_tier}"
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "off_peak_pricing": {"hours_utc": "00:00-01:00", "output_cost_per_reasoning_token": 4.0},
                    }
                ),
                exact_reasoning: 6.0,
            },
        }
    )
    litellm.register_model(
        {
            _MODEL: {
                "output_cost_per_token": 8.0,
                "output_cost_per_reasoning_token": 2.0,
                **({exact_reasoning: 4.0} if register_exact_rate else {}),
            }
        }
    )
    usage: Final = Usage(
        prompt_tokens=1,
        completion_tokens=2,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=1),
    )

    with time_machine.travel(_SWITCH, tick=False):
        in_window: Final = generic_cost_per_token(
            _MODEL, usage, "openai", service_tier=service_tier, current_time=_SWITCH
        )
    after: Final = _SWITCH + timedelta(hours=1)
    with time_machine.travel(after, tick=False):
        outside_window: Final = generic_cost_per_token(
            _MODEL, usage, "openai", service_tier=service_tier, current_time=after
        )

    assert in_window == (1.0, 12.0 if register_exact_rate else 10.0)
    assert outside_window == (1.0, 12.0 if register_exact_rate else 14.0)


@pytest.mark.parametrize(
    ("first_input", "second_input", "expected_first", "expected_next"),
    [(0.0, False, 0.0, 1.0), (False, 0.0, 1.0, 0.0)],
)
def test_scheduled_token_tier_refreshes_when_input_billability_changes(
    first_input: float | bool, second_input: float | bool, expected_first: float, expected_next: float
) -> None:
    next_hour: Final = _SWITCH + timedelta(hours=1)
    publish(
        {
            **litellm.model_cost,
            _MODEL: _scheduled_row(
                {
                    "effective_at": _SWITCH.isoformat(),
                    "tiered_pricing": [
                        {"range": [0, 100], "input_cost_per_token": first_input, "output_cost_per_token": 3.0}
                    ],
                },
                {
                    "effective_at": next_hour.isoformat(),
                    "tiered_pricing": [
                        {"range": [0, 100], "input_cost_per_token": second_input, "output_cost_per_token": 4.0}
                    ],
                },
            ),
        }
    )
    litellm.register_model({_MODEL: {"output_cost_per_token": 8.0}})
    usage: Final = Usage(prompt_tokens=1, completion_tokens=1)
    with time_machine.travel(_SWITCH, tick=False):
        first: Final = generic_cost_per_token(_MODEL, usage, "openai", current_time=_SWITCH)
    with time_machine.travel(next_hour, tick=False):
        next_cost: Final = generic_cost_per_token(_MODEL, usage, "openai", current_time=next_hour)

    assert first == (expected_first, 8.0)
    assert next_cost == (expected_next, 8.0)


@pytest.mark.parametrize(("flat_rate", "rejected_rate"), [(0.0, False), (1.0, True)])
def test_a_later_boolean_window_rate_falls_back_to_priority(flat_rate: float, rejected_rate: bool) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "off_peak_pricing": {"hours_utc": "00:00-02:00", "input_cost_per_token": 3.0},
                    },
                    {
                        "effective_at": "2026-12-01T01:00:00Z",
                        "off_peak_pricing": {"hours_utc": "00:00-02:00", "input_cost_per_token": rejected_rate},
                    },
                ),
                "input_cost_per_token_priority": 9.0,
            },
        }
    )
    litellm.register_model({_MODEL: {"input_cost_per_token": flat_rate}})

    with time_machine.travel(_SWITCH, tick=False):
        initial: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")
    with time_machine.travel(_SWITCH + timedelta(hours=1), tick=False):
        replaced: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")

    assert (initial, replaced) == ((flat_rate, _PROMO), (9.0, _PROMO))


@pytest.mark.parametrize(
    ("initial_rate", "later_rate", "expected"),
    [
        pytest.param(0.0, False, (0.0, 9.0), id="numeric-to-boolean"),
        pytest.param(False, 0.0, (9.0, 0.0), id="boolean-to-numeric"),
    ],
)
def test_unregistered_window_rate_switches_when_the_registered_output_stays_flat(
    initial_rate: float | bool, later_rate: float | bool, expected: tuple[float, float]
) -> None:
    publish(
        {
            **litellm.model_cost,
            _MODEL: {
                **_scheduled_row(
                    {
                        "effective_at": "2026-12-01T00:00:00Z",
                        "off_peak_pricing": {
                            "hours_utc": "00:00-02:00",
                            "input_cost_per_token": initial_rate,
                            "output_cost_per_token": 3.0,
                        },
                    },
                    {
                        "effective_at": "2026-12-01T01:00:00Z",
                        "off_peak_pricing": {
                            "hours_utc": "00:00-02:00",
                            "input_cost_per_token": later_rate,
                            "output_cost_per_token": 4.0,
                        },
                    },
                ),
                "input_cost_per_token_priority": 9.0,
            },
        }
    )
    litellm.register_model({_MODEL: {"output_cost_per_token": 8.0}})

    with time_machine.travel(_SWITCH, tick=False):
        initial: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")
    with time_machine.travel(_SWITCH + timedelta(hours=1), tick=False):
        replaced: Final = cost_per_token(_MODEL, 1, 1, custom_llm_provider="openai", service_tier="priority")

    assert (initial, replaced) == ((expected[0], 8.0), (expected[1], 8.0))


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


def test_clearing_cache_prevents_an_older_lookup_from_serving_later_reads() -> None:
    captured: Final = Event()
    release: Final = Event()
    values: Final = iter((1000, 2000))

    def load() -> int:
        value: Final = next(values)
        if not captured.is_set():
            captured.set()
            assert release.wait(timeout=30), "Lookup was not released"
        return value

    cached: Final = VersionCached(load)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending: Final = executor.submit(cached)
        try:
            assert captured.wait(timeout=30), "Lookup did not start"
            cached.cache_clear()
        finally:
            release.set()

        assert pending.result(timeout=30) == 1000

    assert cached() == 2000
    assert cached() == 2000


def test_a_lookup_answered_after_its_caller_stopped_waiting_replaces_the_failure_kept_for_it() -> None:
    answered: Final = Event()
    sent: Final = list[str]()

    def ask(server: str) -> int:
        sent.append(server)
        assert answered.wait(timeout=30), "Lookup was not released"
        return 4096

    with ThreadPoolExecutor(max_workers=1) as slow_lookups:
        lookups: Final = AnsweredLate[int](0.0, slow_lookups)

        def limit(server: str) -> int | None | FailedLookup[int | None]:
            try:
                return lookups.result(server, lambda: ask(server))
            except LookupUnanswered:
                return FailedLookup(None)

        cached: Final = VersionCached(limit)
        try:
            while_unanswered: Final = (cached("slow"), cached("slow"))
        finally:
            answered.set()

    assert (while_unanswered, cached("slow"), cached("slow"), sent) == ((None, None), 4096, 4096, ["slow"])


def test_a_lookup_that_fails_after_its_caller_stopped_waiting_is_not_asked_again_inside_the_retry_pause() -> None:
    answered: Final = Event()
    sent: Final = list[str]()

    def ask(server: str) -> FailedLookup[None]:
        sent.append(server)
        assert answered.wait(timeout=30), "Lookup was not released"
        return FailedLookup(None)

    with ThreadPoolExecutor(max_workers=1) as slow_lookups:
        lookups: Final = AnsweredLate[FailedLookup[None]](0.0, slow_lookups)

        def limit(server: str) -> FailedLookup[None]:
            try:
                return lookups.result(server, lambda: ask(server))
            except LookupUnanswered:
                return FailedLookup(None)

        cached: Final = VersionCached(limit)
        try:
            while_unanswered: Final = cached("slow")
        finally:
            answered.set()

    assert (while_unanswered, cached("slow"), sent) == (None, None, ["slow"])


def test_a_lookup_sent_before_the_cache_was_cleared_does_not_answer_a_call_made_after_it() -> None:
    answered: Final = Event()
    limits: Final = iter((4096, 8192))
    sent: Final = list[int]()

    def ask() -> int:
        limit: Final = next(limits)
        sent.append(limit)
        assert answered.wait(timeout=30), "Lookup was not released"
        return limit

    with ThreadPoolExecutor(max_workers=1) as slow_lookups:
        lookups: Final = AnsweredLate[int](0.0, slow_lookups)
        try:
            with pytest.raises(LookupUnanswered):
                lookups.result("slow", ask)
            VersionCached(ask).cache_clear()
        finally:
            answered.set()
        slow_lookups.submit(lambda: None).result(timeout=30)
        try:
            after_the_clear: Final = lookups.result("slow", ask)
        except LookupUnanswered:
            after_the_clear = None  # rebind-ok: the second lookup may not have answered yet

    assert after_the_clear in (None, 8192)
    assert sent == [4096, 8192]


def _unanswered(lookups: AnsweredLate[int], key: str, ask: Callable[[], int]) -> bool:
    try:
        lookups.result(key, ask)
    except LookupUnanswered:
        return True
    return False


def test_lookups_a_server_never_answers_do_not_hold_back_a_lookup_another_server_answers() -> None:
    answered: Final = Event()

    def never_answered() -> int:
        assert answered.wait(timeout=60), "Lookup was not released"
        return 0

    try:
        unanswered: Final = [_unanswered(AnsweredLate[int](0.0), f"silent-{i}", never_answered) for i in range(40)]
        limit: Final = AnsweredLate[int](30.0).result("answers", lambda: 4096)
    finally:
        answered.set()

    assert (unanswered, limit) == ([True] * 40, 4096)


def test_a_lookup_that_cannot_be_sent_is_unanswered_instead_of_an_error() -> None:
    stopped: Final = ThreadPoolExecutor(max_workers=1)
    stopped.shutdown()

    with pytest.raises(LookupUnanswered):
        AnsweredLate[int](30.0, stopped).result("slow", lambda: 4096)


def test_more_unanswered_lookups_than_the_limit_are_unanswered_without_being_sent() -> None:
    answered: Final = Event()
    keys: Final = [f"silent-{i}" for i in range(RUNTIME_MODEL_INFO_LATE_ANSWER_MAX_RUNNING)]
    started: Final = {key: Event() for key in (*keys, "one-more")}
    # Written by each lookup's own thread: only the thread can say it ran, and the test joins it before returning
    sent: Final = dict[str, Thread]()

    def never_answered(key: str) -> int:
        sent[key] = current_thread()
        started[key].set()
        assert answered.wait(timeout=60), "Lookup was not released"
        return 0

    lookups: Final = AnsweredLate[int](0.0)
    try:
        unanswered: Final = [_unanswered(lookups, key, partial(never_answered, key)) for key in keys]
        all_sent: Final = [started[key].wait(timeout=60) for key in keys]
        over_the_limit: Final = _unanswered(AnsweredLate[int](30.0), "one-more", partial(never_answered, "one-more"))
    finally:
        answered.set()
        for thread in list(sent.values()):
            thread.join()

    assert (all(unanswered), all(all_sent), over_the_limit, sorted(sent)) == (True, True, True, sorted(keys))
