import logging
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.cost.shared.audio import cost_per_second

pytestmark = pytest.mark.usefixtures("local_model_cost_map")

MODEL: Final = "test-per-second-model"


def _register(provider: str, **rates: float) -> None:
    litellm.register_model(
        {f"{provider}/{MODEL}": {"mode": "audio_transcription", "litellm_provider": provider, **rates}},
        persist_across_reloads=False,
    )


@pytest.mark.parametrize("provider", [None, "", "openai"])
def test_a_missing_provider_prices_the_model_as_openai(provider: str | None) -> None:
    _register("openai", input_cost_per_second=0.5)
    _register("groq", input_cost_per_second=0.25)

    assert cost_per_second(MODEL, provider, 4.0) == (2.0, 0.0)


def test_the_named_provider_picks_the_price() -> None:
    _register("openai", input_cost_per_second=0.5)
    _register("groq", input_cost_per_second=0.25)

    assert cost_per_second(MODEL, "groq", 4.0) == (1.0, 0.0)


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"input_cost_per_second": 0.25}, (1.0, 0.0)),
        ({"output_cost_per_second": 0.25}, (0.0, 1.0)),
        ({"input_cost_per_second": 0.25, "output_cost_per_second": None}, (1.0, 0.0)),
        ({"input_cost_per_second": None, "output_cost_per_second": None}, (0.0, 0.0)),
        ({}, (0.0, 0.0)),
        ({"input_cost_per_second": "unused", "output_cost_per_second": 0.25}, (0.0, 1.0)),
    ],
)
def test_a_given_row_prices_the_call_instead_of_the_cost_map(
    row: Mapping[str, object], expected: tuple[float, float]
) -> None:
    _register("openai", input_cost_per_second=0.5)

    assert cost_per_second(model=MODEL, custom_llm_provider="openai", duration=4.0, row=row) == expected


def test_the_priced_rate_is_logged_once_debug_logging_is_turned_on(caplog: pytest.LogCaptureFixture) -> None:
    row: Final = {"input_cost_per_second": 0.25}
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        cost_per_second(MODEL, "openai", 4.0, row)
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        cost_per_second(MODEL, "openai", 4.0, row)

    assert [record.levelno for record in caplog.records if MODEL in record.getMessage()] == [logging.DEBUG]


def test_a_call_without_a_duration_is_free() -> None:
    _register("openai", input_cost_per_second=0.5)

    assert cost_per_second(MODEL, "openai") == (0.0, 0.0)


def test_a_model_without_a_price_entry_raises_instead_of_billing_zero() -> None:
    with pytest.raises(litellm.ModelNotMappedError, match=MODEL):
        cost_per_second(MODEL, "openai", 4.0)
