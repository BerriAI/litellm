from typing import Final

import pytest

import litellm
from litellm.cost.shared.rust_routes import (
    rust_rerank_cost,
    rust_search_cost,
    rust_speech_cost,
    rust_token_kind_cost,
    rust_transcription_cost,
    rust_video_cost,
)
from litellm.types.utils import Usage


@pytest.fixture(autouse=True)
def _local_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


def test_rerank_bills_search_units_at_the_rows_query_price() -> None:
    query_price: Final = litellm.model_cost["rerank-v3.5"]["input_cost_per_query"]

    assert rust_rerank_cost("rerank-v3.5", "cohere", {"search_units": 3}) == (pytest.approx(3 * query_price), 0.0)


@pytest.mark.parametrize(
    ("model", "search_units"),
    [
        pytest.param("a-reranker-no-row-names", 3, id="unmapped-model"),
        pytest.param("rerank-v3.5", -1, id="negative-count"),
    ],
)
def test_rerank_rust_cannot_price_is_left_to_python(model: str, search_units: int) -> None:
    assert rust_rerank_cost(model, "cohere", {"search_units": search_units}) is None


def test_provider_token_rule_bills_prompt_and_completion_tokens_at_the_rows_prices() -> None:
    row: Final = litellm.model_cost["deepseek/deepseek-chat"]
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    assert rust_token_kind_cost("tokens", "deepseek/deepseek-chat", "deepseek", usage) == (
        pytest.approx(1000 * row["input_cost_per_token"]),
        pytest.approx(500 * row["output_cost_per_token"]),
    )


def test_speech_bills_prompt_characters_at_the_rows_character_price() -> None:
    character_price: Final = litellm.model_cost["tts-1"]["input_cost_per_character"]

    assert rust_speech_cost("tts-1", "openai", Usage(), 1234, None, None) == (pytest.approx(1234 * character_price), 0.0)


def test_speech_without_a_character_count_is_left_to_python() -> None:
    assert rust_speech_cost("tts-1", "openai", Usage(), None, None, None) is None


def test_transcription_bills_the_billed_seconds_at_the_rows_second_price() -> None:
    second_price: Final = litellm.model_cost["gpt-transcribe"]["input_cost_per_second"]

    assert rust_transcription_cost("gpt-transcribe", "openai", Usage(), False, 60.5, None, None) == (
        pytest.approx(60.5 * second_price),
        0.0,
    )


def test_search_bills_each_query_at_the_rows_query_price() -> None:
    query_price: Final = litellm.model_cost["tavily/search"]["input_cost_per_query"]

    assert rust_search_cost("tavily/search", "tavily", 2, None) == (pytest.approx(2 * query_price), 0.0)


@pytest.mark.parametrize("provider", ["parallel_ai", "litellm_proxy"])
def test_search_on_a_provider_priced_from_its_own_usage_is_left_to_python(provider: str) -> None:
    assert rust_search_cost(f"{provider}/search", provider, 1, None) is None


def test_video_bills_generated_seconds_at_the_rows_second_price() -> None:
    second_price: Final = litellm.model_cost["openai/sora-2"]["output_cost_per_video_per_second"]

    assert rust_video_cost("openai/sora-2", "openai", 8.0, None, 1, 0) == pytest.approx(8 * second_price)
