from types import SimpleNamespace
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.cost.shared.response_usage import ResponseTokenCounts, get_usage_object, response_token_counts
from litellm.types.llms.openai import ResponseAPIUsage
from litellm.types.utils import ModelResponse, Usage


class _ProviderUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param(
            {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}},
            ResponseTokenCounts(100, 20, 0, 0),
            id="chat usage in a dict response",
        ),
        pytest.param(
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 60},
                }
            },
            ResponseTokenCounts(100, 20, 0, 60),
            id="cached tokens come from the prompt token details",
        ),
        pytest.param(
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {},
                    "cache_read_input_tokens": 7,
                }
            },
            ResponseTokenCounts(100, 20, 0, 7),
            id="empty prompt token details fall back to the top level cache read count",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 30,
                    "cache_read_input_tokens": 40,
                }
            },
            ResponseTokenCounts(80, 5, 30, 40),
            id="anthropic usage folds cache tokens into the prompt count",
        ),
        pytest.param(
            {"usage": ResponseAPIUsage(input_tokens=11, output_tokens=4, total_tokens=15)},
            ResponseTokenCounts(11, 4, 0, 0),
            id="responses api usage is read as input and output tokens",
        ),
        pytest.param({"usage": None}, ResponseTokenCounts(0, 0, 0, 0), id="missing usage counts as zero"),
        pytest.param({}, ResponseTokenCounts(0, 0, 0, 0), id="response without a usage key counts as zero"),
        pytest.param(
            ModelResponse(usage=Usage(prompt_tokens=9, completion_tokens=3, total_tokens=12)),
            ResponseTokenCounts(9, 3, 0, 0),
            id="usage on a model response",
        ),
    ],
)
def test_response_token_counts_reads_each_usage_shape(response: object, expected: ResponseTokenCounts) -> None:
    counts: Final = response_token_counts(response)

    assert (counts.prompt_tokens, counts.completion_tokens) == (expected.prompt_tokens, expected.completion_tokens)
    assert (counts.cache_creation_input_tokens or 0, counts.cache_read_input_tokens or 0) == (
        expected.cache_creation_input_tokens,
        expected.cache_read_input_tokens,
    )


def test_response_token_counts_replaces_an_unknown_usage_model_with_litellm_usage() -> None:
    response: Final = SimpleNamespace(usage=_ProviderUsage(prompt_tokens=6, completion_tokens=2, total_tokens=8))

    counts: Final = response_token_counts(response)

    assert (counts.prompt_tokens, counts.completion_tokens) == (6, 2)
    assert isinstance(response.usage, Usage)


@pytest.mark.parametrize(("inputs", "outputs"), [(0, 0), (16, 0), (0, 28)])
def test_mixed_chat_pricing_matches_the_same_response_without_placeholders(inputs: int, outputs: int) -> None:
    usage: Final = {"prompt_tokens": 16, "completion_tokens": 28, "total_tokens": 44}
    chat: Final = {"object": "chat.completion", "model": "gpt-4o", "usage": usage}
    mixed: Final = {**chat, "usage": {**usage, "input_tokens": inputs, "output_tokens": outputs}}
    expected: Final = litellm.completion_cost(completion_response=chat, model="gpt-4o")
    assert expected > 0
    assert litellm.completion_cost(completion_response=mixed, model="gpt-4o") == expected
    assert response_token_counts(mixed) == ResponseTokenCounts(16, 28, 0, 0)


def test_mixed_chat_pricing_keeps_chat_and_responses_token_details() -> None:
    usage: Final = {
        "prompt_tokens": 16,
        "completion_tokens": 28,
        "total_tokens": 44,
        "input_tokens": 16,
        "output_tokens": 0,
        "input_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"accepted_prediction_tokens": 7},
    }
    normalized: Final = get_usage_object({"object": "chat.completion", "usage": usage})
    assert normalized is not None
    assert normalized.prompt_tokens_details is not None and normalized.prompt_tokens_details.cached_tokens == 4
    assert normalized.completion_tokens_details is not None
    assert normalized.completion_tokens_details.accepted_prediction_tokens == 7
    assert usage["output_tokens"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_tokens": 9},
        {"total_tokens": None},
        {"completion_tokens": -1, "total_tokens": 15},
        {"completion_tokens": True, "total_tokens": 17},
    ],
)
def test_mixed_chat_pricing_keeps_reported_input_for_ambiguous_counts(overrides: dict[str, int | None]) -> None:
    usage: Final = {
        "prompt_tokens": 16,
        "completion_tokens": 28,
        "total_tokens": 44,
        "input_tokens": 16,
        "output_tokens": 0,
        **overrides,
    }
    counts: Final = response_token_counts({"object": "chat.completion", "usage": usage})
    assert (counts.prompt_tokens, counts.completion_tokens) == (usage["input_tokens"], 0)
