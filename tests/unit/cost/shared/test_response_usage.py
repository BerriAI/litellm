from types import SimpleNamespace
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.cost.shared.response_usage import ResponseTokenCounts, response_token_counts
from litellm.types.llms.openai import ResponseAPIUsage
from litellm.types.utils import ImageResponse, ModelResponse, Usage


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


def _image_cost(requested_model: str, provider_model: dict[str, str]) -> float:
    return litellm.completion_cost(
        completion_response=ImageResponse(
            created=1788457009,
            data=[{"b64_json": "/9j/4AAQSkZJRg=="}],
            usage={
                "input_tokens": 9,
                "output_tokens": 196,
                "total_tokens": 205,
                "input_tokens_details": {"text_tokens": 9, "image_tokens": 0},
                "output_tokens_details": {"image_tokens": 196, "text_tokens": 0},
            },
            **provider_model,
        ),
        model=requested_model,
        custom_llm_provider="openai",
        call_type="image_generation",
    )


def test_image_cost_is_priced_by_the_requested_model_whatever_model_the_provider_reports() -> None:
    assert _image_cost("gpt-image-2", {"model": "gpt-image-1-mini"}) == _image_cost("gpt-image-2", {})


def test_image_model_with_no_price_row_is_not_priced_by_the_model_the_provider_reports() -> None:
    with pytest.raises(Exception, match="Model not found in cost map"):
        _image_cost("an-image-model-with-no-price-row", {"model": "gpt-image-1-mini"})
