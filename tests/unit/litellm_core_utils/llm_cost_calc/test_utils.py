import asyncio
import math
import uuid
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.utils import CompletionTokensDetailsWrapper, ModelResponse, PromptTokensDetailsWrapper, Usage

TIER_MODEL: Final = "tier-priced-test-model"
TIER_ROW: Final[Mapping[str, float]] = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "cache_read_input_token_cost": 1e-06,
        "input_cost_per_token_flex": 1e-06,
        "output_cost_per_token_flex": 2e-06,
        "cache_read_input_token_cost_flex": 2.5e-07,
        "input_cost_per_token_balanced": 2e-06,
        "output_cost_per_token_balanced": 4e-06,
        "cache_read_input_token_cost_balanced": 5e-07,
    }
)
PROMPT_TOKENS: Final = 1000
CACHED_TOKENS: Final = 200
COMPLETION_TOKENS: Final = 500
TIER_API_BASE: Final = "https://tier-pricing.invalid/v1"
AUDIO_TIER_MODEL: Final = "tier-priced-gemini-audio-test-model"
AUDIO_TIER_ROW: Final[Mapping[str, float]] = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "cache_read_input_token_cost": 1e-06,
        "input_cost_per_audio_token": 3e-06,
        "cache_read_input_audio_token_cost": 2e-06,
        "input_cost_per_audio_token_flex": 1e-06,
        "input_cost_per_audio_token_priority": 2e-06,
        "cache_read_input_audio_token_cost_flex": 4e-07,
        "cache_read_input_audio_token_cost_priority": 8e-07,
    }
)


@pytest.mark.parametrize("image_tokens", (60, 100))
@pytest.mark.parametrize(
    ("service_tier", "priority_rate", "image_rate"),
    ((None, 11e-06, 7e-06), ("priority", 11e-06, 11e-06), ("flex", 11e-06, 7e-06), ("priority", 0.0, 0.0)),
)
def test_completion_cost_uses_priority_image_output_rate(
    local_model_cost_map: None, service_tier: str | None, priority_rate: float, image_rate: float, image_tokens: int
) -> None:
    model: Final = "gemini-synthetic-image-priority"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 5e-06,
                "output_cost_per_image_token": 7e-06,
                "output_cost_per_image_token_priority": priority_rate,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=20,
            completion_tokens=100,
            total_tokens=120,
            completion_tokens_details=CompletionTokensDetailsWrapper(image_tokens=image_tokens),
        ),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier=service_tier
    )
    assert cost == pytest.approx(20 * 3e-06 + (100 - image_tokens) * 5e-06 + image_tokens * image_rate)


@pytest.mark.parametrize(
    ("service_tier", "image_input_rate", "cached_image_rate"),
    ((None, 6e-07, 4e-08), ("priority", 11e-07, 7e-08), ("flex", 6e-07, 4e-08)),
)
def test_completion_cost_uses_priority_image_input_and_cache_read_rates(
    local_model_cost_map: None, service_tier: str | None, image_input_rate: float, cached_image_rate: float
) -> None:
    model: Final = "gemini-synthetic-image-input-priority"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 5e-07,
                "output_cost_per_token": 3e-06,
                "cache_read_input_token_cost": 5e-08,
                "input_cost_per_image_token": 6e-07,
                "input_cost_per_image_token_priority": 11e-07,
                "cache_read_input_image_token_cost": 4e-08,
                "cache_read_input_image_token_cost_priority": 7e-08,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=100,
            completion_tokens=4,
            total_tokens=104,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                text_tokens=50,
                image_tokens=50,
                cached_tokens=40,
                cached_tokens_details=CachedTokensDetails(text_tokens=10, image_tokens=30),
            ),
        ),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier=service_tier
    )
    assert cost == pytest.approx(
        40 * 5e-07 + 10 * 5e-08 + 20 * image_input_rate + 30 * cached_image_rate + 4 * 3e-06
    )


@pytest.mark.parametrize(
    ("service_tier", "priority_rate", "image_rate"),
    ((None, 11e-06, 7e-06), ("priority", 11e-06, 11e-06), ("priority", None, 7e-06), ("flex", 11e-06, 7e-06)),
)
def test_completion_cost_uses_priority_rate_for_image_only_model(
    local_model_cost_map: None, service_tier: str | None, priority_rate: float | None, image_rate: float
) -> None:
    model: Final = "gemini-synthetic-image-only-priority"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_image_token": 7e-06,
                "output_cost_per_image_token_priority": priority_rate,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=20, completion_tokens=100, total_tokens=120),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier=service_tier
    )
    assert cost == pytest.approx(20 * 3e-06 + 100 * image_rate)


@pytest.mark.parametrize("prompt_tokens", (199_999, 200_000, 200_001))
@pytest.mark.parametrize(
    ("service_tier", "flat_rate", "context_rate"),
    ((None, 7e-06, 11e-06), ("priority", 13e-06, 17e-06), ("flex", 19e-06, 23e-06)),
)
def test_completion_cost_uses_total_prompt_for_audio_context_tiers(
    local_model_cost_map: None, prompt_tokens: int, service_tier: str | None, flat_rate: float, context_rate: float
) -> None:
    model: Final = "gemini-synthetic-audio-context"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 5e-06,
                "input_cost_per_audio_token": 7e-06,
                "input_cost_per_audio_token_above_200k_tokens": 11e-06,
                "input_cost_per_audio_token_priority": 13e-06,
                "input_cost_per_audio_token_above_200k_tokens_priority": 17e-06,
                "input_cost_per_audio_token_flex": 19e-06,
                "input_cost_per_audio_token_above_200k_tokens_flex": 23e-06,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=10,
            total_tokens=prompt_tokens + 10,
            prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=100),
        ),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier=service_tier
    )
    audio_rate: Final = context_rate if prompt_tokens > 200_000 else flat_rate
    assert cost == pytest.approx((prompt_tokens - 100) * 3e-06 + 100 * audio_rate + 10 * 5e-06)


@pytest.mark.parametrize("prompt_tokens", (200_000, 200_001))
def test_batch_cost_uses_audio_context_and_image_output_tiers(local_model_cost_map: None, prompt_tokens: int) -> None:
    from litellm.cost_calculator import batch_cost_calculator

    model: Final = "gemini-synthetic-batch-audio-context"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 6e-06,
                "output_cost_per_token": 10e-06,
                "input_cost_per_token_batches": 3e-06,
                "output_cost_per_token_batches": 5e-06,
                "input_cost_per_token_above_200k_tokens_batches": 13e-06,
                "output_cost_per_token_above_200k_tokens_batches": 17e-06,
                "output_cost_per_image_token_batches": 19e-06,
                "input_cost_per_audio_token_batches": 7e-06,
                "input_cost_per_audio_token_above_200k_tokens_batches": 11e-06,
            }
        }
    )
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=20,
        total_tokens=prompt_tokens + 20,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=100),
        completion_tokens_details=CompletionTokensDetailsWrapper(image_tokens=10),
    )
    cost: Final = batch_cost_calculator(model=model, custom_llm_provider="vertex_ai", usage=usage)
    audio_rate: Final = 11e-06 if prompt_tokens > 200_000 else 7e-06
    input_rate: Final = 13e-06 if prompt_tokens > 200_000 else 3e-06
    output_rate: Final = 17e-06 if prompt_tokens > 200_000 else 5e-06
    assert sum(cost) == pytest.approx(
        (prompt_tokens - 100) * input_rate + 100 * audio_rate + 10 * output_rate + 10 * 19e-06
    )


@pytest.mark.parametrize("prompt_tokens", (200_000, 200_001))
def test_completion_cost_uses_flex_context_input_and_output_rates(
    local_model_cost_map: None, prompt_tokens: int
) -> None:
    model: Final = "gemini-synthetic-flex-context"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 6e-06,
                "output_cost_per_token": 10e-06,
                "input_cost_per_token_flex": 3e-06,
                "output_cost_per_token_flex": 5e-06,
                "input_cost_per_token_above_200k_tokens_flex": 7e-06,
                "output_cost_per_token_above_200k_tokens_flex": 11e-06,
            }
        }
    )
    response: Final = ModelResponse(
        model=model, usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=10, total_tokens=prompt_tokens + 10)
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier="flex"
    )
    input_rate: Final = 7e-06 if prompt_tokens > 200_000 else 3e-06
    output_rate: Final = 11e-06 if prompt_tokens > 200_000 else 5e-06
    assert cost == pytest.approx(prompt_tokens * input_rate + 10 * output_rate)


def test_completion_cost_bills_flex_image_output_tokens_at_the_flex_image_rate(local_model_cost_map: None) -> None:
    model: Final = "gemini-synthetic-flex-image-output"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "gemini",
                "mode": "image_generation",
                "input_cost_per_token": 6e-06,
                "output_cost_per_token": 10e-06,
                "output_cost_per_image_token": 40e-06,
                "input_cost_per_token_flex": 3e-06,
                "output_cost_per_token_flex": 5e-06,
                "output_cost_per_image_token_flex": 20e-06,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=13,
            completion_tokens=1299,
            total_tokens=1312,
            completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=9, image_tokens=1290),
        ),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="gemini", service_tier="flex"
    )
    assert cost == pytest.approx(13 * 3e-06 + 9 * 5e-06 + 1290 * 20e-06)


@pytest.mark.parametrize(
    ("audio_fields", "audio_rate"),
    (
        ({}, 3e-06),
        ({"input_cost_per_audio_token": 7e-06}, 7e-06),
        ({"input_cost_per_audio_token_above_200k_tokens": 11e-06}, 11e-06),
        ({"input_cost_per_audio_token_above_200k_tokens_priority": 0.0}, 0.0),
    ),
)
def test_audio_context_rates_preserve_fallbacks_and_explicit_zero(
    local_model_cost_map: None, audio_fields: Mapping[str, float], audio_rate: float
) -> None:
    model: Final = "gemini-synthetic-audio-fallback"
    litellm.register_model(
        {
            model: {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 5e-06,
                **audio_fields,
            }
        }
    )
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=200_001,
            completion_tokens=10,
            total_tokens=200_011,
            prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=100),
        ),
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="vertex_ai", service_tier="priority"
    )
    assert cost == pytest.approx(199_901 * 3e-06 + 100 * audio_rate + 10 * 5e-06)


def _cost_at(prices: Mapping[str, float], column_suffix: str) -> float:
    return (
        (PROMPT_TOKENS - CACHED_TOKENS) * prices[f"input_cost_per_token{column_suffix}"]
        + CACHED_TOKENS * prices[f"cache_read_input_token_cost{column_suffix}"]
        + COMPLETION_TOKENS * prices[f"output_cost_per_token{column_suffix}"]
    )


def _register_tier_model() -> None:
    litellm.register_model({TIER_MODEL: {"litellm_provider": "openai", "mode": "chat", **TIER_ROW}})


@pytest.mark.parametrize(
    ("service_tier", "column_suffix"),
    [
        pytest.param(None, "", id="no-tier-bills-base"),
        pytest.param("auto", "", id="auto-bills-base"),
        pytest.param("default", "", id="default-bills-base"),
        pytest.param("priority", "", id="tier-without-columns-bills-base"),
        pytest.param("flex", "_flex", id="flex"),
        pytest.param("balanced", "_balanced", id="balanced"),
        pytest.param("BALANCED", "_balanced", id="balanced-any-case"),
    ],
)
def test_completion_cost_bills_the_price_columns_of_the_service_tier(
    local_model_cost_map: None, service_tier: str | None, column_suffix: str
) -> None:
    _register_tier_model()
    response: Final = ModelResponse(
        model=TIER_MODEL,
        usage=Usage(
            prompt_tokens=PROMPT_TOKENS,
            completion_tokens=COMPLETION_TOKENS,
            total_tokens=PROMPT_TOKENS + COMPLETION_TOKENS,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=CACHED_TOKENS),
        ),
    )

    cost: Final = litellm.completion_cost(
        completion_response=response, model=TIER_MODEL, custom_llm_provider="openai", service_tier=service_tier
    )

    assert cost == pytest.approx(_cost_at(TIER_ROW, column_suffix))


@pytest.mark.parametrize(
    ("service_tier", "audio_rate_key", "cache_audio_rate_key"),
    (
        pytest.param("flex", "input_cost_per_audio_token_flex", "cache_read_input_audio_token_cost_flex"),
        pytest.param("priority", "input_cost_per_audio_token_priority", "cache_read_input_audio_token_cost_priority"),
    ),
)
def test_gemini_audio_and_cached_audio_use_service_tier_rates(
    local_model_cost_map: None, service_tier: str, audio_rate_key: str, cache_audio_rate_key: str
) -> None:
    litellm.register_model(
        {
            AUDIO_TIER_MODEL: {
                "litellm_provider": "gemini",
                "mode": "chat",
                **AUDIO_TIER_ROW,
            }
        }
    )
    usage: Final = Usage(
        prompt_tokens=40,
        completion_tokens=0,
        total_tokens=40,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=20,
            audio_tokens=20,
            cached_tokens=10,
            cached_tokens_details=CachedTokensDetails(audio_tokens=10),
        ),
    )
    response: Final = ModelResponse(model=AUDIO_TIER_MODEL, usage=usage)

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=AUDIO_TIER_MODEL,
        custom_llm_provider="gemini",
        service_tier=service_tier,
    )

    expected: Final = (
        20 * AUDIO_TIER_ROW["input_cost_per_token"]
        + 10 * AUDIO_TIER_ROW[audio_rate_key]
        + 10 * AUDIO_TIER_ROW[cache_audio_rate_key]
    )
    assert cost == pytest.approx(expected)


LONG_CONTEXT_TIER_MODEL: Final = "long-context-tier-priced-test-model"
LONG_CONTEXT_TIER_ROW: Final[Mapping[str, float]] = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "input_cost_per_token_ultrafast": 1e-05,
        "output_cost_per_token_ultrafast": 2e-05,
        "input_cost_per_token_above_272k_tokens_ultrafast": 5e-05,
        "output_cost_per_token_above_272k_tokens_ultrafast": 6e-05,
    }
)


@pytest.mark.parametrize(
    ("service_tier", "prompt_tokens", "input_rate", "output_rate"),
    (
        pytest.param("ultrafast", 300_000, 5e-05, 6e-05, id="long-ultrafast"),
        pytest.param(None, 300_000, 4e-06, 8e-06, id="long-standard"),
        pytest.param("ultrafast", 1_000, 1e-05, 2e-05, id="short-ultrafast"),
        pytest.param("priority", 300_000, 4e-06, 8e-06, id="long-priority-falls-back"),
    ),
)
def test_completion_cost_uses_only_the_request_tiers_long_context_rates(
    local_model_cost_map: None,
    service_tier: str | None,
    prompt_tokens: int,
    input_rate: float,
    output_rate: float,
) -> None:
    litellm.register_model(
        {
            LONG_CONTEXT_TIER_MODEL: {
                "litellm_provider": "openai",
                "mode": "chat",
                **dict(LONG_CONTEXT_TIER_ROW),
            }
        }
    )
    completion_tokens: Final = 100
    response: Final = ModelResponse(
        model=LONG_CONTEXT_TIER_MODEL,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=LONG_CONTEXT_TIER_MODEL,
        custom_llm_provider="openai",
        service_tier=service_tier,
    )

    assert cost == pytest.approx(prompt_tokens * input_rate + completion_tokens * output_rate)


class _CostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cost_by_model_group: Mapping[str, float] = MappingProxyType({})

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = kwargs.get("standard_logging_object")
        cost: Final = kwargs.get("response_cost")
        if isinstance(payload, dict) and isinstance(cost, float):
            self.cost_by_model_group = MappingProxyType(
                {**self.cost_by_model_group, str(payload.get("model_group")): cost}
            )


async def _logged_cost(recorder: _CostRecorder, model_group: str) -> float:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)
    assert model_group in recorder.cost_by_model_group, recorder.cost_by_model_group
    return recorder.cost_by_model_group[model_group]


def _chat_completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl-tier",
        "object": "chat.completion",
        "created": 0,
        "model": TIER_MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": PROMPT_TOKENS,
            "completion_tokens": COMPLETION_TOKENS,
            "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS,
            "prompt_tokens_details": {"cached_tokens": CACHED_TOKENS},
        },
    }


DEPLOYMENT_OVERRIDE: Final = 9e-06
PRICE_COLUMNS: Final = ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost")
PARITY_ROW: Final[Mapping[str, float]] = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "cache_read_input_token_cost": 1e-06,
        **{
            f"{column}_{tier}": price
            for tier in ("flex", "balanced")
            for column, price in zip(PRICE_COLUMNS, (1e-06, 2e-06, 2.5e-07), strict=True)
        },
    }
)


@pytest.mark.parametrize(
    "overridden_columns",
    [
        pytest.param((), id="catalog-only"),
        *(pytest.param((column,), id=f"deployment-overrides-{column}") for column in PRICE_COLUMNS),
        pytest.param(PRICE_COLUMNS, id="deployment-overrides-all"),
    ],
)
@pytest.mark.asyncio
async def test_router_prices_balanced_columns_by_the_same_rules_as_flex(
    local_model_cost_map: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    overridden_columns: tuple[str, ...],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    litellm.register_model({TIER_MODEL: {"litellm_provider": "openai", "mode": "chat", **PARITY_ROW}})
    respx_mock.post(f"{TIER_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_completion_body())
    )
    group: Final = {tier: f"{tier}-{uuid.uuid4().hex}" for tier in ("flex", "balanced")}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": group[tier],
                "litellm_params": {
                    "model": f"openai/{TIER_MODEL}",
                    "api_key": "sk-test",
                    "api_base": TIER_API_BASE,
                    **{f"{column}_{tier}": DEPLOYMENT_OVERRIDE for column in overridden_columns},
                },
            }
            for tier in ("flex", "balanced")
        ]
    )

    for tier in ("flex", "balanced"):
        await router.acompletion(model=group[tier], messages=[{"role": "user", "content": "hi"}], service_tier=tier)
    flex_cost: Final = await _logged_cost(recorder, group["flex"])
    balanced_cost: Final = await _logged_cost(recorder, group["balanced"])

    assert balanced_cost == pytest.approx(flex_cost)
    if not overridden_columns:
        assert balanced_cost == pytest.approx(_cost_at(PARITY_ROW, "_balanced"))


def _vertex_cost_with_cache_writes(model: str, prompt_tokens: int, cache_creation_tokens: int) -> float:
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=100,
            total_tokens=prompt_tokens + 100,
            cache_creation_input_tokens=cache_creation_tokens,
        ),
    )
    return litellm.completion_cost(completion_response=response, model=model, custom_llm_provider="vertex_ai")


@pytest.mark.parametrize(
    "model",
    (
        "gemini-2.5-pro",
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-customtools",
        "vertex_ai/gemini-3-pro-preview",
        "vertex_ai/gemini-3.1-pro-preview",
        "vertex_ai/gemini-3.1-pro-preview-customtools",
    ),
)
def test_vertex_gemini_pro_bills_cache_writes_above_200k_at_the_above_200k_input_rate(
    local_model_cost_map: None, model: str
) -> None:
    rates: Final = litellm.get_model_info(model=model, custom_llm_provider="vertex_ai")
    input_rate_above_200k: Final = rates.get("input_cost_per_token_above_200k_tokens")
    output_rate_above_200k: Final = rates.get("output_cost_per_token_above_200k_tokens")
    cache_creation_tokens: Final = 150_000
    below: Final = _vertex_cost_with_cache_writes(model, 190_000, cache_creation_tokens)
    above: Final = _vertex_cost_with_cache_writes(model, 210_000, cache_creation_tokens)

    assert input_rate_above_200k is not None and output_rate_above_200k is not None
    assert above > below
    assert math.isclose(above, 210_000 * input_rate_above_200k + 100 * output_rate_above_200k)


def test_token_cost_reads_updated_deployment_tiers(local_model_cost_map: None) -> None:
    model: Final = "openai/test-deployment-tiers"

    def register_tier(rate: float) -> None:
        litellm.register_model(
            {
                model: {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "tiered_pricing": [{"range": [0, 100], "input_cost_per_token": rate}],
                }
            }
        )

    register_tier(0.25)
    assert litellm.cost_per_token(model=model, prompt_tokens=4)[0] == 1.0
    register_tier(0.5)
    assert litellm.cost_per_token(model=model, prompt_tokens=6)[0] == 3.0
