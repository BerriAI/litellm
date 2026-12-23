from collections.abc import Generator
from datetime import datetime, timezone
from typing import Final

import pytest

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

PROVIDERS: Final = ("ollama", "ollama_chat")
FLAT_RATE_MODELS: Final = ("glm-5.3-flash", "glm-5.4", "kimi-k3.1-pro")
OFF_PEAK_MODELS: Final = ("deepseek-v4-pro", "deepseek-v4.1-flash")
PEAK_MOMENTS: Final = (
    pytest.param(datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc), id="tuesday-12:00"),
    pytest.param(datetime(2026, 9, 25, 17, 59, tzinfo=timezone.utc), id="friday-17:59"),
)
OFF_PEAK_MOMENTS: Final = (
    pytest.param(datetime(2026, 9, 22, 11, 59, tzinfo=timezone.utc), id="tuesday-11:59"),
    pytest.param(datetime(2026, 9, 25, 18, 0, tzinfo=timezone.utc), id="friday-18:00"),
    pytest.param(datetime(2026, 9, 26, 14, 0, tzinfo=timezone.utc), id="saturday-14:00"),
    pytest.param(datetime(2026, 9, 27, 14, 0, tzinfo=timezone.utc), id="sunday-14:00"),
)


@pytest.fixture
def local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def ollama_cost_at(provider: str, model: str, moment: datetime) -> float:
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            total_tokens=2_000_000,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400_000),
        ),
    )
    with pinned_billing_time(moment):
        return litellm.completion_cost(completion_response=response, model=model, custom_llm_provider=provider)


def listed_cost(provider: str, model: str) -> float:
    info: Final = litellm.get_model_info(model=model, custom_llm_provider=provider)
    cache_read_cost: Final = info["cache_read_input_token_cost"]
    assert cache_read_cost is not None
    return (
        600_000 * info["input_cost_per_token"] + 400_000 * cache_read_cost + 1_000_000 * info["output_cost_per_token"]
    )


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", FLAT_RATE_MODELS + OFF_PEAK_MODELS)
@pytest.mark.parametrize("moment", PEAK_MOMENTS)
def test_ollama_cloud_bills_cached_and_uncached_tokens_at_the_listed_rates(provider: str, model: str, moment: datetime):
    cost: Final = ollama_cost_at(provider, model, moment)
    assert cost > 0
    assert cost == pytest.approx(listed_cost(provider, model))


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", OFF_PEAK_MODELS)
@pytest.mark.parametrize("moment", OFF_PEAK_MOMENTS)
def test_ollama_cloud_deepseek_bills_half_the_listed_rate_off_peak(provider: str, model: str, moment: datetime):
    assert ollama_cost_at(provider, model, moment) == pytest.approx(listed_cost(provider, model) / 2)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", FLAT_RATE_MODELS)
@pytest.mark.parametrize("moment", OFF_PEAK_MOMENTS)
def test_ollama_cloud_models_without_an_off_peak_rate_bill_the_listed_rate_all_week(
    provider: str, model: str, moment: datetime
):
    assert ollama_cost_at(provider, model, moment) == pytest.approx(listed_cost(provider, model))


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", FLAT_RATE_MODELS + OFF_PEAK_MODELS)
def test_the_cloud_tag_resolves_to_the_same_ollama_model(provider: str, model: str):
    saturday: Final = datetime(2026, 9, 26, 14, 0, tzinfo=timezone.utc)
    tagged: Final = litellm.get_model_info(model=f"{model}:cloud", custom_llm_provider=provider)
    untagged: Final = litellm.get_model_info(model=model, custom_llm_provider=provider)
    assert {k: v for k, v in tagged.items() if k != "key"} == {k: v for k, v in untagged.items() if k != "key"}
    assert ollama_cost_at(provider, f"{model}:cloud", saturday) == pytest.approx(
        ollama_cost_at(provider, model, saturday)
    )


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("model", FLAT_RATE_MODELS + OFF_PEAK_MODELS)
def test_the_cloud_tag_is_still_sent_to_ollama(provider: str, model: str):
    assert litellm.get_llm_provider(model=f"{provider}/{model}:cloud")[0] == f"{model}:cloud"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", FLAT_RATE_MODELS + OFF_PEAK_MODELS)
def test_ollama_and_ollama_chat_agree_on_price_limits_and_capabilities(model: str):
    provider_specific: Final = {"key", "litellm_provider", "supported_openai_params"}
    ollama, ollama_chat = (
        {
            k: v
            for k, v in litellm.get_model_info(model=model, custom_llm_provider=provider).items()
            if k not in provider_specific
        }
        for provider in PROVIDERS
    )
    assert ollama == ollama_chat
    assert ollama["supports_reasoning"] and ollama["supports_function_calling"] and ollama["supports_prompt_caching"]
