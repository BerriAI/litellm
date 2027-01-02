from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm import completion_cost, cost_per_token, get_model_info
from litellm.cost.realtime.calculator import handle_realtime_stream_cost_calculation
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import TranscriptionResponse, Usage

REPO_ROOT: Final = Path(__file__).parents[4]
MAIN_COST_MAP: Final = REPO_ROOT / "model_prices_and_context_window.json"
BACKUP_COST_MAP: Final = REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"
COST_MAP_ADAPTER: Final = TypeAdapter(dict[str, dict[str, object]])
A_MILLION: Final = 1_000_000
AN_HOUR_IN_SECONDS: Final = 3600

TOKEN_PRICED_NAMES: Final = (
    "gpt-chat-latest",
    "codex-mini",
    "model-router",
    "cohere-command-a",
    "grok-4-20-reasoning",
    "grok-4-20-non-reasoning",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-mythos-5-2-fast",
    "claude-fable-5-2",
    "claude-fable-5-2-fast",
    "claude-opus-5-5-fast",
)
GROK_4_20_NAMES: Final = ("grok-4-20-reasoning", "grok-4-20-non-reasoning")
LIVE_REALTIME_NAMES: Final = ("gpt-live-1", "gpt-live-1.1", "gpt-live-1.2")
LIVE_NAMES: Final = (*LIVE_REALTIME_NAMES, "gpt-live-transcribe")
CATALOG_NAMES: Final = TOKEN_PRICED_NAMES + ("whisper", *LIVE_NAMES)


def _cost_map_entry(path: Path, catalog_name: str) -> dict[str, object]:
    return COST_MAP_ADAPTER.validate_json(path.read_bytes())[f"azure_ai/{catalog_name}"]


def _whisper_transcription_cost(duration_seconds: int) -> float:
    transcription: Final = TranscriptionResponse(text="hello")
    transcription._hidden_params = {  # pyright: ignore[reportPrivateUsage]  # TranscriptionResponse exposes no public hidden-params setter
        "custom_llm_provider": "azure_ai",
        "model": "azure_ai/whisper",
        "audio_transcription_duration": duration_seconds,
    }
    return completion_cost(
        completion_response=transcription,
        model="azure_ai/whisper",
        custom_llm_provider="azure_ai",
        call_type="atranscription",
    )


@pytest.mark.parametrize("catalog_name", CATALOG_NAMES)
def test_azure_ai_catalog_name_routes_to_azure_ai(catalog_name: str) -> None:
    routed_model, provider, _, _ = get_llm_provider(model=f"azure_ai/{catalog_name}")
    assert (routed_model, provider) == (catalog_name, "azure_ai")


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("catalog_name", TOKEN_PRICED_NAMES)
def test_azure_ai_catalog_name_charges_its_own_entry_per_token(catalog_name: str) -> None:
    entry: Final = get_model_info(f"azure_ai/{catalog_name}")
    prompt_cost, completion_cost_usd = cost_per_token(
        model=f"azure_ai/{catalog_name}", prompt_tokens=A_MILLION, completion_tokens=A_MILLION
    )
    assert prompt_cost > 0
    assert prompt_cost == pytest.approx(A_MILLION * entry["input_cost_per_token"])
    assert completion_cost_usd == pytest.approx(A_MILLION * entry["output_cost_per_token"])


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("catalog_name", TOKEN_PRICED_NAMES)
def test_azure_ai_catalog_name_prices_the_same_in_any_casing(catalog_name: str) -> None:
    lowercase_cost = cost_per_token(model=f"azure_ai/{catalog_name}", prompt_tokens=A_MILLION, completion_tokens=0)
    upper_cost = cost_per_token(model=f"azure_ai/{catalog_name.upper()}", prompt_tokens=A_MILLION, completion_tokens=0)
    assert upper_cost == lowercase_cost


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("catalog_name", GROK_4_20_NAMES)
def test_azure_ai_grok_4_20_bills_cached_prompt_tokens_at_the_input_price(catalog_name: str) -> None:
    uncached_prompt_cost, _ = cost_per_token(
        model=f"azure_ai/{catalog_name}", prompt_tokens=A_MILLION, completion_tokens=0
    )
    cached_prompt_cost, _ = cost_per_token(
        model=f"azure_ai/{catalog_name}",
        prompt_tokens=A_MILLION,
        completion_tokens=0,
        cache_read_input_tokens=A_MILLION,
    )
    assert uncached_prompt_cost > 0
    assert cached_prompt_cost == pytest.approx(uncached_prompt_cost)


@pytest.mark.usefixtures("local_model_cost_map")
def test_azure_ai_whisper_catalog_name_is_priced_per_second() -> None:
    one_second_cost: Final = _whisper_transcription_cost(1)
    one_hour_cost: Final = _whisper_transcription_cost(AN_HOUR_IN_SECONDS)
    assert one_second_cost > 0
    assert one_hour_cost == pytest.approx(AN_HOUR_IN_SECONDS * one_second_cost)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("catalog_name", LIVE_NAMES)
def test_azure_ai_live_catalog_name_resolves_to_its_own_entry_at_the_azure_rate(catalog_name: str) -> None:
    entry: Final = get_model_info(f"azure_ai/{catalog_name}")
    azure_entry: Final = get_model_info(f"azure/{catalog_name}")

    assert entry["key"] == f"azure_ai/{catalog_name}"
    assert entry["litellm_provider"] == "azure_ai"
    assert entry["input_cost_per_second"] == azure_entry["input_cost_per_second"]
    assert entry["mode"] == azure_entry["mode"]
    assert entry["supported_endpoints"] == azure_entry["supported_endpoints"]


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("catalog_name", LIVE_REALTIME_NAMES)
def test_azure_ai_live_catalog_name_bills_a_closed_session_at_its_second_rate(catalog_name: str) -> None:
    entry: Final = get_model_info(f"azure_ai/{catalog_name}")
    results: Final = [
        {"type": "session.started", "session": {"model": catalog_name}},
        {"type": "session.closed", "usage": {"seconds": AN_HOUR_IN_SECONDS}},
    ]
    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="azure_ai",
        litellm_model_name=f"azure_ai/{catalog_name}",
    )

    assert cost == pytest.approx(AN_HOUR_IN_SECONDS * entry["input_cost_per_second"])


@pytest.mark.parametrize("catalog_name", CATALOG_NAMES)
def test_azure_ai_catalog_entry_source_and_backup_match(catalog_name: str) -> None:
    main_entry = _cost_map_entry(MAIN_COST_MAP, catalog_name)
    backup_entry = _cost_map_entry(BACKUP_COST_MAP, catalog_name)

    assert backup_entry == main_entry


def test_azure_ai_model_router_spellings_share_one_entry() -> None:
    underscore_entry = _cost_map_entry(MAIN_COST_MAP, "model_router")
    hyphen_entry = _cost_map_entry(MAIN_COST_MAP, "model-router")

    assert {k: v for k, v in underscore_entry.items() if k != "comment"} == {
        k: v for k, v in hyphen_entry.items() if k != "comment"
    }
