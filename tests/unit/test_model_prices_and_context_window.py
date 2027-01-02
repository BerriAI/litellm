from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from datetime import date
from itertools import chain, product
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

import litellm
from litellm.cost.entry import completion_cost
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.litellm_core_utils.fallback_generalizations import match_capability_generalizations
from litellm.litellm_core_utils.health_check_helpers import wildcard_health_check_models
from litellm.litellm_core_utils.reasoning_effort_capability import (
    REASONING_EFFORT_ADVERTISEMENT_ORDER,
    resolve_supported_reasoning_efforts,
)
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse, OCRUsageInfo
from litellm.llms.bedrock.common_utils import BedrockModelInfo
from litellm.llms.openai.chat.gpt_reasoning_transformation import is_gpt_reasoning_series_name
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.proxy.common_utils.token_count_settings import resolve_token_count_settings
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CompletionTokensDetailsWrapper,
    LlmProviders,
    PromptTokensDetailsWrapper,
    SearchFreeRequests,
    Usage,
)
from litellm.utils import ProviderConfigManager

REPO_ROOT = Path(__file__).parents[2]
PRICES_PATH = REPO_ROOT / "model_prices_and_context_window.json"
BACKUP_PRICES_PATH = REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"

CostMap = Mapping[str, Mapping[str, JsonValue]]


@pytest.fixture(scope="module")
def prices() -> dict:
    return json.loads(PRICES_PATH.read_text())


@pytest.mark.parametrize("context_tier", ("", "_above_200k_tokens"))
def test_perplexity_grok_cache_writes_cost_the_same_as_uncached_input(prices: CostMap, context_tier: str) -> None:
    row: Final = prices["perplexity/xai/grok-4.7"]

    assert row[f"cache_creation_input_token_cost{context_tier}"] == row[f"input_cost_per_token{context_tier}"]


@pytest.mark.parametrize("retired_model", ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp"))
def test_retired_deepseek_flash_names_point_to_the_live_model(prices: CostMap, retired_model: str) -> None:
    bare: Final = _ShutdownRow.model_validate(prices[retired_model])
    qualified: Final = _ShutdownRow.model_validate(prices[f"deepseek/{retired_model}"])
    assert bare.deprecation_date is not None
    assert date.fromisoformat(bare.deprecation_date).isoformat() == qualified.deprecation_date
    assert bare.successor_model is not None
    assert qualified.successor_model == f"deepseek/{bare.successor_model}"
    assert _ShutdownRow.model_validate(prices[bare.successor_model]).deprecation_date is None
    assert _ShutdownRow.model_validate(prices[qualified.successor_model]).deprecation_date is None


@pytest.mark.parametrize(
    ("model", "provider", "mode"),
    (
        ("groq/meta-models/muse-spark-open", "groq", "chat"),
        ("groq/minimaxai/minimax-m2.7", "groq", "chat"),
        ("perplexity/google/gemini-4-neon", "perplexity", "responses"),
        ("fireworks_ai/accounts/fireworks/models/inkling-2-mini", "fireworks_ai", "chat"),
        ("databricks/databricks-gemini-nano-banana-2-1", "databricks", "chat"),
        ("azure_ai/MAI-Image-2.7", "azure_ai", "image_generation"),
        ("azure_ai/MAI-Image-2.7-Flash", "azure_ai", "image_generation"),
        ("mistral/zai-glm-5-4", "mistral", "chat"),
        ("nebius/zai-org/GLM-5.4", "nebius", "chat"),
    ),
)
def test_provider_model_info_resolves_in_its_published_mode(
    local_model_cost_map: None, model: str, provider: str, mode: str
) -> None:
    info: Final = litellm.get_model_info(model)
    assert (info["litellm_provider"], info["mode"]) == (provider, mode)


@pytest.mark.parametrize(
    ("model", "mode", "endpoints"),
    (
        ("openai/Qwen/Qwen3-ASR-1.7B", "audio_transcription", ("/v1/audio/transcriptions", "/v1/chat/completions")),
        ("fireworks_ai/accounts/fireworks/models/rune", "decisions", ("/v1/systemone",)),
        ("fireworks_ai/rune", "decisions", ("/v1/systemone",)),
        ("fal_ai/alibaba/happy-wan/prime/text-to-video", "video_generation", ("/v1/videos",)),
        ("fal_ai/alibaba/happy-wan/prime/image-to-video", "video_generation", ("/v1/videos",)),
        ("gemini/gemini-4-live", "realtime", ("/v1/realtime",)),
        ("gemini/gemini-4-live-translate", "realtime", ("/v1/realtime",)),
        ("cysuo/deepseek-v4.1-flash", "chat", ("/v1/chat/completions", "/v1/responses", "/v1/messages")),
        ("cysuo/deepseek-v4.1-flash-1017", "chat", ("/v1/chat/completions", "/v1/responses", "/v1/messages")),
        ("cysuo/ernie-5.5-flash-preview", "chat", ("/v1/chat/completions", "/v1/responses", "/v1/messages")),
        ("cysuo/glm-5.1", "chat", ("/v1/chat/completions", "/v1/responses", "/v1/messages")),
    ),
)
def test_registry_models_resolve_on_their_published_endpoints(
    local_model_cost_map: None, model: str, mode: str, endpoints: tuple[str, ...]
) -> None:
    info: Final = litellm.get_model_info(model)
    assert (info["mode"], info["supported_endpoints"]) == (mode, list(endpoints))


def test_gemini_live_translate_bills_only_audio_tokens(local_model_cost_map: None, prices: CostMap) -> None:
    model: Final = "gemini/gemini-4-live-translate"
    row: Final = prices[model]
    usage: Final = Usage(
        prompt_tokens=10,
        completion_tokens=15,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=10, text_tokens=0),
        completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=12, text_tokens=3),
    )

    assert litellm.cost_per_token(model=model, usage_object=usage) == pytest.approx(
        (10 * row["input_cost_per_audio_token"], 12 * row["output_cost_per_audio_token"])
    )


@pytest.mark.parametrize(
    "model",
    (
        "cysuo/deepseek-v4-pro-0813",
        "cysuo/deepseek-v4.1-flash",
        "cysuo/deepseek-v4.1-flash-1017",
        "cysuo/ernie-5.5-flash-preview",
        "cysuo/glm-5.3",
    ),
)
def test_cysuo_bills_cached_prompt_tokens_at_its_cache_read_rate(
    local_model_cost_map: None, prices: CostMap, model: str
) -> None:
    input_rate: Final = prices[model]["input_cost_per_token"]
    output_rate: Final = prices[model]["output_cost_per_token"]
    cache_rate: Final = prices[model]["cache_read_input_token_cost"]
    assert isinstance(input_rate, float) and isinstance(output_rate, float) and isinstance(cache_rate, float)
    assert 0 < cache_rate < input_rate < output_rate

    costs: Final = litellm.cost_per_token(
        model=model,
        usage_object=Usage(
            prompt_tokens=19,
            completion_tokens=11,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=7),
        ),
    )

    assert costs == pytest.approx((12 * input_rate + 7 * cache_rate, 11 * output_rate))


@pytest.mark.parametrize(
    "model",
    ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst"),
)
def test_foundry_openai_models_resolve_to_their_own_registry_rows(
    local_model_cost_map: None, prices: CostMap, model: str
) -> None:
    key: Final = f"azure_ai/{model}"
    info: Final = litellm.get_model_info(key)
    row: Final = prices[key]
    assert (info["litellm_provider"], info["mode"], info["supported_endpoints"]) == (
        "azure_ai",
        row["mode"],
        row["supported_endpoints"],
    )
    assert info["input_cost_per_token"] == row["input_cost_per_token"]


def test_mai_code_flash_uses_the_cached_input_rate(local_model_cost_map: None, prices: CostMap) -> None:
    model: Final = "azure_ai/MAI-Code-2-Flash"
    row: Final = prices[model]
    costs: Final = litellm.cost_per_token(
        model=model,
        usage_object=Usage(
            prompt_tokens=1,
            completion_tokens=1,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=1),
        ),
    )
    assert costs == (row["cache_read_input_token_cost"], row["output_cost_per_token"])


@pytest.mark.parametrize("model", ("azure/gpt-audio-1.5-2026-02-23", "azure/gpt-audio-mini-2025-10-06"))
def test_azure_audio_snapshot_capabilities_match_declared_modalities(model: str, local_model_cost_map: None) -> None:
    catalog: Final = TypeAdapter(dict[str, JsonValue]).validate_json(PRICES_PATH.read_bytes())
    backup: Final = TypeAdapter(dict[str, JsonValue]).validate_json(BACKUP_PRICES_PATH.read_bytes())
    entry: Final = catalog[model]
    assert isinstance(entry, dict)
    assert entry == backup[model]
    input_modalities: Final = entry["supported_modalities"]
    output_modalities: Final = entry["supported_output_modalities"]
    assert isinstance(input_modalities, list)
    assert isinstance(output_modalities, list)
    expected: Final = ("audio" in input_modalities, "audio" in output_modalities)
    info: Final = litellm.get_model_info(model)
    assert (info["supports_audio_input"], info["supports_audio_output"]) == expected
    assert (litellm.supports_audio_input(model), litellm.supports_audio_output(model)) == expected


@pytest.mark.parametrize("region", ("", "us/", "eu/", "apac/"))
@pytest.mark.parametrize("modality", ("audio", "video"))
def test_azure_gpt_6_3_astra_media_input_matches_declared_modalities(
    region: str, modality: str, local_model_cost_map: None, prices: CostMap
) -> None:
    model: Final = f"azure/{region}gpt-6.3-astra"
    input_modalities: Final = prices[model]["supported_modalities"]
    assert isinstance(input_modalities, list)
    supports_input: Final = {"audio": litellm.supports_audio_input, "video": litellm.supports_video_input}[modality]
    assert supports_input(model) == (modality in input_modalities), (model, modality, input_modalities)


@pytest.mark.parametrize("model", ("gpt-realtime-2.1", "gpt-realtime-2.1-mini"))
def test_openai_realtime_vision_matches_declared_input_modalities(model: str, prices: CostMap) -> None:
    entry: Final = prices[model]
    input_modalities: Final = entry["supported_modalities"]
    assert isinstance(input_modalities, list)
    assert entry.get("supports_vision", False) == ("image" in input_modalities)


class _CopilotEndpointRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    mode: str
    max_input_tokens: int
    max_output_tokens: int
    supported_endpoints: tuple[str, ...]


class _CopilotThinkingCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    supports_reasoning: bool | None = None
    supports_adaptive_thinking: bool | None = None
    supports_legacy_thinking: bool | None = None
    thinking_always_on: bool | None = None
    supports_between_tools_thinking: bool | None = None


def _copilot_endpoint_rows(path: Path) -> Mapping[str, _CopilotEndpointRow]:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    return MappingProxyType(
        {
            key: _CopilotEndpointRow.model_validate(value)
            for key, value in prices.items()
            if key.startswith("github_copilot/") and isinstance(value, dict) and "supported_endpoints" in value
        }
    )


def _thinking_capabilities(prices: Mapping[str, JsonValue], key: str) -> _CopilotThinkingCapabilities:
    return _CopilotThinkingCapabilities.model_validate(prices[key])


def _github_copilot_catalog_rows(path: Path) -> Mapping[str, JsonValue]:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    return MappingProxyType({key: value for key, value in prices.items() if key.startswith("github_copilot/")})


_THINKING_KEYS: Final[tuple[str, ...]] = (
    "supports_reasoning",
    "supports_adaptive_thinking",
    "supports_legacy_thinking",
    "thinking_always_on",
    "supports_between_tools_thinking",
)


def _anthropic_counterpart(key: str) -> str:
    return key.removeprefix("github_copilot/").removesuffix("-fast").replace(".", "-")


@pytest.mark.parametrize(("path",), [(PRICES_PATH,), (BACKUP_PRICES_PATH,)], ids=("main", "backup"))
def test_github_copilot_rows_derive_mode_from_their_endpoints(path: Path) -> None:
    rows: Final[Mapping[str, _CopilotEndpointRow]] = _copilot_endpoint_rows(path)
    assert rows, f"No GitHub Copilot endpoint rows found in {path}"
    assert {key: row.mode for key, row in rows.items()} == {
        key: "chat" if "/v1/chat/completions" in row.supported_endpoints else "responses" for key, row in rows.items()
    }


def _mantle_route_rows_priced_apart_from_their_provider_row(
    prices: Mapping[str, Mapping[str, object]],
) -> tuple[str, ...]:
    route: Final = "bedrock/mantle/"
    provider_rows: Final = {
        key: prices.get(f"bedrock_mantle/{key.removeprefix(route)}") for key in prices if key.startswith(route)
    }
    return tuple(
        key
        for key, provider_row in provider_rows.items()
        if provider_row is not None and _price_fields(prices[key]) != _price_fields(provider_row)
    )


def _price_fields(row: Mapping[str, object]) -> Mapping[str, object]:
    return {field: value for field, value in row.items() if "cost" in field}


def test_bedrock_mantle_route_rows_price_like_their_bedrock_mantle_provider_rows(prices: dict) -> None:
    assert _mantle_route_rows_priced_apart_from_their_provider_row(prices) == ()


@pytest.mark.parametrize("model", ("anthropic.claude-sonnet-5-5", "anthropic.claude-haiku-5-5"))
def test_claude_5_5_costs_the_same_on_both_govcloud_bedrock_prefixes(
    model: str, local_model_cost_map: None, prices: dict
) -> None:
    litellm.register_model({f"bedrock/us-gov-west-1/{model}": prices[f"bedrock/us-gov-west-1/{model}"]})
    litellm.register_model({f"bedrock_mantle/us-gov-west-1/{model}": prices[f"bedrock_mantle/us-gov-west-1/{model}"]})
    tokens: Final = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert litellm.cost_per_token(model=f"bedrock/us-gov-west-1/{model}", **tokens) == litellm.cost_per_token(
        model=f"bedrock_mantle/us-gov-west-1/{model}", **tokens
    )


@pytest.mark.parametrize(
    ("provider", "region", "model"),
    (
        ("bedrock_mantle", "ap-northeast-1", "deepseek.v3.1"),
        ("bedrock", "ap-south-1", "amazon.nova-pro-v1:0"),
        ("bedrock", "ap-southeast-1", "apac.amazon.nova-lite-v1:0"),
        ("azure", None, "us-gov/o3-mini-2025-01-31"),
    ),
)
def test_regional_catalog_rows_price_the_requested_region(
    provider: str, region: str | None, model: str, local_model_cost_map: None, prices: dict
) -> None:
    key: Final = f"{provider}/{region}/{model}" if region is not None else f"{provider}/{model}"
    row: Final = prices[key]
    assert litellm.cost_per_token(
        model=model, custom_llm_provider=provider, region_name=region, prompt_tokens=1, completion_tokens=1
    ) == pytest.approx((row["input_cost_per_token"], row["output_cost_per_token"]))


@pytest.mark.parametrize("service_tier", ("priority", "flex"))
@pytest.mark.parametrize(
    ("provider", "region", "model"),
    (
        ("bedrock_mantle", "ap-northeast-1", "deepseek.v3.1"),
        ("bedrock", "ap-south-1", "amazon.nova-pro-v1:0"),
    ),
)
def test_regional_catalog_rows_price_the_requested_service_tier(
    provider: str, region: str, model: str, service_tier: str, local_model_cost_map: None, prices: dict
) -> None:
    row: Final = prices[f"{provider}/{region}/{model}"]
    assert litellm.cost_per_token(
        model=model,
        custom_llm_provider=provider,
        region_name=region,
        service_tier=service_tier,
        prompt_tokens=1,
        completion_tokens=1,
    ) == pytest.approx((row[f"input_cost_per_token_{service_tier}"], row[f"output_cost_per_token_{service_tier}"]))


@pytest.mark.parametrize("tokens", (0, 1))
@pytest.mark.parametrize("region", ("ap-northeast-1", "eu-north-1", "us-west-2"))
@pytest.mark.parametrize("model", ("amazon.nova-2-5-sonic", "amazon.nova-2-sonic-v1:0"))
def test_regional_sonic_catalog_rows_price_audio_tokens(
    model: str, region: str, tokens: int, local_model_cost_map: None, prices: dict
) -> None:
    row: Final = prices[f"bedrock/{region}/{model}"]
    assert litellm.cost_per_token(
        model=model,
        custom_llm_provider="bedrock",
        region_name=region,
        prompt_tokens=tokens,
        completion_tokens=tokens,
        usage_object=Usage(
            prompt_tokens=tokens,
            completion_tokens=tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=tokens, text_tokens=0),
            completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=tokens, text_tokens=0),
        ),
    ) == pytest.approx((tokens * row["input_cost_per_audio_token"], tokens * row["output_cost_per_audio_token"]))


@pytest.mark.parametrize("above_threshold", (False, True))
@pytest.mark.parametrize(
    ("model", "threshold"),
    (
        ("ca.anthropic.claude-haiku-5-5", 100_000),
        ("in.openai.gpt-5.6-luna", 272_000),
        ("in.openai.gpt-5.6-terra", 272_000),
    ),
)
def test_geo_catalog_rows_price_the_declared_long_context_boundary(
    model: str, threshold: int, above_threshold: bool, local_model_cost_map: None, prices: dict
) -> None:
    row: Final = prices[model]
    prompt_tokens: Final = threshold + int(above_threshold)
    suffix: Final = f"_above_{threshold // 1000}k_tokens" if above_threshold else ""
    assert litellm.cost_per_token(
        model=model, custom_llm_provider="bedrock", prompt_tokens=prompt_tokens, completion_tokens=1
    ) == pytest.approx((prompt_tokens * row[f"input_cost_per_token{suffix}"], row[f"output_cost_per_token{suffix}"]))


@pytest.mark.parametrize("model", ("openai.gpt-6.2-sol", "openai.gpt-6.2-astra"))
def test_bedrock_mantle_gpt_6_2_deployments_are_served_by_the_mantle_responses_config(
    model: str, local_model_cost_map: None
) -> None:
    # A proxy deployment registers its model_info under its own bedrock_mantle/ name. Without a
    # bedrock_mantle row, that registration merges into the bedrock_converse row for the same
    # Bedrock id, Mantle loses its Responses capability, and requests leave unsigned.
    litellm.register_model({f"bedrock_mantle/{model}": {"litellm_provider": "bedrock_mantle", "mode": "responses"}})
    config: Final = ProviderConfigManager.get_provider_responses_api_config(
        provider=litellm.LlmProviders.BEDROCK_MANTLE, model=model
    )
    assert isinstance(config, litellm.BedrockMantleResponsesAPIConfig)
    assert config.get_complete_url(api_base=None, litellm_params={"aws_region_name": "us-east-1"}) == (
        "https://bedrock-mantle.us-east-1.api.aws/openai/v1/responses"
    )


def _rows_carrying_legacy_max_tokens(prices: Mapping[str, Mapping[str, object]]) -> tuple[str, ...]:
    return tuple(key for key, row in prices.items() if "max_tokens" in row)


def test_no_row_carries_the_retired_max_tokens_field(prices: dict) -> None:
    assert _rows_carrying_legacy_max_tokens(prices) == ()


GOOGLE_PROVIDER_ROOTS: Final = ("gemini", "vertex_ai")
GOOGLE_EARLY_ACCESS_ID: Final = re.compile(r"-eap(?:$|[@:])")


def google_early_access_rows(rows: Mapping[str, object]) -> list[str]:
    return sorted(
        name
        for name, entry in rows.items()
        if GOOGLE_EARLY_ACCESS_ID.search(name)
        and (
            name.startswith(tuple(f"{root}/" for root in GOOGLE_PROVIDER_ROOTS))
            or (
                isinstance(entry, dict)
                and str(entry.get("litellm_provider", "")).split("-", 1)[0] in GOOGLE_PROVIDER_ROOTS
            )
        )
    )


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_google_early_access_ids_have_no_catalog_row(path: Path) -> None:
    assert google_early_access_rows(json.loads(path.read_text())) == [], (
        f"{path.name} carries a Google id ending in -eap. Google hands those ids out under a confidential early "
        "access program and they are not public models, so they get no catalog row, with or without a price "
        "(Kerry, 2026-12-18). Add the row under the public id once Google launches the model"
    )


def test_google_early_access_guard_flags_only_google_eap_ids() -> None:
    rows: Final = {
        "gemini/gemini-4-example-eap": {"litellm_provider": "gemini", "mode": "chat"},
        "gemini/gemini-4-example-eap-preview": {"litellm_provider": "gemini", "mode": "chat"},
        "gemini/gemini-4-example": {"alias_of": "gemini/gemini-example"},
        "gemini-4-example-eap": {"litellm_provider": "vertex_ai-language-models", "mode": "chat"},
        "vertex_ai/gemini-4-example-eap@001": {"alias_of": "gemini-4-example-eap"},
        "other_provider/model-eap": {"litellm_provider": "other_provider", "mode": "chat"},
    }
    assert google_early_access_rows(rows) == [
        "gemini-4-example-eap",
        "gemini/gemini-4-example-eap",
        "vertex_ai/gemini-4-example-eap@001",
    ]


def test_github_copilot_backup_rows_match_the_main_catalog() -> None:
    assert _github_copilot_catalog_rows(PRICES_PATH) == _github_copilot_catalog_rows(BACKUP_PRICES_PATH)


class _TokenLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    max_input_tokens: int
    max_output_tokens: int


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_zerogpu_rows_have_an_output_limit_that_fits_the_context_window(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    rows: Final = MappingProxyType(
        {key: _TokenLimits.model_validate(value) for key, value in prices.items() if key.startswith("zerogpu/")}
    )
    assert rows, f"No ZeroGPU rows found in {path}"
    assert tuple(key for key, row in rows.items() if row.max_output_tokens > row.max_input_tokens) == ()


class _TokenCountFraming(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    token_count_framing: int | None = None
    token_count_tool_framing: int | None = None


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_xai_latest_aliases_carry_the_token_count_framing_of_the_model_they_name(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    framing: Final = MappingProxyType(
        {key: _TokenCountFraming.model_validate(value) for key, value in prices.items() if key.startswith("xai/")}
    )
    aliases: Final = tuple(key for key in framing if key.endswith("-latest") and key.removesuffix("-latest") in framing)
    assert aliases, f"No xAI -latest aliases found in {path}"
    assert {alias: framing[alias] for alias in aliases} == {
        alias: framing[alias.removesuffix("-latest")] for alias in aliases
    }


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
@pytest.mark.parametrize("prefix", ("", "us.", "global."))
@pytest.mark.parametrize(
    ("model", "counted_like"),
    (
        ("anthropic.claude-opus-5-6", "anthropic.claude-sonnet-5-5"),
        ("anthropic.claude-sonnet-5-6", "anthropic.claude-sonnet-5-5"),
        ("anthropic.claude-fable-5-1", "anthropic.claude-fable-5"),
        ("anthropic.claude-fable-5-2", "anthropic.claude-fable-5"),
    ),
)
def test_bedrock_claude_rows_missing_from_mantle_count_with_the_model_their_predecessor_counts_with(
    path: Path, prefix: str, model: str, counted_like: str
) -> None:
    prices: Final[CostMap] = json.loads(path.read_text())
    row: Final = prices[f"{prefix}{model}"]
    count_model: Final = resolve_token_count_settings({}, row, lambda: "us-east-1").count_model

    assert count_model is not None
    assert (
        count_model
        == resolve_token_count_settings({}, prices[f"{prefix}{counted_like}"], lambda: "us-east-1").count_model
    )
    provider_config: Final = row["bedrock_provider_config"]
    assert isinstance(provider_config, Mapping)
    assert provider_config.get("token_count_model") == row["token_count_model"]


def test_github_copilot_rows_resolve_through_get_model_info() -> None:
    loaded: Final = tuple(key for key in _copilot_endpoint_rows(PRICES_PATH) if key in litellm.model_cost)
    assert loaded
    assert {
        key: (litellm.get_model_info(key)["mode"], litellm.get_model_info(key)["max_input_tokens"]) for key in loaded
    } == {key: (litellm.model_cost[key]["mode"], litellm.model_cost[key]["max_input_tokens"]) for key in loaded}


def test_github_copilot_rows_keep_the_reasoning_flag_their_family_fallback_supplies() -> None:
    reasoning_rows: Final = tuple(
        key
        for key in _copilot_endpoint_rows(PRICES_PATH)
        if (match_capability_generalizations(key) or {}).get("supports_reasoning") is True
    )
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(PRICES_PATH.read_bytes())
    assert reasoning_rows
    assert {key: _thinking_capabilities(prices, key).supports_reasoning for key in reasoning_rows} == dict.fromkeys(
        reasoning_rows, True
    )
    assert {key: litellm.get_model_info(key).get("supports_reasoning") for key in reasoning_rows} == dict.fromkeys(
        reasoning_rows, True
    )
    assert {
        key: resolve_supported_reasoning_efforts(
            litellm.get_model_info(key),
            deployment_is_mapped=True,
        )
        != ()
        for key in reasoning_rows
    } == dict.fromkeys(reasoning_rows, True)


def test_github_copilot_messages_claude_rows_keep_their_anthropic_thinking_capabilities() -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(PRICES_PATH.read_bytes())
    claude_rows: Final = tuple(
        key
        for key, row in _copilot_endpoint_rows(PRICES_PATH).items()
        if key.startswith("github_copilot/claude-") and "/v1/messages" in row.supported_endpoints
    )
    assert claude_rows
    assert {key: _thinking_capabilities(prices, key) for key in claude_rows} == {
        key: _thinking_capabilities(prices, _anthropic_counterpart(key)) for key in claude_rows
    }
    assert {
        key: tuple(litellm.get_model_info(key).get(thinking_key) for thinking_key in _THINKING_KEYS)
        for key in claude_rows
    } == {
        key: tuple(
            litellm.get_model_info(_anthropic_counterpart(key)).get(thinking_key) for thinking_key in _THINKING_KEYS
        )
        for key in claude_rows
    }


def _claude_thinking_capabilities(row: Mapping[str, JsonValue]) -> tuple[bool, ...]:
    nested: Final = row.get("anthropic_chat_model_config")
    nested_between_tools: Final = isinstance(nested, dict) and nested.get("supports_between_tools_thinking") is True
    return (*(row.get(key) is True for key in _THINKING_KEYS), nested_between_tools)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_every_sonnet_5_6_row_thinks_like_the_anthropic_row(path: Path) -> None:
    prices: Final = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_json(path.read_bytes())
    sonnet_5_6_rows: Final = {
        key: row
        for key, row in prices.items()
        if key.replace(".", "-").removesuffix("@default").endswith("claude-sonnet-5-6") and key != "claude-sonnet-5-6"
    }
    assert sonnet_5_6_rows
    expected: Final = _claude_thinking_capabilities(prices["claude-sonnet-5-6"])
    assert {key: _claude_thinking_capabilities(row) for key, row in sonnet_5_6_rows.items()} == dict.fromkeys(
        sonnet_5_6_rows, expected
    )


def find_duplicate_keys(path: Path) -> list[str]:
    duplicates: list[str] = []

    def record_duplicates(pairs):
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen:
                duplicates.append(key)
            seen.add(key)
        return dict(pairs)

    json.loads(path.read_text(), object_pairs_hook=record_duplicates)
    return duplicates


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_price_map_has_no_duplicate_keys(path: Path):
    assert find_duplicate_keys(path) == [], (
        f"{path.name} defines the same key twice; JSON parsers keep only the last "
        "occurrence, so the earlier entry's fields are silently dropped. This is what "
        "a clean text merge of two branches that both added a model looks like: "
        "deduplicate the keys into one entry"
    )


DATED_VARIANT = re.compile(r"^(.*?)-(\d{4}-\d{2}-\d{2})$")
SERVICE_TIER_SUFFIXES = ("_flex", "_priority")


def tier_anchor(tier_key: str) -> str:
    matched = next(suffix for suffix in SERVICE_TIER_SUFFIXES if tier_key.endswith(suffix))
    return tier_key[: -len(matched)]


def test_dated_variants_carry_base_alias_service_tier_pricing(prices: dict):
    drifted = [
        f"{name}: missing {tier_key}={base[tier_key]} (base alias {match.group(1)})"
        for name, entry in prices.items()
        if isinstance(entry, dict)
        for match in [DATED_VARIANT.match(name)]
        if match is not None
        for base in [prices.get(match.group(1))]
        if isinstance(base, dict)
        for tier_key in base
        if tier_key.endswith(SERVICE_TIER_SUFFIXES)
        and tier_anchor(tier_key) in base
        and entry.get(tier_anchor(tier_key)) == base[tier_anchor(tier_key)]
        and entry.get(tier_key) != base[tier_key]
    ]
    assert drifted == [], (
        "dated model variants are missing flex/priority pricing their base alias has; "
        "sync the tier keys so service-tier requests against pinned snapshots are not "
        "billed at standard rates:\n" + "\n".join(drifted)
    )


# Azure OpenAI web_search runs on Grounding with Bing and bills each Bing request reported in
# tool_usage.web_search.num_requests: https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/web-search
# Grounding with Bing lists $14 per 1,000 transactions: https://www.microsoft.com/en-us/bing/apis/grounding-pricing
AZURE_WEB_SEARCH_COST_PER_REQUEST: Final = 0.014
_AZURE_DEPLOYMENT_PREFIX: Final = re.compile(r"^azure/(us/|eu/|global/|global-standard/)?")


def _azure_rows(prices: Mapping[str, object]) -> Mapping[str, dict]:
    return MappingProxyType(
        {key: row for key, row in prices.items() if key.startswith("azure/") and isinstance(row, dict)}
    )


def test_azure_web_search_rows_charge_the_grounding_with_bing_price(prices: dict):
    wrong = {
        key: row["search_context_cost_per_query"]
        for key, row in _azure_rows(prices).items()
        if row.get("search_context_cost_per_query")
        and set(row["search_context_cost_per_query"].values()) != {AZURE_WEB_SEARCH_COST_PER_REQUEST}
    }
    assert wrong == {}


def test_azure_rows_price_web_search_when_their_openai_model_does(prices: dict):
    missing = sorted(
        key
        for key, row in _azure_rows(prices).items()
        if not row.get("search_context_cost_per_query")
        and row.get("mode") in ("chat", "responses", None)
        and isinstance(twin := prices.get(_AZURE_DEPLOYMENT_PREFIX.sub("", key)), dict)
        and twin.get("search_context_cost_per_query")
    )
    assert missing == []


PRIORITY_SUFFIX: Final = "_priority"
MIN_PRIORITY_MARKUP: Final = 1.0
MAX_PRIORITY_MARKUP: Final = 5.0
# Vertex pricing, verified 2026-11-03: https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing
VERIFIED_PRIORITY_MARKUP_MAXIMA: Final = MappingProxyType(
    {("gemini-2.5-flash", "input_cost_per_audio_token_above_200k_tokens_priority"): 6.0}
)


def _rate(value: JsonValue | None) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _priority_markup(entry: Mapping[str, JsonValue], key: str) -> float | None:
    if not key.endswith(PRIORITY_SUFFIX):
        return None
    priority: Final = _rate(entry[key])
    standard: Final = _rate(entry.get(key.removesuffix(PRIORITY_SUFFIX)))
    if priority is None or standard is None or standard <= 0:
        return None
    return priority / standard


def priority_markups(prices: Mapping[str, JsonValue]) -> Iterator[tuple[str, str, float]]:
    for name, entry in prices.items():
        if not isinstance(entry, dict):
            continue
        for key in entry:
            if (markup := _priority_markup(entry, key)) is not None:
                yield name, key, markup


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_priority_rates_stay_within_a_premium_of_their_standard_rate(path: Path) -> None:
    prices: Final = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    markups: Final = tuple(priority_markups(prices))
    assert markups
    overpriced: Final = tuple(
        f"{name}.{key} is {markup:.1f}x its standard rate"
        for name, key, markup in markups
        if not MIN_PRIORITY_MARKUP <= markup <= VERIFIED_PRIORITY_MARKUP_MAXIMA.get((name, key), MAX_PRIORITY_MARKUP)
    )
    assert overpriced == (), (
        "a priority rate is a premium on the standard rate, so one below it or far above it was likely copied from "
        "another model; drop the key when the provider sells no priority tier for the model:\n" + "\n".join(overpriced)
    )


# Azure Foundry GPT-6.1 Sol announcement, 2026-09-29: https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-gpt-6-1-sol-in-microsoft-foundry-advanced-intelligence-optimized-for/4560811
AZURE_GPT_6_1_SOL_REGIONAL_PREMIUM: Final = MappingProxyType({"us": 1.1, "eu": 1.2, "apac": 1.2})


@pytest.mark.parametrize("region", sorted(AZURE_GPT_6_1_SOL_REGIONAL_PREMIUM))
def test_azure_gpt_6_1_sol_data_zone_rows_charge_the_global_web_search_price(prices: dict, region: str):
    global_search_cost = prices["azure/gpt-6.1-sol"]["search_context_cost_per_query"]
    assert global_search_cost
    assert prices[f"azure/{region}/gpt-6.1-sol"].get("search_context_cost_per_query") == global_search_cost


@pytest.mark.parametrize("region", sorted(AZURE_GPT_6_1_SOL_REGIONAL_PREMIUM))
def test_azure_gpt_6_1_sol_data_zone_rows_price_requests_at_the_regional_premium(region: str):
    premium = AZURE_GPT_6_1_SOL_REGIONAL_PREMIUM[region]
    usage = {"prompt_tokens": 300_000, "completion_tokens": 1_000, "cache_read_input_tokens": 100_000}

    def total_cost(model: str) -> float:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            custom_llm_provider="azure",
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cache_read_input_tokens=usage["cache_read_input_tokens"],
        )
        return prompt_cost + completion_cost

    global_cost = total_cost("azure/gpt-6.1-sol")
    assert global_cost > 0
    assert total_cost(f"azure/{region}/gpt-6.1-sol") == pytest.approx(global_cost * premium)


@pytest.mark.parametrize("region", ("us", "eu"))
@pytest.mark.parametrize("model", ("grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning"))
def test_azure_grok_4_1_fast_data_zone_rows_bill_more_than_global(
    region: str, model: str, local_model_cost_map: None
) -> None:
    tokens: Final = {"prompt_tokens": 1000, "completion_tokens": 1000}
    global_input, global_output = litellm.cost_per_token(model=f"azure_ai/{model}", **tokens)
    regional_input, regional_output = litellm.cost_per_token(model=f"azure_ai/{region}/{model}", **tokens)

    assert 0 < global_input < regional_input
    assert 0 < global_output < regional_output


AZURE_GPT_6_1_SOL_ROWS: Final = (
    "azure/gpt-6.1-sol",
    "azure/gpt-6.1-sol-2026-09-29",
    "azure/us/gpt-6.1-sol",
    "azure/eu/gpt-6.1-sol",
    "azure/apac/gpt-6.1-sol",
    "azure_ai/gpt-6.1-sol",
)


@pytest.mark.parametrize("row", AZURE_GPT_6_1_SOL_ROWS)
def test_azure_gpt_6_1_sol_rows_accept_the_same_reasoning_efforts_as_the_openai_row(prices: dict, row: str):
    openai_efforts: Final = resolve_supported_reasoning_efforts(prices["gpt-6.1-sol"], deployment_is_mapped=True)
    assert openai_efforts

    assert resolve_supported_reasoning_efforts(prices[row], deployment_is_mapped=True) == openai_efforts


AZURE_DATA_ZONES: Final = frozenset(("eu", "us", "apac", "global", "us-gov"))
# TODO: drop each row once a live Azure deployment of its model shows the data zone row takes its global row's efforts
AZURE_DATA_ZONE_ROWS_PENDING_LIVE_PROOF: Final = frozenset(
    ("azure/eu/gpt-5.3-codex", "azure/us/gpt-5.3-codex", "azure/eu/gpt-5.2-pro", "azure/us/gpt-5.2-pro")
)
# TODO: align these once the Codex catalog lists only the efforts Azure's Responses API takes. Aligning them today
# lists minimal there, which that API refuses, while refusing minimal breaks chat requests Azure accepts
AZURE_DATA_ZONE_ROWS_PENDING_A_MINIMAL_DECISION: Final = frozenset(
    f"azure/{zone}/{model}" for zone, model in product(("eu", "us"), ("gpt-5.2", "gpt-5.4-mini", "gpt-5.4-nano"))
)
# TODO: align these once accepting none no longer makes LiteLLM refuse top_p on requests that set no effort, which
# these rows answer 200 today
AZURE_DATA_ZONE_ROWS_PENDING_A_TOP_P_DECISION: Final = frozenset(
    ("azure/eu/gpt-5.5-2026-04-23", "azure/us/gpt-5.5-2026-04-23")
)
AZURE_DATA_ZONE_ROWS_KEPT_AS_ON_MAIN: Final = (
    AZURE_DATA_ZONE_ROWS_PENDING_LIVE_PROOF
    | AZURE_DATA_ZONE_ROWS_PENDING_A_MINIMAL_DECISION
    | AZURE_DATA_ZONE_ROWS_PENDING_A_TOP_P_DECISION
)


def _azure_data_zone_global_row(name: str, prices: CostMap) -> str | None:
    parts: Final = name.split("/")
    if len(parts) != 3 or parts[0] != "azure" or parts[1] not in AZURE_DATA_ZONES:
        return None
    global_row: Final = f"azure/{parts[2]}"
    return global_row if global_row in prices and AzureOpenAIGPT5Config.is_model_gpt_5_model(name) else None


def _azure_data_zone_pairs(prices: CostMap) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, global_row)
        for name in prices
        if name not in AZURE_DATA_ZONE_ROWS_KEPT_AS_ON_MAIN
        and (global_row := _azure_data_zone_global_row(name, prices)) is not None
    )


def test_azure_data_zone_gpt_5_rows_accept_every_reasoning_effort_their_global_row_accepts(
    prices: CostMap, local_model_cost_map: None
) -> None:
    pairs: Final = _azure_data_zone_pairs(prices)
    assert pairs
    refused: Final = tuple(
        f"{zone} refuses {level}, which {twin} accepts"
        for (zone, twin), level in product(pairs, REASONING_EFFORT_ADVERTISEMENT_ORDER)
        if AzureOpenAIGPT5Config.refuses_reasoning_effort_level(zone, level)
        and not AzureOpenAIGPT5Config.refuses_reasoning_effort_level(twin, level)
    )
    assert refused == ()


def test_azure_data_zone_gpt_5_rows_default_to_the_same_reasoning_effort_as_their_global_row(
    prices: CostMap, local_model_cost_map: None
) -> None:
    pairs: Final = _azure_data_zone_pairs(prices)
    assert pairs
    drifted: Final = tuple(
        f"{zone} and {twin} disagree on whether an omitted reasoning_effort means none"
        for zone, twin in pairs
        if AzureOpenAIGPT5Config.effort_resolves_to_none(zone, None)
        != AzureOpenAIGPT5Config.effort_resolves_to_none(twin, None)
    )
    assert drifted == ()


# https://ai.google.dev/gemini-api/docs/models/deep-research-preview-04-2026
@pytest.mark.parametrize("model", ["gemini/deep-research-preview-04-2026", "gemini/deep-research-max-preview-04-2026"])
def test_gemini_deep_research_previews_accept_the_documented_input_window(prices: dict, model: str):
    assert prices[model]["max_input_tokens"] == 1_048_576
    assert prices[model]["max_output_tokens"] == 65_536


# https://cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions, checked 2026-11-21
VERTEX_GEMINI_FLASH_RETIREMENT_DATES: Final = MappingProxyType(
    {"gemini-3.6-flash": "2027-01-28", "gemini-3.7-flash": "2027-01-28"}
)


@pytest.mark.parametrize("model", sorted(VERTEX_GEMINI_FLASH_RETIREMENT_DATES))
@pytest.mark.parametrize("prefix", ["", "vertex_ai/"])
def test_vertex_gemini_flash_rows_carry_the_documented_retirement_date(prices: dict, model: str, prefix: str):
    assert prices[f"{prefix}{model}"]["deprecation_date"] == VERTEX_GEMINI_FLASH_RETIREMENT_DATES[model]


# https://developers.openai.com/api/docs/deprecations dates the GPT-4 series snapshots in its 2026-10-14 notice and
# the search preview snapshots (2026-07-23) in its 2026-04-22 one. GET https://api.openai.com/v1/models/<alias> gave
# the undated search preview aliases the same shutdown_date on 2026-12-15
OPENAI_GPT_4_SERIES_SNAPSHOTS: Final = MappingProxyType(
    {
        "gpt-4o": ("gpt-4o-2024-08-06", "gpt-4o-2024-11-20"),
        "gpt-4o-mini": ("gpt-4o-mini-2024-07-18",),
        "gpt-4.1": ("gpt-4.1-2025-04-14",),
        "gpt-4.1-mini": ("gpt-4.1-mini-2025-04-14",),
        "gpt-4o-search-preview": ("gpt-4o-search-preview-2025-03-11",),
        "gpt-4o-mini-search-preview": ("gpt-4o-mini-search-preview-2025-03-11",),
    }
)


class _ShutdownRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    deprecation_date: str | None = None
    successor_model: str | None = None
    litellm_provider: str | None = None
    supports_reasoning: bool = False


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
@pytest.mark.parametrize("alias", sorted(OPENAI_GPT_4_SERIES_SNAPSHOTS))
def test_openai_gpt_4_series_aliases_retire_with_their_snapshots(path: Path, alias: str) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    snapshot_shutdowns: Final = frozenset(
        _ShutdownRow.model_validate(prices[snapshot]) for snapshot in OPENAI_GPT_4_SERIES_SNAPSHOTS[alias]
    )
    assert snapshot_shutdowns == {_ShutdownRow.model_validate(prices[alias])}


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_gpt_4o_mini_realtime_preview_snapshot_retired_before_its_live_successor(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    retired: Final = _ShutdownRow.model_validate(prices["gpt-4o-mini-realtime-preview-2024-12-17"])
    # openai-python d0aebdd (2026-12-16) announces 2026-05-07 for this snapshot, and
    # https://developers.openai.com/api/docs/models/gpt-4o-mini-realtime-preview marks it Shut down (2026-12-27)
    assert retired.deprecation_date == "2026-05-07"
    assert retired.successor_model is not None
    successor: Final = _ShutdownRow.model_validate(prices[retired.successor_model])
    assert successor.litellm_provider == "openai"
    assert successor.deprecation_date is None or successor.deprecation_date > retired.deprecation_date


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_abliteration_large_retires_into_a_live_abliteration_successor(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    retired: Final = _ShutdownRow.model_validate(prices["abliteration/abliterated-model-large"])
    # Abliteration's 2026-12-10 deprecation email, and https://docs.abliteration.ai/models marks it Deprecated
    assert retired.deprecation_date == "2026-12-24"
    assert retired.successor_model is not None
    successor: Final = _ShutdownRow.model_validate(prices[retired.successor_model])
    assert successor.litellm_provider == "abliteration"
    assert successor.deprecation_date is None or successor.deprecation_date > retired.deprecation_date


# https://docs.oracle.com/en-us/iaas/Content/generative-ai/deprecating-on-demand.htm, read 2026-12-25, retires these
# grok models for on-demand use on 2026-08-15 and names xAI Grok 4.3 as the replacement of each
OCI_GROK_ON_DEMAND_RETIREMENTS: Final = (
    "oci/xai.grok-3",
    "oci/xai.grok-3-fast",
    "oci/xai.grok-3-mini",
    "oci/xai.grok-3-mini-fast",
    "oci/xai.grok-4",
    "oci/xai.grok-4-fast",
    "oci/xai.grok-4.1-fast",
    "oci/xai.grok-code-fast-1",
)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
@pytest.mark.parametrize("model", OCI_GROK_ON_DEMAND_RETIREMENTS)
def test_oci_grok_rows_oracle_retired_retire_into_a_live_oci_row(path: Path, model: str) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    retired: Final = _ShutdownRow.model_validate(prices[model])
    assert retired.deprecation_date == "2026-08-15"
    assert retired.successor_model is not None
    successor: Final = _ShutdownRow.model_validate(prices[retired.successor_model])
    assert successor.litellm_provider == "oci"
    assert successor.deprecation_date is None


# https://docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes, read 2026-12-26, says on 2026-07-08
# that Vertex AI shuts these down on 2026-08-20 and names Grok 4.2 or Grok 4.3 as the replacement
VERTEX_GROK_4_1_FAST_RETIREMENTS: Final = (
    "vertex_ai/xai/grok-4.1-fast-reasoning",
    "vertex_ai/xai/grok-4.1-fast-non-reasoning",
)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
@pytest.mark.parametrize("model", VERTEX_GROK_4_1_FAST_RETIREMENTS)
def test_vertex_grok_rows_google_retired_retire_into_a_live_vertex_row(path: Path, model: str) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    retired: Final = _ShutdownRow.model_validate(prices[model])
    assert retired.deprecation_date == "2026-08-20"
    assert retired.successor_model is not None
    successor: Final = _ShutdownRow.model_validate(prices[retired.successor_model])
    assert successor.litellm_provider == "vertex_ai"
    assert successor.deprecation_date is None
    assert successor.supports_reasoning == retired.supports_reasoning


@pytest.mark.usefixtures("local_model_cost_map")
def test_oci_grok_wildcard_health_check_probes_a_model_oracle_still_serves_first() -> None:
    probes: Final = wildcard_health_check_models(wildcard="oci/xai.grok-*", custom_llm_provider="oci")
    assert probes[0] not in OCI_GROK_ON_DEMAND_RETIREMENTS


# OCI's ListModels in us-chicago-1, read 2026-12-30, lists no xai.grok-4.20, and OCI answers 404 for it, while Oracle
# prices the served grok-4.20 ids at its Grok 4.2 rates
@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_the_unserved_oci_grok_4_20_id_retires_into_a_served_row_at_its_price(path: Path) -> None:
    prices: Final[dict[str, dict[str, JsonValue]]] = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_json(
        path.read_bytes()
    )
    retired: Final = _ShutdownRow.model_validate(prices["oci/xai.grok-4.20"])
    assert retired.deprecation_date is not None
    assert retired.successor_model is not None
    assert _ShutdownRow.model_validate(prices[retired.successor_model]).deprecation_date is None
    assert {key: value for key, value in prices["oci/xai.grok-4.20"].items() if "cost" in key} == {
        key: value for key, value in prices[retired.successor_model].items() if "cost" in key
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_an_oci_grok_4_20_wildcard_health_check_probes_a_served_id_first() -> None:
    probes: Final = wildcard_health_check_models(wildcard="oci/xai.grok-4.20*", custom_llm_provider="oci")
    assert probes[0] != "oci/xai.grok-4.20"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("version", ("4.3", "4.6", "4.7"))
@pytest.mark.parametrize(
    ("prompt_tokens", "tier"), ((10_000, ""), (250_000, "_above_200k_tokens")), ids=("short_context", "long_context")
)
def test_oci_grok_rows_bill_cached_and_long_context_tokens_at_their_own_tiers(
    version: str, prompt_tokens: int, tier: str
) -> None:
    row: Final = litellm.model_cost[f"oci/xai.grok-{version}"]
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=2_000,
        total_tokens=prompt_tokens + 2_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=4_000),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=f"xai.grok-{version}", usage=usage, custom_llm_provider="oci"
    )
    assert prompt_cost == pytest.approx(
        (prompt_tokens - 4_000) * row[f"input_cost_per_token{tier}"] + 4_000 * row[f"cache_read_input_token_cost{tier}"]
    )
    assert completion_cost == pytest.approx(2_000 * row[f"output_cost_per_token{tier}"])


@pytest.mark.parametrize("model", ("pplx-decider", "pplx-decider-flash"))
def test_perplexity_decider_latest_shares_current_version_metadata(local_model_cost_map: None, model: str) -> None:
    alias: Final = litellm.model_cost[f"perplexity/{model}-latest"]
    version: Final = litellm.model_cost[f"perplexity/{model}-v1.3"]
    assert alias is version


# Perplexity documents the shared tool interface for all Agent API models (2026-11-30).
# https://docs.perplexity.ai/docs/cookbook/articles/multi-provider-orchestration/README
@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_perplexity_agent_rows_advertise_web_search_and_function_calling(path: Path) -> None:
    rows: Final = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    missing: Final = sorted(
        key
        for key, row in rows.items()
        if isinstance(row, dict)
        and (row.get("litellm_provider"), row.get("mode")) == ("perplexity", "responses")
        and not (row.get("supports_web_search") is True and row.get("supports_function_calling") is True)
    )
    assert missing == []


def _sampling_flags_across_provider_twins(prices: Mapping[str, Mapping[str, object]], key: str) -> frozenset[object]:
    bare: Final = key.split("/")[-1]
    twins: Final = tuple(twin for twin in (bare, f"vertex_ai/{bare}", f"gemini/{bare}") if twin in prices)
    return frozenset(prices[twin].get("supports_sampling_params") for twin in (key, *twins))


def test_gemini_rows_agree_on_supports_sampling_params_across_their_provider_twins(
    prices: Mapping[str, Mapping[str, object]],
) -> None:
    """The bare, vertex_ai/ and gemini/ rows of one Gemini model gate sampling params identically, so a request
    takes the same drop-or-400 path on the Vertex route and the AI Studio route"""
    flagged: Final = tuple(
        key
        for key, row in prices.items()
        if "supports_sampling_params" in row and key.split("/")[-1].startswith("gemini-")
    )
    assert flagged
    for key in flagged:
        assert len(_sampling_flags_across_provider_twins(prices, key)) == 1, key


OPENAI_REASONING_FAMILY_MARKERS = ("codex", "deep-research", "chat-latest")


def is_openai_o_series(name: str) -> bool:
    return len(name) > 1 and name[0] == "o" and name[1].isdigit()


def is_openai_reasoning_family(name: str) -> bool:
    base = name.split("/")[-1].removeprefix("ft:")
    if "search-api" in base:
        return False
    return (
        is_openai_o_series(base)
        or is_gpt_reasoning_series_name(base)
        or any(marker in base for marker in OPENAI_REASONING_FAMILY_MARKERS)
    )


def test_openai_reasoning_family_entries_carry_supports_reasoning(prices: dict):
    unflagged = [
        name
        for name, entry in prices.items()
        if isinstance(entry, dict)
        and entry.get("litellm_provider") == "openai"
        and is_openai_reasoning_family(name)
        and entry.get("supports_reasoning") is not True
    ]
    assert unflagged == [], (
        "OpenAI o-series, gpt-5+, codex, deep-research, and chat-latest models are reasoning "
        "models, and the Responses API drops the `reasoning` param for any mapped OpenAI model "
        "whose entry lacks supports_reasoning; flag these entries:\n" + "\n".join(unflagged)
    )


_ABSENT: Final = object()

REASONING_ANNOTATION_KEYS: Final = (
    "supports_reasoning",
    "supports_minimal_reasoning_effort",
    "supports_none_reasoning_effort",
    "supports_xhigh_reasoning_effort",
    "default_reasoning_effort",
)


def chatgpt_openai_twins(prices: dict) -> list[tuple[str, str]]:
    """`chatgpt/<model>` rows paired with the bare `<model>` row served by the openai provider.

    Scoped to openai twins on purpose. `ChatGPTConfig` and `ChatGPTResponsesAPIConfig` subclass
    their openai counterparts, so a chatgpt row's reasoning behaviour is whatever the openai row
    describes. The azure rows are a separate registry that already diverges from openai here, and
    pinning them to each other would assert something this repository does not control.
    """
    pairs = []
    for name, entry in prices.items():
        if not isinstance(entry, dict) or not name.startswith("chatgpt/"):
            continue
        bare = name.split("/", 1)[1]
        twin = prices.get(bare)
        if isinstance(twin, dict) and twin.get("litellm_provider") == "openai":
            pairs.append((name, bare))
    return pairs


def test_chatgpt_rows_carry_their_openai_twin_reasoning_annotations(prices: dict):
    """A chatgpt row must not silently drop the reasoning annotations of the model it proxies.

    `litellm.utils._get_model_info_from_generalization` refuses to fall back when an exact cost-map
    key exists, so an unannotated `chatgpt/<model>` row wins over its annotated twin and
    `/model/info` reports the model as non-reasoning.
    """
    twins = chatgpt_openai_twins(prices)
    assert twins, "no chatgpt/* row has an openai twin any more; this guard has stopped guarding"

    mismatched = []
    for name, bare in twins:
        for key in REASONING_ANNOTATION_KEYS:
            if prices[name].get(key, _ABSENT) != prices[bare].get(key, _ABSENT):
                mismatched.append(
                    f"{name}.{key} is {prices[name].get(key)!r}, {bare}.{key} is {prices[bare].get(key)!r}"
                )

    assert mismatched == [], (
        "chatgpt/* entries proxy their openai twin through ChatGPTConfig, so they must carry the "
        "same reasoning annotations; an exact cost-map key blocks the generalization fallback, so "
        "a missing flag here is reported to callers as 'not a reasoning model':\n" + "\n".join(mismatched)
    )


def test_chat_latest_declares_the_one_effort_openai_accepts(prices: dict):
    """OpenAI rejects every reasoning.effort on chat-latest except medium, and a reasoning entry
    with no declared levels resolves to None, which lets /model_group/info and the dashboard offer
    levels the upstream will 400 on."""
    assert resolve_supported_reasoning_efforts(prices["chat-latest"], deployment_is_mapped=True) == ("medium",)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_azure_luna_advertises_decisions(path: Path) -> None:
    """https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions (2026-12-18)."""
    prices: Final = TypeAdapter(CostMap).validate_json(path.read_bytes())
    endpoints: Final = prices["azure/gpt-6-luna"]["supported_endpoints"]
    assert isinstance(endpoints, list) and "/v1/decisions" in endpoints


@pytest.mark.parametrize("key", ["azure/gpt-chat-latest", "azure/chat-latest", "azure/us/gpt-chat-latest"])
def test_azure_gpt_chat_latest_declares_the_one_effort_azure_accepts(prices: dict, key: str):
    """Azure answers every reasoning_effort on a gpt-chat-latest deployment except medium with
    "Unsupported value ... Supported values are: 'medium'", the same fixed level OpenAI's chat-latest
    carries, so the Foundry product name and the OpenAI API name both declare that one level."""
    assert resolve_supported_reasoning_efforts(prices[key], deployment_is_mapped=True) == ("medium",)


BEDROCK_OPENAI_GPT_MARKERS: Final = ("openai.gpt-5.4", "openai.gpt-5.5", "openai.gpt-5.6", "openai.gpt-6-astra")
BEDROCK_PROVIDERS: Final = frozenset(("bedrock", "bedrock_converse", "bedrock_mantle"))
BEDROCK_ROW_PREFIXES: Final = ("bedrock_mantle/", "us.", "global.")
GPT_5_4_BEDROCK_LADDER: Final = ("none", "low", "medium", "high", "xhigh")
GPT_5_6_BEDROCK_LADDER: Final = ("none", "low", "medium", "high", "xhigh", "max")
GPT_6_ASTRA_BEDROCK_LADDER: Final = ("low", "medium", "high", "xhigh", "max")
BEDROCK_OPENAI_GPT_LADDERS: Final = MappingProxyType(
    {
        "bedrock_mantle/openai.gpt-5.4": GPT_5_4_BEDROCK_LADDER,
        "bedrock_mantle/openai.gpt-5.5": GPT_5_4_BEDROCK_LADDER,
        **{
            f"{prefix}openai.gpt-5.6-{variant}": GPT_5_6_BEDROCK_LADDER
            for prefix in BEDROCK_ROW_PREFIXES
            for variant in ("luna", "sol", "terra")
        },
        **{f"{prefix}openai.gpt-6-astra": GPT_6_ASTRA_BEDROCK_LADDER for prefix in BEDROCK_ROW_PREFIXES},
    }
)


@pytest.mark.parametrize(
    ("name", "ladder"), tuple(BEDROCK_OPENAI_GPT_LADDERS.items()), ids=tuple(BEDROCK_OPENAI_GPT_LADDERS)
)
def test_bedrock_openai_gpt_rows_advertise_the_ladder_bedrock_accepts(prices: dict, name: str, ladder: tuple[str, ...]):
    """Each ladder is the set of levels Bedrock answered 200 to for that row through the proxy on
    2026-09-11 (PR #40740): the Mantle rows go out over its Responses endpoint and the Converse rows
    over inference profiles. Bedrock differs from the direct OpenAI rows in two places, gpt-5.6 and
    gpt-6-astra take max there, and gpt-6-astra refuses none; minimal is refused on every row.
    xhigh and max are opt-in for the resolver, so a row missing either flag silently drops that
    level from every group it belongs to."""
    assert resolve_supported_reasoning_efforts(prices[name], deployment_is_mapped=True) == ladder


def test_every_bedrock_openai_gpt_row_advertises_xhigh(prices: dict):
    """The GovCloud and gpt-5.6-cyber rows cannot be called from our account, so they carry the
    family's xhigh flag rather than a measured ladder."""
    missing: Final = [
        name
        for name, entry in prices.items()
        if isinstance(entry, dict)
        and entry.get("litellm_provider") in BEDROCK_PROVIDERS
        and any(marker in name for marker in BEDROCK_OPENAI_GPT_MARKERS)
        and "xhigh" not in (resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) or ())
    ]
    assert missing == []


BEDROCK_SIGNED_REASONING_FAMILIES: Final = (r"openai\.gpt-(?!oss)", r"xai\.grok-", r"amazon\.ergo-")


@pytest.mark.parametrize("family", BEDROCK_SIGNED_REASONING_FAMILIES)
def test_every_bedrock_converse_row_of_a_signed_reasoning_family_names_the_same_signer(
    prices: CostMap, family: str
) -> None:
    """A row without the signer silently drops that model's reasoning on every follow-up turn."""
    pattern: Final = re.compile(family)
    signers: Final = {
        name: entry.get("bedrock_converse_reasoning_signer")
        for name, entry in prices.items()
        if entry.get("litellm_provider") in ("bedrock", "bedrock_converse") and pattern.search(name)
    }
    assert signers
    assert len(set(signers.values())) == 1 and None not in signers.values(), signers


GOOGLE_GEMINI_PROVIDERS: Final = frozenset({"gemini", "vertex_ai", "vertex_ai-language-models"})
GEMINI_MODELS_GOOGLE_DOCUMENTS_NO_LEVELS_FOR: Final = frozenset(
    {
        "deep-research-max-preview-04-2026",
        "deep-research-preview-04-2026",
        "deep-research-pro-preview-12-2025",
        "gemini-2.5-computer-use-preview-10-2025",
        "gemini-3-pro-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-exp-1206",
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
        "gemini-omni-1.1-flash",
        "gemini-omni-1.1-flash-preview",
        "gemini-omni-1.2-flash",
        "gemini-omni-flash-preview",
        "gemini-pro-latest",
        "gemini-robotics-er-1.5-preview",
        "gemini-robotics-er-2-streaming-preview",
        "gemma-4-26b-a4b-it",
        "gemma-4-31b-it",
    }
)
GEMINI_BUDGET_LADDER: Final = ("none", "minimal", "low", "medium", "high")
GEMINI_BUDGET_LADDER_THAT_CANNOT_TURN_THINKING_OFF: Final = ("minimal", "low", "medium", "high")
GEMINI_LEVEL_LADDER_WITH_MINIMAL: Final = ("none", "minimal", "low", "medium", "high")
GEMINI_LEVEL_LADDER_WITHOUT_MINIMAL: Final = ("none", "low", "medium", "high")
GEMINI_LADDERS: Final = MappingProxyType(
    {
        "gemini-2.5-flash": GEMINI_BUDGET_LADDER,
        "gemini-2.5-flash-preview-09-2025": GEMINI_BUDGET_LADDER,
        "gemini-2.5-flash-lite": GEMINI_BUDGET_LADDER,
        "gemini-2.5-flash-lite-preview-09-2025": GEMINI_BUDGET_LADDER,
        "gemini-2.5-pro": GEMINI_BUDGET_LADDER_THAT_CANNOT_TURN_THINKING_OFF,
        "gemini-3-flash-preview": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-3.1-flash-lite": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-3.5-flash": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-3.5-flash-lite": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-3.6-flash": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-robotics-er-2-preview": GEMINI_LEVEL_LADDER_WITH_MINIMAL,
        "gemini-3.1-pro-preview": GEMINI_LEVEL_LADDER_WITHOUT_MINIMAL,
        "gemini-3.1-pro-preview-customtools": GEMINI_LEVEL_LADDER_WITHOUT_MINIMAL,
    }
)


def _google_gemini_chat_reasoning_rows(prices: CostMap) -> Mapping[str, Mapping[str, object]]:
    return {
        name: {**entry, "key": name}
        for name, entry in prices.items()
        if "gemini" in name
        and isinstance(entry, dict)
        and entry.get("litellm_provider") in GOOGLE_GEMINI_PROVIDERS
        and entry.get("mode") == "chat"
        and entry.get("supports_reasoning") is True
    }


def test_every_google_gemini_chat_reasoning_row_advertises_its_effort_levels(prices: CostMap) -> None:
    """A reasoning row with no effort flag resolves to unknown, so /model_group/info reports null
    for its group. The excluded models are the ones Google's thinking pages give no levels or
    budget range for (ai.google.dev/gemini-api/docs/thinking and
    docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking, read 2026-11-30)."""
    unknown: Final = sorted(
        name
        for name, entry in _google_gemini_chat_reasoning_rows(prices).items()
        if name.split("/")[-1] not in GEMINI_MODELS_GOOGLE_DOCUMENTS_NO_LEVELS_FOR
        and resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) is None
    )
    assert unknown == []


@pytest.mark.parametrize(("model", "ladder"), tuple(GEMINI_LADDERS.items()), ids=tuple(GEMINI_LADDERS))
def test_google_gemini_rows_advertise_the_ladder_google_documents(
    prices: CostMap, model: str, ladder: tuple[str, ...]
) -> None:
    """Google's thinking pages, read 2026-11-30. Gemini 2.5 takes a thinking budget, and the budget
    litellm sends for every level from minimal to high sits inside each model's range. Only 2.5 Pro
    cannot turn thinking off, so it alone leaves out none. Gemini 3 takes a thinking level: the
    Flash, Flash-Lite and Robotics-ER 2 models take minimal, 3.1 Pro does not, and none goes out as
    the lowest level the model takes."""
    rows: Final = {
        name: entry
        for name, entry in _google_gemini_chat_reasoning_rows(prices).items()
        if name.split("/")[-1] == model
    }
    assert rows
    assert {
        name: resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) for name, entry in rows.items()
    } == dict.fromkeys(rows, ladder)


def is_active_priced_mistral_chat_row(name: str, entry: Mapping[str, object]) -> bool:
    input_cost: Final = entry.get("input_cost_per_token")
    return (
        name.startswith("mistral/")
        and entry.get("mode") == "chat"
        and entry.get("deprecation_date") is None
        and isinstance(input_cost, (int, float))
        and input_cost > 0
    )


def cache_read_is_below_input(entry: Mapping[str, object]) -> bool:
    cache_read: Final = entry.get("cache_read_input_token_cost")
    input_cost: Final = entry.get("input_cost_per_token")
    return isinstance(cache_read, float) and isinstance(input_cost, (int, float)) and 0 < cache_read < input_cost


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_active_mistral_chat_rows_price_cache_reads_below_input(path: Path):
    """A Mistral chat row without a cache-read rate bills cached prompt tokens at zero, so every
    active priced row must carry one, and it must be cheaper than a fresh input token."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    drifted: Final = [
        f"{name}: cache_read={entry.get('cache_read_input_token_cost')} input={entry.get('input_cost_per_token')}"
        for name, entry in rows.items()
        if isinstance(entry, dict)
        and is_active_priced_mistral_chat_row(name, entry)
        and not cache_read_is_below_input(entry)
    ]
    assert drifted == []


DEEPSEEK_PRICED_ROWS: Final = tuple(
    f"{prefix}{name}"
    for name in ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro")
    for prefix in ("", "deepseek/")
)
DEEPSEEK_OFF_PEAK_WINDOWS: Final = (
    {"hours_utc": ["00:00-01:00", "04:00-06:00", "10:00-00:00"], "weekdays": [1, 2, 3, 4, 5]},
    {"hours_utc": "00:00-00:00", "weekdays": [6, 7]},
)
DEEPSEEK_HALVED_RATES: Final = ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost")
OPENCODE_GO_DEEPSEEK_PRICED_ROWS: Final = (
    "opencode_go/deepseek-v4.1-flash",
    "opencode_go/deepseek-v4-pro",
)
TENCENT_TOKENHUB_DEEPSEEK_PRICED_ROWS: Final = (
    "tencent/deepseek-v4-pro-0813",
    "tencent/deepseek-v4.1-flash",
)
TENCENT_TOKENHUB_GLM_ROWS: Final = MappingProxyType(
    {
        "tencent/glm-5.3-flashx": (3.7e-07, 1.25e-06, 7.5e-08, True, True),
        "tencent/glm-5.3-flash": (1.5e-07, 5e-07, 3e-08, True, True),
        "tencent/glm-5.3": (1.4e-06, 4.4e-06, 2.6e-07, False, False),
        "tencent/glm-5.2": (1.4e-06, 4.4e-06, 2.6e-07, False, False),
    }
)
TENCENT_TOKENHUB_KIMI_ROWS: Final = MappingProxyType(
    {
        "tencent/kimi-k3": (3e-06, 1.5e-05, 3e-07, 1000000, False, False),
        "tencent/kimi-k2.8-preview": (1e-06, 4e-06, 2.5e-07, 1000000, False, False),
        "tencent/kimi-k2.7-code-highspeed": (1.9e-06, 8e-06, 3.8e-07, 256000, False, False),
        "tencent/kimi-k2.7-code": (9.5e-07, 4e-06, 1.9e-07, 256000, False, False),
    }
)


def deepseek_off_peak_drift(entry: Mapping[str, object]) -> str | None:
    block: Final = entry.get("off_peak_pricing")
    if not isinstance(block, dict):
        return "no off_peak_pricing block"
    if tuple(block.get("windows", ())) != DEEPSEEK_OFF_PEAK_WINDOWS:
        return f"windows={block.get('windows')}"
    halved: Final = {rate: block.get(rate) for rate in DEEPSEEK_HALVED_RATES}
    expected: Final = {rate: float(str(entry[rate])) / 2 for rate in DEEPSEEK_HALVED_RATES}
    mismatched: Final = {
        rate for rate in DEEPSEEK_HALVED_RATES if halved[rate] != pytest.approx(expected[rate], rel=1e-9)
    }
    return f"off-peak rates {halved} are not half of the listed rates" if mismatched else None


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_deepseek_rows_bill_half_rate_outside_weekday_peak_hours(path: Path):
    """DeepSeek charges half its listed rate outside 01:00-04:00 and 06:00-10:00 UTC Monday to
    Friday (api-docs.deepseek.com/quick_start/pricing, read 2026-09-19), so every row on that
    pricing page carries an off_peak_pricing block with those windows and the halved rates."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    drifted: Final = {
        name: deepseek_off_peak_drift(entry)
        for name in DEEPSEEK_PRICED_ROWS
        if isinstance(entry := rows.get(name), dict) and deepseek_off_peak_drift(entry) is not None
    }
    assert drifted == {}
    assert all(name in rows for name in DEEPSEEK_PRICED_ROWS)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_opencode_go_deepseek_rows_bill_half_rate_outside_weekday_peak_hours(path: Path):
    """OpenCode Go lists the peak rate and halves it outside 01:00-04:00 and 06:00-10:00 UTC
    Monday to Friday (opencode.ai/console/go#pricing, read 2026-12-10)."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    drifted: Final = {
        name: deepseek_off_peak_drift(entry)
        for name in OPENCODE_GO_DEEPSEEK_PRICED_ROWS
        if isinstance(entry := rows.get(name), dict) and deepseek_off_peak_drift(entry) is not None
    }
    assert drifted == {}
    assert all(name in rows for name in OPENCODE_GO_DEEPSEEK_PRICED_ROWS)


@pytest.mark.parametrize(("prompt_tokens", "write_tokens"), ((0, 1_000_000), (300_000, 300_000)))
@pytest.mark.parametrize("model", ("opencode_go/gpt-6-luna", "opencode_go/gpt-5.6-luna"))
def test_opencode_go_gpt_luna_bills_12h_cache_writes_above_30m(
    local_model_cost_map: None, model: str, prompt_tokens: int, write_tokens: int
) -> None:
    """OpenCode Go prices a 12h cache write at twice the 30m write in both token bands
    (opencode.ai/console/go#pricing, read 2026-12-10)."""

    def write_cost(details: CacheCreationTokenDetails) -> float:
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cache_write_tokens=write_tokens,
                cache_creation_token_details=details,
            ),
        )
        return generic_cost_per_token(
            model=model.removeprefix("opencode_go/"),
            usage=usage,
            custom_llm_provider="opencode_go",
        )[0]

    assert write_cost(CacheCreationTokenDetails(ephemeral_12h_input_tokens=write_tokens)) == pytest.approx(
        2 * write_cost(CacheCreationTokenDetails(ephemeral_30m_input_tokens=write_tokens))
    )


AZURE_GPT_5_6_LUNA_ROWS: Final = (
    "azure/gpt-5.6-luna",
    "azure/gpt-5.6-luna-2026-07-09",
    "azure_ai/gpt-5.6-luna",
    "azure_ai/gpt-5.6-luna-2026-07-09",
)


def _azure_luna_priority_cost(model: str, prompt_tokens: int, details: CacheCreationTokenDetails | None) -> float:
    provider, _, name = model.partition("/")
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=1_000,
        total_tokens=prompt_tokens + 1_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=50_000,
            cache_creation_tokens=100_000,
            cache_creation_token_details=details,
        ),
    )
    return completion_cost(
        completion_response=litellm.ModelResponse(model=name, usage=usage),
        model=model,
        custom_llm_provider=provider,
        service_tier="priority",
    )


@pytest.mark.parametrize(
    ("prompt_tokens", "expected"),
    (
        pytest.param(
            200_000,
            50_000 * 0.4e-6 + 50_000 * 0.04e-6 + 100_000 * 0.5e-6 + 1_000 * 2.4e-6,
            id="up_to_272k",
        ),
        pytest.param(
            300_000,
            150_000 * 0.8e-6 + 50_000 * 0.08e-6 + 100_000 * 1.0e-6 + 1_000 * 3.6e-6,
            id="above_272k",
        ),
    ),
)
@pytest.mark.parametrize("ttl", ("12h", "unspecified"))
@pytest.mark.parametrize("model", AZURE_GPT_5_6_LUNA_ROWS)
def test_azure_gpt_5_6_luna_priority_bills_every_token_at_the_priority_meters(
    local_model_cost_map: None, model: str, ttl: str, prompt_tokens: int, expected: float
) -> None:
    """Azure's eastus Global priority meters for 5.6 luna are $0.40 input, $0.04 cached input, $0.50 cache write and $2.40
    output
    per 1M tokens up to 272k prompt tokens, and $0.80, $0.08, $1.00 and $3.60 above it. Azure lists no separate
    priority meter for a 12h write, so a 12h write bills at the priority write meter (prices.azure.com retail
    price feed, serviceName Foundry Models, read 2026-12-24)."""
    details: Final = CacheCreationTokenDetails(ephemeral_12h_input_tokens=100_000) if ttl == "12h" else None

    assert _azure_luna_priority_cost(model, prompt_tokens, details) == pytest.approx(expected)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_tencent_tokenhub_deepseek_rows_bill_half_rate_outside_weekday_peak_hours(path: Path):
    """Tencent TokenHub applies the DeepSeek weekday peak windows and half-rate off-peak prices
    to these models (tencentcloud.com/document/product/1300/78937, read 2026-10-13)."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    drifted: Final = {
        name: deepseek_off_peak_drift(entry)
        for name in TENCENT_TOKENHUB_DEEPSEEK_PRICED_ROWS
        if isinstance(entry := rows.get(name), dict) and deepseek_off_peak_drift(entry) is not None
    }
    invalid_timezones: Final = tuple(
        name
        for name in TENCENT_TOKENHUB_DEEPSEEK_PRICED_ROWS
        if isinstance(entry := rows.get(name), dict)
        and isinstance(block := entry.get("off_peak_pricing"), dict)
        and block.get("weekday_timezone") != "Asia/Shanghai"
    )
    assert drifted == {}
    assert all(name in rows for name in TENCENT_TOKENHUB_DEEPSEEK_PRICED_ROWS)
    assert invalid_timezones == ()


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_tencent_tokenhub_glm_rows_match_published_metadata(path: Path):
    """TokenHub publishes these prices and capabilities in its official model catalog and rate card
    (tencentcloud.com/document/product/1300/78934 and /78937, read 2026-10-13)."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    actual: Final = MappingProxyType(
        {
            name: (
                entry.get("input_cost_per_token"),
                entry.get("output_cost_per_token"),
                entry.get("cache_read_input_token_cost"),
                entry.get("supports_vision", False),
                entry.get("supports_video_input", False),
            )
            for name in TENCENT_TOKENHUB_GLM_ROWS
            if isinstance(entry := rows.get(name), dict)
        }
    )
    invalid_metadata: Final = tuple(
        name
        for name in TENCENT_TOKENHUB_GLM_ROWS
        if not isinstance(entry := rows.get(name), dict)
        or entry.get("litellm_provider") != "tencent"
        or entry.get("max_input_tokens") != 1000000
        or entry.get("max_output_tokens") != 128000
        or entry.get("input_cost_per_token_cache_hit") != entry.get("cache_read_input_token_cost")
    )
    assert actual == TENCENT_TOKENHUB_GLM_ROWS
    assert invalid_metadata == ()


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_tencent_tokenhub_kimi_rows_match_published_metadata(path: Path):
    """TokenHub publishes these Kimi prices and capabilities in its official model catalog and rate card
    (tencentcloud.com/document/product/1300/78934 and /78937, read 2026-10-13)."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    actual: Final = MappingProxyType(
        {
            name: (
                entry.get("input_cost_per_token"),
                entry.get("output_cost_per_token"),
                entry.get("cache_read_input_token_cost"),
                entry.get("max_output_tokens"),
                entry.get("supports_vision", False),
                entry.get("supports_video_input", False),
            )
            for name in TENCENT_TOKENHUB_KIMI_ROWS
            if isinstance(entry := rows.get(name), dict)
        }
    )
    invalid_metadata: Final = tuple(
        name
        for name, expected in TENCENT_TOKENHUB_KIMI_ROWS.items()
        if not isinstance(entry := rows.get(name), dict)
        or entry.get("litellm_provider") != "tencent"
        or entry.get("max_input_tokens") != expected[3]
        or entry.get("max_output_tokens") != expected[3]
        or entry.get("input_cost_per_token_cache_hit") != entry.get("cache_read_input_token_cost")
        or not entry.get("supports_reasoning")
        or not entry.get("supports_response_schema")
        or not entry.get("supports_function_calling")
        or not entry.get("supports_prompt_caching")
    )
    assert actual == TENCENT_TOKENHUB_KIMI_ROWS
    assert invalid_metadata == ()


class TestBedrockClaude35SonnetContextWindow:
    @pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
    def test_bare_model_ids_match_us_and_eu_siblings(self, path: Path):
        rows = json.loads(path.read_text())
        for model in (
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
        ):
            assert rows[model]["max_input_tokens"] == rows[f"us.{model}"]["max_input_tokens"]
            assert rows[model]["max_input_tokens"] == rows[f"eu.{model}"]["max_input_tokens"]

    @pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
    def test_bare_model_ids_have_200k_context_window(self, path: Path):
        rows = json.loads(path.read_text())
        # Claude 3.5 Sonnet context window is 200K tokens, https://www.anthropic.com/news/claude-3-5-sonnet (accessed 2026-10-13)
        for model in (
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
        ):
            assert rows[model]["max_input_tokens"] == 200000

    @pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
    def test_bare_model_ids_have_no_above_200k_pricing(self, path: Path):
        rows = json.loads(path.read_text())
        above_200k_fields = (
            "input_cost_per_token_above_200k_tokens",
            "output_cost_per_token_above_200k_tokens",
            "cache_creation_input_token_cost_above_200k_tokens",
            "cache_read_input_token_cost_above_200k_tokens",
        )
        for model in (
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
        ):
            assert not set(above_200k_fields).intersection(rows[model])


PROVIDER_LABELS_WITHOUT_A_MODEL_SET: Final = frozenset({"sagemaker", "bedrock_converse"})
MODES_SERVED_OUTSIDE_THE_LLM_PROVIDER_REGISTRY: Final = frozenset({"search", "decisions"})


def is_registered_provider(label: str, model_names: tuple[str, ...]) -> bool:
    if label in litellm.models_by_provider or JSONProviderRegistry.exists(label):
        return True
    family_root: Final = label.split("-", 1)[0]
    wildcard_models: Final = litellm.models_by_provider.get(family_root, ())
    return any(
        name in wildcard_models or name.removeprefix(f"{family_root}/") in wildcard_models for name in model_names
    )


def unregistered_providers(rows: Mapping[str, object]) -> list[str]:
    labelled_rows: Final = tuple(
        (name, entry["litellm_provider"])
        for name, entry in rows.items()
        if name != "sample_spec"
        and isinstance(entry, dict)
        and "litellm_provider" in entry
        and entry.get("mode") not in MODES_SERVED_OUTSIDE_THE_LLM_PROVIDER_REGISTRY
        and entry["litellm_provider"] not in PROVIDER_LABELS_WITHOUT_A_MODEL_SET
    )
    return sorted(
        label
        for label in {label for _, label in labelled_rows}
        if not is_registered_provider(label, tuple(name for name, row_label in labelled_rows if row_label == label))
    )


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_every_cost_map_provider_is_registered(path: Path):
    assert unregistered_providers(json.loads(path.read_text())) == [], (
        f"{path.name} carries a litellm_provider whose models a `<provider>/*` grant does not list. A new provider "
        "needs a `<provider>_models` set in litellm/__init__.py, filled in _populate_provider_model_sets and listed "
        "in _build_models_by_provider. A new `<provider>-<family>` label needs its rows added to a set that "
        "`models_by_provider[<provider>]` includes"
    )


def test_unregistered_provider_guard_flags_only_labels_nobody_registered():
    wired_vertex_model: Final = sorted(litellm.vertex_language_models)[0]
    rows: Final = {
        "sample_spec": {"litellm_provider": "one of the supported providers", "mode": "chat"},
        "nobody_registered/StartJob": {"litellm_provider": "nobody_registered", "mode": "audio_transcription"},
        "gpt-4o": {"litellm_provider": "openai", "mode": "chat"},
        wired_vertex_model: {"litellm_provider": "vertex_ai-language-models", "mode": "chat"},
        "vertex_ai/new-family-model": {"litellm_provider": "vertex_ai-new_family_models", "mode": "chat"},
        "unknown_root/model": {"litellm_provider": "unknown_root-new_family_models", "mode": "chat"},
        "some_search/search": {"litellm_provider": "some_search", "mode": "search"},
    }
    assert unregistered_providers(rows) == [
        "nobody_registered",
        "unknown_root-new_family_models",
        "vertex_ai-new_family_models",
    ]


@pytest.mark.parametrize("model", ("gpt-realtime-2.1", "gpt-realtime-2.1-mini"))
def test_realtime_family_cache_image_rate_tracks_azure(prices: dict, model: str):
    openai: Final = prices[model]
    azure: Final = prices[f"azure/{model}"]

    assert openai["cache_read_input_image_token_cost"] > 0
    assert azure["cache_read_input_image_token_cost"] == openai["cache_read_input_image_token_cost"]
    assert azure["input_cost_per_image_token"] >= azure["cache_read_input_image_token_cost"]


@pytest.mark.parametrize(
    "model,mode",
    (
        ("gpt-realtime-translate", "realtime"),
        ("gpt-live-transcribe", "audio_transcription"),
        ("gpt-transcribe", "audio_transcription"),
    ),
)
def test_azure_realtime_specialized_models_follow_openai_modes(prices: dict, model: str, mode: str):
    openai: Final = prices[model]
    azure: Final = prices[f"azure/{model}"]

    assert openai["mode"] == azure["mode"] == mode
    assert azure["supports_audio_input"] is True
    assert set(openai.get("supported_endpoints", ())) <= set(azure.get("supported_endpoints", ()))


def test_openai_transcription_successors_serve_the_endpoints_of_the_model_they_replace(prices: CostMap) -> None:
    successors: Final = {
        name: str(entry["successor_model"])
        for name, entry in prices.items()
        if entry.get("litellm_provider") == "openai"
        and entry.get("mode") == "audio_transcription"
        and "successor_model" in entry
    }
    unserved_endpoints: Final = {
        name: sorted(set(prices[name]["supported_endpoints"]) - set(prices[successor]["supported_endpoints"]))
        for name, successor in successors.items()
    }

    assert successors
    assert unserved_endpoints == dict.fromkeys(successors, [])


def test_bedrock_openai_rows_that_advertise_web_search_price_each_search(prices: CostMap) -> None:
    web_search_rows: Final = {
        name: entry
        for name, entry in prices.items()
        if name.startswith(("us.openai.", "global.openai.", "bedrock_mantle/openai."))
        and entry.get("supports_web_search") is True
    }
    unpriced: Final = sorted(
        name
        for name, entry in web_search_rows.items()
        if not all(price > 0 for price in entry.get("search_context_cost_per_query", {"unpriced": 0}).values())
    )

    assert web_search_rows
    assert unpriced == [], "a search on these rows is logged at zero cost"


def test_elevenlabs_rows_list_realtime_only_for_speech_to_text(prices: dict) -> None:
    realtime_modes: Final = {
        name: entry["mode"]
        for name, entry in prices.items()
        if name.startswith("elevenlabs/") and "/v1/realtime" in entry.get("supported_endpoints", ())
    }

    assert realtime_modes
    assert set(realtime_modes.values()) == {"audio_transcription"}, (
        "released proxies health check every elevenlabs row listing /v1/realtime on the speech-to-text socket"
    )


_DATED_SNAPSHOT: Final = re.compile(r"(?P<alias>.+)-\d{4}-\d{2}-\d{2}")


def _azure_realtime_snapshots_with_an_alias(prices: Mapping[str, dict]) -> tuple[tuple[str, str], ...]:
    dated: Final = (
        (name, _DATED_SNAPSHOT.fullmatch(name))
        for name, entry in prices.items()
        if name.startswith("azure/") and "/v1/realtime" in entry.get("supported_endpoints", ())
    )
    return tuple((name, match["alias"]) for name, match in dated if match is not None and match["alias"] in prices)


def _realtime_ga_only(entry: dict) -> object:
    return (entry.get("provider_specific_entry") or {}).get("realtime_ga_only")


def test_dated_azure_realtime_models_select_the_same_protocol_as_their_alias(prices: dict):
    snapshots: Final = _azure_realtime_snapshots_with_an_alias(prices)
    disagreeing: Final = tuple(
        (snapshot, alias)
        for snapshot, alias in snapshots
        if _realtime_ga_only(prices[snapshot]) != _realtime_ga_only(prices[alias])
    )

    assert snapshots
    assert disagreeing == ()


def test_model_prices_backup_is_synchronized(prices: dict):
    backup: Final = json.loads(BACKUP_PRICES_PATH.read_text())

    assert backup == prices


@pytest.mark.parametrize(
    "alias,snapshot",
    (
        ("gpt-realtime-translate", "gpt-realtime-translate-2026-05-06"),
        ("gpt-realtime-whisper", "gpt-realtime-whisper-2026-05-06"),
        ("gpt-realtime-2.1", "gpt-realtime-2.1-2026-07-07"),
        ("gpt-realtime-2.1-mini", "gpt-realtime-2.1-mini-2026-07-07"),
        ("gpt-6.1-terra", "us/gpt-6.1-terra"),
        ("gpt-6.1-terra", "eu/gpt-6.1-terra"),
        ("gpt-6.1-terra", "apac/gpt-6.1-terra"),
        ("whisper", "whisper-1"),
        ("us-gov/gpt-4o", "us-gov/gpt-4o-2024-11-20"),
        ("us-gov/o3-mini", "us-gov/o3-mini-2025-01-31"),
    ),
)
def test_azure_aliases_and_model_variants_retire_together(prices: CostMap, alias: str, snapshot: str) -> None:
    assert prices[f"azure/{alias}"]["deprecation_date"] == prices[f"azure/{snapshot}"]["deprecation_date"]


# Aliases from https://api.mistral.ai/v1/models, read 2026-12-03
@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
@pytest.mark.parametrize(
    ("alias", "version"),
    (
        ("glm-5-2", "zai-glm-5-2"),
        ("mistral-medium-latest", "mistral-medium-3-5"),
        ("mistral-medium", "mistral-medium-3-5"),
        ("mistral-medium-3.5", "mistral-medium-3-5"),
        ("mistral-medium-3", "mistral-medium-3-5"),
        ("mistral-medium-2604", "mistral-medium-3-5"),
        ("mistral-vibe-cli-latest", "mistral-medium-3-5"),
        ("mistral-vibe-cli-with-tools", "mistral-medium-3-5"),
        ("mistral-small-latest", "mistral-small-2603"),
        ("mistral-vibe-cli-fast", "mistral-small-2603"),
        ("codestral-latest", "codestral-2508"),
        ("mistral-code-latest", "codestral-2508"),
        ("mistral-code-fim-latest", "codestral-2508"),
        ("voxtral-mini-latest", "voxtral-mini-2602"),
        ("voxtral-mini-realtime-latest", "voxtral-mini-transcribe-realtime-2602"),
        ("voxtral-mini-realtime-2602", "voxtral-mini-transcribe-realtime-2602"),
    ),
)
def test_mistral_aliases_retire_and_bill_like_the_versions_they_serve(path: Path, alias: str, version: str) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    alias_row: Final = TypeAdapter(dict[str, JsonValue]).validate_python(prices[f"mistral/{alias}"])
    version_row: Final = TypeAdapter(dict[str, JsonValue]).validate_python(prices[f"mistral/{version}"])
    assert _ShutdownRow.model_validate(alias_row) == _ShutdownRow.model_validate(version_row)
    assert {key: value for key, value in alias_row.items() if "cost" in key} == {
        key: value for key, value in version_row.items() if "cost" in key
    }


def test_gmi_gemini_hydrogen_bills_at_its_hosted_rates(prices: CostMap, local_model_cost_map: None) -> None:
    model: Final = "gmi/google/gemini-4-hydrogen"
    row: Final = prices[model]

    prompt_cost, completion_cost = litellm.cost_per_token(
        model=model,
        usage_object=Usage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=40, cache_write_tokens=10),
        ),
    )

    expected_input: Final = (
        50 * TypeAdapter(float).validate_python(row["input_cost_per_token"])
        + 10 * TypeAdapter(float).validate_python(row["cache_creation_input_token_cost"])
        + 40 * TypeAdapter(float).validate_python(row["cache_read_input_token_cost"])
    )
    expected_output: Final = 20 * TypeAdapter(float).validate_python(row["output_cost_per_token"])
    assert (prompt_cost, completion_cost) == pytest.approx((expected_input, expected_output))


def _search_free_requests_rows(path: Path) -> Mapping[str, dict[str, JsonValue]]:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    return MappingProxyType(
        {key: row for key, row in prices.items() if isinstance(row, dict) and "search_free_requests" in row}
    )


def _supports_continuation_rows(path: Path) -> frozenset[str]:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    return frozenset(
        key for key, row in prices.items() if isinstance(row, dict) and row.get("supports_continuation") is True
    )


def test_gemini_4_argon_google_rows_carry_supports_continuation_in_both_cost_map_copies() -> None:
    main_rows: Final = _supports_continuation_rows(PRICES_PATH)
    # long decode models: https://ai.google.dev/gemini-api/docs/generate-content/long-decode and
    # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-argon (2026-11-02)
    long_decode_rows: Final = {
        "gemini/gemini-4-argon",
        "vertex_ai/gemini-4-argon",
        "vertex_ai/gemini-4-argon-cyber-permissive",
    }
    assert long_decode_rows <= main_rows, sorted(main_rows)
    assert _supports_continuation_rows(BACKUP_PRICES_PATH) == main_rows


def test_gemini_4_rows_share_the_gemini_3_search_allowance_in_both_cost_map_copies() -> None:
    main_rows: Final = _search_free_requests_rows(PRICES_PATH)
    # 5,000 free grounding requests per month shared across Gemini 3 and newer:
    # https://ai.google.dev/gemini-api/docs/pricing#gemini-4-carbon and
    # https://cloud.google.com/vertex-ai/generative-ai/pricing (2026-11-10)
    gemini_4_rows: Final = {
        "gemini/gemini-4-argon",
        "vertex_ai/gemini-4-argon",
        "vertex_ai/gemini-4-argon-cyber-permissive",
        "gemini/gemini-4-carbon",
        "vertex_ai/gemini-4-carbon",
        "vertex_ai/gemini-4-carbon-cyber-permissive",
    }
    assert gemini_4_rows <= main_rows.keys(), sorted(main_rows)
    gemini_3_allowances: Final = {
        json.dumps(main_rows[key]["search_free_requests"], sort_keys=True)
        for key in ("gemini/gemini-3.8-flash", "vertex_ai/gemini-3.8-flash")
    }
    assert {
        json.dumps(main_rows[key]["search_free_requests"], sort_keys=True) for key in gemini_4_rows
    } == gemini_3_allowances
    assert _search_free_requests_rows(BACKUP_PRICES_PATH) == main_rows


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_search_free_requests_rows_are_grounding_rows_with_one_allowance_per_group(path: Path) -> None:
    rows = _search_free_requests_rows(path)
    assert rows
    allowances = {
        key: TypeAdapter(SearchFreeRequests).validate_python(row["search_free_requests"]) for key, row in rows.items()
    }
    for key, row in rows.items():
        assert row.get("supports_web_search") is True, key
        assert row.get("search_context_cost_per_query"), key
        assert allowances[key]["count"] > 0, key
    for group in {allowance["shared_group"] for allowance in allowances.values()}:
        same_group = {(a["count"], a["period"]) for a in allowances.values() if a["shared_group"] == group}
        assert len(same_group) == 1, (group, same_group)


def test_search_free_requests_backup_rows_match_the_main_catalog() -> None:
    assert _search_free_requests_rows(BACKUP_PRICES_PATH) == _search_free_requests_rows(PRICES_PATH)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_volcengine_doubao_seed_2_1_pro_260915_row_matches_published_metadata(path: Path):
    """Volcengine Ark lists doubao-seed-2-1-pro-260915 at 6 / 30 CNY per million input / output tokens with
    cache hits at 1.2 (ark.volcengine.com model detail and docs.volcengine.com/docs/82379/1544106, read
    2026-10-20), a 1024k context window and a 256k output cap. USD rows use the 6.9565 CNY/USD rate of the
    sibling 260628 row."""
    rows: Mapping[str, object] = json.loads(path.read_text())
    entry = rows.get("volcengine/doubao-seed-2-1-pro-260915")
    assert isinstance(entry, dict)
    assert entry["litellm_provider"] == "volcengine"
    assert entry["mode"] == "chat"
    assert entry["max_input_tokens"] == 1024000
    assert entry["max_output_tokens"] == 256000
    # Volcengine Ark pricing https://www.volcengine.com/docs/82379/1544106 checked 2026-10-20
    assert entry["input_cost_per_token"] == pytest.approx(6.0 / 6.9565 / 1_000_000, rel=1e-4)
    assert entry["output_cost_per_token"] == pytest.approx(30.0 / 6.9565 / 1_000_000, rel=1e-4)
    assert entry["cache_read_input_token_cost"] == pytest.approx(1.2 / 6.9565 / 1_000_000, rel=1e-4)
    sibling = rows["volcengine/doubao-seed-2-1-pro-260628"]
    assert isinstance(sibling, dict)
    assert all(
        entry[key] == sibling[key]
        for key in ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost")
    )


def _bedrock_gpt_oss_rows(prices: Mapping[str, JsonValue]) -> tuple[str, ...]:
    return tuple(
        key
        for key, row in prices.items()
        if "gpt-oss" in key and isinstance(row, dict) and str(row.get("litellm_provider", "")).startswith("bedrock")
    )


@pytest.mark.parametrize("path", [PRICES_PATH, BACKUP_PRICES_PATH], ids=["main", "backup"])
def test_bedrock_gpt_oss_rows_declare_vision_support_like_their_safeguard_siblings(path: Path) -> None:
    prices: Final = json.loads(path.read_text())
    rows: Final = _bedrock_gpt_oss_rows(prices)
    assert rows, "no Bedrock gpt-oss rows found"
    reference: Final = prices["openai.gpt-oss-safeguard-120b"]["supports_vision"]
    undeclared: Final = tuple(key for key in rows if prices[key].get("supports_vision") is not reference)
    assert undeclared == (), f"modality routing only skips rows that declare supports_vision: {undeclared}"


def test_bedrock_gpt_oss_vision_is_explicitly_disabled_for_the_router_gate() -> None:
    assert litellm.utils.is_vision_explicitly_disabled("bedrock/openai.gpt-oss-120b-1:0") is True
    assert litellm.utils.is_vision_explicitly_disabled("bedrock_mantle/openai.gpt-oss-20b") is True


def _nace_rows(path: Path) -> Mapping[str, Mapping[str, JsonValue]]:
    prices: Final = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_json(path.read_bytes())
    return {key: row for key, row in prices.items() if key.startswith("nace/")}


@pytest.mark.parametrize("model", ("drex-v1.0", "drex-v1.5", "drex-latest", "drex-max"))
def test_drex_alias_metadata_matches_the_served_version(local_model_cost_map: None, model: str) -> None:
    alias: Final = litellm.model_cost[f"nace/{model}"]
    served: Final = litellm.model_cost["nace/drex-max-v1.1"]
    for field in ("input_cost_per_token", "output_cost_per_token", "max_input_tokens", "supports_vision"):
        assert alias.get(field) == served[field]
    assert litellm.supports_vision(f"nace/{model}") is True


def test_drex_max_metadata_supports_decisions_and_input_billing(local_model_cost_map: None) -> None:
    served: Final = litellm.model_cost["nace/drex-max-v1.1"]
    assert served["input_cost_per_token"] > 0
    assert served["output_cost_per_token"] == 0
    assert (served["litellm_provider"], served["mode"]) == ("nace", "decisions")
    assert served["max_input_tokens"] > 0
    assert litellm.supports_vision("nace/drex-max-v1.1") is True


@pytest.mark.parametrize("effort", ("low", "medium", "high"))
def test_nace_parse_bills_each_processed_page_at_its_effort_row_price(local_model_cost_map: None, effort: str) -> None:
    model: Final = f"nace/parse-{effort}"
    row: Final = litellm.model_cost[model]
    assert (row["litellm_provider"], row["mode"], row["supported_endpoints"]) == ("nace", "ocr", ["/v1/ocr"])
    response: Final = OCRResponse(
        pages=[OCRPage(index=0, markdown="page")],
        model=f"parse-{effort}",
        usage_info=OCRUsageInfo(pages_processed=3),
    )
    cost: Final = completion_cost(
        completion_response=response, model=model, custom_llm_provider="nace", call_type="ocr"
    )
    assert cost == pytest.approx(3 * row["ocr_cost_per_page"])
    assert cost > 0


def test_nace_backup_rows_match_the_main_catalog() -> None:
    assert {"nace/drex-max", "nace/drex-max-v1.1", "nace/parse-low"} <= _nace_rows(PRICES_PATH).keys()
    assert _nace_rows(BACKUP_PRICES_PATH) == _nace_rows(PRICES_PATH)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_azure_ai_claude_rows_bill_web_search_like_their_anthropic_rows(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    pairs: Final = {
        key: (row, prices[key.removeprefix("azure_ai/")])
        for key, row in prices.items()
        if key.startswith("azure_ai/claude") and isinstance(row, dict) and key.removeprefix("azure_ai/") in prices
    }
    priced_pairs: Final = {
        key: (row, bare)
        for key, (row, bare) in pairs.items()
        if isinstance(bare, dict) and bare.get("search_context_cost_per_query")
    }
    assert priced_pairs
    drifted: Final = tuple(
        key
        for key, (row, bare) in priced_pairs.items()
        if row.get("search_context_cost_per_query") != bare["search_context_cost_per_query"]
        or row.get("supports_web_search") is not True
    )
    assert drifted == (), drifted


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_azure_ai_claude_rows_priced_for_web_search_say_they_support_it(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    priced_rows: Final = {
        key: row
        for key, row in prices.items()
        if key.startswith("azure_ai/claude") and isinstance(row, dict) and row.get("search_context_cost_per_query")
    }
    assert priced_rows
    unflagged: Final = tuple(key for key, row in priced_rows.items() if row.get("supports_web_search") is not True)
    assert unflagged == (), unflagged


_ANTHROPIC_BILLED_PROVIDERS: Final = ("anthropic", "anthropic_google_cloud")
_CLAUDE_PLATFORM_PREFIX: Final = "bedrock/claude_platform/"


def _anthropic_billing_group(key: str, row: dict[str, JsonValue]) -> str | None:
    if key.startswith(_CLAUDE_PLATFORM_PREFIX):
        return _CLAUDE_PLATFORM_PREFIX
    return next((provider for provider in _ANTHROPIC_BILLED_PROVIDERS if row.get("litellm_provider") == provider), None)


@pytest.mark.parametrize("path", (PRICES_PATH, BACKUP_PRICES_PATH), ids=("main", "backup"))
def test_anthropic_rows_that_support_web_search_price_it(path: Path) -> None:
    prices: Final[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
    web_search_rows: Final = {
        key: row
        for key, row in prices.items()
        if isinstance(row, dict)
        and row.get("supports_web_search") is True
        and _anthropic_billing_group(key, row) is not None
    }
    groups: Final = frozenset(_anthropic_billing_group(key, row) for key, row in web_search_rows.items())
    assert groups == {*_ANTHROPIC_BILLED_PROVIDERS, _CLAUDE_PLATFORM_PREFIX}, groups
    unpriced: Final = tuple(key for key, row in web_search_rows.items() if not row.get("search_context_cost_per_query"))
    assert unpriced == (), unpriced


@pytest.mark.parametrize(
    ("model", "supports_vision", "supports_video_input", "supports_audio_input"),
    (
        ("deepinfra/zai-org/GLM-5.3-Flash", True, True, False),
        ("deepinfra/XiaomiMiMo/MiMo-V2.6-Flash", True, True, True),
        ("deepinfra/nvidia/NVIDIA-Nemotron-3.5-Super-VL", True, True, False),
        ("deepinfra/tencent/Hy4-preview", False, False, False),
    ),
)
def test_deepinfra_new_catalog_models_resolve_pricing_and_capabilities(
    model: str,
    supports_vision: bool,
    supports_video_input: bool,
    supports_audio_input: bool,
    local_model_cost_map: None,
) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    catalog: Final = TypeAdapter(dict[str, JsonValue]).validate_json(PRICES_PATH.read_bytes())
    backup: Final = TypeAdapter(dict[str, JsonValue]).validate_json(BACKUP_PRICES_PATH.read_bytes())
    row: Final = catalog[model]
    assert isinstance(row, dict)
    assert row == backup[model]
    assert (row["litellm_provider"], row["mode"]) == ("deepinfra", "chat")

    max_input: Final = row["max_input_tokens"]
    input_cost: Final = row["input_cost_per_token"]
    output_cost: Final = row["output_cost_per_token"]
    cache_read_cost: Final = row["cache_read_input_token_cost"]
    assert isinstance(max_input, int) and max_input > 0
    assert isinstance(input_cost, float) and isinstance(output_cost, float) and isinstance(cache_read_cost, float)
    assert 0 < cache_read_cost < input_cost and output_cost > 0

    bare_model: Final = model.removeprefix("deepinfra/")
    info: Final = litellm.get_model_info(model=bare_model, custom_llm_provider="deepinfra")
    assert info["input_cost_per_token"] == input_cost
    assert info["output_cost_per_token"] == output_cost
    assert info["cache_read_input_token_cost"] == cache_read_cost

    prompt_cost, completion_cost = litellm.cost_per_token(
        model=model, prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert (prompt_cost, completion_cost) == pytest.approx((input_cost * 1_000_000, output_cost * 1_000_000))

    assert litellm.supports_reasoning(model=model) is True
    assert litellm.supports_function_calling(model=model) is True
    assert litellm.supports_response_schema(model=model) is True
    assert litellm.utils.supports_prompt_caching(model=model) is True
    assert litellm.supports_vision(model=model) is supports_vision
    assert litellm.supports_video_input(model=model) is supports_video_input
    assert litellm.supports_audio_input(model=model) is supports_audio_input
    assert "reasoning_effort" in DeepInfraConfig().get_supported_openai_params(model=model)


# Probed against Bedrock Converse in us-east-1 on 2026-11-19: each id takes toolChoice auto, any, and a named tool
BEDROCK_CONVERSE_MISTRAL_TOOL_CHOICE_MODELS: Final = (
    "mistral.mistral-large-3-675b-instruct",
    "mistral.ministral-3-14b-instruct",
    "mistral.ministral-3-8b-instruct",
    "mistral.ministral-3-3b-instruct",
)
WEATHER_TOOL: Final = MappingProxyType(
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
)


@pytest.mark.parametrize("route", ("", "converse/"))
@pytest.mark.parametrize("model", BEDROCK_CONVERSE_MISTRAL_TOOL_CHOICE_MODELS)
@pytest.mark.parametrize(
    ("tool_choice", "converse_tool_choice"),
    (
        ("auto", {"auto": {}}),
        ("required", {"any": {}}),
        ({"type": "function", "function": {"name": "get_weather"}}, {"tool": {"name": "get_weather"}}),
    ),
)
def test_bedrock_converse_mistral_rows_send_tool_choice_to_bedrock(
    local_model_cost_map: None,
    route: str,
    model: str,
    tool_choice: str | dict[str, JsonValue],
    converse_tool_choice: dict[str, JsonValue],
) -> None:
    optional_params: Final = litellm.get_optional_params(
        model=f"{route}{model}", custom_llm_provider="bedrock", tools=[dict(WEATHER_TOOL)], tool_choice=tool_choice
    )

    assert optional_params["tool_choice"] == converse_tool_choice


def _region_pinned_bedrock_converse_rows(prices: CostMap) -> Iterator[tuple[str, str]]:
    return (
        (key, base)
        for key, row in prices.items()
        if key.startswith("bedrock/")
        and row.get("litellm_provider") == "bedrock_converse"
        and (base := BedrockModelInfo.get_base_model(key)) in prices
    )


def _capabilities_missing_from_one_side(prices: CostMap, key: str, base: str) -> Iterator[str]:
    capabilities: Final = sorted({name for name in (*prices[key], *prices[base]) if name.startswith("supports_")})
    return (
        f"{key} {name}={prices[key].get(name)} but {base} {name}={prices[base].get(name)}"
        for name in capabilities
        if bool(prices[key].get(name)) != bool(prices[base].get(name))
    )


def test_region_pinned_bedrock_converse_rows_carry_their_base_rows_capabilities(prices: CostMap) -> None:
    rows: Final = tuple(_region_pinned_bedrock_converse_rows(prices))
    assert {base for _, base in rows} >= set(BEDROCK_CONVERSE_MISTRAL_TOOL_CHOICE_MODELS)

    assert list(chain.from_iterable(_capabilities_missing_from_one_side(prices, key, base) for key, base in rows)) == []


def _bedrock_claude_fields_sent_to_aws(model: str) -> Mapping[str, object]:
    optional_params: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        reasoning_effort="max",
        context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
    )
    config: Final = ProviderConfigManager.get_provider_chat_config(model=model, provider=LlmProviders.BEDROCK)
    assert config is not None
    body: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "How many primes are below 60?"}],
        optional_params=dict(optional_params),
        litellm_params={},
        headers={},
    )
    converse_fields: Final = body.get("additionalModelRequestFields")
    fields: Final = converse_fields if isinstance(converse_fields, dict) else body
    return MappingProxyType({key: fields.get(key) for key in ("thinking", "output_config", "context_management")})


def test_india_sonnet_5_6_profile_sends_aws_its_reasoning_effort_and_context_management() -> None:
    india: Final = _bedrock_claude_fields_sent_to_aws("in.anthropic.claude-sonnet-5-6")
    us: Final = _bedrock_claude_fields_sent_to_aws("us.anthropic.claude-sonnet-5-6")

    assert (india["thinking"], india["output_config"]) == (us["thinking"], us["output_config"])
    assert india["output_config"] == {"effort": "max"}
    assert india["context_management"] == {"edits": [{"type": "clear_tool_uses_20250919"}]}


def test_vertex_deepseek_maas_rows_leave_room_for_input_in_the_shared_context_window(prices: CostMap) -> None:
    rows: Final = {
        key: row for key, row in prices.items() if row.get("litellm_provider") == "vertex_ai-deepseek_models"
    }
    assert rows

    assert [key for key, row in rows.items() if not row["max_output_tokens"] < row["max_input_tokens"]] == []


def _regional_twins(prices: CostMap) -> Iterator[tuple[str, str]]:
    for key in prices:
        if key.startswith("qwen_ai_platform/"):
            yield key, f"dashscope/{key.removeprefix('qwen_ai_platform/')}"
        elif key.startswith("tencent/ap-guangzhou/"):
            yield key, f"tencent/{key.removeprefix('tencent/ap-guangzhou/')}"


def _price_parts(entry: Mapping[str, JsonValue]) -> tuple[tuple[str, Mapping[str, JsonValue]], ...]:
    tiers: Final = entry.get("tiered_pricing")
    tier_parts: Final = tuple(enumerate(tiers)) if isinstance(tiers, list) else ()
    return (("", entry), *((f"tier {index} ", tier) for index, tier in tier_parts if isinstance(tier, dict)))


def _part_cache_fields(entry: Mapping[str, JsonValue]) -> Iterator[str]:
    for prefix, part in _price_parts(entry):
        yield from (prefix + field for field in part if "cache" in field and "_cost" in field)


def _cache_fields(entry: Mapping[str, JsonValue]) -> frozenset[str]:
    return frozenset(_part_cache_fields(entry))


def test_regional_rows_price_every_cache_field_their_default_region_prices(prices: CostMap) -> None:
    missing: Final = {
        regional: sorted(_cache_fields(prices[base]) - _cache_fields(prices[regional]))
        for regional, base in _regional_twins(prices)
        if regional.startswith("tencent/")
        and base in prices
        and _cache_fields(prices[base]) - _cache_fields(prices[regional])
    }
    assert missing == {}


def test_regional_rows_never_price_a_cache_read_above_the_input_rate(prices: CostMap) -> None:
    def over(entry: Mapping[str, JsonValue]) -> bool:
        def part_over(part: Mapping[str, JsonValue]) -> bool:
            cache_read: Final = part.get("cache_read_input_token_cost")
            input_rate: Final = part.get("input_cost_per_token")
            return isinstance(cache_read, float) and isinstance(input_rate, float) and cache_read > input_rate

        return any(part_over(part) for _, part in _price_parts(entry))

    assert [regional for regional, _ in _regional_twins(prices) if over(prices[regional])] == []


def test_chinese_provider_rows_that_price_a_cache_never_declare_prompt_caching_unsupported(prices: CostMap) -> None:
    providers: Final = ("dashscope/", "qwencloud/", "qwen_ai_platform/", "tencent/")
    contradicting: Final = [
        key
        for key, entry in prices.items()
        if key.startswith(providers) and _cache_fields(entry) and entry.get("supports_prompt_caching") is False
    ]
    assert contradicting == []
