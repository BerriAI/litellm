import asyncio
import base64
import datetime
import io
import json
import math
import os
import threading
import time
import wave
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal, NoReturn, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm import TranscriptionResponse, model_cost
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.constants import REALTIME_METERED_USAGE_KEY, REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY, ZOOM_AI_BYOL_LLM_KEY
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.chat.providers.fireworks_ai import get_base_model_for_pricing
from litellm.cost.chat.providers.together_ai import get_model_params_and_category
from litellm.cost.dispatch import cost_per_token
from litellm.cost.entry import completion_cost, response_cost_calculator
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.realtime.calculator import (
    BaseTokenUsageProcessor,
    RealtimeAPITokenUsageProcessor,
    ResponsesWebSocketTokenUsageProcessor,
    handle_realtime_stream_cost_calculation,
)
from litellm.cost.shared.token_details import parse_prompt_tokens_details
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    convert_to_model_response_object,
)
from litellm.litellm_core_utils.llm_response_utils.response_metadata import update_response_metadata
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.model_cost_table import publish, published
from litellm.litellm_core_utils.reasoning_effort_capability import declared_reasoning_efforts_for_model
from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse, OCRUsageInfo
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.fireworks_ai.common_utils import resolve_fireworks_resource_name
from litellm.llms.xai.common_utils import USD_TICKS_PER_DOLLAR
from litellm.proxy.common_request_processing import cost_headers, stream_response_cost_header_value
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.decisions import DecisionsResponse, DecisionsUsage
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.llms.openai import (
    HttpxBinaryResponseContent,
    OpenAIRealtimeStreamList,
    ResponseAPIUsage,
    ResponsesAPIResponse,
)
from litellm.types.llms.xai import RealtimeMeteredUsage
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CallTypes,
    CallTypesLiteral,
    Choices,
    CompletionTokensDetailsWrapper,
    CostPerToken,
    EmbeddingResponse,
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
    LiteLLMRealtimeStreamLoggingObject,
    Message,
    ModelInfo,
    ModelResponse,
    PromptTokensDetails,
    PromptTokensDetailsWrapper,
    ServerToolUse,
    StandardBuiltInToolsParams,
    Usage,
)
from litellm.types.videos.main import VideoObject
from litellm.utils import cached_get_model_info_helper, supports_prompt_caching


class ResponseCostCapture(CustomLogger):
    def __init__(self) -> None:
        self.success_cost: float | None = None
        self.success_event: Final = threading.Event()
        self.failure_cost: float | None = None

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        response_cost: Final = kwargs.get("response_cost")
        self.success_cost = float(response_cost) if isinstance(response_cost, (int, float)) else None
        self.success_event.set()

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failure_cost = float(kwargs["response_cost"])

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        response_cost: Final = kwargs.get("response_cost")
        self.success_cost = float(response_cost) if isinstance(response_cost, (int, float)) else None
        self.success_event.set()

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failure_cost = float(kwargs["response_cost"])


@pytest.fixture
def _local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


@pytest.fixture
def _claude_family_generalization() -> Iterator[None]:
    previous_rules: Final = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(
            [
                {
                    "name": "claude-family-baseline",
                    "pattern": r"claude-[a-z]+-\d+(?:[-.]\d+)?(?:-\d{8})?",
                    "model_info": {"mode": "chat", "max_input_tokens": 200000, "max_output_tokens": 64000},
                }
            ]
        )
        yield
    finally:
        set_fallback_generalizations(previous_rules)


@pytest.fixture
def _priced_claude_family_generalization() -> Iterator[None]:
    previous_rules: Final = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(
            [
                {
                    "name": "claude-family-priced",
                    "pattern": r"claude-[a-z]+-\d+(?:[-.]\d+)?(?:-\d{8})?",
                    "model_info": {
                        "mode": "chat",
                        "max_input_tokens": 200000,
                        "max_output_tokens": 64000,
                        "input_cost_per_token": 0.0000321,
                        "output_cost_per_token": 0.0000765,
                    },
                }
            ]
        )
        yield
    finally:
        set_fallback_generalizations(previous_rules)


def test_cost_per_token_duplicate_openai_prefix_matches_model_cost(monkeypatch):
    """
    Router/proxy configs may use deployment ids like openai/openai/<model>. Cost lookup must
    resolve to model_prices keys (e.g. gpt-5.5), not fail or multiply prefixes.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    prompt_usd, completion_usd = cost_per_token(
        model="openai/openai/gpt-5.5",
        prompt_tokens=100,
        completion_tokens=50,
        custom_llm_provider="openai",
    )

    assert prompt_usd + completion_usd > 0


def test_a_str_enum_model_with_no_repeated_provider_prefix_is_looked_up_as_the_enum_itself():
    from enum import Enum

    from litellm.cost.dispatch import _without_repeated_provider_prefix

    class Deployment(str, Enum):
        SOL = "gpt-5.6-sol"
        REPEATED = "azure_ai/azure_ai/gpt-5.6-sol"

    assert _without_repeated_provider_prefix(Deployment.SOL, "azure_ai/") is Deployment.SOL
    deduped: Final = _without_repeated_provider_prefix(Deployment.REPEATED, "azure_ai/")
    assert (type(deduped), deduped) == (str, "azure_ai/gpt-5.6-sol")


def test_cost_per_token_non_string_model_does_not_hang():
    """
    The provider-prefix dedup loop must not spin forever when `model` is a
    non-string object (e.g. a MagicMock from a mocked transport). It should
    return or raise promptly instead of looping on a truthy `.startswith()`.
    """
    import threading
    from unittest.mock import MagicMock

    result: dict = {}

    def _run():
        try:
            cost_per_token(
                model=MagicMock(),
                prompt_tokens=10,
                completion_tokens=5,
                custom_llm_provider="anthropic",
            )
            result["status"] = "returned"
        except Exception:
            result["status"] = "raised"

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "cost_per_token hung on a non-string model"
    assert result.get("status") in ("returned", "raised")


def test_completion_cost_uses_response_model_for_dynamic_routing(_local_model_cost_map):
    """
    Test that completion_cost uses the model from the response object
    when the input model (e.g., azure-model-router) is not in model_cost.
    This supports Azure Model Router and similar dynamic routing scenarios.
    """

    # Simulate Azure Model Router: input is generic router, response has actual model
    response = ModelResponse(
        id="test-id",
        model="azure_ai/gpt-4o-2024-08-06",  # Response contains actual model used
        choices=[],
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Should calculate cost using the response model, not the input model
    cost = completion_cost(
        completion_response=response,
        model="azure_ai/azure-model-router",  # Input model doesn't exist in model_cost
        custom_llm_provider="azure_ai",
    )

    assert cost > 0, "Cost should be calculated using response model"


_ROUTER_FEE_PER_INPUT_TOKEN: Final = 3e-07


def _model_router_cost_map(routed_model_rows: Mapping[str, tuple[float, float]]) -> dict[str, dict[str, object]]:
    fee_rows: Final = {
        f"{provider}/model-router": {
            "litellm_provider": provider,
            "mode": "chat",
            "input_cost_per_token": _ROUTER_FEE_PER_INPUT_TOKEN,
            "output_cost_per_token": 0.0,
        }
        for provider in ("azure", "azure_ai")
    }
    routed_rows: Final = {
        key: {
            "litellm_provider": key.partition("/")[0],
            "mode": "chat",
            "input_cost_per_token": input_rate,
            "output_cost_per_token": output_rate,
        }
        for key, (input_rate, output_rate) in routed_model_rows.items()
    }
    return {**fee_rows, **routed_rows}


def _routed_response(served_model: str) -> ModelResponse:
    response: Final = ModelResponse(
        model=served_model, choices=[], usage=Usage(prompt_tokens=25, completion_tokens=10, total_tokens=35)
    )
    response._hidden_params = {"model": "model-router"}
    return response


@pytest.mark.parametrize(
    ("routed_model_rows", "served_model", "billed_rates"),
    [
        ({"azure_ai/foundry-only-model": (2e-06, 5e-06)}, "foundry-only-model", (2e-06, 5e-06)),
        (
            {"azure/azure-priced-model": (1e-06, 4e-06), "azure_ai/azure-priced-model": (9e-06, 9e-06)},
            "azure-priced-model",
            (1e-06, 4e-06),
        ),
    ],
)
def test_azure_model_router_bills_the_routed_model_and_the_router_fee_once(
    monkeypatch: pytest.MonkeyPatch,
    routed_model_rows: Mapping[str, tuple[float, float]],
    served_model: str,
    billed_rates: tuple[float, float],
) -> None:
    monkeypatch.setattr(litellm, "model_cost", _model_router_cost_map(routed_model_rows))

    cost: Final = completion_cost(
        completion_response=_routed_response(served_model), model="model-router", custom_llm_provider="azure"
    )

    input_rate, output_rate = billed_rates
    assert cost == pytest.approx(25 * input_rate + 10 * output_rate + 25 * _ROUTER_FEE_PER_INPUT_TOKEN)


def test_azure_and_azure_ai_model_routers_bill_a_foundry_only_routed_model_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", _model_router_cost_map({"azure_ai/foundry-only-model": (2e-06, 5e-06)}))

    azure_cost: Final = completion_cost(
        completion_response=_routed_response("foundry-only-model"), model="model-router", custom_llm_provider="azure"
    )
    azure_ai_cost: Final = completion_cost(
        completion_response=_routed_response("foundry-only-model"),
        model="model-router",
        custom_llm_provider="azure_ai",
    )

    assert azure_cost == pytest.approx(azure_ai_cost)


def test_completion_cost_prefers_exact_route_price_over_capability_generalization(
    _local_model_cost_map: None,
    _claude_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    priced_model: Final = "bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0"
    priced_entry: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 0.0000123,
        "output_cost_per_token": 0.0000456,
    }
    monkeypatch.setattr(litellm, "model_cost", {priced_model: priced_entry})
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        choices=[],
        usage=usage,
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=priced_model,
        custom_llm_provider="bedrock",
    )

    input_rate: Final = priced_entry["input_cost_per_token"]
    output_rate: Final = priced_entry["output_cost_per_token"]
    assert isinstance(input_rate, (int, float)), priced_entry
    assert isinstance(output_rate, (int, float)), priced_entry
    assert cost == usage.prompt_tokens * input_rate + usage.completion_tokens * output_rate


def test_completion_cost_keeps_priced_generalization_before_later_exact_candidate(
    _local_model_cost_map: None,
    _priced_claude_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    priced_model: Final = "bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0"
    exact_entry: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 0.0000123,
        "output_cost_per_token": 0.0000456,
    }
    monkeypatch.setattr(litellm, "model_cost", {priced_model: exact_entry})
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        choices=[],
        usage=usage,
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=priced_model,
        custom_llm_provider="bedrock",
    )

    assert cost == pytest.approx(usage.prompt_tokens * 0.0000321 + usage.completion_tokens * 0.0000765)


@pytest.fixture
def _per_second_priced_claude_family_generalization() -> Iterator[None]:
    previous_rules: Final = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(
            [
                {
                    "name": "claude-family-per-second",
                    "pattern": r"claude-[a-z]+-\d+(?:[-.]\d+)?(?:-\d{8})?",
                    "model_info": {"cost_per_second": 0.25},
                }
            ]
        )
        yield
    finally:
        set_fallback_generalizations(previous_rules)


def test_completion_cost_keeps_per_second_priced_generalization_before_later_exact_candidate(
    _local_model_cost_map: None,
    _per_second_priced_claude_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    priced_model: Final = "bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            priced_model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.0000123,
                "output_cost_per_token": 0.0000456,
            }
        },
    )
    response: Final = ModelResponse(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        choices=[],
        usage=Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=priced_model,
        custom_llm_provider="bedrock",
        total_time=2000,
    )

    assert cost == pytest.approx(0.25 * 2)


@pytest.fixture
def _price_free_gpt_family_generalization() -> Iterator[None]:
    previous_rules: Final = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(
            [
                {
                    "name": "gpt-family-baseline",
                    "pattern": r"gpt-\d+(?:\.\d+)?",
                    "model_info": {"mode": "chat", "supports_reasoning": True},
                }
            ]
        )
        yield
    finally:
        set_fallback_generalizations(previous_rules)


def test_completion_cost_prices_rule_only_response_model_at_the_azure_deployment_rate(
    _local_model_cost_map: None,
    _price_free_gpt_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment_model: Final = "azure/gpt-4o-2024-11-20"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            deployment_model: {
                "litellm_provider": "azure",
                "mode": "chat",
                "input_cost_per_token": 0.0000111,
                "output_cost_per_token": 0.0000222,
            }
        },
    )
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(model="gpt-9.9", choices=[], usage=usage)

    cost: Final = completion_cost(
        completion_response=response,
        model=deployment_model,
        custom_llm_provider="azure",
    )

    assert cost == pytest.approx(usage.prompt_tokens * 0.0000111 + usage.completion_tokens * 0.0000222)


@pytest.mark.parametrize("region", ["eu", "us"])
@pytest.mark.parametrize(
    ("alias", "dated"),
    [
        ("o1", "o1-2024-12-17"),
        ("o3", "o3-2025-04-16"),
        ("o3-mini", "o3-mini-2025-01-31"),
        ("o4-mini", "o4-mini-2025-04-16"),
        ("gpt-4o", "gpt-4o-2024-11-20"),
        ("gpt-4o-mini", "gpt-4o-mini-2024-07-18"),
    ],
)
def test_completion_cost_bills_undated_azure_data_zone_base_model_at_its_dated_rate(
    _local_model_cost_map: None, region: str, alias: str, dated: str
) -> None:
    """LIT-9812: a deployment with base_model azure/eu/o3 (undated, like the global azure/o3) must bill the EU
    Data Zone rate of its latest dated row, not $0 and not the global rate"""
    dated_info: Final = litellm.model_cost[f"azure/{region}/{dated}"]
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(model=dated, choices=[], usage=usage)

    cost: Final = completion_cost(
        completion_response=response,
        model="azure/my-data-zone-deployment",
        custom_llm_provider="azure",
        base_model=f"azure/{region}/{alias}",
    )

    assert cost == pytest.approx(
        usage.prompt_tokens * dated_info["input_cost_per_token"]
        + usage.completion_tokens * dated_info["output_cost_per_token"]
    )


def test_completion_cost_prices_rule_only_base_model_from_the_response_model(
    _local_model_cost_map: None,
    _price_free_gpt_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIT-9812: a deployment whose base_model is an undated name only a capability rule matches must not
    stop the ladder at $0 when the response names a priced model"""
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "azure/gpt-9.9-2026-01-01": {
                "litellm_provider": "azure",
                "mode": "chat",
                "input_cost_per_token": 0.0000111,
                "output_cost_per_token": 0.0000222,
            }
        },
    )
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(model="gpt-9.9-2026-01-01", choices=[], usage=usage)

    cost: Final = completion_cost(
        completion_response=response,
        model="azure/my-eu-deployment",
        custom_llm_provider="azure",
        base_model="azure/eu/gpt-9.9",
    )

    assert cost == pytest.approx(usage.prompt_tokens * 0.0000111 + usage.completion_tokens * 0.0000222)


def _token_rates_cost(row: Mapping[str, object], usage: Usage) -> float:
    input_rate: Final = row["input_cost_per_token"]
    output_rate: Final = row["output_cost_per_token"]
    assert isinstance(input_rate, float) and isinstance(output_rate, float), row
    return usage.prompt_tokens * input_rate + usage.completion_tokens * output_rate


@pytest.mark.parametrize(
    "requested_model",
    ["accounts/fireworks/models/sol-display-test", "fireworks_ai/accounts/fireworks/models/sol-display-test"],
)
def test_completion_cost_bills_requested_model_when_response_names_an_unmapped_display_name(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, requested_model: str
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fireworks_ai/accounts/fireworks/models/sol-display-test",
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="Sol Display Max", choices=[], usage=usage),
        model=requested_model,
        custom_llm_provider="fireworks_ai",
    )

    assert cost == pytest.approx(
        _token_rates_cost(litellm.model_cost["fireworks_ai/accounts/fireworks/models/sol-display-test"], usage)
    )


def test_completion_cost_bills_requested_model_when_stream_reports_an_unmapped_display_name(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_model: Final = "fireworks_ai/accounts/fireworks/models/sol-display-test"
    monkeypatch.setitem(
        litellm.model_cost,
        requested_model,
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response: Final = ModelResponse(model="accounts/fireworks/models/sol-display-test", choices=[], usage=usage)
    response._hidden_params["provider_response_model"] = "Sol Display Max"

    cost: Final = completion_cost(
        completion_response=response, model=requested_model, custom_llm_provider="fireworks_ai"
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[requested_model], usage))


def test_completion_cost_bills_requested_model_when_response_row_has_no_rates(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/sol-requested-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/sol-served-snapshot-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": None, "output_cost_per_token": None},
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="sol-served-snapshot-test", choices=[], usage=usage),
        model="openai/sol-requested-test",
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost["openai/sol-requested-test"], usage))


def test_completion_cost_bills_priced_response_model_over_priced_requested_model(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/sol-requested-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/sol-requested-test-2099-01-01",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 5e-6, "output_cost_per_token": 11e-6},
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="sol-requested-test-2099-01-01", choices=[], usage=usage),
        model="openai/sol-requested-test",
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost["openai/sol-requested-test-2099-01-01"], usage))


_BEDROCK_PROFILE_GLOBAL_RATES: Final = MappingProxyType(
    {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 5e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 1.25e-6,
    }
)
_BEDROCK_PROFILE_MODEL: Final = "anthropic.bedrock-profile-test-v1:0"
_BEDROCK_PROFILE_RATE_MULTIPLIERS: Final = MappingProxyType(
    {
        _BEDROCK_PROFILE_MODEL: 1.0,
        f"eu.{_BEDROCK_PROFILE_MODEL}": 1.1,
        f"us.{_BEDROCK_PROFILE_MODEL}": 1.2,
        f"jp.{_BEDROCK_PROFILE_MODEL}": 1.3,
        f"global.{_BEDROCK_PROFILE_MODEL}": 0.9,
        "anthropic.bedrock-profile-other-test-v1:0": 3.0,
        "anthropic.bedrock-profile-unpriced-test-v1:0": 1.0,
        "bedrock-profile-router-test": 5.0,
    }
)
_BEDROCK_PROFILE_CACHE_USAGE: Final = MappingProxyType(
    {"cache_creation_input_tokens": 2000, "cache_read_input_tokens": 24000}
)


@pytest.fixture
def _bedrock_profile_rows(_local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, multiplier in _BEDROCK_PROFILE_RATE_MULTIPLIERS.items():
        monkeypatch.setitem(
            litellm.model_cost,
            key,
            {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                **{field: rate * multiplier for field, rate in _BEDROCK_PROFILE_GLOBAL_RATES.items()},
            },
        )
    monkeypatch.setitem(
        litellm.model_cost,
        "eu.anthropic.bedrock-profile-unpriced-test-v1:0",
        {"litellm_provider": "bedrock_converse", "mode": "chat"},
    )


def _bedrock_messages_body(model: str) -> dict[str, object]:
    return {
        "id": "msg_bdrk_profile",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 18, "output_tokens": 4, **_BEDROCK_PROFILE_CACHE_USAGE},
    }


def _bedrock_stream_response(model: str) -> ModelResponse:
    cached: Final = _BEDROCK_PROFILE_CACHE_USAGE["cache_read_input_tokens"]
    written: Final = _BEDROCK_PROFILE_CACHE_USAGE["cache_creation_input_tokens"]
    return ModelResponse(
        model=model,
        choices=[],
        usage=Usage(
            prompt_tokens=18 + cached + written,
            completion_tokens=4,
            total_tokens=22 + cached + written,
            cache_creation_input_tokens=written,
            cache_read_input_tokens=cached,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached),
        ),
    )


def _bedrock_private_route_response(model: str) -> ModelResponse:
    response: Final = _bedrock_stream_response("bedrock-profile-alias")
    response._hidden_params = {"custom_llm_provider": "bedrock", "provider_response_model": model}
    return response


def _bedrock_global_cost(served_shape: Callable[[str], object]) -> float:
    return completion_cost(
        completion_response=served_shape(_BEDROCK_PROFILE_MODEL),
        model=f"bedrock/{_BEDROCK_PROFILE_MODEL}",
        custom_llm_provider="bedrock",
    )


_BEDROCK_SERVED_SHAPES: Final = (
    pytest.param(_bedrock_messages_body, id="non-streaming"),
    pytest.param(_bedrock_stream_response, id="streaming"),
    pytest.param(_bedrock_private_route_response, id="private-provider-response-model"),
)


@pytest.mark.parametrize("served_shape", _BEDROCK_SERVED_SHAPES)
@pytest.mark.parametrize("route", ["bedrock/", "bedrock/invoke/"])
@pytest.mark.parametrize("region", ["eu", "us", "jp"])
def test_completion_cost_bills_bedrock_cross_region_profile_when_bedrock_serves_the_region_stripped_id(
    _bedrock_profile_rows: None, region: str, route: str, served_shape: Callable[[str], object]
) -> None:
    profile: Final = f"{region}.{_BEDROCK_PROFILE_MODEL}"

    cost: Final = completion_cost(
        completion_response=served_shape(_BEDROCK_PROFILE_MODEL),
        model=f"{route}{profile}",
        custom_llm_provider="bedrock",
    )

    assert cost == pytest.approx(_bedrock_global_cost(served_shape) * _BEDROCK_PROFILE_RATE_MULTIPLIERS[profile])


@pytest.mark.parametrize("served_shape", _BEDROCK_SERVED_SHAPES)
@pytest.mark.parametrize(
    ("deployment", "served_model"),
    [
        pytest.param(f"bedrock/eu.{_BEDROCK_PROFILE_MODEL}", f"us.{_BEDROCK_PROFILE_MODEL}", id="other-region"),
        pytest.param(f"bedrock/eu.{_BEDROCK_PROFILE_MODEL}", f"global.{_BEDROCK_PROFILE_MODEL}", id="global-profile"),
        pytest.param(
            f"bedrock/jp.{_BEDROCK_PROFILE_MODEL}", "anthropic.bedrock-profile-other-test-v1:0", id="other-model"
        ),
        pytest.param(
            "bedrock/eu.anthropic.bedrock-profile-unpriced-test-v1:0",
            "anthropic.bedrock-profile-unpriced-test-v1:0",
            id="unpriced-profile",
        ),
    ],
)
def test_completion_cost_keeps_the_served_bedrock_row_unless_it_is_the_region_stripped_profile(
    _bedrock_profile_rows: None, deployment: str, served_model: str, served_shape: Callable[[str], object]
) -> None:
    cost: Final = completion_cost(
        completion_response=served_shape(served_model),
        model=deployment,
        custom_llm_provider="bedrock",
    )

    assert cost == pytest.approx(_bedrock_global_cost(served_shape) * _BEDROCK_PROFILE_RATE_MULTIPLIERS[served_model])


_FIREWORKS_SERVED_MODEL: Final = "accounts/fireworks/models/router-pricing-test"
_FIREWORKS_SERVED_RATES: Final = MappingProxyType({"input_cost_per_token": 3e-7, "output_cost_per_token": 1.2e-6})


def _fireworks_router_cost(monkeypatch: pytest.MonkeyPatch, router: str, router_row: Mapping[str, float]) -> float:
    row_base: Final = {"litellm_provider": "fireworks_ai", "mode": "chat"}
    monkeypatch.setitem(
        litellm.model_cost, f"fireworks_ai/{_FIREWORKS_SERVED_MODEL}", {**row_base, **_FIREWORKS_SERVED_RATES}
    )
    monkeypatch.setitem(litellm.model_cost, f"fireworks_ai/{router}", {**row_base, **router_row})
    response: Final = ModelResponse(
        model=f"fireworks_ai/{_FIREWORKS_SERVED_MODEL}",
        usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
    )
    return completion_cost(completion_response=response, model=f"fireworks_ai/{router}")


def test_completion_cost_bills_the_fireworks_router_row_when_fireworks_serves_the_base_model(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cost: Final = _fireworks_router_cost(
        monkeypatch,
        "accounts/fireworks/routers/router-pricing-test-spot",
        {"input_cost_per_token": 1.5e-7, "output_cost_per_token": 6e-7},
    )

    assert cost == pytest.approx(1000 * 1.5e-7 + 100 * 6e-7)


@pytest.mark.parametrize(
    ("requested", "requested_row"),
    [
        pytest.param("accounts/fireworks/routers/router-pricing-test-unpriced", {}, id="unpriced-router"),
        pytest.param(
            "accounts/fireworks/models/router-pricing-test-alias",
            {"input_cost_per_token": 1.5e-7, "output_cost_per_token": 6e-7},
            id="priced-non-router",
        ),
    ],
)
def test_completion_cost_keeps_the_served_fireworks_row_unless_a_priced_router_was_requested(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, requested: str, requested_row: Mapping[str, float]
) -> None:
    cost: Final = _fireworks_router_cost(monkeypatch, requested, requested_row)

    assert cost == pytest.approx(1000 * 3e-7 + 100 * 1.2e-6)


def test_completion_cost_bills_the_model_that_answered_a_custom_firerouter_name_not_the_last_model_in_it(
    _local_model_cost_map: None,
) -> None:
    answered: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/kimi-k3"]
    last_in_name: Final = litellm.model_cost["fireworks_ai/accounts/fireworks/models/glm-5p3-flash"]
    response: Final = ModelResponse(
        model="accounts/fireworks/models/kimi-k3",
        usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="firerouter/kimi-k3/glm-5p3-flash",
        custom_llm_provider="fireworks_ai",
    )

    assert answered["input_cost_per_token"] != last_in_name["input_cost_per_token"]
    assert cost == pytest.approx(1000 * answered["input_cost_per_token"] + 100 * answered["output_cost_per_token"])


def _served_fireworks_cost(model: str) -> float:
    response: Final = ModelResponse(
        model=f"fireworks_ai/{_FIREWORKS_SERVED_MODEL}",
        usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
    )
    return completion_cost(completion_response=response, model=model)


def test_completion_cost_bills_a_fireworks_short_name_like_the_router_it_resolves_to(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"fireworks_ai/{_FIREWORKS_SERVED_MODEL}",
        {"litellm_provider": "fireworks_ai", "mode": "chat", **_FIREWORKS_SERVED_RATES},
    )
    router_prefix: Final = "accounts/fireworks/routers/"
    router_names: Final = tuple(
        key.removeprefix(f"fireworks_ai/{router_prefix}")
        for key in GetModelCostMap.loaded_model_cost_map()
        if key.startswith(f"fireworks_ai/{router_prefix}")
    )
    short_names: Final = tuple(
        name
        for name in router_names
        if resolve_fireworks_resource_name(f"fireworks_ai/{name}") == f"{router_prefix}{name}"
    )

    assert short_names
    assert {name: _served_fireworks_cost(f"fireworks_ai/{name}") for name in short_names} == {
        name: pytest.approx(_served_fireworks_cost(f"fireworks_ai/{router_prefix}{name}")) for name in short_names
    }


@pytest.mark.parametrize(
    ("base_model", "custom_pricing", "router_model_id", "priced_row"),
    [
        pytest.param(
            "bedrock/anthropic.bedrock-profile-other-test-v1:0",
            None,
            None,
            "anthropic.bedrock-profile-other-test-v1:0",
            id="base-model",
        ),
        pytest.param(None, True, "bedrock-profile-router-test", "bedrock-profile-router-test", id="custom-pricing"),
    ],
)
def test_completion_cost_explicit_pricing_precedes_the_bedrock_cross_region_profile(
    _bedrock_profile_rows: None,
    base_model: str | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
    priced_row: str,
) -> None:
    cost: Final = completion_cost(
        completion_response=_bedrock_messages_body(_BEDROCK_PROFILE_MODEL),
        model=f"bedrock/eu.{_BEDROCK_PROFILE_MODEL}",
        custom_llm_provider="bedrock",
        base_model=base_model,
        custom_pricing=custom_pricing,
        router_model_id=router_model_id,
    )

    assert cost == pytest.approx(
        _bedrock_global_cost(_bedrock_messages_body) * _BEDROCK_PROFILE_RATE_MULTIPLIERS[priced_row]
    )


def test_completion_cost_keeps_the_served_row_for_a_region_dotted_name_outside_bedrock(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/eu.profile-dotted-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/profile-dotted-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 5e-6, "output_cost_per_token": 11e-6},
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="profile-dotted-test", choices=[], usage=usage),
        model="openai/eu.profile-dotted-test",
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost["openai/profile-dotted-test"], usage))


def test_completion_cost_keeps_response_pricing_when_requested_alias_has_no_rates(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    size_bucket: Final = get_base_model_for_pricing("Sol 70B Display")
    monkeypatch.setitem(
        litellm.model_cost,
        size_bucket,
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="Sol 70B Display", choices=[], usage=usage),
        model="sol-team-alias",
        custom_llm_provider="fireworks_ai",
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[size_bucket], usage))


def test_completion_cost_bills_requested_model_priced_only_by_a_rule_when_response_row_has_no_rates(
    _local_model_cost_map: None, _priced_claude_family_generalization: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "anthropic/sol-served-snapshot-test",
        {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": None, "output_cost_per_token": None},
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    cost: Final = completion_cost(
        completion_response=ModelResponse(model="sol-served-snapshot-test", choices=[], usage=usage),
        model="anthropic/claude-sol-9",
        custom_llm_provider="anthropic",
    )

    assert cost == pytest.approx(usage.prompt_tokens * 0.0000321 + usage.completion_tokens * 0.0000765)


def test_completion_cost_bills_requested_model_from_hidden_params_when_no_model_is_passed(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_model: Final = "fireworks_ai/accounts/fireworks/models/sol-display-test"
    monkeypatch.setitem(
        litellm.model_cost,
        requested_model,
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response: Final = ModelResponse(model="Sol Display Max", choices=[], usage=usage)
    response._hidden_params["litellm_model_name"] = requested_model

    cost: Final = completion_cost(completion_response=response)

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[requested_model], usage))


def test_completion_cost_bills_requested_model_regional_row_when_response_names_an_unmapped_display_name(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock/sol-regional-test",
        {"litellm_provider": "bedrock", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock/eu-central-1/sol-regional-test",
        {"litellm_provider": "bedrock", "mode": "chat", "input_cost_per_token": 5e-6, "output_cost_per_token": 11e-6},
    )
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response: Final = ModelResponse(model="Sol Regional Display", choices=[], usage=usage)
    response._hidden_params.update(
        {
            "litellm_model_name": "bedrock/sol-regional-test",
            "region_name": "eu-central-1",
            "custom_llm_provider": "bedrock",
        }
    )

    cost: Final = completion_cost(completion_response=response)

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost["bedrock/eu-central-1/sol-regional-test"], usage))


def test_completion_cost_keeps_served_row_rates_filled_by_a_rule_over_the_requested_alias(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "sol-fill-snapshot-test", {"litellm_provider": "openai", "mode": "chat"})
    monkeypatch.setitem(
        litellm.model_cost,
        "sol-fill-alias-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    filled_rates: Final = {"input_cost_per_token": 5e-6, "output_cost_per_token": 11e-6}
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response: Final = ModelResponse(model="sol-fill-snapshot-test", choices=[], usage=usage)
    response._hidden_params.update(
        {"litellm_model_name": "openai/sol-fill-alias-test", "custom_llm_provider": "openai"}
    )
    previous_rules: Final = list(get_fallback_generalization_rules())
    set_fallback_generalizations(
        [
            {
                "name": "sol-fill-snapshot-rates",
                "pattern": r"^sol-fill-snapshot-test$",
                "fill_missing_for_providers": ["openai"],
                "model_info": filled_rates,
            }
        ]
    )
    try:
        cost: Final = completion_cost(completion_response=response)
    finally:
        set_fallback_generalizations(previous_rules)

    assert cost == pytest.approx(_token_rates_cost(filled_rates, usage))


_SIZE_BUCKET_CASES: Final = (
    pytest.param(
        "fireworks_ai",
        "fireworks_ai/accounts/fireworks/models/sol-bucket-requested-test",
        "Sol Bucket 405B Display",
        "fireworks-ai-above-16b",
        id="fireworks_ai",
    ),
    pytest.param(
        "together_ai",
        "together_ai/sol-bucket-requested-test",
        "meta-llama/Sol-Bucket-8B-Test",
        "together-ai-4.1b-8b",
        id="together_ai",
    ),
)


def _size_bucket_response(served_model: str, requested_model: str, custom_llm_provider: str) -> ModelResponse:
    response: Final = ModelResponse(model=served_model, choices=[], usage=_SIZE_BUCKET_USAGE)
    response._hidden_params.update({"litellm_model_name": requested_model, "custom_llm_provider": custom_llm_provider})
    return response


_SIZE_BUCKET_USAGE: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)


@pytest.mark.parametrize(("custom_llm_provider", "requested_model", "served_model", "bucket"), _SIZE_BUCKET_CASES)
def test_completion_cost_bills_requested_listed_rates_over_a_served_size_bucket(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: str,
    requested_model: str,
    served_model: str,
    bucket: str,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        requested_model,
        {
            "litellm_provider": custom_llm_provider,
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )

    cost: Final = completion_cost(
        completion_response=_size_bucket_response(served_model, requested_model, custom_llm_provider)
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[requested_model], _SIZE_BUCKET_USAGE))
    assert cost != pytest.approx(_token_rates_cost(litellm.model_cost[bucket], _SIZE_BUCKET_USAGE))


@pytest.mark.parametrize(("custom_llm_provider", "requested_model", "served_model", "bucket"), _SIZE_BUCKET_CASES)
def test_completion_cost_keeps_served_size_bucket_rates_when_the_requested_model_is_unpriced(
    _local_model_cost_map: None,
    custom_llm_provider: str,
    requested_model: str,
    served_model: str,
    bucket: str,
) -> None:
    cost: Final = completion_cost(
        completion_response=_size_bucket_response(served_model, requested_model, custom_llm_provider)
    )

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[bucket], _SIZE_BUCKET_USAGE))


def test_completion_cost_bills_a_requested_model_priced_after_an_unpriced_lookup(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_model: Final = "fireworks_ai/accounts/fireworks/models/sol-late-priced-test"
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    def display_name_response() -> ModelResponse:
        response: Final = ModelResponse(model="Sol Late Display", choices=[], usage=usage)
        response._hidden_params.update({"litellm_model_name": requested_model, "custom_llm_provider": "fireworks_ai"})
        return response

    completion_cost(completion_response=display_name_response())
    monkeypatch.setitem(
        litellm.model_cost,
        requested_model,
        {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 7e-6,
        },
    )
    publish(litellm.model_cost)

    cost: Final = completion_cost(completion_response=display_name_response())

    assert cost == pytest.approx(_token_rates_cost(litellm.model_cost[requested_model], usage))


def test_completion_cost_orders_candidates_without_extra_huggingface_config_requests(
    _local_model_cost_map: None,
) -> None:
    model: Final = "lazy-candidate-regression-org/lazy-candidate-model"
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(
        model=model,
        choices=[],
        usage=usage,
    )

    with respx.mock(assert_all_called=False) as huggingface:
        huggingface.get(host="huggingface.co").mock(
            return_value=httpx.Response(200, json={"max_position_embeddings": 4096})
        )
        cost: Final = completion_cost(
            completion_response=response,
            model=f"huggingface/{model}",
            custom_llm_provider="huggingface",
        )

        assert len(huggingface.calls) == 1
    assert cost == 0.0


def test_completion_cost_skips_huggingface_config_request_with_custom_pricing(
    _local_model_cost_map: None,
) -> None:
    model: Final = "unmapped-cost-regression-org/unmapped-model"
    usage: Final = Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26)
    response: Final = ModelResponse(
        model=model,
        choices=[],
        usage=usage,
    )

    with respx.mock(assert_all_called=False) as huggingface:
        huggingface.get(host="huggingface.co").mock(
            return_value=httpx.Response(200, json={"max_position_embeddings": 4096})
        )
        cost: Final = completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="huggingface",
            custom_pricing=True,
            custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
        )

        assert len(huggingface.calls) == 0
    assert cost == pytest.approx(usage.prompt_tokens * 0.001 + usage.completion_tokens * 0.002)


def test_completion_cost_returns_zero_for_capability_only_generalization(
    _local_model_cost_map: None,
    _claude_family_generalization: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "bedrock/invoke/anthropic.claude-haiku-9-9-20991231-v1:0"
    monkeypatch.setattr(litellm, "model_cost", {})
    response: Final = ModelResponse(
        model="anthropic.claude-haiku-9-9-20991231-v1:0",
        choices=[],
        usage=Usage(prompt_tokens=17, completion_tokens=9, total_tokens=26),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
    )

    assert cost == 0.0


@pytest.mark.parametrize("custom_llm_provider", ["openai", "hosted_vllm"])
def test_completion_cost_prices_base_model_under_its_own_provider(
    custom_llm_provider: str, _local_model_cost_map: None
) -> None:
    response: Final = ModelResponse(
        model="my-deploy",
        choices=[],
        usage=Usage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=f"{custom_llm_provider}/my-deploy",
        custom_llm_provider=custom_llm_provider,
        base_model="claude-sonnet-4-5",
    )

    info: Final = litellm.get_model_info("claude-sonnet-4-5", custom_llm_provider="anthropic")
    assert cost == pytest.approx(1000 * info["input_cost_per_token"] + 1000 * info["output_cost_per_token"])


def test_completion_cost_strips_dated_azure_snapshot_model(_local_model_cost_map: None) -> None:
    dated_response = ModelResponse(
        model="gpt-5.6-luna-2099-01-01",
        choices=[Choices(index=0, message=Message(role="assistant", content="hi"), finish_reason="stop")],
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    dated_response._hidden_params = {"custom_llm_provider": "azure"}

    undated_response = ModelResponse(
        model="gpt-5.6-luna",
        choices=[Choices(index=0, message=Message(role="assistant", content="hi"), finish_reason="stop")],
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    undated_response._hidden_params = {"custom_llm_provider": "azure"}

    dated_cost = litellm.completion_cost(completion_response=dated_response)
    undated_cost = litellm.completion_cost(completion_response=undated_response)

    assert dated_cost == undated_cost
    assert dated_cost > 0


def test_cost_calculator_with_response_cost_in_additional_headers():
    class MockResponse(BaseModel):
        _hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": 1000}}

    result = response_cost_calculator(
        response_object=MockResponse(),
        model="",
        custom_llm_provider=None,
        call_type="",
        optional_params={},
        cache_hit=None,
        base_model=None,
    )

    assert result == 1000


@pytest.mark.parametrize(
    (
        "custom_pricing_overrides_provider_returned_cost",
        "input_cost_per_token",
        "output_cost_per_token",
        "expected_cost",
    ),
    (
        (True, 0.0, 0.0, 0.0),
        (True, 0.001, 0.002, 10 * 0.001 + 253 * 0.002),
        (False, 0.0, 0.0, 0.000413),
        (False, 0.001, 0.002, 0.000413),
    ),
)
def test_deployment_custom_pricing_beats_the_upstream_response_cost_header_only_when_set_to(
    monkeypatch: pytest.MonkeyPatch,
    custom_pricing_overrides_provider_returned_cost: bool,
    input_cost_per_token: float,
    output_cost_per_token: float,
    expected_cost: float,
) -> None:
    monkeypatch.setattr(
        litellm, "custom_pricing_overrides_provider_returned_cost", custom_pricing_overrides_provider_returned_cost
    )
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-custom-priced-chat": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": input_cost_per_token,
                "output_cost_per_token": output_cost_per_token,
            }
        }
    )
    response: Final = ModelResponse(
        model="cc-custom-priced-chat",
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(prompt_tokens=10, completion_tokens=253, total_tokens=263),
    )
    response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": 0.000413}}

    cost: Final = response_cost_calculator(
        response_object=response,
        model="cc-custom-priced-chat",
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
        custom_pricing=True,
        router_model_id="deployment-id",
    )

    assert cost == pytest.approx(expected_cost)


def _header_cost_chat_response(additional_headers: dict[str, str]) -> ModelResponse:
    response: Final = ModelResponse(
        model="cc-header-cost-chat",
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )
    response._hidden_params = {"additional_headers": additional_headers}
    return response


_ENTRY_POINTS: Final = ("completion_cost", "response_cost_calculator")


def _price_chat_response(entry_point: str, response: ModelResponse, **overrides: object) -> float:
    if entry_point == "completion_cost":
        return completion_cost(
            completion_response=response,
            model="cc-header-cost-chat",
            custom_llm_provider="openai",
            call_type="completion",
            **overrides,
        )
    return response_cost_calculator(
        response_object=response,
        model="cc-header-cost-chat",
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
        **overrides,
    )


def _cost_with_upstream_headers(
    monkeypatch: pytest.MonkeyPatch,
    additional_headers: dict[str, str],
    entry_point: str = "response_cost_calculator",
    **overrides: object,
) -> float:
    _register_header_cost_chat(monkeypatch)
    return _price_chat_response(entry_point, _header_cost_chat_response(additional_headers), **overrides)


def _register_header_cost_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-header-cost-chat": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
    )


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
@pytest.mark.parametrize("header_cost", ("-5", "not-a-number", "nan", "inf"))
def test_prices_from_the_map_when_upstream_cost_header_is_not_billable(
    monkeypatch: pytest.MonkeyPatch,
    header_cost: str,
    entry_point: str,
) -> None:
    price_map_cost: Final = _cost_with_upstream_headers(monkeypatch, {}, entry_point)

    cost: Final = _cost_with_upstream_headers(
        monkeypatch, {"llm_provider-x-litellm-response-cost": header_cost}, entry_point
    )

    assert price_map_cost > 0
    assert cost == pytest.approx(price_map_cost)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
@pytest.mark.parametrize(("header_cost", "expected_cost"), (("0", 0.0), ("0.25", 0.25)))
def test_bills_a_finite_non_negative_upstream_cost_header(
    monkeypatch: pytest.MonkeyPatch,
    header_cost: str,
    expected_cost: float,
    entry_point: str,
) -> None:
    cost: Final = _cost_with_upstream_headers(
        monkeypatch, {"llm_provider-x-litellm-response-cost": header_cost}, entry_point
    )

    assert cost == expected_cost


_PER_TOKEN_CALLER_PRICES: Final = MappingProxyType(
    {"custom_cost_per_token": CostPerToken(input_cost_per_token=0.003, output_cost_per_token=0.003)}
)
_MODEL_INFO_CALLER_PRICES: Final = MappingProxyType(
    {"requested_model_info_override": ModelInfo(input_cost_per_token=0.003, output_cost_per_token=0.003)}
)


@pytest.mark.parametrize(
    ("entry_point", "caller_prices"),
    (
        ("completion_cost", _PER_TOKEN_CALLER_PRICES),
        ("response_cost_calculator", _PER_TOKEN_CALLER_PRICES),
        ("completion_cost", MappingProxyType({"custom_cost_per_second": 0.003, "total_time": 30.0})),
        ("completion_cost", _MODEL_INFO_CALLER_PRICES),
        ("response_cost_calculator", _MODEL_INFO_CALLER_PRICES),
    ),
)
def test_prices_the_caller_passes_win_over_the_upstream_cost_header(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
    caller_prices: Mapping[str, object],
) -> None:
    without_header: Final = _cost_with_upstream_headers(monkeypatch, {}, entry_point, **caller_prices)

    cost: Final = _cost_with_upstream_headers(
        monkeypatch, {"llm_provider-x-litellm-response-cost": "0.25"}, entry_point, **caller_prices
    )

    assert 0 < without_header != 0.25
    assert cost == pytest.approx(without_header)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_upstream_cost_header_still_wins_when_a_base_model_is_set(
    monkeypatch: pytest.MonkeyPatch, entry_point: str
) -> None:
    cost: Final = _cost_with_upstream_headers(
        monkeypatch, {"llm_provider-x-litellm-response-cost": "0.25"}, entry_point, base_model="cc-header-cost-chat"
    )

    assert cost == 0.25


_REPORTED_COST: Final = 0.25


def _deployment_logging_obj(bill_provider_reported_cost: bool) -> Logging:
    logging_obj: Final = Logging(
        model="cc-header-cost-chat",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="bill-provider-reported-cost",
        function_id="bill-provider-reported-cost",
    )
    logging_obj.update_environment_variables(
        litellm_params={"bill_provider_reported_cost": True} if bill_provider_reported_cost else {},
        optional_params={},
    )
    return logging_obj


def _chat_response_reporting(channel: Literal["usage", "header", "none"]) -> ModelResponse:
    response: Final = ModelResponse(
        model="cc-header-cost-chat",
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            cost=_REPORTED_COST if channel == "usage" else None,
        ),
    )
    response._hidden_params = {
        "additional_headers": (
            {"llm_provider-x-litellm-response-cost": str(_REPORTED_COST)} if channel == "header" else {}
        )
    }
    return response


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
@pytest.mark.parametrize(
    "deployment_prices",
    (
        MappingProxyType({"custom_pricing": True, **_PER_TOKEN_CALLER_PRICES}),
        MappingProxyType({"custom_pricing": True, **_MODEL_INFO_CALLER_PRICES}),
        MappingProxyType({"custom_pricing": True}),
    ),
    ids=("per-token", "model-info", "custom-pricing"),
)
@pytest.mark.parametrize("channel", ("usage", "header"))
@pytest.mark.parametrize("bill_provider_reported_cost", (True, False), ids=("opted-in", "not-opted-in"))
def test_only_an_opted_in_deployment_bills_the_reported_cost_over_its_own_prices(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
    deployment_prices: Mapping[str, object],
    channel: Literal["usage", "header"],
    bill_provider_reported_cost: bool,
) -> None:
    _register_header_cost_chat(monkeypatch)
    unreported: Final = _price_chat_response(
        entry_point,
        _chat_response_reporting("none"),
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
        **deployment_prices,
    )

    cost: Final = _price_chat_response(
        entry_point,
        _chat_response_reporting(channel),
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
        **deployment_prices,
    )

    assert 0 < unreported != _REPORTED_COST
    assert cost == pytest.approx(_REPORTED_COST if bill_provider_reported_cost else unreported)


@pytest.mark.parametrize("bill_provider_reported_cost", (True, False), ids=("opted-in", "not-opted-in"))
def test_a_usage_block_total_is_billed_over_a_base_model_with_the_setting_on_or_off(
    monkeypatch: pytest.MonkeyPatch, bill_provider_reported_cost: bool
) -> None:
    _register_header_cost_chat(monkeypatch)
    monkeypatch.setitem(
        litellm.model_cost,
        "cc-base-model-chat",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.003, "output_cost_per_token": 0.003},
    )

    cost: Final = completion_cost(
        completion_response=_chat_response_reporting("usage"),
        model="cc-header-cost-chat",
        custom_llm_provider="openai",
        base_model="cc-base-model-chat",
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
    )

    assert cost == pytest.approx(_REPORTED_COST)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
@pytest.mark.parametrize("channel", ("usage", "header"))
@pytest.mark.parametrize("bill_provider_reported_cost", (True, False), ids=("opted-in", "not-opted-in"))
def test_only_an_opted_in_deployment_with_a_custom_price_and_a_base_model_bills_the_reported_cost(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
    channel: Literal["usage", "header"],
    bill_provider_reported_cost: bool,
) -> None:
    _register_header_cost_chat(monkeypatch)
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", True)

    cost: Final = _price_chat_response(
        entry_point,
        _chat_response_reporting(channel),
        base_model="cc-header-cost-chat",
        custom_pricing=True,
        router_model_id="deployment-id",
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
    )

    assert cost == pytest.approx(_REPORTED_COST if bill_provider_reported_cost else 10 * 0.001 + 20 * 0.002)


@pytest.mark.parametrize("bill_provider_reported_cost", (True, False), ids=("opted-in", "not-opted-in"))
def test_an_opted_in_custom_priced_anthropic_call_bills_the_reported_usage_cost_over_the_rust_price(
    bill_provider_reported_cost: bool,
) -> None:
    def priced(usage_cost: float | None) -> float:
        return completion_cost(
            completion_response=ModelResponse(
                model="claude-haiku-5-5",
                choices=[Choices(message=Message(content="ok"))],
                usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500, cost=usage_cost),
            ),
            model="claude-haiku-5-5",
            custom_llm_provider="anthropic",
            custom_pricing=True,
            litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
        )

    unreported: Final = priced(None)

    assert 0 < unreported != _REPORTED_COST
    assert priced(_REPORTED_COST) == pytest.approx(_REPORTED_COST if bill_provider_reported_cost else unreported)


def test_an_opted_in_perplexity_call_reporting_a_negative_cost_is_billed_at_its_token_prices() -> None:
    def priced(usage_cost: float | None) -> float:
        return completion_cost(
            completion_response=ModelResponse(
                model="sonar",
                choices=[Choices(message=Message(content="ok"))],
                usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30, cost=usage_cost),
            ),
            model="perplexity/sonar",
            custom_llm_provider="perplexity",
            litellm_logging_obj=_deployment_logging_obj(True),
        )

    unreported: Final = priced(None)

    assert unreported > 0
    assert priced(-_REPORTED_COST) == pytest.approx(unreported)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
@pytest.mark.parametrize(
    ("custom_pricing_overrides_provider_returned_cost", "deployment_pricing", "expected_cost"),
    (
        (False, {}, 0.25),
        (True, {}, 0.25),
        (False, {"custom_pricing": True, "router_model_id": "deployment-id"}, 0.25),
        (True, {"custom_pricing": True, "router_model_id": "deployment-id"}, 10 * 0.001 + 20 * 0.002),
    ),
)
def test_usage_block_cost_wins_over_a_base_model_like_the_upstream_cost_header_does(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
    custom_pricing_overrides_provider_returned_cost: bool,
    deployment_pricing: Mapping[str, object],
    expected_cost: float,
) -> None:
    monkeypatch.setattr(
        litellm, "custom_pricing_overrides_provider_returned_cost", custom_pricing_overrides_provider_returned_cost
    )
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-header-cost-chat": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
    )
    response: Final = ModelResponse(
        model="cc-header-cost-chat",
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30, cost=0.25),
    )

    cost: Final = _price_chat_response(entry_point, response, base_model="cc-header-cost-chat", **deployment_pricing)

    assert cost == pytest.approx(expected_cost)


@pytest.mark.parametrize("custom_pricing_overrides_provider_returned_cost", [True, False])
def test_an_image_deployment_custom_price_beats_the_upstream_cost_header_with_or_without_the_setting(
    monkeypatch: pytest.MonkeyPatch, custom_pricing_overrides_provider_returned_cost: bool
) -> None:
    monkeypatch.setattr(
        litellm, "custom_pricing_overrides_provider_returned_cost", custom_pricing_overrides_provider_returned_cost
    )
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-image-deployment-id": {
                "litellm_provider": "openai",
                "mode": "image_generation",
                "input_cost_per_image": 0.07,
            }
        }
    )
    response: Final = ImageResponse(created=1, data=[ImageObject(url="https://example.com/image.png")])
    response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": "0.25"}}

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model="cc-image-deployment-id",
        custom_llm_provider="openai",
        call_type="image_generation",
        custom_pricing=True,
        router_model_id="cc-image-deployment-id",
        optional_params={"n": 1},
    )

    assert cost == pytest.approx(0.07)


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_a_cache_hit_costs_nothing_even_with_an_upstream_cost_header(
    monkeypatch: pytest.MonkeyPatch, entry_point: str
) -> None:
    cost: Final = _cost_with_upstream_headers(
        monkeypatch, {"llm_provider-x-litellm-response-cost": "0.25"}, entry_point, cache_hit=True
    )

    assert cost == 0.0


def test_completion_cost_bills_a_stated_decisions_cost_when_the_provider_reports_no_usage() -> None:
    response: Final = DecisionsResponse(model="cost-test-decider", answers={})
    response.set_hidden_params({"additional_headers": {"llm_provider-x-litellm-response-cost": 0.125}})

    assert litellm.completion_cost(completion_response=response, model="cost-test-decider") == 0.125


def test_response_cost_calculator_keeps_optional_params_out_of_hidden_params():
    class MockResponse(BaseModel):
        pass

    response = MockResponse()
    response._hidden_params = {"custom_llm_provider": "openai"}
    optional_params = {
        "dimensions": 256,
        "extra_headers": {"x-goog-api-key": "goog-secret"},
        "aws_session_token": "session-secret",
    }

    response_cost_calculator(
        response_object=response,
        model="text-embedding-3-small",
        custom_llm_provider="openai",
        call_type="embedding",
        optional_params=optional_params,
    )

    assert response._hidden_params == {"custom_llm_provider": "openai"}
    assert optional_params["extra_headers"] == {"x-goog-api-key": "goog-secret"}
    assert optional_params["aws_session_token"] == "session-secret"


def test_embedding_success_logging_and_spend_log_carry_no_forwarded_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.legacy_spend_log_rows import (
        _get_proxy_server_request_for_spend_logs_payload,
    )

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    shared_metadata: dict[str, object] = {"user_api_key_alias": "alias"}
    proxy_server_request: Final = {"body": {"model": "emb", "input": "hi", "metadata": shared_metadata}}
    shared_optional_params: dict[str, object] = {"encoding_format": "float"}
    logging_obj = Logging(
        model="text-embedding-3-small",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="aembedding",
        start_time=datetime.datetime.now(),
        litellm_call_id="embedding-hidden-params",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="text-embedding-3-small",
        litellm_params={"metadata": shared_metadata, "proxy_server_request": proxy_server_request},
        optional_params=shared_optional_params,
        custom_llm_provider="openai",
    )
    shared_optional_params["extra_headers"] = {"x-goog-api-key": "goog-secret"}
    response = EmbeddingResponse(model="text-embedding-3-small", data=[], usage=Usage(prompt_tokens=3, total_tokens=3))
    response._hidden_params = {"custom_llm_provider": "openai"}

    logging_obj._process_hidden_params_and_response_cost(
        response,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
    )

    litellm_params = logging_obj.model_call_details["litellm_params"]
    stored_request: Final = _get_proxy_server_request_for_spend_logs_payload(
        metadata=shared_metadata,
        litellm_params=litellm_params,
        kwargs=logging_obj.model_call_details,
    )
    hidden_params = litellm_params["metadata"]["hidden_params"]
    assert isinstance(hidden_params, dict)
    assert "optional_params" not in hidden_params
    assert '"hidden_params"' in stored_request
    assert "goog-secret" not in stored_request
    assert "goog-secret" not in str(logging_obj.model_call_details["standard_logging_object"])
    assert logging_obj.model_call_details["response_cost"] is not None
    assert logging_obj.optional_params["extra_headers"] == {"x-goog-api-key": "goog-secret"}


def test_realtime_stream_combines_text_and_audio_token_details():
    """Realtime response.done usage with input_token_details / output_token_details."""
    from litellm.cost.realtime.calculator import RealtimeAPITokenUsageProcessor

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "gpt-4o-realtime-preview"}},
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    "input_token_details": {"text_tokens": 8, "audio_tokens": 2},
                    "output_token_details": {"text_tokens": 12, "audio_tokens": 8},
                }
            },
        },
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 15,
                    "total_tokens": 20,
                    "input_token_details": {"text_tokens": 3, "audio_tokens": 2},
                    "output_token_details": {"text_tokens": 5, "audio_tokens": 10},
                }
            },
        },
    ]

    combined = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
        results=results,
    )

    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.text_tokens == 11
    assert combined.prompt_tokens_details.audio_tokens == 4

    assert combined.completion_tokens_details is not None
    assert combined.completion_tokens_details.text_tokens == 17
    assert combined.completion_tokens_details.audio_tokens == 18


def test_realtime_logging_object_allows_null_transcript_in_conversation_item_added():
    results: OpenAIRealtimeStreamList = [
        {
            "type": "conversation.item.added",
            "event_id": "event_added",
            "item": {
                "id": "item_123",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [{"type": "audio", "transcript": None}],
            },
        },
        {
            "type": "response.done",
            "event_id": "event_done",
            "response": {
                "id": "resp_123",
                "object": "realtime.response",
                "status": "completed",
                "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            },
        },
    ]

    usage = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(results=results)
    logging_result = RealtimeAPITokenUsageProcessor.create_logging_realtime_object(
        usage=usage,
        results=results,
    )
    assert logging_result.usage.total_tokens == 18
    assert logging_result.results[0]["item"]["content"][0]["transcript"] is None
    assert logging_result.results[0]["item"]["content"][0]["transcript"] is None


def test_realtime_logging_object_does_not_validate_unknown_event_types():
    """
    A realtime session emits events outside the OpenAIRealtimeEvents union (e.g.
    rate_limits.updated, response.function_call_arguments.delta). Building the
    logging object must not revalidate every event against the union; doing so
    produces thousands of Pydantic ValidationErrors per session, blocks the event
    loop, and the raised error discards the session's usage. The events must
    survive verbatim, the combined usage must be preserved, and serialization
    must stay clean.
    """
    import warnings

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "event_id": "ev0", "session": {"id": "s"}},
    ]
    for i in range(50):
        results += [
            {
                "type": "rate_limits.updated",
                "event_id": f"rl{i}",
                "rate_limits": [{"name": "requests", "limit": 1000, "remaining": 900}],
            },
            {
                "type": "response.function_call_arguments.delta",
                "event_id": f"fc{i}",
                "delta": "{}",
            },
            {
                "type": "response.done",
                "event_id": f"rd{i}",
                "response": {
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 6,
                        "total_tokens": 10,
                    }
                },
            },
        ]

    usage = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(results=results)
    # On unfixed code this raises pydantic ValidationError instead of returning.
    logging_result = RealtimeAPITokenUsageProcessor.create_logging_realtime_object(
        usage=usage,
        results=results,
    )

    assert logging_result.usage.total_tokens == 500
    assert len(logging_result.results) == len(results)
    unknown_types = {
        r["type"]
        for r in logging_result.results
        if r["type"] in ("rate_limits.updated", "response.function_call_arguments.delta")
    }
    assert unknown_types == {
        "rate_limits.updated",
        "response.function_call_arguments.delta",
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dumped = logging_result.model_dump()
    assert len(dumped["results"]) == len(results)


def test_realtime_transcription_honors_deployment_pricing_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment's pricing override must reach transcription events too.

    Transcription is billed separately from response usage inside the same realtime
    session, so a deployment registered at zero rates has to zero both. Resolving
    transcription against the public ASR model instead billed a zero-rated
    deployment for every .completed event.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    deployment_id = "deployment-hash-zero-rated-asr"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "realtime",
                "input_cost_per_second": 0.0,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "input_cost_per_audio_token": 0.0,
            }
        }
    )

    results: OpenAIRealtimeStreamList = [
        {
            "type": "session.created",
            "session": {
                "type": "transcription",
                "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}},
            },
        },
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "usage": {"type": "duration", "seconds": 120.0},
        },
    ]

    public_rate_cost = 120.0 * litellm.model_cost["gpt-realtime-whisper"]["input_cost_per_second"]
    assert public_rate_cost > 0, "the public ASR rate must be non-zero for this test to mean anything"

    without_override = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-realtime-whisper",
    )
    assert abs(without_override - public_rate_cost) < 1e-9

    with_override = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-realtime-whisper",
        custom_pricing_model=deployment_id,
    )
    assert with_override == 0.0, "the zero-rated deployment must not be billed for transcription"


def test_realtime_transcription_partial_override_keeps_unset_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """An override must not blank the rates it does not set.

    A deployment that prices tokens but omits input_cost_per_second would otherwise
    bill duration-based transcription at nothing, because the cost helpers read
    `.get(key) or 0.0`. Only the fields the operator actually set may win.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    deployment_id = "deployment-hash-tokens-only"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "realtime",
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
        }
    )

    results: OpenAIRealtimeStreamList = [
        {
            "type": "session.created",
            "session": {
                "type": "transcription",
                "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}},
            },
        },
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "usage": {"type": "duration", "seconds": 120.0},
        },
    ]

    cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-realtime-whisper",
        custom_pricing_model=deployment_id,
    )

    expected = 120.0 * litellm.model_cost["gpt-realtime-whisper"]["input_cost_per_second"]
    assert expected > 0, "the public ASR per-second rate must be non-zero for this test to mean anything"
    assert cost == pytest.approx(expected, rel=1e-9), (
        "duration must keep the ASR per-second rate the override left unset"
    )


@pytest.mark.parametrize(
    "label,override,expected_audio_rate,expected_per_second",
    [
        ("tokens only", {"input_cost_per_token": 0.0}, 0.0, 0.017 / 60),
        ("audio zeroed", {"input_cost_per_audio_token": 0.0}, 0.0, 0.017 / 60),
        ("per second only", {"input_cost_per_second": 0.001}, 6e-06, 0.001),
        ("empty override", {}, 6e-06, 0.017 / 60),
        ("no override", None, 6e-06, 0.017 / 60),
    ],
)
def test_transcription_rate_precedence(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    override: dict[str, float] | None,
    expected_audio_rate: float,
    expected_per_second: float,
) -> None:
    """Rates resolve within one entry before moving to the next, and zero is a real value.

    An override that prices only tokens must apply its own token rate to audio rather
    than reaching past itself for the public audio rate, a deliberate zero must win
    instead of being treated as unset, and a rate the override never mentions must keep
    the base entry's value.
    """
    from litellm.cost.realtime.calculator import handle_realtime_transcription_cost_calculation

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    base_model = "asr-precedence-base"
    deployment_id = "asr-precedence-deployment"
    litellm.register_model(
        model_cost={
            base_model: {
                "litellm_provider": "openai",
                "mode": "audio_transcription",
                "input_cost_per_audio_token": 6e-06,
                "input_cost_per_token": 2.5e-06,
                "input_cost_per_second": 0.017 / 60,
            }
        }
    )
    if override is not None:
        litellm.register_model(
            model_cost={deployment_id: {"litellm_provider": "openai", "mode": "audio_transcription", **override}}
        )

    def cost_for(usage: dict[str, object]) -> float:
        return handle_realtime_transcription_cost_calculation(
            results=[
                {"type": "transcription_session.created", "session": {"model": base_model}},
                {"type": "conversation.item.input_audio_transcription.completed", "usage": usage},
            ],
            custom_llm_provider="openai",
            litellm_model_name=base_model,
            custom_pricing_model=deployment_id if override is not None else None,
        )

    audio_cost = cost_for({"type": "tokens", "input_token_details": {"audio_tokens": 100}})
    assert audio_cost == pytest.approx(100 * expected_audio_rate, rel=1e-9), f"{label}: audio rate"

    per_second_cost = cost_for({"type": "duration", "seconds": 120.0})
    assert per_second_cost == pytest.approx(120.0 * expected_per_second, rel=1e-9), (
        f"{label}: an override must never blank a rate it does not set"
    )


def test_realtime_transcription_per_second_override_keeps_public_token_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-second override must not zero the token rates ``get_model_info`` synthesizes.

    ``get_model_info`` defaults input_cost_per_token and output_cost_per_token to 0 for entries
    that omit them, so a deployment priced only per second looked like it had declared token
    rates of 0. Token-shaped transcription then billed nothing instead of falling through to the
    public ASR rates, while the per-second rate the operator did set stayed in force.
    """
    from litellm.cost.realtime.calculator import handle_realtime_transcription_cost_calculation

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    asr_model = "gpt-4o-transcribe"
    per_second_rate = 0.001
    deployment_id = "deployment-hash-per-second-only"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "litellm_provider": "openai",
                "mode": "audio_transcription",
                "input_cost_per_second": per_second_rate,
            }
        }
    )

    public = litellm.model_cost[asr_model]
    session_event = {"type": "transcription_session.created", "session": {"model": asr_model}}

    def cost_for(usage: dict[str, object]) -> float:
        return handle_realtime_transcription_cost_calculation(
            results=[session_event, {"type": "conversation.item.input_audio_transcription.completed", "usage": usage}],
            custom_llm_provider="openai",
            litellm_model_name=asr_model,
            custom_pricing_model=deployment_id,
        )

    token_cost = cost_for(
        {
            "type": "tokens",
            "input_token_details": {"audio_tokens": 400, "text_tokens": 12},
            "output_tokens": 30,
        }
    )
    expected_token_cost = (
        400 * public["input_cost_per_audio_token"]
        + 12 * public["input_cost_per_token"]
        + 30 * public["output_cost_per_token"]
    )
    assert expected_token_cost > 0, "the public ASR token rates must be non-zero for this test to mean anything"
    assert token_cost == pytest.approx(expected_token_cost, rel=1e-9), (
        "an override that prices only seconds must leave the public token rates in place"
    )

    assert cost_for({"type": "duration", "seconds": 120.0}) == pytest.approx(120.0 * per_second_rate, rel=1e-9)


def test_realtime_transcription_text_tokens_are_priced_on_top_of_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.cost.realtime.calculator import handle_realtime_transcription_cost_calculation

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    def cost_for(usage: dict[str, object]) -> float:
        return handle_realtime_transcription_cost_calculation(
            results=[
                {"type": "session.created", "session": {"model": "stt-rt-v6"}},
                {"type": "conversation.item.input_audio_transcription.completed", "usage": usage},
            ],
            custom_llm_provider="soniox",
            litellm_model_name="stt-rt-v6",
        )

    row = litellm.model_cost["soniox/stt-rt-v6"]
    audio_only = cost_for({"type": "duration", "seconds": 4.0})
    with_context = cost_for({"type": "duration", "seconds": 4.0, "input_text_tokens": 2_000})

    assert audio_only == pytest.approx(4.0 * row["input_cost_per_second"])
    assert with_context - audio_only == pytest.approx(2_000 * row["input_cost_per_token"])
    assert with_context > 10 * audio_only


def test_realtime_transcription_no_completed_events_is_zero(monkeypatch):
    """A realtime stream without transcription completed events adds no extra cost."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    from litellm.cost.realtime.calculator import handle_realtime_transcription_cost_calculation

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "gpt-realtime-whisper"}},
        {"type": "response.done", "response": {"usage": {}}},
    ]
    assert (
        handle_realtime_transcription_cost_calculation(
            results=results,
            custom_llm_provider="openai",
            litellm_model_name="gpt-realtime-whisper",
        )
        == 0.0
    )


def test_transcription_usage_cost_returns_zero_for_unknown_type():
    """An unrecognized usage type yields 0 (safe fallback, no exception)."""
    from litellm.cost.transcription.pricing import transcription_usage_cost as _transcription_usage_cost

    assert _transcription_usage_cost({"type": "future_billing_type"}, {}) == 0.0
    assert _transcription_usage_cost({}, {}) == 0.0


@pytest.mark.parametrize("malformed_seconds", [-1.0, float("nan"), float("inf"), 10**1000, True])
def test_transcription_ignores_invalid_provider_duration(malformed_seconds: float | int | bool) -> None:
    from litellm.cost.shared.response_usage import get_transcription_usage_duration as _get_transcription_usage_duration

    response: Final = SimpleNamespace(usage={"type": "duration", "seconds": malformed_seconds})

    assert _get_transcription_usage_duration(response) is None


def test_realtime_transcription_prices_each_clip_at_the_transcription_model_set_when_it_ran(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    from litellm.cost.realtime.calculator import handle_realtime_transcription_cost_calculation

    realtime_model = "gpt-realtime-2.1-mini"
    first_asr, second_asr = "gpt-4o-transcribe", "gpt-transcribe"
    first_rate = litellm.model_cost[first_asr]["input_cost_per_second"]
    second_rate = litellm.model_cost[second_asr]["input_cost_per_second"]
    assert first_rate != second_rate and first_rate > 0 and second_rate > 0

    def session_frame(frame_type: str, asr_model: str | None) -> dict[str, object]:
        transcription = None if asr_model is None else {"model": asr_model}
        return {
            "type": frame_type,
            "session": {"model": realtime_model, "audio": {"input": {"transcription": transcription}}},
        }

    clip = {
        "type": "conversation.item.input_audio_transcription.completed",
        "usage": {"type": "duration", "seconds": 5},
    }
    results: OpenAIRealtimeStreamList = [
        session_frame("session.created", None),
        session_frame("session.updated", first_asr),
        clip,
        session_frame("session.updated", second_asr),
        clip,
    ]

    cost = handle_realtime_transcription_cost_calculation(
        results=results, custom_llm_provider="openai", litellm_model_name=realtime_model
    )

    assert cost == pytest.approx(5 * first_rate + 5 * second_rate, rel=1e-9)


def test_get_transcription_model_falls_back_to_session_model(monkeypatch):
    """session.model is used when transcription-specific model fields are absent."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    from litellm.cost.realtime.calculator import _get_transcription_model_name_from_results

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "gpt-realtime-whisper"}},
    ]
    assert _get_transcription_model_name_from_results(results) == "gpt-realtime-whisper"

    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "prod/claude-3-5-sonnet-20240620",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5-20250929",
                    "api_key": "test_api_key",
                },
                "model_info": {
                    "id": "my-unique-model-id",
                    "input_cost_per_token": 0.000006,
                    "output_cost_per_token": 0.00003,
                    "cache_creation_input_token_cost": 0.0000075,
                    "cache_read_input_token_cost": 0.0000006,
                },
            },
            {
                "model_name": "claude-3-5-sonnet-20240620",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5-20250929",
                    "api_key": "test_api_key",
                },
                "model_info": {
                    "input_cost_per_token": 100,
                    "output_cost_per_token": 200,
                },
            },
        ]
    )

    result = router.completion(
        model="claude-3-5-sonnet-20240620",
        messages=[{"role": "user", "content": "Hello, world!"}],
        mock_response=True,
    )

    result_2 = router.completion(
        model="prod/claude-3-5-sonnet-20240620",
        messages=[{"role": "user", "content": "Hello, world!"}],
        mock_response=True,
    )

    assert result._hidden_params["response_cost"] > result_2._hidden_params["response_cost"]

    model_info = router.get_deployment_model_info(
        model_id="my-unique-model-id", model_name="anthropic/claude-sonnet-4-5-20250929"
    )
    assert model_info is not None
    assert model_info["input_cost_per_token"] == 0.000006
    assert model_info["output_cost_per_token"] == 0.00003
    assert model_info["cache_creation_input_token_cost"] == 0.0000075
    assert model_info["cache_read_input_token_cost"] == 0.0000006


def test_custom_pricing_cost_calc_uses_router_model_id_from_litellm_metadata():
    """When custom pricing is in litellm_metadata.model_info,
    use_custom_pricing_for_model should return True and
    _select_model_name_for_cost_calc should use router_model_id.

    This tests the full chain that was broken for /messages and /responses
    endpoints. Regression test for #23185.
    """
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    custom_model_id = "claude-sonnet-4-custom-pricing-test"
    custom_pricing_info = {
        "input_cost_per_token": 0.0003,
        "output_cost_per_token": 0.0015,
        "max_tokens": 8192,
        "litellm_provider": "anthropic",
    }
    litellm.register_model(model_cost={custom_model_id: custom_pricing_info})

    litellm_params = {
        "litellm_metadata": {
            "model_info": {
                "id": custom_model_id,
                "input_cost_per_token": 0.0003,
                "output_cost_per_token": 0.0015,
            },
        },
    }

    custom_pricing = use_custom_pricing_for_model(litellm_params)
    assert custom_pricing is True

    # _select_model_name_for_cost_calc appends provider prefix to the
    # selected router_model_id, so the result is "anthropic/<model_id>"
    selected_model = select_model_name_for_cost_calc(
        model="anthropic/claude-sonnet-4-20250514",
        completion_response=None,
        custom_pricing=custom_pricing,
        custom_llm_provider="anthropic",
        router_model_id=custom_model_id,
    )
    assert selected_model is not None
    assert custom_model_id in selected_model

    # Without custom_pricing, the router_model_id is NOT selected
    selected_model_no_custom = select_model_name_for_cost_calc(
        model="anthropic/claude-sonnet-4-20250514",
        completion_response=None,
        custom_pricing=False,
        custom_llm_provider="anthropic",
        router_model_id=custom_model_id,
    )
    assert custom_model_id not in (selected_model_no_custom or "")


def test_per_request_custom_pricing_with_router():
    """When custom pricing is passed as per-request kwargs (not in model_list),
    _select_model_name_for_cost_calc should fall back to the model name
    (where register_model stored the pricing) instead of the router_model_id
    (which has no pricing data).

    Regression test for the bug where response._hidden_params["response_cost"]
    returned 0.0 for per-request custom pricing via Router.
    """
    from litellm import Router
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    router = Router(
        model_list=[
            {
                "model_name": "openai/gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "test_api_key",
                },
            },
        ]
    )

    # Get the deployment's model_id (hash) that the router registered
    deployment = router.model_list[0]
    router_model_id = deployment["model_info"]["id"]

    # The router registered this hash in model_cost but without custom pricing
    assert router_model_id in litellm.model_cost
    entry = litellm.model_cost[router_model_id]
    # No custom pricing was set in model_list, so these should be None
    assert entry.get("input_cost_per_token") is None

    # Now simulate what completion() does: register custom pricing under the model name
    litellm.register_model(
        {
            "openai/gpt-3.5-turbo": {
                "input_cost_per_token": 2.0,
                "output_cost_per_token": 2.0,
                "litellm_provider": "openai",
            }
        }
    )

    # _select_model_name_for_cost_calc should pick the model name (which has pricing),
    # NOT the router_model_id (which has no pricing)
    selected = select_model_name_for_cost_calc(
        model="openai/gpt-3.5-turbo",
        completion_response=None,
        custom_pricing=True,
        custom_llm_provider="openai",
        router_model_id=router_model_id,
    )
    assert selected is not None
    assert router_model_id not in selected
    assert "gpt-3.5-turbo" in selected


def test_tiered_pricing_only_deployment_selects_router_model_id():
    """A deployment priced solely via ``tiered_pricing`` (no flat
    input/output cost) must resolve cost against its ``router_model_id``
    entry, which holds the tiered table, instead of the shared backend alias
    that has custom pricing fields stripped. Regression for tier-only models
    (e.g. dashscope/qwen3.7-plus) being billed as free.
    """
    from litellm import Router
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    router = Router(
        model_list=[
            {
                "model_name": "qwen-tier-only",
                "litellm_params": {
                    "model": "dashscope/qwen-tier-only-test",
                    "api_key": "sk-fake",
                },
                "model_info": {
                    "tiered_pricing": [
                        {
                            "input_cost_per_token": 4e-07,
                            "output_cost_per_token": 1.6e-06,
                            "range": [0, 256000],
                        },
                    ],
                },
            },
        ]
    )
    router_model_id = router.model_list[0]["model_info"]["id"]

    entry = litellm.model_cost[router_model_id]
    assert entry.get("input_cost_per_token") is None
    assert entry.get("tiered_pricing") is not None
    # The stripped shared alias must not carry tiered pricing.
    assert litellm.model_cost["dashscope/qwen-tier-only-test"].get("tiered_pricing") is None

    selected = select_model_name_for_cost_calc(
        model="dashscope/qwen-tier-only-test",
        completion_response=None,
        custom_pricing=True,
        custom_llm_provider="dashscope",
        router_model_id=router_model_id,
    )
    assert selected is not None
    assert router_model_id in selected


def test_text_message_pricing_only_deployment_selects_router_model_id():
    """A deployment priced solely via ``input_cost_per_text_message`` (an xAI realtime
    deployment with no per-second rate) counts as priced, so cost resolves against its
    ``router_model_id`` entry instead of falling back to the stripped backend alias."""
    from litellm import Router
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    router = Router(
        model_list=[
            {
                "model_name": "xai-text-only",
                "litellm_params": {
                    "model": "xai/grok-voice-text-only-test",
                    "api_key": "sk-fake",
                },
                "model_info": {
                    "input_cost_per_text_message": 0.004,
                },
            },
        ]
    )
    router_model_id = router.model_list[0]["model_info"]["id"]

    entry = litellm.model_cost[router_model_id]
    assert entry.get("input_cost_per_token") is None
    assert entry.get("input_cost_per_text_message") == 0.004
    assert litellm.model_cost["xai/grok-voice-text-only-test"].get("input_cost_per_text_message") is None

    selected = select_model_name_for_cost_calc(
        model="xai/grok-voice-text-only-test",
        completion_response=None,
        custom_pricing=True,
        custom_llm_provider="xai",
        router_model_id=router_model_id,
    )
    assert selected is not None
    assert router_model_id in selected


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_completion_cost_image_generation_reads_deployment_model_info_price_from_logging_metadata(
    _local_model_cost_map: None, metadata_key: str
) -> None:
    cost = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/img.png")]),
        model="fal_ai/fal-ai/unlisted-image-model",
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={metadata_key: {"model_info": {"output_cost_per_image": 0.08}}}
        ),
    )

    assert cost == pytest.approx(0.08)


def test_completion_cost_image_generation_registered_deployment_price_keeps_map_token_rates(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment_id: Final = "gemini-image-deployment-priced-per-image"
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_id,
        {"mode": "image_generation", "litellm_provider": "gemini", "output_cost_per_image": 0.1},
    )
    map_model: Final = "gemini/gemini-3.1-flash-image"
    row: Final = litellm.model_cost[map_model]
    usage: Final = ImageUsage(
        input_tokens=10,
        input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=10),
        output_tokens=1290,
        total_tokens=1300,
    )

    cost = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/img.png")], usage=usage),
        model=map_model,
        custom_llm_provider="gemini",
        call_type="image_generation",
        custom_pricing=True,
        router_model_id=deployment_id,
        litellm_logging_obj=SimpleNamespace(litellm_params={"metadata": {"model_info": {"id": deployment_id}}}),
    )

    expected: Final = (
        usage.input_tokens * row["input_cost_per_token"] + usage.output_tokens * row["output_cost_per_image_token"]
    )
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "provider", "call_type", "token_priced"),
    [
        ("gpt-image-2.6-sunburst", "openai", "aimage_generation", True),
        ("gpt-image-2.6-sunburst", "openai", "aimage_edit", True),
        ("gemini-3.1-flash-lite-image", "vertex_ai", "aimage_generation", True),
        ("gemini-3.1-flash-lite-image", "gemini", "aimage_edit", True),
        ("dall-e-3", "azure", "aimage_generation", False),
    ],
)
def test_image_cost_records_the_input_and_output_costs(
    model: str, provider: str, call_type: Literal["aimage_generation", "aimage_edit"], token_priced: bool
) -> None:
    usage: Final = (
        ImageUsage(
            input_tokens=12,
            input_tokens_details=ImageUsageInputTokensDetails(text_tokens=12, image_tokens=0),
            output_tokens=345,
            total_tokens=357,
        )
        if token_priced
        else None
    )
    response: Final = ImageResponse(created=1000, data=[ImageObject(b64_json="aW1hZ2U=")], usage=usage)
    logger: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="image-cost-test",
        function_id="image-cost-test",
    )
    if token_priced:
        prices: Final = model_cost[model if provider == "openai" else f"{provider}/{model}"]
        expected_input, expected_output = (
            12 * prices["input_cost_per_token"],
            345 * prices["output_cost_per_image_token"],
        )
    else:
        flat_prices: Final = model_cost[f"{provider}/standard/1024-x-1024/{model}"]
        expected_input, expected_output = 0.0, 1024 * 1024 * flat_prices["input_cost_per_pixel"]

    cost: Final = completion_cost(
        model=model,
        custom_llm_provider=provider,
        completion_response=response,
        call_type=call_type,
        litellm_logging_obj=logger,
    )

    assert cost == pytest.approx(expected_input + expected_output)
    breakdown: Final = logger.cost_breakdown
    assert breakdown is not None
    assert breakdown.get("total_cost") == cost
    assert breakdown.get("input_cost") == pytest.approx(expected_input)
    assert breakdown.get("output_cost") == pytest.approx(expected_output)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_per_token_prices_bill_usage_whatever_the_model_is_named(
    _local_model_cost_map: None, provider: str
) -> None:
    input_cost_per_token: Final = 5e-6
    output_cost_per_token: Final = 3e-5
    usage: Final = ImageUsage(
        input_tokens=11,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=11, image_tokens=0),
        output_tokens=186,
        total_tokens=197,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": input_cost_per_token,
                        "output_cost_per_token": output_cost_per_token,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(11 * input_cost_per_token + 186 * output_cost_per_token)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_token_and_pixel_prices_bills_pixels_when_usage_is_all_zero(
    _local_model_cost_map: None, provider: str
) -> None:
    input_cost_per_pixel: Final = 2e-8
    zero_usage: Final = ImageUsage(
        input_tokens=0,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=0, image_tokens=0),
        output_tokens=0,
        total_tokens=0,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=zero_usage),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        size="1024x1024",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": 5e-6,
                        "output_cost_per_token": 3e-5,
                        "input_cost_per_pixel": input_cost_per_pixel,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(1024 * 1024 * input_cost_per_pixel)


def test_token_priced_azure_dall_e_3_deployment_with_all_zero_usage_bills_its_cost_map_image_price(
    _local_model_cost_map: None,
) -> None:
    zero_usage: Final = ImageUsage(
        input_tokens=0,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=0, image_tokens=0),
        output_tokens=0,
        total_tokens=0,
    )

    def dall_e_3_cost(deployment_model_info: dict[str, float]) -> float:
        return completion_cost(
            completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=zero_usage),
            model="azure/dall-e-3",
            custom_llm_provider="azure",
            call_type="image_generation",
            size="1024x1024",
            custom_pricing=True,
            litellm_logging_obj=SimpleNamespace(litellm_params={"metadata": {"model_info": deployment_model_info}}),
        )

    cost_map_price: Final = dall_e_3_cost({})

    assert cost_map_price > 0
    assert dall_e_3_cost({"input_cost_per_token": 5e-6, "output_cost_per_token": 3e-5}) == pytest.approx(cost_map_price)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_token_and_per_image_prices_bills_per_image_when_only_total_tokens_is_set(
    _local_model_cost_map: None, provider: str
) -> None:
    output_cost_per_image: Final = 0.04
    usage_with_only_a_total: Final = ImageUsage(
        input_tokens=0,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=0, image_tokens=0),
        output_tokens=0,
        total_tokens=197,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage_with_only_a_total),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": 5e-6,
                        "output_cost_per_token": 3e-5,
                        "output_cost_per_image": output_cost_per_image,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(output_cost_per_image)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_an_input_token_rate_bills_per_image_when_usage_has_only_output_tokens(
    _local_model_cost_map: None, provider: str
) -> None:
    output_cost_per_image: Final = 0.04
    usage_with_only_output_tokens: Final = ImageUsage(
        input_tokens=0,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=0, image_tokens=0),
        output_tokens=186,
        total_tokens=186,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage_with_only_output_tokens),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": 5e-6,
                        "output_cost_per_image": output_cost_per_image,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(output_cost_per_image)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_zero_token_rates_bills_its_per_image_price(
    _local_model_cost_map: None, provider: str
) -> None:
    output_cost_per_image: Final = 0.04
    usage: Final = ImageUsage(
        input_tokens=11,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=11, image_tokens=0),
        output_tokens=186,
        total_tokens=197,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": 0.0,
                        "output_cost_per_image": output_cost_per_image,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(output_cost_per_image)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_per_token_prices_bill_chat_shaped_usage(_local_model_cost_map: None, provider: str) -> None:
    input_cost_per_token: Final = 5e-6
    output_cost_per_token: Final = 3e-5
    response: Final = ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")])
    response.usage = Usage(prompt_tokens=11, completion_tokens=186, total_tokens=197)

    cost: Final = completion_cost(
        completion_response=response,
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_token": input_cost_per_token,
                        "output_cost_per_token": output_cost_per_token,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(11 * input_cost_per_token + 186 * output_cost_per_token)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_only_an_image_input_rate_bills_per_image_when_input_is_all_text(
    _local_model_cost_map: None, provider: str
) -> None:
    output_cost_per_image: Final = 0.04
    text_only_usage: Final = ImageUsage(
        input_tokens=11,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=11, image_tokens=0),
        output_tokens=0,
        total_tokens=11,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=text_only_usage),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {
                        "input_cost_per_image_token": 1e-5,
                        "output_cost_per_image": output_cost_per_image,
                    }
                }
            }
        ),
    )

    assert cost == pytest.approx(output_cost_per_image)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_priced_from_usage_reports_its_input_and_output_token_costs(provider: str) -> None:
    input_cost_per_token: Final = 5e-6
    output_cost_per_token: Final = 3e-5
    usage: Final = ImageUsage(
        input_tokens=11,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=11, image_tokens=0),
        output_tokens=186,
        total_tokens=197,
    )
    reported: Final[list[tuple[float, float]]] = []  # mutable-ok: collects what the calculator reports

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="vendor-image-model",
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage),
        custom_llm_provider=provider,
        model_info={"input_cost_per_token": input_cost_per_token, "output_cost_per_token": output_cost_per_token},
        report_token_cost=lambda input_cost, output_cost, _breakdown: reported.append((input_cost, output_cost)),
    )

    assert reported == [(pytest.approx(11 * input_cost_per_token), pytest.approx(186 * output_cost_per_token))], (
        reported
    )
    assert cost == pytest.approx(11 * input_cost_per_token + 186 * output_cost_per_token)


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_image_deployment_with_an_input_token_rate_and_a_per_image_price_bills_per_image(
    _local_model_cost_map: None, provider: str
) -> None:
    output_cost_per_image: Final = 0.04
    usage: Final = ImageUsage(
        input_tokens=11,
        input_tokens_details=ImageUsageInputTokensDetails(text_tokens=11, image_tokens=0),
        output_tokens=186,
        total_tokens=197,
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(b64_json="aGVsbG8=")], usage=usage),
        model=f"{provider}/vendor-image-model",
        custom_llm_provider=provider,
        call_type="image_generation",
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(
            litellm_params={
                "metadata": {
                    "model_info": {"input_cost_per_token": 5e-6, "output_cost_per_image": output_cost_per_image}
                }
            }
        ),
    )

    assert cost == pytest.approx(output_cost_per_image)


def test_completion_cost_image_generation_ignores_deployment_model_info_without_custom_pricing(
    _local_model_cost_map: None,
) -> None:
    cost = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/img.png")]),
        model="fal_ai/openai/gpt-image-2",
        call_type="image_generation",
        custom_pricing=False,
        optional_params={"quality": "high", "image_size": {"width": 1024, "height": 1024}},
        litellm_logging_obj=SimpleNamespace(
            litellm_params={"litellm_metadata": {"model_info": {"output_cost_per_image": 0.5}}}
        ),
    )

    assert cost == pytest.approx(0.211)


async def test_router_image_generation_bills_litellm_params_output_cost_per_image() -> None:
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "img",
                "litellm_params": {
                    "model": "fal_ai/fal-ai/unlisted-image-model",
                    "api_key": "sk-fake",
                    "output_cost_per_image": 0.08,
                },
            }
        ]
    )

    response = await router.aimage_generation(model="img", prompt="x", mock_response="https://example.com/img.png")

    assert response._hidden_params["response_cost"] == pytest.approx(0.08)


def test_tiered_pricing_only_deployment_completion_cost_is_nonzero():
    """End-to-end: a tier-only deployment must produce the tiered cost, not
    $0. Mirrors the reported dashscope/qwen3.7-plus trace (12 prompt + 377
    completion tokens).
    """
    from litellm import Router
    from litellm.types.utils import Choices, Message

    router = Router(
        model_list=[
            {
                "model_name": "qwen-3.7-plus",
                "litellm_params": {
                    "model": "dashscope/qwen3.7-plus",
                    "api_key": "sk-fake",
                },
                "model_info": {
                    "tiered_pricing": [
                        {
                            "input_cost_per_token": 4e-07,
                            "output_cost_per_token": 1.6e-06,
                            "range": [0, 256000],
                        },
                        {
                            "input_cost_per_token": 1.2e-06,
                            "output_cost_per_token": 4.8e-06,
                            "range": [256000, 1000000],
                        },
                    ],
                },
            },
        ]
    )
    router_model_id = router.model_list[0]["model_info"]["id"]

    response = ModelResponse(
        model="dashscope/qwen3.7-plus",
        choices=[Choices(index=0, message=Message(role="assistant", content="hi"))],
        usage=Usage(prompt_tokens=12, completion_tokens=377, total_tokens=389),
    )
    response._hidden_params = {"custom_llm_provider": "dashscope", "model_id": router_model_id}

    cost = completion_cost(
        completion_response=response,
        model="dashscope/qwen3.7-plus",
        custom_llm_provider="dashscope",
        custom_pricing=True,
        router_model_id=router_model_id,
    )

    expected = 12 * 4e-07 + 377 * 1.6e-06
    assert cost == pytest.approx(expected)
    assert cost > 0


def test_per_query_priced_rerank_deployment_completion_cost_is_nonzero():
    """A rerank deployment priced only via ``input_cost_per_query`` must resolve
    cost against its ``router_model_id`` entry: the shared backend alias has
    custom pricing stripped, so pricing it there bills every search unit as $0.
    """
    from litellm import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "semantic-ranker-custom-test",
                "litellm_params": {
                    "model": "vertex_ai/semantic-ranker-custom-test",
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                },
                "model_info": {"input_cost_per_query": 0.001},
            },
        ]
    )
    router_model_id: Final = router.model_list[0]["model_info"]["id"]
    assert litellm.model_cost.get("vertex_ai/semantic-ranker-custom-test", {}).get("input_cost_per_query") is None

    response: Final = RerankResponse(
        id="vertex_ai_rerank_test",
        results=[{"index": 3, "relevance_score": 0.48}],
        meta={"billed_units": {"search_units": 3}},
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="vertex_ai/semantic-ranker-custom-test",
        custom_llm_provider="vertex_ai",
        call_type="arerank",
        custom_pricing=True,
        router_model_id=router_model_id,
    )

    assert cost == pytest.approx(3 * 0.001)


def _priced_deployment_id(model: str, prices: Mapping[str, float], declared_provider: str | None) -> str:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {
                    "model": model,
                    "api_base": "https://example.invalid",
                    "api_key": "<API_KEY>",
                    **prices,
                },
                "model_info": {} if declared_provider is None else {"litellm_provider": declared_provider},
            },
        ]
    )
    return router.registry().all()[0]["model_info"]["id"]


def _cross_provider_priced_deployment_id(
    model: str, declared_provider: str, input_cost_per_token: float, output_cost_per_token: float
) -> str:
    return _priced_deployment_id(
        model,
        {"input_cost_per_token": input_cost_per_token, "output_cost_per_token": output_cost_per_token},
        declared_provider,
    )


def _transcription_lasting(seconds: float | None, response_ms: float = 2000) -> TranscriptionResponse:
    transcription: Final = TranscriptionResponse(text="hello")
    setattr(transcription, "duration", seconds)
    setattr(transcription, "_response_ms", response_ms)
    return transcription


@pytest.mark.parametrize("declared_provider", (None, "groq"))
@pytest.mark.parametrize(
    ("model", "prices", "call_type", "response", "prompt", "expected_cost"),
    (
        pytest.param(
            "openai/whisper-1",
            {"input_cost_per_second": 0.0007},
            "transcription",
            lambda: _transcription_lasting(5),
            "",
            5 * 0.0007,
            id="transcription-per-second",
        ),
        pytest.param(
            "openai/whisper-1",
            {"input_cost_per_second": 0.0007},
            "transcription",
            lambda: _transcription_lasting(None, response_ms=4000),
            "",
            0.0,
            id="transcription-without-audio-duration",
        ),
        pytest.param(
            "openai/tts-1",
            {"input_cost_per_character": 7e-5},
            "speech",
            lambda: HttpxBinaryResponseContent(httpx.Response(200, content=b"audio")),
            "a" * 600,
            600 * 7e-5,
            id="speech-per-character",
        ),
        pytest.param(
            "cohere/rerank-v4.0-pro",
            {"input_cost_per_query": 0.0125},
            "rerank",
            lambda: RerankResponse(id="rerank", results=[], meta={"billed_units": {"search_units": 2}}),
            "",
            2 * 0.0125,
            id="rerank-per-query",
        ),
        pytest.param(
            "cohere/rerank-v5.0-pro",
            {"input_cost_per_token": 3e-6},
            "rerank",
            lambda: RerankResponse(id="rerank", results=[], meta={"billed_units": {"input_tokens": 42}}),
            "",
            42 * 3e-6,
            id="rerank-per-token-cohere",
        ),
        pytest.param(
            "azure_ai/cohere-rerank-v5-pro",
            {"input_cost_per_token": 3e-6},
            "rerank",
            lambda: RerankResponse(id="rerank", results=[], meta={"billed_units": {"input_tokens": 42}}),
            "",
            42 * 3e-6,
            id="rerank-per-token-azure-ai",
        ),
        pytest.param(
            "cohere/rerank-v4.0-pro",
            {"input_cost_per_query": 0.0125, "input_cost_per_token": 3e-6},
            "rerank",
            lambda: RerankResponse(
                id="rerank", results=[], meta={"billed_units": {"search_units": 2, "input_tokens": 42}}
            ),
            "",
            2 * 0.0125,
            id="rerank-per-query-wins-over-per-token",
        ),
        pytest.param(
            "mistral/mistral-ocr-latest",
            {"ocr_cost_per_page": 0.01, "input_cost_per_token": 1e-6},
            "ocr",
            lambda: _ocr_response("mistral-ocr-latest", pages_processed=4),
            "",
            4 * 0.01,
            id="ocr-page-and-token-prices",
        ),
    ),
)
def test_non_chat_deployment_prices_apply_whatever_provider_it_declares(
    declared_provider: str | None,
    model: str,
    prices: Mapping[str, float],
    call_type: Literal["transcription", "speech", "rerank", "ocr"],
    response: Callable[[], object],
    prompt: str,
    expected_cost: float,
) -> None:
    deployment_id: Final = _priced_deployment_id(model, prices, declared_provider)
    call_provider, _, bare_model = model.partition("/")

    cost: Final = completion_cost(
        completion_response=response(),
        model=bare_model,
        custom_llm_provider=call_provider,
        call_type=call_type,
        prompt=prompt,
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    ("call_provider", "declared_provider", "input_cost_per_token", "output_cost_per_token"),
    (
        ("anthropic", "deepseek", 2.1e-6, 8.4e-6),
        ("anthropic", "bigmodel", 2.1e-6, 8.4e-6),
        ("anthropic", "deepseek", 0.0, 0.0),
        ("openai", "huggingface", 2.1e-6, 8.4e-6),
        ("openai", "lemonade", 2.1e-6, 8.4e-6),
        ("openai", "scaledown", 2.1e-6, 8.4e-6),
    ),
)
def test_deployment_prices_apply_when_its_declared_provider_differs_from_the_call(
    call_provider: str, declared_provider: str, input_cost_per_token: float, output_cost_per_token: float
) -> None:
    deployment_id: Final = _cross_provider_priced_deployment_id(
        f"{call_provider}/deepseek-v4-flash", declared_provider, input_cost_per_token, output_cost_per_token
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)),
        model="deepseek-v4-flash",
        custom_llm_provider=call_provider,
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(1000 * input_cost_per_token + 200 * output_cost_per_token)


_MODEL_USED_AS_ID: Final = "model-used-as-id"
_CATALOG_ROW: Final = MappingProxyType({"mode": "chat", "input_cost_per_token": 5e-6, "output_cost_per_token": 7e-6})
_VERTEX_CATALOG_ROW: Final = MappingProxyType(
    {**_CATALOG_ROW, "litellm_provider": "vertex_ai", "regional_endpoint_uplift_multiplier": 1.1}
)


def _register_deployment_with_its_model_name_as_id(
    call_provider: str, catalog: Mapping[str, Mapping[str, object]], model_info: Mapping[str, object]
) -> None:
    litellm.register_model({key: dict(row) for key, row in catalog.items()}, persist_across_reloads=False)
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {
                    "model": f"{call_provider}/{_MODEL_USED_AS_ID}",
                    "api_base": "https://example.invalid",
                    "api_key": "<API_KEY>",
                    "input_cost_per_token": 2e-3,
                    "output_cost_per_token": 3e-3,
                },
                "model_info": {"id": _MODEL_USED_AS_ID, **model_info},
            }
        ]
    )


def _cost_of_model_used_as_id(call_provider: str, call_type: str, custom_pricing: bool) -> float:
    return completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)),
        model=_MODEL_USED_AS_ID,
        custom_llm_provider=call_provider,
        call_type=call_type,
        custom_pricing=custom_pricing,
        router_model_id=_MODEL_USED_AS_ID,
        vertex_location="us-east5",
    )


@pytest.mark.parametrize("call_type", ("completion", "adecisions"))
@pytest.mark.parametrize(
    ("call_provider", "catalog", "model_info"),
    (
        pytest.param(
            "vertex_ai",
            {f"vertex_ai/{_MODEL_USED_AS_ID}": _VERTEX_CATALOG_ROW},
            {"regional_endpoint_uplift_multiplier": 1.0},
            id="regional-uplift-in-model-info",
        ),
        pytest.param(
            "mistral",
            {f"mistral/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "mistral"}},
            {},
            id="provider-row-only",
        ),
        pytest.param(
            "deepseek",
            {
                f"deepseek/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "deepseek"},
                _MODEL_USED_AS_ID: {**_CATALOG_ROW, "litellm_provider": "deepseek"},
            },
            {},
            id="provider-row-and-bare-row",
        ),
        pytest.param(
            "anthropic",
            {
                f"anthropic/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "anthropic"},
                f"deepseek/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "deepseek"},
            },
            {"litellm_provider": "deepseek"},
            id="declares-another-provider-that-lists-the-model",
        ),
    ),
)
def test_deployment_prices_apply_when_its_id_is_the_name_of_a_catalog_model(
    call_provider: str,
    catalog: Mapping[str, Mapping[str, object]],
    model_info: Mapping[str, object],
    call_type: str,
) -> None:
    _register_deployment_with_its_model_name_as_id(call_provider, catalog, model_info)

    cost: Final = _cost_of_model_used_as_id(call_provider, call_type, custom_pricing=True)

    assert cost == pytest.approx(1000 * 2e-3 + 200 * 3e-3)


def test_a_call_without_custom_pricing_keeps_the_catalog_prices_when_a_deployment_id_is_its_model_name() -> None:
    _register_deployment_with_its_model_name_as_id(
        "vertex_ai",
        {f"vertex_ai/{_MODEL_USED_AS_ID}": _VERTEX_CATALOG_ROW},
        {"regional_endpoint_uplift_multiplier": 1.0},
    )

    cost: Final = _cost_of_model_used_as_id("vertex_ai", "completion", custom_pricing=False)

    assert cost == pytest.approx((1000 * 5e-6 + 200 * 7e-6) * 1.1)


_SEARCH_FEE: Final = MappingProxyType(
    {"search_context_size_low": 0.5, "search_context_size_medium": 0.5, "search_context_size_high": 0.5}
)
_TWO_SEARCHES: Final = PromptTokensDetailsWrapper(web_search_requests=2)


@pytest.mark.parametrize(
    ("call_provider", "call_type", "model_info", "usage", "expected"),
    (
        pytest.param(
            "perplexity",
            "completion",
            {"citation_cost_per_token": 4e-3, "search_context_cost_per_query": dict(_SEARCH_FEE)},
            Usage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                prompt_tokens_details=_TWO_SEARCHES,
                citation_tokens=25,
            ),
            1000 * 2e-3 + 200 * 3e-3 + 25 * 4e-3 + 2 * 0.5,
            id="perplexity-citation-and-search-fees",
        ),
        pytest.param(
            "xai",
            "completion",
            {"output_cost_per_reasoning_token": 9e-3},
            Usage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1250,
                completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=50),
            ),
            1000 * 2e-3 + 250 * 3e-3,
            id="xai-bills-reasoning-as-output",
        ),
        pytest.param(
            "dashscope",
            "completion",
            {
                "tiered_pricing": [
                    {"range": [0, 500], "input_cost_per_token": 1e-3, "output_cost_per_token": 1e-3},
                    {"range": [500, 1000000], "input_cost_per_token": 4e-3, "output_cost_per_token": 6e-3},
                ]
            },
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            1000 * 4e-3 + 200 * 6e-3,
            id="dashscope-bills-every-token-at-one-tier",
        ),
        pytest.param(
            "vertex_ai",
            "completion",
            {"input_cost_per_token_above_128k_tokens": 9e-3, "output_cost_per_token_above_128k_tokens": 9e-3},
            Usage(prompt_tokens=150000, completion_tokens=200, total_tokens=150200),
            150000 * 9e-3 + 200 * 3e-3,
            id="vertex-above-128k-tokens",
        ),
        pytest.param(
            "vertex_ai",
            "adecisions",
            {"input_cost_per_token_decisions": 5e-3},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            1000 * 5e-3 + 200 * 3e-3,
            id="decisions-rates",
        ),
        pytest.param(
            "parallel_ai",
            "adecisions",
            {"input_cost_per_query_decisions": 0.7},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            0.7,
            id="decisions-per-query",
        ),
        pytest.param(
            "vertex_ai",
            "completion",
            {"input_cost_per_token_priority": 4e-3, "regional_endpoint_uplift_multiplier": 1.5},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            (1000 * 4e-3 + 200 * 3e-3) * 1.5,
            id="vertex-priority-tier-and-regional-uplift",
        ),
        pytest.param(
            "xai",
            "completion",
            {},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, cost=0.077),
            0.077,
            id="xai-returned-total-wins",
        ),
        pytest.param(
            "perplexity",
            "completion",
            {},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, cost=0.077),
            0.077,
            id="perplexity-returned-total-wins",
        ),
    ),
)
def test_provider_pricing_rules_apply_to_a_deployment_whose_id_is_its_model_name(
    call_provider: str, call_type: str, model_info: Mapping[str, object], usage: Usage, expected: float
) -> None:
    _register_deployment_with_its_model_name_as_id(
        call_provider,
        {f"{call_provider}/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": call_provider}},
        model_info,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=usage),
        model=_MODEL_USED_AS_ID,
        custom_llm_provider=call_provider,
        call_type=call_type,
        custom_pricing=True,
        router_model_id=_MODEL_USED_AS_ID,
        service_tier="priority",
        vertex_location="us-east5",
    )

    assert cost == pytest.approx(expected)


def test_vertex_deployment_priced_per_character_bills_its_characters_when_its_id_is_its_model_name() -> None:
    model: Final = _MODEL_USED_AS_ID
    litellm.register_model({f"vertex_ai/{model}": dict(_VERTEX_CATALOG_ROW)}, persist_across_reloads=False)
    litellm.register_model(
        {model: {"mode": "chat", "input_cost_per_character": 1e-2, "output_cost_per_character": 2e-2}},
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(
            choices=[Choices(message=Message(content="ready"))],
            usage=Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
        ),
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        custom_llm_provider="vertex_ai",
        custom_pricing=True,
        router_model_id=model,
    )

    assert cost == pytest.approx(5 * 1e-2 + 5 * 2e-2)


def test_rerank_deployment_bills_its_query_price_when_its_id_is_its_model_name() -> None:
    litellm.register_model(
        {
            f"cohere/{_MODEL_USED_AS_ID}": {
                "mode": "rerank",
                "litellm_provider": "cohere",
                "input_cost_per_query": 0.002,
            },
            _MODEL_USED_AS_ID: {"mode": "rerank", "input_cost_per_query": 0.0125},
        },
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=RerankResponse(id="rerank", results=[], meta={"billed_units": {"search_units": 2}}),
        model=_MODEL_USED_AS_ID,
        call_type="rerank",
        custom_llm_provider="cohere",
        custom_pricing=True,
        router_model_id=_MODEL_USED_AS_ID,
    )

    assert cost == pytest.approx(2 * 0.0125)


@pytest.mark.parametrize("call_type", ("transcription", "atranscription"))
@pytest.mark.parametrize(
    ("call_provider", "model", "token_prices", "usage", "audio_seconds", "expected"),
    (
        pytest.param("groq", "whisper-large-v3", {}, {}, 2.0, 2 * 3e-3, id="groq-clip-under-its-catalog-minimum"),
        pytest.param("zoom_ai", _MODEL_USED_AS_ID, {}, {}, 60.0, 60 * 3e-3 + 60 * 4e-4, id="zoom-add-on"),
        pytest.param(
            "deepgram",
            _MODEL_USED_AS_ID,
            {"input_cost_per_token": 2e-3},
            {},
            20.0,
            20 * 3e-3,
            id="seconds-and-token-prices-without-token-counts",
        ),
        pytest.param(
            "deepgram",
            _MODEL_USED_AS_ID,
            {"input_cost_per_token": 2e-3},
            {"usage": {"type": "tokens", "input_tokens": 100, "output_tokens": 0, "total_tokens": 100}},
            20.0,
            100 * 2e-3,
            id="seconds-and-token-prices-with-token-counts",
        ),
    ),
)
def test_transcription_deployment_keeps_provider_charges_when_its_id_is_its_model_name(
    call_provider: str,
    model: str,
    token_prices: Mapping[str, float],
    usage: Mapping[str, object],
    audio_seconds: float,
    expected: float,
    call_type: str,
) -> None:
    add_on: Final = "zoom_ai/add-on/example"
    litellm.register_model(
        {
            key: {"mode": "audio_transcription", "litellm_provider": provider, "input_cost_per_second": rate, **extra}
            for key, provider, rate, extra in (
                (f"{call_provider}/{model}", call_provider, 1e-5, {}),
                (model, call_provider, 3e-3, token_prices),
                (add_on, "zoom_ai", 4e-4, {}),
            )
        },
        persist_across_reloads=False,
    )
    response: Final = TranscriptionResponse(text="ready", **usage)
    response._hidden_params = {
        "audio_transcription_duration": audio_seconds,
        **({"transcription_addon_pricing_models": (add_on,)} if call_provider == "zoom_ai" else {}),
    }

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        call_type=call_type,
        custom_llm_provider=call_provider,
        custom_pricing=True,
        router_model_id=model,
    )

    assert cost == pytest.approx(expected)


def test_chat_deployment_priced_per_second_bills_response_time_when_its_id_is_its_model_name() -> None:
    litellm.register_model(
        {
            f"mistral/{_MODEL_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "mistral"},
            _MODEL_USED_AS_ID: {"mode": "chat", "litellm_provider": "mistral", "input_cost_per_second": 3e-3},
        },
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12)),
        model=_MODEL_USED_AS_ID,
        total_time=2000.0,
        custom_llm_provider="mistral",
        custom_pricing=True,
        router_model_id=_MODEL_USED_AS_ID,
    )

    assert cost == pytest.approx(2 * 3e-3)


def test_vertex_embedding_deployment_bills_tokens_when_its_id_is_its_model_name() -> None:
    litellm.register_model(
        {
            f"vertex_ai/{_MODEL_USED_AS_ID}": dict(_VERTEX_CATALOG_ROW),
            _MODEL_USED_AS_ID: {"mode": "embedding", "input_cost_per_token": 2e-3, "input_cost_per_character": 1e-2},
        },
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=EmbeddingResponse(
            model=_MODEL_USED_AS_ID, usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000)
        ),
        model=_MODEL_USED_AS_ID,
        messages=[{"role": "user", "content": "hello"}],
        call_type="embedding",
        custom_llm_provider="vertex_ai",
        custom_pricing=True,
        router_model_id=_MODEL_USED_AS_ID,
    )

    assert cost == pytest.approx(1000 * 2e-3)


def test_deployment_prices_apply_when_its_id_is_a_vertex_model_name_that_lookups_rename() -> None:
    renamed_model: Final = "mistral-large"
    litellm.register_model(
        {f"vertex_ai/{renamed_model}@latest": dict(_VERTEX_CATALOG_ROW), renamed_model: {"input_cost_per_token": 2e-3}},
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000)),
        model=renamed_model,
        custom_llm_provider="vertex_ai",
        custom_pricing=True,
        router_model_id=renamed_model,
    )

    assert cost == pytest.approx(1000 * 2e-3)


def test_vertex_ai_beta_deployment_that_declares_vertex_ai_keeps_its_regional_uplift() -> None:
    deployment_id: Final = "beta-deployment"
    litellm.register_model(
        {deployment_id: {**_VERTEX_CATALOG_ROW, "input_cost_per_token": 2e-3}}, persist_across_reloads=False
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000)),
        model=_MODEL_USED_AS_ID,
        custom_llm_provider="vertex_ai_beta",
        custom_pricing=True,
        router_model_id=deployment_id,
        vertex_location="us-east5",
    )

    assert cost == pytest.approx(1000 * 2e-3 * 1.1)


def test_perplexity_deployment_that_declares_another_provider_bills_its_cache_write_rate() -> None:
    litellm.register_model(
        {
            _MODEL_USED_AS_ID: {
                **_CATALOG_ROW,
                "litellm_provider": "anthropic",
                "input_cost_per_token": 2e-3,
                "cache_creation_input_token_cost": 8e-3,
            }
        },
        persist_across_reloads=False,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(
            usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000, cache_creation_input_tokens=500)
        ),
        model=_MODEL_USED_AS_ID,
        custom_llm_provider="perplexity",
        custom_pricing=True,
        router_model_id=_MODEL_USED_AS_ID,
    )

    assert cost == pytest.approx(500 * 2e-3 + 500 * 8e-3)


def test_perplexity_call_priced_from_a_caller_row_bills_its_cache_write_rate() -> None:
    row: Final = ModelInfo(
        key="sonar",
        litellm_provider="perplexity",
        mode="chat",
        input_cost_per_token=2e-3,
        output_cost_per_token=3e-3,
        cache_creation_input_token_cost=8e-3,
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(
            usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000, cache_creation_input_tokens=500)
        ),
        model="sonar",
        custom_llm_provider="perplexity",
        requested_model_info_override=row,
    )

    assert cost == pytest.approx(500 * 2e-3 + 500 * 8e-3)


def test_deployment_prices_apply_when_the_caller_names_no_provider() -> None:
    deployment_id: Final = _cross_provider_priced_deployment_id(
        "anthropic/deepseek-v4-flash", "deepseek", 2.1e-6, 8.4e-6
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)),
        model="anthropic/deepseek-v4-flash",
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(1000 * 2.1e-6 + 200 * 8.4e-6)


def _cost_on_a_deployment_with_id(
    deployment_id: str, call_provider: str, call_type: str, prices: Mapping[str, object], usage: Usage
) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {
                    "model": f"{call_provider}/{_MODEL_USED_AS_ID}",
                    "api_base": "https://example.invalid",
                    "api_key": "<API_KEY>",
                    "input_cost_per_token": 2e-3,
                    "output_cost_per_token": 3e-3,
                    **prices,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    return completion_cost(
        completion_response=ModelResponse(model=_MODEL_USED_AS_ID, usage=usage),
        model=_MODEL_USED_AS_ID,
        custom_llm_provider=call_provider,
        call_type=call_type,
        custom_pricing=True,
        router_model_id=deployment_id,
        service_tier="priority",
        vertex_location="us-east5",
    )


@pytest.mark.parametrize("call_type", ("completion", "decisions"))
@pytest.mark.parametrize(
    ("prices", "usage"),
    (
        pytest.param({}, Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200), id="tokens"),
        pytest.param(
            {"search_context_cost_per_query": dict(_SEARCH_FEE), "web_search_billing_unit": "per_query"},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, prompt_tokens_details=_TWO_SEARCHES),
            id="web-searches",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token": 5e-3,
                "output_cost_per_audio_token": 7e-3,
                "cache_read_input_token_cost": 1e-4,
            },
            Usage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=300, text_tokens=300, cached_tokens=400),
                completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=50, text_tokens=150),
            ),
            id="audio-and-cached-tokens",
        ),
        pytest.param(
            {"output_cost_per_reasoning_token": 9e-3, "citation_cost_per_token": 4e-3},
            Usage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1250,
                completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=50),
                citation_tokens=25,
            ),
            id="reasoning-and-citation-tokens",
        ),
        pytest.param(
            {"input_cost_per_token_priority": 4e-3, "input_cost_per_token_above_200k_tokens": 6e-3},
            Usage(prompt_tokens=300000, completion_tokens=200, total_tokens=300200),
            id="priority-tier-above-200k-tokens",
        ),
        pytest.param(
            {"input_cost_per_query": 0.5, "input_cost_per_token_decisions": 5e-3},
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            id="decisions-prices",
        ),
    ),
)
@pytest.mark.parametrize("call_provider", ("vertex_ai", "perplexity", "xai", "parallel_ai", "mistral"))
def test_a_deployment_whose_id_is_its_model_name_is_billed_like_one_with_an_id_of_its_own(
    monkeypatch: pytest.MonkeyPatch, call_provider: str, prices: Mapping[str, object], usage: Usage, call_type: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    monkeypatch.setitem(
        litellm.model_cost,
        f"{call_provider}/{_MODEL_USED_AS_ID}",
        {
            **_CATALOG_ROW,
            "litellm_provider": call_provider,
            "search_context_cost_per_query": {"search_context_size_medium": 0.014},
        },
    )

    billed: Final = _cost_on_a_deployment_with_id(_MODEL_USED_AS_ID, call_provider, call_type, prices, usage)

    assert billed > 1.0
    assert billed == pytest.approx(
        _cost_on_a_deployment_with_id("an-id-of-its-own", call_provider, call_type, prices, usage)
    )


@pytest.mark.parametrize(
    "prices",
    (
        pytest.param({}, id="no-search-fee-of-its-own"),
        pytest.param({"search_context_cost_per_query": {size: 0.25 for size in _SEARCH_FEE}}, id="its-own-search-fee"),
    ),
)
@pytest.mark.parametrize("call_provider", ("vertex_ai", "perplexity", "xai", "mistral"))
def test_a_deployment_whose_id_is_its_model_name_borrows_nothing_from_the_catalog_row_of_that_name(
    monkeypatch: pytest.MonkeyPatch, call_provider: str, prices: Mapping[str, object]
) -> None:
    catalog_row: Final = {
        **_CATALOG_ROW,
        "litellm_provider": call_provider,
        "output_cost_per_reasoning_token": 9e-3,
        "cache_read_input_token_cost": 1e-4,
        "search_context_cost_per_query": dict(_SEARCH_FEE),
        "web_search_billing_unit": "per_query",
        "regional_endpoint_uplift_multiplier": 1.1,
    }
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    monkeypatch.setitem(litellm.model_cost, f"{call_provider}/{_MODEL_USED_AS_ID}", catalog_row)
    monkeypatch.setitem(litellm.model_cost, _MODEL_USED_AS_ID, dict(catalog_row))
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400, web_search_requests=2),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=50),
    )

    billed: Final = _cost_on_a_deployment_with_id(_MODEL_USED_AS_ID, call_provider, "completion", prices, usage)

    assert billed > 1.0
    assert billed == pytest.approx(
        _cost_on_a_deployment_with_id("an-id-of-its-own", call_provider, "completion", prices, usage)
    )


def _token_reporting_transcription_cost_on_a_deployment_with_id(
    deployment_id: str, seconds: float | None, service_tier: str | None
) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-transcription",
                "litellm_params": {
                    "model": f"groq/{_MODEL_USED_AS_ID}",
                    "api_key": "<API_KEY>",
                    "input_cost_per_audio_token": 1e-3,
                    "input_cost_per_audio_token_priority": 4e-3,
                    "input_cost_per_second": 0.05,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    transcription: Final = _transcription_lasting(seconds)
    transcription.usage = Usage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=100),
    )
    return completion_cost(
        completion_response=transcription,
        model=_MODEL_USED_AS_ID,
        custom_llm_provider="groq",
        call_type="atranscription",
        custom_pricing=True,
        router_model_id=deployment_id,
        service_tier=service_tier,
    )


@pytest.mark.parametrize("service_tier", (None, "priority"))
@pytest.mark.parametrize("seconds", (12.0, None))
def test_a_transcription_reporting_tokens_bills_audio_token_prices_when_the_deployment_id_is_its_model_name(
    monkeypatch: pytest.MonkeyPatch, seconds: float | None, service_tier: str | None
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    monkeypatch.setitem(
        litellm.model_cost,
        f"groq/{_MODEL_USED_AS_ID}",
        {"litellm_provider": "groq", "mode": "audio_transcription", "input_cost_per_second": 1e-5},
    )

    billed: Final = _token_reporting_transcription_cost_on_a_deployment_with_id(
        _MODEL_USED_AS_ID, seconds, service_tier
    )

    assert billed > 0.05
    assert billed == pytest.approx(
        _token_reporting_transcription_cost_on_a_deployment_with_id("an-id-of-its-own", seconds, service_tier)
    )


_CLAUDE_USED_AS_ID: Final = "claude-used-as-id"


def _search_fee_per_query(fee: float) -> dict[str, float]:
    return {f"search_context_size_{size}": fee for size in ("low", "medium", "high")}


def _cost_on_a_deployment_of_a_catalog_model(
    deployment_id: str,
    call_provider: str,
    model: str,
    prices: Mapping[str, object],
    response: ModelResponse | TranscriptionResponse,
) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {"model": f"{call_provider}/{model}", "api_key": "<API_KEY>", **prices},
                "model_info": {"id": deployment_id},
            }
        ]
    )
    return completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider=call_provider,
        call_type="atranscription" if isinstance(response, TranscriptionResponse) else "completion",
        custom_pricing=True,
        router_model_id=deployment_id,
    )


@pytest.mark.parametrize(
    ("call_provider", "model", "catalog_rows", "prices", "response"),
    (
        pytest.param(
            "vertex_ai",
            _MODEL_USED_AS_ID,
            {
                _MODEL_USED_AS_ID: {
                    **_VERTEX_CATALOG_ROW,
                    "input_cost_per_token_above_200k_tokens": 9e-6,
                    "output_cost_per_token_above_200k_tokens": 11e-6,
                }
            },
            {"input_cost_per_token": 2e-3, "output_cost_per_token": 3e-3},
            lambda: ModelResponse(usage=Usage(prompt_tokens=250_000, completion_tokens=200, total_tokens=250_200)),
            id="catalog-row-with-a-tier-the-deployment-does-not-price",
        ),
        pytest.param(
            "openai",
            _MODEL_USED_AS_ID,
            {
                _MODEL_USED_AS_ID: {
                    "mode": "audio_transcription",
                    "litellm_provider": "openai",
                    "output_cost_per_second": 1e-4,
                }
            },
            {"input_cost_per_second": 0.05},
            lambda: _transcription_lasting(3.0),
            id="catalog-row-priced-per-output-second",
        ),
        pytest.param(
            "vertex_ai",
            _CLAUDE_USED_AS_ID,
            {
                _CLAUDE_USED_AS_ID: {**_CATALOG_ROW, "litellm_provider": "anthropic"},
                f"vertex_ai/{_CLAUDE_USED_AS_ID}": {**_CATALOG_ROW, "litellm_provider": "vertex_ai-anthropic_models"},
            },
            {"input_cost_per_character": 1e-4, "output_cost_per_character": 2e-4},
            lambda: ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)),
            id="another-providers-catalog-row-and-prices-the-call-does-not-use",
        ),
        pytest.param(
            "vertex_ai",
            _CLAUDE_USED_AS_ID,
            {
                _CLAUDE_USED_AS_ID: {
                    **_CATALOG_ROW,
                    "litellm_provider": "anthropic",
                    "search_context_cost_per_query": _search_fee_per_query(0.01),
                },
                f"vertex_ai/{_CLAUDE_USED_AS_ID}": {
                    **_CATALOG_ROW,
                    "litellm_provider": "vertex_ai-anthropic_models",
                    "search_context_cost_per_query": _search_fee_per_query(0.01),
                },
            },
            {
                "input_cost_per_token": 1e-3,
                "output_cost_per_token": 2e-3,
                "search_context_cost_per_query": _search_fee_per_query(0.25),
            },
            lambda: ModelResponse(
                model=_CLAUDE_USED_AS_ID,
                usage=Usage(
                    prompt_tokens=1000,
                    completion_tokens=200,
                    total_tokens=1200,
                    server_tool_use=ServerToolUse(web_search_requests=2),
                ),
            ),
            id="another-providers-catalog-row-and-a-web-search-fee-of-its-own",
        ),
    ),
)
def test_a_deployment_bills_the_same_when_its_id_is_a_catalog_row_of_its_model(
    monkeypatch: pytest.MonkeyPatch,
    call_provider: str,
    model: str,
    catalog_rows: Mapping[str, Mapping[str, object]],
    prices: Mapping[str, object],
    response: Callable[[], ModelResponse | TranscriptionResponse],
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    for key, row in catalog_rows.items():
        monkeypatch.setitem(litellm.model_cost, key, dict(row))

    billed: Final = _cost_on_a_deployment_of_a_catalog_model(model, call_provider, model, prices, response())

    assert billed > 0
    assert billed == pytest.approx(
        _cost_on_a_deployment_of_a_catalog_model("an-id-of-its-own", call_provider, model, prices, response())
    )


def _speech_cost_on_a_deployment_with_id(deployment_id: str, model: str, prices: Mapping[str, float]) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-speech-deployment",
                "litellm_params": {"model": f"openai/{model}", "api_key": "<API_KEY>", **prices},
                "model_info": {"id": deployment_id},
            }
        ]
    )
    return completion_cost(
        completion_response=None,
        model=model,
        custom_llm_provider="openai",
        call_type="aspeech",
        prompt="a" * 1000,
        custom_pricing=True,
        router_model_id=deployment_id,
    )


@pytest.mark.parametrize("per_second_price", ("output_cost_per_second", "input_cost_per_second"))
def test_speech_on_a_deployment_with_only_a_per_second_price_bills_the_same_when_its_id_is_the_model_name(
    monkeypatch: pytest.MonkeyPatch, per_second_price: str
) -> None:
    model: Final = "tts-1"
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    billed_under_its_own_id: Final = _speech_cost_on_a_deployment_with_id(
        "an-id-of-its-own", model, {per_second_price: 0.5}
    )

    billed: Final = _speech_cost_on_a_deployment_with_id(model, model, {per_second_price: 0.5})

    assert billed > 0
    assert billed == pytest.approx(billed_under_its_own_id)


@pytest.mark.parametrize(
    ("model", "id_naming_another_catalog_model"),
    (("tts-1", "tts-1-hd"), ("tts-1-hd", "tts-1"), ("tts-1-hd", "gpt-4o")),
)
@pytest.mark.parametrize("per_second_price", ("output_cost_per_second", "input_cost_per_second"))
def test_speech_on_a_deployment_with_only_a_per_second_price_bills_its_own_model_when_its_id_names_another(
    monkeypatch: pytest.MonkeyPatch, model: str, id_naming_another_catalog_model: str, per_second_price: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    billed_under_its_own_id: Final = _speech_cost_on_a_deployment_with_id(
        "an-id-of-its-own", model, {per_second_price: 0.5}
    )

    billed: Final = _speech_cost_on_a_deployment_with_id(
        id_naming_another_catalog_model, model, {per_second_price: 0.5}
    )

    assert billed > 0
    assert billed == pytest.approx(billed_under_its_own_id)


def _thousand_character_speech_cost(
    *, provider: str, model: str, deployment_id: str, base_model: str | None, prices: Mapping[str, float]
) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-speech-deployment",
                "litellm_params": {
                    "model": f"{provider}/{model}",
                    "api_key": "<API_KEY>",
                    "api_base": "https://example.invalid",
                    "api_version": "2024-02-01",
                    **prices,
                },
                "model_info": {"id": deployment_id, **({"base_model": base_model} if base_model else {})},
            }
        ]
    )
    return completion_cost(
        completion_response=None,
        model=model,
        custom_llm_provider=provider,
        call_type="aspeech",
        prompt="a" * 1000,
        custom_pricing=True,
        router_model_id=deployment_id,
        base_model=base_model,
    )


_PRICES_SPEECH_IS_NOT_BILLED_BY: Final = (
    {"input_cost_per_second": 0.001},
    {"output_cost_per_second": 0.5},
    {"output_cost_per_character": 0.002},
)


def _catalog_cost_of_a_thousand_characters(catalog_model: str) -> float:
    return 1000 * litellm.model_cost[catalog_model]["input_cost_per_character"]


@pytest.mark.parametrize(
    ("provider", "model", "deployment_id", "base_model", "catalog_model_billed"),
    (
        ("azure", "my-tts", "azure/tts-1", "azure/tts-1", "azure/tts-1"),
        ("azure", "my-tts", "tts-1", "azure/tts-1", "azure/tts-1"),
        ("azure", "my-tts", "a-uuid-like-id", "azure/tts-1", "azure/tts-1"),
        ("azure", "my-tts", "my-tts", "azure/tts-1", "azure/tts-1"),
        ("azure", "my-tts", "azure/tts-1", "azure/tts-1-hd", "azure/tts-1-hd"),
        ("openai", "my-custom-tts", "tts-1-hd", "tts-1", "tts-1"),
        ("openai", "my-custom-tts", "a-uuid-like-id", "tts-1-hd", "tts-1-hd"),
        ("openai", "tts-1", "a-uuid-like-id", "tts-1-hd", "tts-1-hd"),
    ),
)
@pytest.mark.parametrize("prices", _PRICES_SPEECH_IS_NOT_BILLED_BY)
def test_speech_on_a_deployment_that_sets_no_speech_price_bills_its_declared_base_model(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    deployment_id: str,
    base_model: str,
    catalog_model_billed: str,
    prices: Mapping[str, float],
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    expected: Final = _catalog_cost_of_a_thousand_characters(catalog_model_billed)

    billed: Final = _thousand_character_speech_cost(
        provider=provider, model=model, deployment_id=deployment_id, base_model=base_model, prices=prices
    )

    assert billed == pytest.approx(expected)


@pytest.mark.parametrize(
    ("provider", "model", "id_naming_a_catalog_model", "base_model", "catalog_model_billed"),
    (
        ("azure", "my-tts", "azure/tts-1", None, "azure/tts-1"),
        ("azure", "my-tts", "azure/tts-1-hd", None, "azure/tts-1-hd"),
        ("azure", "my-tts", "azure/tts-1", "not-in-the-catalog", "azure/tts-1"),
        ("openai", "my-custom-tts", "tts-1-hd", None, "tts-1-hd"),
    ),
)
@pytest.mark.parametrize("prices", _PRICES_SPEECH_IS_NOT_BILLED_BY)
def test_speech_on_an_off_catalog_model_with_no_priced_base_model_bills_the_catalog_model_its_id_names(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    id_naming_a_catalog_model: str,
    base_model: str | None,
    catalog_model_billed: str,
    prices: Mapping[str, float],
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    expected: Final = _catalog_cost_of_a_thousand_characters(catalog_model_billed)

    billed: Final = _thousand_character_speech_cost(
        provider=provider, model=model, deployment_id=id_naming_a_catalog_model, base_model=base_model, prices=prices
    )

    assert billed == pytest.approx(expected)


def test_speech_on_an_off_catalog_model_bills_the_character_price_its_deployment_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))

    billed: Final = _thousand_character_speech_cost(
        provider="azure",
        model="my-tts",
        deployment_id="azure/tts-1",
        base_model="azure/tts-1-hd",
        prices={"input_cost_per_character": 0.001},
    )

    assert billed == pytest.approx(1000 * 0.001)


@pytest.mark.parametrize("id_naming_a_catalog_model", ("tts-1", "tts-1-hd"))
@pytest.mark.parametrize("per_second_price", ("output_cost_per_second", "input_cost_per_second"))
def test_speech_on_a_per_second_only_deployment_missing_from_the_catalog_bills_the_catalog_model_its_id_names(
    monkeypatch: pytest.MonkeyPatch, id_naming_a_catalog_model: str, per_second_price: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    billed_as_the_catalog_model: Final = _speech_cost_on_a_deployment_with_id(
        "an-id-of-its-own", id_naming_a_catalog_model, {per_second_price: 0.5}
    )

    billed: Final = _speech_cost_on_a_deployment_with_id(
        id_naming_a_catalog_model, "a-deployment-name-missing-from-the-catalog", {per_second_price: 0.5}
    )

    assert billed > 0
    assert billed == pytest.approx(billed_as_the_catalog_model)


def _groq_whisper_clip_cost_on_a_deployment_with_id(deployment_id: str, seconds: float) -> float:
    litellm.Router(
        model_list=[
            {
                "model_name": "priced-transcription",
                "litellm_params": {
                    "model": "groq/whisper-large-v3",
                    "api_key": "<API_KEY>",
                    "input_cost_per_second": 0.05,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    return completion_cost(
        completion_response=_transcription_lasting(seconds),
        model="whisper-large-v3",
        custom_llm_provider="groq",
        call_type="atranscription",
        custom_pricing=True,
        router_model_id=deployment_id,
    )


@pytest.mark.parametrize("seconds", (2.0, 30.0))
def test_a_groq_whisper_clip_bills_the_same_seconds_when_the_deployment_id_is_its_model_name(
    monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))

    billed: Final = _groq_whisper_clip_cost_on_a_deployment_with_id("whisper-large-v3", seconds)

    assert billed == pytest.approx(seconds * 0.05)
    assert billed == pytest.approx(_groq_whisper_clip_cost_on_a_deployment_with_id("an-id-of-its-own", seconds))


def test_cross_provider_deployment_takes_the_discount_of_the_provider_serving_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", {"anthropic": 0.5, "deepseek": 0.25})
    deployment_id: Final = _cross_provider_priced_deployment_id("anthropic/deepseek-v4-flash", "deepseek", 2e-6, 8e-6)

    cost: Final = completion_cost(
        completion_response=ModelResponse(usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)),
        model="deepseek-v4-flash",
        custom_llm_provider="anthropic",
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx((1000 * 2e-6 + 200 * 8e-6) * 0.5)


def test_image_generation_cost_takes_the_provider_discount_then_margin(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/discounted-image-model",
        {"mode": "image_generation", "litellm_provider": "openai", "output_cost_per_image": 0.5},
    )
    monkeypatch.setattr(litellm, "cost_discount_config", {"openai": 0.1})
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": 0.2})

    logger: Final = Logging(
        model="discounted-image-model",
        messages=[],
        stream=False,
        call_type="image_generation",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="image-discount-test",
        function_id="image-discount-test",
    )

    cost: Final = completion_cost(
        completion_response=ImageResponse(data=[ImageObject(url="https://example.com/img.png")]),
        model="discounted-image-model",
        custom_llm_provider="openai",
        call_type="image_generation",
        litellm_logging_obj=logger,
    )

    assert cost == pytest.approx(0.5 * 0.9 * 1.2)

    breakdown: Final = logger.cost_breakdown
    assert breakdown is not None
    assert {
        field: breakdown.get(field)
        for field in (
            "total_cost",
            "original_cost",
            "discount_percent",
            "discount_amount",
            "margin_percent",
            "margin_total_amount",
        )
    } == pytest.approx(
        {
            "total_cost": cost,
            "original_cost": 0.5,
            "discount_percent": 0.1,
            "discount_amount": 0.5 * 0.1,
            "margin_percent": 0.2,
            "margin_total_amount": 0.5 * 0.9 * 0.2,
        }
    )


def test_video_generation_cost_takes_the_provider_discount_then_margin(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/discounted-video-model",
        {"mode": "video_generation", "litellm_provider": "openai", "output_cost_per_video_per_second": 0.25},
    )
    monkeypatch.setattr(litellm, "cost_discount_config", {"openai": 0.1})
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": 0.2})

    logger: Final = Logging(
        model="discounted-video-model",
        messages=[],
        stream=False,
        call_type="create_video",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="video-discount-test",
        function_id="video-discount-test",
    )

    cost: Final = completion_cost(
        completion_response=VideoObject(
            id="video_1", object="video", status="queued", model="discounted-video-model", usage={"duration_seconds": 4}
        ),
        model="discounted-video-model",
        custom_llm_provider="openai",
        call_type="create_video",
        litellm_logging_obj=logger,
    )

    assert cost == pytest.approx(4 * 0.25 * 0.9 * 1.2)

    breakdown: Final = logger.cost_breakdown
    assert breakdown is not None
    assert {
        field: breakdown.get(field)
        for field in (
            "total_cost",
            "original_cost",
            "discount_percent",
            "discount_amount",
            "margin_percent",
            "margin_total_amount",
        )
    } == pytest.approx(
        {
            "total_cost": cost,
            "original_cost": 4 * 0.25,
            "discount_percent": 0.1,
            "discount_amount": 4 * 0.25 * 0.1,
            "margin_percent": 0.2,
            "margin_total_amount": 4 * 0.25 * 0.9 * 0.2,
        }
    )


@pytest.mark.parametrize("declared_provider", (None, "azure"))
def test_realtime_session_bills_the_deployment_prices_whatever_provider_it_declares(
    declared_provider: str | None,
) -> None:
    deployment_id: Final = _priced_deployment_id(
        "openai/gpt-realtime-2.1", {"input_cost_per_token": 3e-6, "output_cost_per_token": 9e-6}, declared_provider
    )
    session: Final = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
        results=[
            {"type": "session.created", "session": {"model": "gpt-realtime-2.1"}},
            {
                "type": "response.done",
                "response": {"usage": {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}},
            },
        ],
    )

    cost: Final = completion_cost(
        completion_response=session,
        model="gpt-realtime-2.1",
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(1000 * 3e-6 + 200 * 9e-6)


@pytest.mark.parametrize("declared_provider", (None, "azure"))
def test_realtime_transcription_bills_the_deployment_prices_whatever_provider_it_declares(
    declared_provider: str | None,
) -> None:
    deployment_id: Final = _priced_deployment_id(
        "openai/gpt-realtime-2.1",
        {"input_cost_per_token": 3e-6, "output_cost_per_token": 9e-6, "input_cost_per_second": 1e-3},
        declared_provider,
    )
    session: Final = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
        results=[
            {
                "type": "session.created",
                "session": {"model": "gpt-realtime-2.1", "input_audio_transcription": {"model": "gpt-4o-transcribe"}},
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "usage": {"type": "duration", "seconds": 10},
            },
            {
                "type": "response.done",
                "response": {"usage": {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}},
            },
        ],
    )

    cost: Final = completion_cost(
        completion_response=session,
        model="gpt-realtime-2.1",
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(1000 * 3e-6 + 200 * 9e-6 + 10 * 1e-3)


def _gpt_deployment_ids(*declared_providers: str | None) -> tuple[str, ...]:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {
                    "model": "openai/gpt-6.2-sol",
                    "api_key": "<API_KEY>",
                    "input_cost_per_token": 1e-6,
                    "output_cost_per_token": 2e-6,
                },
                "model_info": {} if declared_provider is None else {"litellm_provider": declared_provider},
            }
            for declared_provider in declared_providers
        ]
    )
    return tuple(deployment["model_info"]["id"] for deployment in router.registry().all())


def _gpt_cost(usage: Usage, service_tier: str | None, router_model_id: str | None) -> float:
    return completion_cost(
        completion_response=ModelResponse(usage=usage),
        model="gpt-6.2-sol",
        custom_llm_provider="openai",
        custom_pricing=router_model_id is not None,
        router_model_id=router_model_id,
        service_tier=service_tier,
    )


@pytest.mark.parametrize(
    ("usage", "service_tier"),
    (
        pytest.param(
            Usage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800),
            ),
            None,
            id="cached-tokens",
        ),
        pytest.param(
            Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200), "priority", id="priority-tier"
        ),
    ),
)
def test_a_deployment_declaring_another_provider_leaves_the_other_prices_of_its_model_alone(
    usage: Usage, service_tier: str | None
) -> None:
    catalog_cost: Final = _gpt_cost(usage, service_tier, router_model_id=None)
    (alone_id,) = _gpt_deployment_ids(None)
    alone_cost: Final = _gpt_cost(usage, service_tier, router_model_id=alone_id)
    _, after_foreign_id = _gpt_deployment_ids("azure", None)

    assert _gpt_cost(usage, service_tier, router_model_id=after_foreign_id) == pytest.approx(alone_cost)
    assert _gpt_cost(usage, service_tier, router_model_id=None) == pytest.approx(catalog_cost)


@pytest.mark.parametrize("plain_sibling_first", (True, False))
def test_a_deployment_declaring_another_provider_leaves_the_catalog_row_of_its_model_alone(
    plain_sibling_first: bool,
) -> None:
    catalog_info: Final = dict(litellm.get_model_info("gpt-6.1-sol", custom_llm_provider="openai"))
    plain: Final = {"model_name": "plain-deployment", "litellm_params": {"model": "openai/gpt-6.1-sol"}}
    foreign: Final = {
        "model_name": "foreign-deployment",
        "litellm_params": {"model": "openai/gpt-6.1-sol"},
        "model_info": {"litellm_provider": "azure", "max_input_tokens": 7, "supports_vision": False},
    }

    litellm.Router(model_list=[plain, foreign] if plain_sibling_first else [foreign, plain])

    assert litellm.get_model_info("gpt-6.1-sol", custom_llm_provider="openai") == catalog_info


def test_a_deployment_declaring_another_provider_still_describes_a_model_the_cost_map_lacks() -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "gateway-custom",
                "litellm_params": {"model": "clf_ai_gateway/gateway-custom-model"},
                "model_info": {"litellm_provider": "openai", "reasoning_effort_levels": ["high"]},
            }
        ]
    )

    assert declared_reasoning_efforts_for_model("gateway-custom-model", "clf_ai_gateway") == ("high",)


@pytest.mark.parametrize(
    "model",
    (
        "vertex_ai/semantic-ranker-default",
        "vertex_ai/semantic-ranker-default@latest",
        "vertex_ai/semantic-ranker-default-004",
        "vertex_ai/semantic-ranker-default-003",
        "vertex_ai/semantic-ranker-default-002",
        "vertex_ai/semantic-ranker-fast",
        "vertex_ai/semantic-ranker-fast@latest",
        "vertex_ai/semantic-ranker-fast-004",
    ),
)
def test_vertex_semantic_ranker_rerank_completion_cost_is_nonzero(model: str, _local_model_cost_map: None) -> None:
    response: Final = RerankResponse(
        id="vertex_ai_rerank_pricing_test",
        results=[],
        meta={"billed_units": {"search_units": 3}},
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="vertex_ai",
        call_type="rerank",
    )

    assert cost > 0
    assert cost == pytest.approx(3 * litellm.model_cost[model]["input_cost_per_query"])


_PRICED_RERANKER: Final = "cohere/test-priced-reranker"
_UNMAPPED_RERANKER: Final = "cohere/test-unmapped-reranker"
_PER_QUERY_PRICE: Final = 0.001
_TOKEN_PRICED_RERANKER: Final = "hosted_vllm/test-token-priced-reranker"
_PER_TOKEN_PRICE: Final = 0.00005
_SEARCH_UNITS: Final = 2
_MAP_PRICED_RERANK_COST: Final = _SEARCH_UNITS * _PER_QUERY_PRICE


@pytest.fixture
def _priced_test_reranker(_local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            _PRICED_RERANKER: {
                "input_cost_per_query": _PER_QUERY_PRICE,
                "litellm_provider": "cohere",
                "mode": "rerank",
            },
            _TOKEN_PRICED_RERANKER: {
                "input_cost_per_token": _PER_TOKEN_PRICE,
                "litellm_provider": "hosted_vllm",
                "mode": "rerank",
            },
        },
    )
    publish(litellm.model_cost)
    assert _UNMAPPED_RERANKER not in litellm.model_cost


@pytest.mark.parametrize(
    ("pricing", "expected"),
    [
        ({"input_cost_per_query": 0.002}, 0.002),
        ({"input_cost_per_query": 0.002, "input_cost_per_token": None}, 0.002),
        ({"input_cost_per_token": 0.00005}, 42 * 0.00005),
        ({"input_cost_per_query": 0.002, "input_cost_per_token": 0.00005}, 42 * 0.00005),
        ({"input_cost_per_query": 0.002, "input_cost_per_token": 0.0}, 0.002),
        ({"input_cost_per_query": 0.0, "input_cost_per_token": 0.0}, 0.0),
    ],
)
def test_hosted_vllm_rerank_cost_preserves_configured_pricing_mode(
    pricing: dict[str, float | None], expected: float
) -> None:
    model: Final = "hosted_vllm/test-rerank-pricing-mode"
    litellm.register_model({model: {"litellm_provider": "hosted_vllm", "mode": "rerank", **pricing}})
    response: Final = RerankResponse(
        id="rerank-pricing-mode", results=[], meta={"billed_units": {"search_units": 1, "total_tokens": 42}}
    )

    cost: Final = completion_cost(
        completion_response=response, model=model, custom_llm_provider="hosted_vllm", call_type="rerank"
    )

    assert cost == pytest.approx(expected)


def _provider_usage_rerank(usage: Mapping[str, object] | None) -> RerankResponse:
    return RerankResponse(
        id="rerank-cost-test", results=[], meta={"billed_units": {"search_units": _SEARCH_UNITS}}, usage=usage
    )


def _rerank_cost(response: RerankResponse, model: str = _PRICED_RERANKER, **pricing: object) -> float:
    return completion_cost(
        completion_response=response, model=model, custom_llm_provider="cohere", call_type="rerank", **pricing
    )


@pytest.mark.parametrize(
    ("model", "reported"),
    [(_PRICED_RERANKER, 0.004), (_PRICED_RERANKER, 0.0), (_PRICED_RERANKER, 0), (_UNMAPPED_RERANKER, 0.004)],
)
def test_rerank_cost_bills_the_provider_reported_cost_over_the_cost_map(
    model: str, reported: float, _priced_test_reranker: None
) -> None:
    cost: Final = _rerank_cost(_provider_usage_rerank({"search_units": _SEARCH_UNITS, "cost": reported}), model)

    assert cost == pytest.approx(reported)
    assert cost != pytest.approx(_MAP_PRICED_RERANK_COST)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"search_units": _SEARCH_UNITS},
        {"cost": None},
        {"cost": "n/a"},
        {"cost": "0.004"},
        {"cost": -1},
        {"cost": True},
        {"cost": float("inf")},
    ],
)
def test_rerank_cost_without_a_usable_reported_cost_keeps_the_cost_map_price(
    usage: Mapping[str, object] | None, _priced_test_reranker: None
) -> None:
    assert _rerank_cost(_provider_usage_rerank(usage)) == pytest.approx(_MAP_PRICED_RERANK_COST)


@pytest.mark.parametrize(
    ("setting", "adjustment", "expected"),
    [
        ("cost_discount_config", {"cohere": 0.25}, 0.003),
        ("cost_margin_config", {"cohere": {"percentage": 0.5, "fixed_amount": 0.001}}, 0.007),
    ],
)
def test_rerank_cost_applies_configured_discounts_and_margins_to_the_reported_cost(
    setting: str,
    adjustment: dict[str, object],
    expected: float,
    _priced_test_reranker: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, setting, adjustment)

    assert _rerank_cost(_provider_usage_rerank({"cost": 0.004, "vendor_detail": {"tier": "x"}})) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("call_type", ["rerank", "arerank"])
@pytest.mark.parametrize(
    ("meta", "billed_queries"),
    [
        ({"billed_units": {"search_units": 1}}, 1),
        ({"billed_units": {"search_units": 7}}, 7),
        ({"billed_units": {"search_units": 7, "total_tokens": 900}}, 7),
        ({"billed_units": {"search_units": 0}}, 0),
        ({"billed_units": {"total_tokens": 900}}, 0),
        ({"billed_units": None}, 0),
        ({}, 0),
        (None, 0),
    ],
)
def test_rerank_route_bills_a_per_query_reranker_for_the_search_units_the_response_states(
    meta: dict[str, object] | None,
    billed_queries: int,
    call_type: Literal["rerank", "arerank"],
    _priced_test_reranker: None,
) -> None:
    cost: Final = completion_cost(
        completion_response=RerankResponse(id="rerank-route", results=[], meta=meta),
        model=_PRICED_RERANKER,
        custom_llm_provider="cohere",
        call_type=call_type,
    )

    assert cost == pytest.approx(billed_queries * _PER_QUERY_PRICE)


def test_rerank_route_bills_reported_tokens_for_a_token_priced_reranker(_priced_test_reranker: None) -> None:
    def _cost(total_tokens: int) -> float:
        return completion_cost(
            completion_response=RerankResponse(
                id="rerank-route", results=[], meta={"billed_units": {"search_units": 3, "total_tokens": total_tokens}}
            ),
            model=_TOKEN_PRICED_RERANKER,
            custom_llm_provider="hosted_vllm",
            call_type="rerank",
        )

    assert _cost(42) == pytest.approx(42 * _PER_TOKEN_PRICE)
    assert _cost(84) == pytest.approx(84 * _PER_TOKEN_PRICE)


def test_rerank_cost_prefers_custom_deployment_pricing_over_the_reported_cost(_priced_test_reranker: None) -> None:
    litellm.register_model(
        {"test-rerank-deployment-id": {"input_cost_per_query": 0.003, "litellm_provider": "cohere", "mode": "rerank"}}
    )

    cost: Final = _rerank_cost(
        _provider_usage_rerank({"cost": 0.5}), custom_pricing=True, router_model_id="test-rerank-deployment-id"
    )

    assert cost == pytest.approx(_SEARCH_UNITS * 0.003)


def test_rerank_cost_prefers_a_request_price_over_the_reported_cost(_priced_test_reranker: None) -> None:
    cost: Final = _rerank_cost(
        _provider_usage_rerank({"cost": 0.5}),
        custom_cost_per_token={"input_cost_per_token": 0.0, "output_cost_per_token": 0.01},
    )

    assert cost == pytest.approx(_SEARCH_UNITS * 0.01)


@pytest.mark.parametrize("base_model", [_PRICED_RERANKER, _UNMAPPED_RERANKER])
def test_rerank_with_a_base_model_bills_the_reported_cost(base_model: str, _priced_test_reranker: None) -> None:
    cost: Final = _rerank_cost(_provider_usage_rerank({"cost": 0.5}), _UNMAPPED_RERANKER, base_model=base_model)

    assert cost == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("billed_units", "billed_queries"),
    [
        pytest.param({"search_units": 0}, 0, id="reported-zero"),
        pytest.param({"search_units": 4}, 4, id="reported-four"),
        pytest.param({"search_units": None}, 1, id="null-count"),
        pytest.param({}, 1, id="omitted-count"),
    ],
)
def test_rerank_caller_set_output_price_bills_a_reported_zero_search_units_as_no_queries(
    billed_units: dict[str, int | None], billed_queries: int, _priced_test_reranker: None
) -> None:
    output_price: Final = 0.01

    cost: Final = _rerank_cost(
        RerankResponse(id="rerank-zero-units", results=[], meta={"billed_units": billed_units}),
        custom_cost_per_token={"input_cost_per_token": 0.0, "output_cost_per_token": output_price},
    )

    assert cost == pytest.approx(billed_queries * output_price), f"billed_units={billed_units}"


@pytest.mark.parametrize("usage", [None, {"search_units": _SEARCH_UNITS}, {"cost": "n/a"}])
def test_unmapped_rerank_cost_without_a_usable_reported_cost_stays_zero(
    usage: Mapping[str, object] | None, _priced_test_reranker: None
) -> None:
    assert _rerank_cost(_provider_usage_rerank(usage), _UNMAPPED_RERANKER) == 0.0


def _register_reranker(model: str, rates: dict[str, float]) -> None:
    litellm.register_model({model: {**rates, "litellm_provider": "cohere", "mode": "rerank"}})


_SHARED_RERANKER: Final = "test-shared-reranker"


@pytest.mark.parametrize("persist_across_reloads", [True, False])
@pytest.mark.parametrize(
    ("provider_metadata", "expected"),
    [
        ({"litellm_provider": "jina_ai"}, 0.5),
        ({"litellm_provider": "cohere"}, _SEARCH_UNITS * 0.001),
        ({}, _SEARCH_UNITS * 0.001),
        ({"litellm_provider": None}, _SEARCH_UNITS * 0.001),
    ],
)
def test_rerank_cost_bills_a_bare_name_registration_only_for_its_provider(
    persist_across_reloads: bool,
    provider_metadata: Mapping[str, str | None],
    expected: float,
    _priced_test_reranker: None,
) -> None:
    litellm.register_model(
        {_SHARED_RERANKER: {"input_cost_per_query": 0.001, "mode": "rerank", **provider_metadata}},
        persist_across_reloads=persist_across_reloads,
    )

    cost: Final = _rerank_cost(_provider_usage_rerank({"cost": 0.5}), f"cohere/{_SHARED_RERANKER}")

    assert cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("bill_provider_reported_cost", "expected"),
    ((True, 0.5), (False, _SEARCH_UNITS * 0.001)),
    ids=("opted-in", "not-opted-in"),
)
def test_an_opted_in_rerank_deployment_bills_the_reported_cost_over_a_registered_price(
    bill_provider_reported_cost: bool, expected: float, _priced_test_reranker: None
) -> None:
    _register_reranker(_SHARED_RERANKER, {"input_cost_per_query": 0.001})

    cost: Final = _rerank_cost(
        _provider_usage_rerank({"cost": 0.5}),
        f"cohere/{_SHARED_RERANKER}",
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
    )

    assert cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("setting", "adjustment", "expected"),
    [
        (None, {}, _SEARCH_UNITS * 0.001),
        ("cost_discount_config", {"cohere": 0.5}, 0.001),
        ("cost_margin_config", {"cohere": {"percentage": 0.1}}, 0.0022),
    ],
)
def test_rerank_cost_bills_and_adjusts_a_registered_price_instead_of_the_reported_cost(
    setting: str | None,
    adjustment: dict[str, object],
    expected: float,
    _priced_test_reranker: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_reranker("cohere/test-registered-reranker", {"input_cost_per_query": 0.001})
    if setting is not None:
        monkeypatch.setattr(litellm, setting, adjustment)

    cost: Final = _rerank_cost(_provider_usage_rerank({"cost": 0.5}), "cohere/test-registered-reranker")

    assert cost == pytest.approx(expected)


_FIXED_MARGIN: Final = {"cohere": {"fixed_amount": 0.001}}


@pytest.mark.parametrize(
    ("usage", "pricing"),
    [
        (None, {"custom_pricing": True}),
        ({"cost": 0.5}, {"custom_pricing": True}),
        (None, {"base_model": _UNMAPPED_RERANKER}),
    ],
)
@pytest.mark.parametrize(("margin", "expected"), [({}, 0.0), (_FIXED_MARGIN, 0.001)])
def test_caller_priced_rerank_without_a_resolvable_price_bills_only_the_configured_margin(
    usage: Mapping[str, object] | None,
    pricing: dict[str, object],
    margin: dict[str, object],
    expected: float,
    _priced_test_reranker: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", margin)

    assert _rerank_cost(_provider_usage_rerank(usage), _UNMAPPED_RERANKER, **pricing) == pytest.approx(expected)


def test_custom_priced_rerank_bills_the_reported_cost_by_default(_priced_test_reranker: None) -> None:
    cost: Final = _rerank_cost(
        _provider_usage_rerank({"cost": 0.5}), _UNMAPPED_RERANKER, custom_pricing=True, router_model_id="deployment-id"
    )

    assert cost == pytest.approx(0.5)


def test_a_custom_price_on_a_rerank_no_deployment_served_beats_the_reported_cost(_priced_test_reranker: None) -> None:
    cost: Final = _rerank_cost(_provider_usage_rerank({"cost": 0.5}), _UNMAPPED_RERANKER, custom_pricing=True)

    assert cost == 0.0


@pytest.mark.parametrize("usage", [None, {"cost": 0.5}])
@pytest.mark.parametrize(
    "rates",
    [
        {"input_cost_per_query": 0.0},
        {"input_cost_per_token": 0.0},
        {"input_cost_per_query": 0.0, "input_cost_per_token": 5e-08},
    ],
)
def test_rerank_cost_keeps_a_configured_zero_price(
    rates: dict[str, float], usage: Mapping[str, object] | None, _priced_test_reranker: None
) -> None:
    _register_reranker("cohere/test-free-reranker", rates)

    assert _rerank_cost(_provider_usage_rerank(usage), "cohere/test-free-reranker") == 0.0


def test_rerank_cost_without_the_rate_the_provider_prices_by_stays_zero(
    _priced_test_reranker: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "cohere/test-token-priced-reranker",
        {"input_cost_per_token": 5e-08, "litellm_provider": "cohere", "mode": "rerank"},
    )
    publish(litellm.model_cost)

    assert (
        _rerank_cost(_provider_usage_rerank({"search_units": _SEARCH_UNITS}), "cohere/test-token-priced-reranker")
        == 0.0
    )


@pytest.mark.parametrize("usage", [{"search_units": _SEARCH_UNITS}, {"search_units": _SEARCH_UNITS, "cost": 0.5}])
@pytest.mark.parametrize(("margin", "expected"), [({}, 0.0), (_FIXED_MARGIN, 0.001)])
def test_registered_rerank_without_the_rate_the_provider_prices_by_bills_only_the_configured_margin(
    usage: Mapping[str, object],
    margin: dict[str, object],
    expected: float,
    _priced_test_reranker: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", margin)
    _register_reranker("cohere/test-token-priced-reranker", {"input_cost_per_token": 5e-08})

    assert _rerank_cost(_provider_usage_rerank(usage), "cohere/test-token-priced-reranker") == pytest.approx(expected)


@pytest.mark.parametrize("billed_units", [{}, {"search_units": None}])
def test_rerank_cost_of_a_priced_model_without_billed_units_stays_zero(
    billed_units: dict[str, None], _priced_test_reranker: None
) -> None:
    response: Final = RerankResponse(id="rerank-cost-test", results=[], meta={"billed_units": billed_units})

    assert _rerank_cost(response) == 0.0


def test_azure_realtime_cost_calculator(_local_model_cost_map):

    cost = handle_realtime_stream_cost_calculation(
        results=[
            {
                "type": "session.created",
                "session": {"model": "gpt-4o-realtime-preview-2024-12-17"},
            },
        ],
        combined_usage_object=Usage(
            prompt_tokens=100,
            completion_tokens=100,
            prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=10, audio_tokens=90),
        ),
        custom_llm_provider="azure",
        litellm_model_name="my-custom-azure-deployment",
    )

    assert cost > 0


def test_azure_audio_output_cost_calculation(_local_model_cost_map):
    """
    Test that Azure audio models correctly calculate costs for audio output tokens.

    Reproduces issue: https://github.com/BerriAI/litellm/issues/19764
    Audio tokens should be charged at output_cost_per_audio_token rate,
    not at the text token rate (output_cost_per_token).
    """
    from litellm.types.utils import Choices, CompletionTokensDetailsWrapper, Message

    # Scenario from issue #19764:
    # Input: 17 text tokens, 0 audio tokens
    # Output: 110 text tokens, 482 audio tokens
    usage_object = Usage(
        prompt_tokens=17,
        completion_tokens=592,  # 110 text + 482 audio
        total_tokens=609,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=0,
            cached_tokens=0,
            text_tokens=17,
            image_tokens=0,
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            audio_tokens=482,
            reasoning_tokens=0,
            text_tokens=110,
        ),
    )

    completion = ModelResponse(
        id="test-azure-audio-cost",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Test response",
                    role="assistant",
                ),
            )
        ],
        created=1729282652,
        model="azure/gpt-audio-2025-08-28",
        object="chat.completion",
        usage=usage_object,
    )

    cost = completion_cost(completion, model="azure/gpt-audio-2025-08-28")

    model_info = litellm.get_model_info("azure/gpt-audio-2025-08-28")

    # Calculate expected cost
    expected_input_cost = model_info["input_cost_per_token"] * 17  # text tokens
    expected_output_cost = (
        model_info["output_cost_per_token"] * 110  # text tokens
        + model_info["output_cost_per_audio_token"] * 482  # audio tokens
    )
    expected_total_cost = expected_input_cost + expected_output_cost

    # The bug was: all output tokens charged at text rate
    wrong_output_cost = model_info["output_cost_per_token"] * 592
    wrong_total_cost = expected_input_cost + wrong_output_cost

    # Verify audio tokens are NOT charged at text rate (the bug)
    assert abs(cost - wrong_total_cost) > 0.001, "Bug: Audio tokens are being charged at text token rate"

    # Verify cost matches
    assert abs(cost - expected_total_cost) < 0.0000001, f"Expected cost {expected_total_cost}, got {cost}"


def test_default_image_cost_calculator(monkeypatch):
    from litellm.cost.shared.image_pricing import default_image_cost_calculator

    temp_object = {
        "litellm_provider": "azure",
        "input_cost_per_pixel": 10,
    }

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {"azure/bf9001cd7209f5734ecb4ab937a5a0e2ba5f119708bd68f184db362930f9dc7b": temp_object},
    )

    args = {
        "model": "azure/bf9001cd7209f5734ecb4ab937a5a0e2ba5f119708bd68f184db362930f9dc7b",
        "custom_llm_provider": "azure",
        "quality": "standard",
        "n": 1,
        "size": "1024-x-1024",
        "optional_params": {},
    }
    cost = default_image_cost_calculator(**args)
    assert cost == 10485760


@pytest.mark.parametrize(
    ("model", "quality", "size", "priced_key", "pixels"),
    [
        ("azure/dall-e-3", "standard", "1024x1024", "azure/standard/1024-x-1024/dall-e-3", 1024 * 1024),
        ("azure/dall-e-3", "hd", "1024x1792", "azure/hd/1024-x-1792/dall-e-3", 1024 * 1792),
        ("dall-e-3", "hd", "1024x1792", "azure/hd/1024-x-1792/dall-e-3", 1024 * 1792),
    ],
)
def test_default_image_cost_calculator_matches_provider_first_quality_key(
    monkeypatch, model: str, quality: str, size: str, priced_key: str, pixels: int
):
    from litellm.cost.shared.image_pricing import default_image_cost_calculator

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "azure/standard/1024-x-1024/dall-e-3": {"litellm_provider": "azure", "input_cost_per_pixel": 1e-08},
            "azure/hd/1024-x-1792/dall-e-3": {"litellm_provider": "azure", "input_cost_per_pixel": 3e-08},
        },
    )

    cost = default_image_cost_calculator(
        model=model,
        custom_llm_provider="azure",
        quality=quality,
        n=1,
        size=size,
        optional_params={},
    )

    assert cost == litellm.model_cost[priced_key]["input_cost_per_pixel"] * pixels


def test_cost_calculator_with_cache_creation():
    from litellm import completion_cost
    from litellm.types.utils import Choices, Message, Usage

    litellm_model_response = ModelResponse(
        id="chatcmpl-cc5638bc-fdfe-48e4-8884-57c8f4fb7c63",
        created=1750733889,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Hello! How can I help you today?",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                    provider_specific_fields=None,
                ),
            )
        ],
        usage=Usage(
            **{
                "total_tokens": 28508,
                "prompt_tokens": 28495,
                "completion_tokens": 13,
                "prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 0},
                "cache_read_input_tokens": 28491,
                "completion_tokens_details": {
                    "audio_tokens": None,
                    "reasoning_tokens": 0,
                    "accepted_prediction_tokens": None,
                    "rejected_prediction_tokens": None,
                },
                "cache_creation_input_tokens": 15,
            }
        ),
    )
    model = "claude-sonnet-4@20250514"

    assert litellm_model_response.usage.prompt_tokens_details.cached_tokens == 28491

    result = completion_cost(
        completion_response=litellm_model_response,
        model=model,
        custom_llm_provider="vertex_ai",
    )

    print(result)


def test_bedrock_cost_calculator_comparison_with_without_cache():
    """Test that Bedrock caching reduces costs compared to non-cached requests"""
    from litellm import completion_cost
    from litellm.types.utils import Choices, Message, Usage

    # Response WITHOUT caching
    response_no_cache = ModelResponse(
        id="msg_no_cache",
        created=1750733889,
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        object="chat.completion",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Response without cache",
                    role="assistant",
                ),
            )
        ],
        usage=Usage(
            total_tokens=28508,
            prompt_tokens=28495,
            completion_tokens=13,
        ),
    )

    # Response WITH caching (same total tokens, but most are cached)
    response_with_cache = ModelResponse(
        id="msg_with_cache",
        created=1750733889,
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        object="chat.completion",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Response with cache",
                    role="assistant",
                ),
            )
        ],
        usage=Usage(
            **{
                "total_tokens": 28508,
                "prompt_tokens": 28495,
                "completion_tokens": 13,
                "prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 0},
                "cache_read_input_tokens": 28491,  # Most tokens are read from cache (cheaper)
                "completion_tokens_details": {
                    "audio_tokens": None,
                    "reasoning_tokens": 0,
                    "accepted_prediction_tokens": None,
                    "rejected_prediction_tokens": None,
                },
                "cache_creation_input_tokens": 15,  # Only 15 new tokens added to cache
            }
        ),
    )

    # Calculate costs
    cost_no_cache = completion_cost(
        completion_response=response_no_cache,
        model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
        custom_llm_provider="bedrock",
    )

    cost_with_cache = completion_cost(
        completion_response=response_with_cache,
        model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
        custom_llm_provider="bedrock",
    )

    # Verify that cached request is cheaper
    assert cost_with_cache < cost_no_cache
    print(f"Cost without cache: {cost_no_cache}")
    print(f"Cost with cache: {cost_with_cache}")


def test_gemini_25_explicit_caching_cost_direct_usage():
    """
    Test that Gemini 2.5 models correctly calculate costs with explicit caching.

    This test reproduces the issue from #11156 where cached tokens should receive
    a 75% discount.
    """
    from litellm.cost.shared.token_cost import generic_cost_per_token
    from litellm.types.utils import (
        CompletionTokensDetailsWrapper,
        PromptTokensDetailsWrapper,
        Usage,
    )
    from litellm.utils import get_model_info

    model_info = get_model_info(model="gemini-2.5-pro", custom_llm_provider="gemini")

    usage = Usage(
        completion_tokens=2522,
        prompt_tokens=42001,
        total_tokens=44523,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=1908,
            rejected_prediction_tokens=None,
            text_tokens=614,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=40938, text_tokens=1063, image_tokens=None
        ),
    )

    input_cost, output_cost = generic_cost_per_token(
        model="gemini/gemini-2.5-pro",
        usage=usage,
        custom_llm_provider="gemini",
    )

    total_cost = input_cost + output_cost

    expected_higher_than_actual_cost = (
        model_info["input_cost_per_token"] * usage.prompt_tokens
        + model_info["output_cost_per_token"] * usage.completion_tokens
    )

    print(f"expected_higher_than_actual_cost: {expected_higher_than_actual_cost}")

    assert expected_higher_than_actual_cost > total_cost

    expected_actual_cost = (
        model_info["input_cost_per_token"] * usage.prompt_tokens_details.text_tokens
        + model_info["cache_read_input_token_cost"] * usage.prompt_tokens_details.cached_tokens
        + model_info["output_cost_per_token"] * usage.completion_tokens
    )

    print(
        f"model_info['input_cost_per_token']: {model_info['input_cost_per_token']}, usage.prompt_tokens_details.text_tokens: {usage.prompt_tokens_details.text_tokens}, model_info['cache_read_input_token_cost']: {model_info['cache_read_input_token_cost']}, model_info['output_cost_per_token']: {model_info['output_cost_per_token']}"
    )

    print(f"Expected actual cost: {expected_actual_cost}")

    assert expected_actual_cost == total_cost


def test_azure_ai_cache_cost_calculation(_local_model_cost_map):
    """
    Test that azure_ai provider correctly calculates cache costs using generic_cost_per_token.

    This verifies that azure_ai models with custom cache pricing in model_info
    will have their cache_creation_input_token_cost and cache_read_input_token_cost
    applied correctly.
    """
    from litellm.cost.shared.token_cost import generic_cost_per_token
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    # Register a custom azure_ai model with cache pricing
    test_model_id = "test-azure-ai-claude-model"
    litellm.register_model(
        model_cost={
            test_model_id: {
                "input_cost_per_token": 5.0e-06,
                "output_cost_per_token": 2.5e-05,
                "cache_creation_input_token_cost": 6.25e-06,
                "cache_read_input_token_cost": 5.0e-07,
                "litellm_provider": "azure_ai",
                "max_tokens": 200000,
            }
        }
    )

    # Create usage with cache tokens
    usage = Usage(
        completion_tokens=100,
        prompt_tokens=1000,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=800,  # 800 cache read tokens
            text_tokens=100,  # 100 regular text tokens
        ),
        cache_creation_input_tokens=100,  # 100 cache creation tokens
    )

    input_cost, output_cost = generic_cost_per_token(
        model=test_model_id,
        usage=usage,
        custom_llm_provider="azure_ai",
    )

    total_cost = input_cost + output_cost

    # Calculate expected cost manually
    model_info = litellm.model_cost[test_model_id]
    expected_input_cost = (
        model_info["input_cost_per_token"] * 100  # text tokens
        + model_info["cache_read_input_token_cost"] * 800  # cached tokens
        + model_info["cache_creation_input_token_cost"] * 100  # cache creation tokens
    )
    expected_output_cost = model_info["output_cost_per_token"] * 100

    print(f"Input cost: {input_cost}, Expected: {expected_input_cost}")
    print(f"Output cost: {output_cost}, Expected: {expected_output_cost}")
    print(f"Total cost: {total_cost}")

    assert abs(input_cost - expected_input_cost) < 1e-10, (
        f"Input cost mismatch: got {input_cost}, expected {expected_input_cost}"
    )
    assert abs(output_cost - expected_output_cost) < 1e-10, (
        f"Output cost mismatch: got {output_cost}, expected {expected_output_cost}"
    )


def test_vertex_regional_deployment_costs_uplift_over_global(monkeypatch):
    """
    Regression for https://github.com/BerriAI/litellm/issues/34393: two Vertex
    deployments differing only in vertex_location must not price identically.
    Google bills non-global endpoints at 1.1x for regional-pricing models, so the
    regional request costs 1.1x the global one for the exact same usage, through
    both vertex cost routes (Claude via cost_per_token, Gemini via
    cost_per_character's token fallback).
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    usage = Usage(prompt_tokens=15, completion_tokens=5, total_tokens=20)
    for model in ("claude-haiku-4-5@20251001", "gemini-3.5-flash", "gemini-3.1-flash-image"):
        global_prompt, global_completion = cost_per_token(
            model=model,
            custom_llm_provider="vertex_ai",
            usage_object=usage,
            vertex_location="global",
        )
        regional_prompt, regional_completion = cost_per_token(
            model=model,
            custom_llm_provider="vertex_ai",
            usage_object=usage,
            vertex_location="us-east5",
        )
        global_total = global_prompt + global_completion
        regional_total = regional_prompt + regional_completion
        assert global_total > 0
        assert regional_total == pytest.approx(global_total * 1.10, rel=1e-9), (
            f"{model}: regional Vertex request must cost 1.1x the global one"
        )


@pytest.mark.parametrize(
    "usage",
    [
        ImageUsage(
            input_tokens=100,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=100),
            output_tokens=1120,
            total_tokens=1220,
        ),
        None,
    ],
    ids=["token-priced", "per-image-fallback"],
)
def test_vertex_regional_image_generation_costs_uplift_over_global(monkeypatch, usage):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            "vertex_ai/fake-regional-image-model": {
                "litellm_provider": "vertex_ai-language-models",
                "mode": "image_generation",
                "input_cost_per_token": 5e-07,
                "output_cost_per_token": 3e-06,
                "output_cost_per_image_token": 6e-05,
                "output_cost_per_image": 0.0672,
                "regional_endpoint_uplift_multiplier": 1.1,
            },
        },
    )

    def image_cost(vertex_location: str) -> float:
        return completion_cost(
            completion_response=ImageResponse(data=[ImageObject(b64_json="img")], usage=usage),
            model="vertex_ai/fake-regional-image-model",
            call_type="image_generation",
            vertex_location=vertex_location,
        )

    global_cost: Final = image_cost("global")
    assert global_cost > 0
    assert image_cost("us-central1") == pytest.approx(global_cost * 1.10, rel=1e-9)


def test_vertex_gemini_flash_image_generation_regional_costs_uplift_over_global(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    usage: Final = ImageUsage(
        input_tokens=100,
        input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=100),
        output_tokens=1120,
        total_tokens=1220,
    )

    def image_cost(vertex_location: str) -> float:
        return completion_cost(
            completion_response=ImageResponse(data=[ImageObject(b64_json="img")], usage=usage),
            model="vertex_ai/gemini-3.1-flash-image",
            call_type="image_generation",
            vertex_location=vertex_location,
        )

    global_cost: Final = image_cost("global")
    assert global_cost > 0
    assert image_cost("us-central1") == pytest.approx(global_cost * 1.10, rel=1e-9)


@pytest.mark.parametrize("requested_tier", ["flex", "priority"])
def test_vertex_gemini_image_generation_bills_only_the_tier_vertex_served(
    _local_model_cost_map: None, requested_tier: str
) -> None:
    """Image requests never send service_tier upstream, so a request tier must not change the bill
    when Vertex reports no trafficType, while a served ON_DEMAND_PRIORITY still bills priority rates."""
    usage: Final = ImageUsage(
        input_tokens=1000,
        input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=1000),
        output_tokens=1120,
        total_tokens=2120,
    )

    def image_cost(traffic_type: str | None, service_tier: str | None) -> float:
        response: Final = ImageResponse(data=[ImageObject(b64_json="img")], usage=usage)
        response.hidden_params["provider_specific_fields"] = {"traffic_type": traffic_type} if traffic_type else {}
        return completion_cost(
            completion_response=response,
            model="vertex_ai/gemini-3.1-flash-image",
            call_type="image_generation",
            optional_params={"service_tier": service_tier} if service_tier else {},
        )

    standard_cost: Final = image_cost(None, None)
    assert standard_cost > 0
    assert image_cost(None, requested_tier) == standard_cost
    assert image_cost("ON_DEMAND", requested_tier) == standard_cost
    assert image_cost("ON_DEMAND_PRIORITY", requested_tier) > standard_cost


def test_vertex_uplift_composes_with_above_128k_pricing(monkeypatch):
    """The regional-endpoint uplift multiplies whatever rate the request priced at,
    including the above-128k dynamic rates, so a synthetic model carrying both keys
    prices regional above-128k usage at 1.1x the above-128k rate."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            "vertex_ai/fake-regional-128k-model": {
                "litellm_provider": "vertex_ai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
                "input_cost_per_token_above_128k_tokens": 2e-06,
                "output_cost_per_token_above_128k_tokens": 4e-06,
                "regional_endpoint_uplift_multiplier": 1.1,
            },
        },
    )

    usage = Usage(prompt_tokens=200_000, completion_tokens=10, total_tokens=200_010)
    global_prompt, global_completion = cost_per_token(
        model="fake-regional-128k-model",
        custom_llm_provider="vertex_ai",
        usage_object=usage,
        vertex_location="global",
    )
    regional_prompt, regional_completion = cost_per_token(
        model="fake-regional-128k-model",
        custom_llm_provider="vertex_ai",
        usage_object=usage,
        vertex_location="europe-west1",
    )

    assert global_prompt == pytest.approx(200_000 * 2e-06, rel=1e-9)
    assert regional_prompt == pytest.approx(global_prompt * 1.10, rel=1e-9)
    assert regional_completion == pytest.approx(global_completion * 1.10, rel=1e-9)


def test_cost_discount_vertex_ai(monkeypatch):
    """
    Test that cost discount is applied correctly for Vertex AI provider
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response (use a model that exists in model_prices_and_context_window.json)
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gemini-3-pro-preview",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without discount
    monkeypatch.setattr(litellm, "cost_discount_config", {})
    cost_without_discount = completion_cost(
        completion_response=response,
        model="vertex_ai/gemini-3-pro-preview",
        custom_llm_provider="vertex_ai",
    )

    # Set 5% discount for vertex_ai
    monkeypatch.setattr(litellm, "cost_discount_config", {"vertex_ai": 0.05})

    # Calculate cost with discount
    cost_with_discount = completion_cost(
        completion_response=response,
        model="vertex_ai/gemini-3-pro-preview",
        custom_llm_provider="vertex_ai",
    )

    # Verify discount is applied (5% off means 95% of original cost)
    expected_cost = cost_without_discount * 0.95
    assert cost_with_discount == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost discount test passed:")
    print(f"  - Original cost: ${cost_without_discount:.6f}")
    print(f"  - Discounted cost (5% off): ${cost_with_discount:.6f}")
    print(f"  - Savings: ${cost_without_discount - cost_with_discount:.6f}")


def test_cost_discount_model_pattern_beats_bare_provider(monkeypatch):
    """
    Test that a <provider>/<model-pattern> discount key applies only to matching models
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    claude_response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="claude-sonnet-4-5",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    gemini_response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gemini-3-pro-preview",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    monkeypatch.setattr(litellm, "cost_discount_config", {})
    claude_undiscounted = completion_cost(
        completion_response=claude_response,
        model="vertex_ai/claude-sonnet-4-5",
        custom_llm_provider="vertex_ai",
    )
    gemini_undiscounted = completion_cost(
        completion_response=gemini_response,
        model="vertex_ai/gemini-3-pro-preview",
        custom_llm_provider="vertex_ai",
    )

    monkeypatch.setattr(litellm, "cost_discount_config", {"vertex_ai/claude-*": 0.2, "vertex_ai": 0.05})
    claude_discounted = completion_cost(
        completion_response=claude_response,
        model="vertex_ai/claude-sonnet-4-5",
        custom_llm_provider="vertex_ai",
    )
    gemini_discounted = completion_cost(
        completion_response=gemini_response,
        model="vertex_ai/gemini-3-pro-preview",
        custom_llm_provider="vertex_ai",
    )

    assert claude_discounted == pytest.approx(claude_undiscounted * 0.8, rel=1e-9)
    assert gemini_discounted == pytest.approx(gemini_undiscounted * 0.95, rel=1e-9)


def test_cost_discount_model_pattern_matches_custom_priced_deployment(monkeypatch):
    """
    A custom-priced deployment prices against its router model id, but the discount still matches the request model
    """
    from litellm import Router, completion_cost
    from litellm.types.utils import Choices, Message, Usage

    router: Final = Router(
        model_list=[
            {
                "model_name": "qwen-3.7-plus",
                "litellm_params": {"model": "dashscope/qwen3.7-plus", "api_key": "sk-fake"},
                "model_info": {"input_cost_per_token": 4e-07, "output_cost_per_token": 1.6e-06},
            }
        ]
    )
    router_model_id: Final = router.model_list[0]["model_info"]["id"]
    response: Final = ModelResponse(
        model="dashscope/qwen3.7-plus",
        choices=[Choices(index=0, message=Message(role="assistant", content="hi"))],
        usage=Usage(prompt_tokens=12, completion_tokens=377, total_tokens=389),
    )

    monkeypatch.setattr(litellm, "cost_discount_config", {"dashscope/qwen*": 0.2})
    discounted: Final = completion_cost(
        completion_response=response,
        model="dashscope/qwen3.7-plus",
        custom_llm_provider="dashscope",
        custom_pricing=True,
        router_model_id=router_model_id,
    )

    assert discounted == pytest.approx((12 * 4e-07 + 377 * 1.6e-06) * 0.8, rel=1e-9)


def test_cost_discount_together_ai_pattern_matches_unrewritten_model(monkeypatch):
    """
    Test that a <provider>/<model-pattern> discount matches the request model, not the
    pricing category the Together AI cost lookup rewrites it to
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="together_ai/my-org/Custom-70B-Instruct",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    monkeypatch.setattr(litellm, "cost_discount_config", {})
    undiscounted = completion_cost(
        completion_response=response,
        model="together_ai/my-org/Custom-70B-Instruct",
        custom_llm_provider="together_ai",
    )
    assert undiscounted > 0

    monkeypatch.setattr(
        litellm,
        "cost_discount_config",
        {"together_ai": 0.05, "together_ai/my-org/Custom-*": 0.20},
    )
    discounted = completion_cost(
        completion_response=response,
        model="together_ai/my-org/Custom-70B-Instruct",
        custom_llm_provider="together_ai",
    )

    assert discounted == pytest.approx(undiscounted * 0.8, rel=1e-9)


def test_cost_discount_not_applied_to_other_providers(monkeypatch):
    """
    Test that cost discount only applies to configured providers
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response for OpenAI
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Set discount only for vertex_ai (not openai)
    monkeypatch.setattr(litellm, "cost_discount_config", {"vertex_ai": 0.05})

    # Calculate cost for OpenAI - should NOT have discount applied
    cost_with_selective_discount = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Clear discount config
    monkeypatch.setattr(litellm, "cost_discount_config", {})
    cost_without_discount = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Costs should be the same (no discount applied to OpenAI)
    assert cost_with_selective_discount == cost_without_discount

    print("✓ Selective discount test passed:")
    print(f"  - OpenAI cost (no discount configured): ${cost_without_discount:.6f}")
    print(f"  - Cost remains unchanged: ${cost_with_selective_discount:.6f}")


def test_cost_margin_percentage(monkeypatch):
    """
    Test that percentage-based cost margin is applied correctly
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without margin
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    cost_without_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set 10% margin for openai
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": 0.10})

    # Calculate cost with margin
    cost_with_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify margin is applied (10% margin means 110% of original cost)
    expected_cost = cost_without_margin * 1.10
    assert cost_with_margin == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin percentage test passed:")
    print(f"  - Original cost: ${cost_without_margin:.6f}")
    print(f"  - Cost with margin (10%): ${cost_with_margin:.6f}")
    print(f"  - Margin added: ${cost_with_margin - cost_without_margin:.6f}")


def test_cost_margin_fixed_amount(monkeypatch):
    """
    Test that fixed amount cost margin is applied correctly
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without margin
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    cost_without_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set $0.001 fixed margin for openai
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": 0.001}})

    # Calculate cost with margin
    cost_with_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify fixed margin is applied
    expected_cost = cost_without_margin + 0.001
    assert cost_with_margin == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin fixed amount test passed:")
    print(f"  - Original cost: ${cost_without_margin:.6f}")
    print(f"  - Cost with margin ($0.001): ${cost_with_margin:.6f}")
    print(f"  - Margin added: ${cost_with_margin - cost_without_margin:.6f}")


def test_cost_margin_combined(monkeypatch):
    """
    Test that combined percentage and fixed amount margin is applied correctly
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without margin
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    cost_without_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set 8% margin + $0.0005 fixed for openai
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"percentage": 0.08, "fixed_amount": 0.0005}})

    # Calculate cost with margin
    cost_with_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify combined margin is applied
    expected_cost = cost_without_margin * 1.08 + 0.0005
    assert cost_with_margin == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin combined test passed:")
    print(f"  - Original cost: ${cost_without_margin:.6f}")
    print(f"  - Cost with margin (8% + $0.0005): ${cost_with_margin:.6f}")
    print(f"  - Margin added: ${cost_with_margin - cost_without_margin:.6f}")


def test_cost_margin_global(monkeypatch):
    """
    Test that global margin is applied when no provider-specific margin is configured
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without margin
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    cost_without_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set 5% global margin (no provider-specific margin)
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": 0.05})

    # Calculate cost with global margin
    cost_with_global_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify global margin is applied
    expected_cost = cost_without_margin * 1.05
    assert cost_with_global_margin == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin global test passed:")
    print(f"  - Original cost: ${cost_without_margin:.6f}")
    print(f"  - Cost with global margin (5%): ${cost_with_global_margin:.6f}")
    print(f"  - Margin added: ${cost_with_global_margin - cost_without_margin:.6f}")


def test_cost_margin_provider_overrides_global(monkeypatch):
    """
    Test that provider-specific margin overrides global margin
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate cost without margin
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    cost_without_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set 5% global margin and 10% provider-specific margin
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": 0.05, "openai": 0.10})

    # Calculate cost - should use provider-specific margin (10%), not global (5%)
    cost_with_provider_margin = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify provider-specific margin is used (not global)
    expected_cost = cost_without_margin * 1.10  # 10% from provider, not 5% from global
    assert cost_with_provider_margin == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin provider override test passed:")
    print(f"  - Original cost: ${cost_without_margin:.6f}")
    print(f"  - Cost with provider margin (10%, overrides 5% global): ${cost_with_provider_margin:.6f}")
    print(f"  - Margin added: ${cost_with_provider_margin - cost_without_margin:.6f}")


def test_cost_margin_with_discount(monkeypatch):
    """
    Test that margin is applied after discount (independent calculation)
    """
    from litellm import completion_cost
    from litellm.types.utils import Usage

    # Create mock response
    response = ModelResponse(
        id="test-id",
        choices=[],
        created=1234567890,
        model="gpt-4",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Calculate base cost
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    monkeypatch.setattr(litellm, "cost_discount_config", {})
    base_cost = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Set 5% discount and 10% margin
    monkeypatch.setattr(litellm, "cost_discount_config", {"openai": 0.05})
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": 0.10})

    # Calculate cost with both discount and margin
    cost_with_both = completion_cost(
        completion_response=response,
        model="gpt-4",
        custom_llm_provider="openai",
    )

    # Verify: discount applied first, then margin
    # Base cost -> discount: base * 0.95 -> margin: (base * 0.95) * 1.10
    expected_cost = base_cost * 0.95 * 1.10
    assert cost_with_both == pytest.approx(expected_cost, rel=1e-9)

    print("✓ Cost margin with discount test passed:")
    print(f"  - Base cost: ${base_cost:.6f}")
    print(f"  - Cost with 5% discount + 10% margin: ${cost_with_both:.6f}")
    print(f"  - Expected: ${expected_cost:.6f}")


def test_completion_cost_extracts_service_tier_from_response(_local_model_cost_map):
    """Test that completion_cost extracts service_tier from completion_response object."""
    from litellm import completion_cost

    # Test with gpt-5-nano which has flex pricing
    model = "gpt-5-nano"

    # Create usage object
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    # Create ModelResponse with service_tier in the response object
    response_with_service_tier = ModelResponse(
        usage=usage,
        model=model,
    )
    # Set service_tier as an attribute on the response
    setattr(response_with_service_tier, "service_tier", "flex")

    # Test that flex pricing is used when service_tier is in response
    flex_cost = completion_cost(
        completion_response=response_with_service_tier,
        model=model,
        custom_llm_provider="openai",
    )

    # Create ModelResponse without service_tier (should use standard pricing)
    response_without_service_tier = ModelResponse(
        usage=usage,
        model=model,
    )

    # Test that standard pricing is used when service_tier is not in response
    standard_cost = completion_cost(
        completion_response=response_without_service_tier,
        model=model,
        custom_llm_provider="openai",
    )

    # Flex should be approximately 50% of standard
    assert flex_cost > 0, "Flex cost should be greater than 0"
    assert standard_cost > 0, "Standard cost should be greater than 0"
    assert flex_cost < standard_cost, "Flex cost should be less than standard cost"

    flex_ratio = flex_cost / standard_cost
    assert 0.45 <= flex_ratio <= 0.55, f"Flex pricing should be ~50% of standard, got {flex_ratio:.2f}"


def test_completion_cost_extracts_service_tier_from_usage(_local_model_cost_map):
    """Test that completion_cost extracts service_tier from usage object."""
    from litellm import completion_cost

    # Test with gpt-5-nano which has flex pricing
    model = "gpt-5-nano"

    # Create usage object with service_tier
    usage_with_service_tier = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    # Set service_tier as an attribute on the usage object
    setattr(usage_with_service_tier, "service_tier", "flex")

    # Create ModelResponse with usage containing service_tier
    response = ModelResponse(
        usage=usage_with_service_tier,
        model=model,
    )

    # Test that flex pricing is used when service_tier is in usage
    flex_cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
    )

    # Create usage object without service_tier
    usage_without_service_tier = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    # Create ModelResponse with usage without service_tier
    response_standard = ModelResponse(
        usage=usage_without_service_tier,
        model=model,
    )

    # Test that standard pricing is used when service_tier is not in usage
    standard_cost = completion_cost(
        completion_response=response_standard,
        model=model,
        custom_llm_provider="openai",
    )

    # Flex should be approximately 50% of standard
    assert flex_cost > 0, "Flex cost should be greater than 0"
    assert standard_cost > 0, "Standard cost should be greater than 0"
    assert flex_cost < standard_cost, "Flex cost should be less than standard cost"

    flex_ratio = flex_cost / standard_cost
    assert 0.45 <= flex_ratio <= 0.55, f"Flex pricing should be ~50% of standard, got {flex_ratio:.2f}"


def test_completion_cost_service_tier_priority(_local_model_cost_map):
    """Test that the served tier wins over the requested tier: response > usage > request."""
    from litellm import completion_cost

    # Test with gpt-5-nano which has flex pricing
    model = "gpt-5-nano"

    # Create usage object with service_tier="flex"
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    setattr(usage, "service_tier", "flex")

    # Create response with service_tier="priority"
    response = ModelResponse(
        usage=usage,
        model=model,
    )
    setattr(response, "service_tier", "priority")

    # A request-level tier loses to the tier the response actually served
    cost_from_params = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
        optional_params={"service_tier": "flex"},
    )

    # Response takes priority over usage
    cost_served_priority = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
    )

    # Create a new response without service_tier attribute so it falls back to usage
    response_no_tier = ModelResponse(
        usage=usage,
        model=model,
    )

    cost_from_usage = completion_cost(
        completion_response=response_no_tier,
        model=model,
        custom_llm_provider="openai",
    )

    assert cost_from_params > 0, "Cost from params should be greater than 0"
    assert cost_from_usage > 0, "Cost from usage should be greater than 0"

    # Requested flex is ignored once the response reports served priority
    assert cost_from_params == pytest.approx(cost_served_priority), (
        "request-level service_tier must defer to the served tier on the response"
    )


def test_completion_cost_service_tier_for_bedrock(_local_model_cost_map):
    """Test that Bedrock cost calculation applies service_tier-specific pricing."""
    from litellm import completion_cost

    model = "bedrock/us-east-1/test-bedrock-service-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
                "input_cost_per_token_priority": 0.01,
                "output_cost_per_token_priority": 0.02,
                "input_cost_per_token_flex": 0.0005,
                "output_cost_per_token_flex": 0.001,
                "litellm_provider": "bedrock",
                "max_tokens": 8192,
            }
        }
    )

    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    response = ModelResponse(usage=usage, model=model)

    default_cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
    )

    priority_cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
        optional_params={"service_tier": "priority"},
    )

    response_with_flex_tier = ModelResponse(usage=usage, model=model)
    setattr(response_with_flex_tier, "service_tier", "flex")
    flex_cost = completion_cost(
        completion_response=response_with_flex_tier,
        model=model,
        custom_llm_provider="bedrock",
    )

    assert priority_cost > default_cost > flex_cost > 0


@pytest.mark.parametrize(
    ("model", "service_tier", "regional_row"),
    [
        pytest.param(
            "bedrock/moonshotai.kimi-k2.5",
            "priority",
            "bedrock/us-west-2/moonshotai.kimi-k2.5",
            id="kimi-k2.5-priority",
        ),
        pytest.param("zai.glm-5", "flex", "bedrock/us-west-2/zai.glm-5", id="glm-5-flex"),
    ],
)
def test_cost_per_token_bedrock_service_tier_without_a_region_matches_the_regional_row(
    _local_model_cost_map, model: str, service_tier: str, regional_row: str
) -> None:
    """Regression for #46880: a Bedrock priority or flex call priced without a region fell back to the
    standard rate because the region-less row lacked the tier prices its regional rows carry."""
    regional: Final = litellm.model_cost[regional_row]
    tier_input: Final = regional[f"input_cost_per_token_{service_tier}"]
    tier_output: Final = regional[f"output_cost_per_token_{service_tier}"]
    assert tier_input != regional["input_cost_per_token"]

    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    prompt_usd, completion_usd = cost_per_token(
        model=model, custom_llm_provider="bedrock", usage_object=usage, service_tier=service_tier
    )

    assert prompt_usd == pytest.approx(1000 * tier_input)
    assert completion_usd == pytest.approx(500 * tier_output)


def test_completion_cost_service_tier_for_anthropic(_local_model_cost_map):
    """
    Anthropic priority-tier requests must be priced at the priority rate.

    Regression for LIT-3771: the Anthropic cost route dropped ``service_tier``,
    so priority requests (whose tier is reported on the response usage) were
    always billed at the standard rate. The tier is captured by the
    transformation and must flow through to ``generic_cost_per_token``.
    """
    from litellm import completion_cost
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    model = "claude-test-service-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
            }
        }
    )

    def _cost_for_tier(service_tier):
        usage = AnthropicConfig().calculate_usage(
            usage_object={
                "input_tokens": 1000,
                "output_tokens": 500,
                "service_tier": service_tier,
            },
            reasoning_content=None,
        )
        response = ModelResponse(usage=usage, model=model)
        return completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="anthropic",
        )

    standard_cost = _cost_for_tier("standard")
    priority_cost = _cost_for_tier("priority")

    expected_standard = 1000 * 3e-6 + 500 * 15e-6
    assert standard_cost == pytest.approx(expected_standard)
    # priority rates are exactly 2x standard for both input and output
    assert priority_cost == pytest.approx(2 * standard_cost)


def test_completion_cost_anthropic_auto_tier_uses_served_priority_rate(_local_model_cost_map):
    """
    Proxy billing path regression for LIT-3771.

    Priority is opted into with ``service_tier="auto"``; Anthropic then serves
    "priority" and reports it on the response usage. The proxy forwards the
    request-level "auto" into ``completion_cost`` (via ``response_cost_calculator``),
    and that preference must not shadow the served tier, otherwise priority
    requests are silently billed at the standard rate.
    """
    from litellm import completion_cost
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    model = "claude-test-auto-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
            }
        }
    )

    usage = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 1000,
            "output_tokens": 500,
            "service_tier": "priority",
        },
        reasoning_content=None,
    )
    response = ModelResponse(usage=usage, model=model)

    cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="anthropic",
        service_tier="auto",
        optional_params={"service_tier": "auto"},
    )

    expected_priority = 1000 * 6e-6 + 500 * 30e-6
    assert cost == pytest.approx(expected_priority)


def test_completion_cost_vertex_ai_gemini_flex_traffic_type(_local_model_cost_map):
    """
    Vertex AI flex-tier billing regression for issue #37647.

    Vertex Gemini 3.x models route through ``cost_per_character`` (the
    ``cost_router`` token-path gate only matches "gemini-2"), and its token
    fallbacks dropped ``service_tier``. A response served with
    ``trafficType=ON_DEMAND_FLEX`` must be billed at the flex rate, not the
    standard rate.
    """
    from litellm import completion_cost

    model = "gemini-3-test-flex-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 1.5e-6,
                "output_cost_per_token": 9e-6,
                "input_cost_per_token_flex": 7.5e-7,
                "output_cost_per_token_flex": 4.5e-6,
                "litellm_provider": "vertex_ai",
                "max_tokens": 8192,
            }
        }
    )

    def _cost_for_traffic_type(traffic_type):
        usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
        response = ModelResponse(usage=usage, model=model)
        response._hidden_params["provider_specific_fields"] = {"traffic_type": traffic_type}
        return completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="vertex_ai",
        )

    standard_cost = _cost_for_traffic_type("ON_DEMAND")
    flex_cost = _cost_for_traffic_type("ON_DEMAND_FLEX")

    assert standard_cost == pytest.approx(1000 * 1.5e-6 + 500 * 9e-6)
    assert flex_cost == pytest.approx(1000 * 7.5e-7 + 500 * 4.5e-6)


def test_completion_cost_non_string_service_tier_defers_to_served_tier(_local_model_cost_map):
    """
    Regression: a non-string request-level ``service_tier`` (reachable via
    ``allowed_openai_params``/``drop_params``) must not crash cost tracking.

    Before the fix, ``completion_cost`` called ``service_tier.lower()`` on the
    request-level value, so a dict raised ``AttributeError``. ``response_cost_calculator``
    swallowed it and reported ``response_cost=None``, silently dropping the cost.
    The non-string preference must be ignored so pricing defers to the tier the
    provider actually served on the response usage.
    """
    from litellm import completion_cost
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    model = "claude-test-non-string-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
            }
        }
    )

    usage = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 1000,
            "output_tokens": 500,
            "service_tier": "priority",
        },
        reasoning_content=None,
    )
    response = ModelResponse(usage=usage, model=model)

    cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="anthropic",
        optional_params={"service_tier": {"name": "auto"}},
    )

    expected_priority = 1000 * 6e-6 + 500 * 30e-6
    assert cost == pytest.approx(expected_priority)


def test_completion_cost_non_string_response_service_tier_defers_to_served_tier(_local_model_cost_map):
    """
    Regression: a non-string ``service_tier`` on the response object must not
    crash cost tracking.

    Before the fix ``completion_cost`` read the response-level value verbatim and
    passed it to ``_get_service_tier_cost_key``, which called ``service_tier.lower()``
    on the dict and raised ``AttributeError``. The non-string preference is not a
    billable tier, so pricing defers to the concrete tier the provider served on
    the usage object instead of crashing.
    """
    from litellm import completion_cost
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    model = "claude-test-response-non-string-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
            }
        }
    )

    usage = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 1000,
            "output_tokens": 500,
            "service_tier": "priority",
        },
        reasoning_content=None,
    )
    response = ModelResponse(usage=usage, model=model, service_tier={"name": "priority"})

    cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="anthropic",
    )

    expected_priority = 1000 * 6e-6 + 500 * 30e-6
    assert cost == pytest.approx(expected_priority)


def test_completion_cost_non_string_usage_service_tier_prices_standard(_local_model_cost_map):
    """
    Regression: a non-string ``service_tier`` on the usage object must not crash
    cost tracking.

    The dict reaches ``completion_cost`` via the usage extraction path with no
    concrete tier to defer to, so pricing falls back to the standard rate instead
    of raising ``AttributeError`` in ``_get_service_tier_cost_key``.
    """
    from litellm import completion_cost

    model = "claude-test-usage-non-string-tier-cost-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
            }
        }
    )

    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        service_tier={"name": "priority"},
    )
    response = ModelResponse(usage=usage, model=model)

    cost = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="anthropic",
    )

    expected_standard = 1000 * 3e-6 + 500 * 15e-6
    assert cost == pytest.approx(expected_standard)


def test_anthropic_cost_per_token_prices_cache_at_served_tier_with_multiplier(_local_model_cost_map):
    """
    Regression for the cache/tier interaction in the Anthropic geo/speed path.

    When a request is served at "priority" and also carries the ``fast`` speed
    multiplier, the cache portion must be priced at the served tier's cache
    rate and, per Anthropic's fast-mode pricing, scaled by the multiplier like
    every other token type.
    """
    from litellm.cost.chat.providers.anthropic import (
        cost_per_token as anthropic_cost_per_token,
    )
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    model = "claude-test-priority-cache-fast-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "cache_read_input_token_cost": 0.3e-6,
                "input_cost_per_token_priority": 6e-6,
                "output_cost_per_token_priority": 30e-6,
                "cache_read_input_token_cost_priority": 0.6e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
                "provider_specific_entry": {"fast": 2.0},
            }
        }
    )

    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=200),
    )
    usage.speed = "fast"

    prompt_cost, completion_cost = anthropic_cost_per_token(model=model, usage=usage, service_tier="priority")

    expected_prompt = ((1000 - 200) * 6e-6 + 200 * 0.6e-6) * 2
    expected_completion = 500 * 30e-6 * 2
    assert prompt_cost == pytest.approx(expected_prompt)
    assert completion_cost == pytest.approx(expected_completion)


def _register_anthropic_geo_cache_model(model: str) -> None:
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 5e-6,
                "output_cost_per_token": 25e-6,
                "cache_creation_input_token_cost": 6.25e-6,
                "cache_read_input_token_cost": 0.5e-6,
                "litellm_provider": "anthropic",
                "max_tokens": 8192,
                "provider_specific_entry": {"us": 1.1, "fast": 2.0},
            }
        }
    )


def test_anthropic_geo_multiplier_applies_to_cache_tokens(_local_model_cost_map, monkeypatch):
    """
    Regression: the regional (geo) uplift must scale cache read and cache write
    cost too, not just non-cache input and output.

    Anthropic's regional surcharge applies to every token type, so a cache-heavy
    row (nearly all cache-creation tokens) must still come in 10% above the
    global-priced row. Before the fix the uplift was applied only to the
    non-cache portion, so cache-heavy spend was under-reported by ~10%.
    """
    from litellm.cost.chat.providers.anthropic import (
        cost_per_token as anthropic_cost_per_token,
    )
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    model = "claude-test-geo-cache-model"
    _register_anthropic_geo_cache_model(model)

    def make_usage() -> "Usage":
        return Usage(
            prompt_tokens=1_000_000,
            completion_tokens=500,
            total_tokens=1_000_500,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=200_000,
                cache_creation_tokens=799_800,
            ),
        )

    base_usage = make_usage()
    base_prompt_cost, base_completion_cost = anthropic_cost_per_token(model=model, usage=base_usage)

    geo_usage = make_usage()
    geo_usage.inference_geo = "us"
    geo_prompt_cost, geo_completion_cost = anthropic_cost_per_token(model=model, usage=geo_usage)

    expected_base_prompt = 200 * 5e-6 + 200_000 * 0.5e-6 + 799_800 * 6.25e-6
    assert base_prompt_cost == pytest.approx(expected_base_prompt)
    assert geo_prompt_cost == pytest.approx(expected_base_prompt * 1.1)
    assert geo_completion_cost == pytest.approx(base_completion_cost * 1.1)


def test_anthropic_geo_and_fast_multipliers_compose(_local_model_cost_map, monkeypatch):
    """
    Anthropic's fast-mode pricing doubles every token type, cache reads and
    writes included, and the regional uplift stacks on top, so a fast +
    regional row prices as ``(non_cache + cache) * fast * geo``.
    """
    from litellm.cost.chat.providers.anthropic import (
        cost_per_token as anthropic_cost_per_token,
    )
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    model = "claude-test-geo-fast-cache-model"
    _register_anthropic_geo_cache_model(model)

    usage = Usage(
        prompt_tokens=10_000,
        completion_tokens=500,
        total_tokens=10_500,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=2_000,
            cache_creation_tokens=6_000,
        ),
    )
    usage.inference_geo = "us"
    usage.speed = "fast"

    prompt_cost, completion_cost = anthropic_cost_per_token(model=model, usage=usage)

    cache_cost = 2_000 * 0.5e-6 + 6_000 * 6.25e-6
    non_cache_cost = 2_000 * 5e-6
    assert prompt_cost == pytest.approx((non_cache_cost + cache_cost) * 2.0 * 1.1)
    assert completion_cost == pytest.approx(500 * 25e-6 * 2.0 * 1.1)


@pytest.mark.parametrize(
    "model",
    ["claude-sonnet-4-6", "claude-mythos-5", "claude-mythos-preview"],
)
def test_anthropic_us_data_residency_uplift_on_claude_4_6_and_later_models(_local_model_cost_map, monkeypatch, model):
    """
    Anthropic bills every Claude 4.6+ model served with ``inference_geo="us"`` at
    1.1x, and echoes that geo back in the response usage, so each of these real
    cost-map entries has to carry the ``us`` multiplier or US-pinned traffic is
    under-reported by 10%.
    """
    from litellm.cost.chat.providers.anthropic import (
        cost_per_token as anthropic_cost_per_token,
    )
    from litellm.types.utils import Usage

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    def make_usage() -> "Usage":
        return Usage(prompt_tokens=1_000, completion_tokens=100, total_tokens=1_100)

    base_prompt_cost, base_completion_cost = anthropic_cost_per_token(model=model, usage=make_usage())

    geo_usage = make_usage()
    geo_usage.inference_geo = "us"
    geo_prompt_cost, geo_completion_cost = anthropic_cost_per_token(model=model, usage=geo_usage)

    assert base_prompt_cost > 0
    assert geo_prompt_cost == pytest.approx(base_prompt_cost * 1.1)
    assert geo_completion_cost == pytest.approx(base_completion_cost * 1.1)


_WINDOWED_ROW: Final = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "responses",
        "input_cost_per_token": 4e-6,
        "cache_read_input_token_cost": 1e-6,
        "cache_creation_input_token_cost": 5e-6,
        "output_cost_per_token": 8e-6,
        "input_cost_per_token_priority": 8e-6,
        "cache_read_input_token_cost_priority": 2e-6,
        "cache_creation_input_token_cost_priority": 10e-6,
        "output_cost_per_token_priority": 16e-6,
        "background_completion_window_discount_multiplier_2h": 0.75,
        "background_completion_window_discount_multiplier_8h": 0.5,
        "regional_processing_uplift_multiplier_eu": 1.5,
    }
)
_WINDOWED_STANDARD_COST: Final = 1_000 * 4e-6 + 2_000 * 1e-6 + 3_000 * 5e-6 + 500 * 8e-6


def _windowed_responses_cost(
    optional_params: Mapping[str, object],
    data_residency: str | None = None,
    call_type: CallTypesLiteral | None = "aresponses",
    background: bool = True,
) -> float:
    return completion_cost(
        completion_response=ResponsesAPIResponse(
            id="resp_windowed",
            object="response",
            status="completed",
            created_at=1,
            model="windowed-test",
            output=[],
            usage=ResponseAPIUsage(
                input_tokens=6_000,
                input_tokens_details={"cached_tokens": 2_000, "cache_write_tokens": 3_000},
                output_tokens=500,
                output_tokens_details={"reasoning_tokens": 200},
                total_tokens=6_500,
            ),
        ),
        model="openai/windowed-test",
        custom_llm_provider="openai",
        call_type=call_type,
        optional_params={**({"background": True} if background else {}), **optional_params},
        data_residency=data_residency,
    )


@pytest.mark.parametrize(
    ("optional_params", "expected_factor"),
    [
        pytest.param({"background_options": {"completion_window": "2h"}}, 0.75, id="2h"),
        pytest.param({"background_options": {"completion_window": "8h"}}, 0.5, id="8h"),
        pytest.param(
            {"background_options": {"completion_window": "2h"}, "service_tier": "default"},
            0.75,
            id="2h_default_tier",
        ),
        pytest.param({"extra_body": {"background_options": {"completion_window": "8h"}}}, 0.5, id="8h_in_extra_body"),
        pytest.param(
            {
                "background": False,
                "extra_body": {"background": True, "background_options": {"completion_window": "8h"}},
            },
            0.5,
            id="background_in_extra_body",
        ),
        pytest.param(
            {
                "background_options": {"completion_window": "8h"},
                "extra_body": {"background_options": {"completion_window": "soonest"}},
            },
            1.0,
            id="extra_body_soonest_replaces_top_level_8h",
        ),
        pytest.param(
            {"background_options": {"completion_window": "8h"}, "extra_body": {"background_options": {}}},
            1.0,
            id="empty_extra_body_options_replace_top_level_8h",
        ),
        pytest.param({"background_options": {"completion_window": "soonest"}}, 1.0, id="soonest"),
        pytest.param({"background_options": {"completion_window": "24h"}}, 1.0, id="unknown_window"),
        pytest.param({"background_options": {"continuation_id": "bgc_1"}}, 1.0, id="options_without_a_window"),
        pytest.param({"background_options": None}, 1.0, id="null_options"),
        pytest.param({}, 1.0, id="no_options"),
        pytest.param(
            {"background_options": {"completion_window": "8h"}, "service_tier": "priority"},
            2.0,
            id="8h_priority_tier_is_not_discounted",
        ),
    ],
)
def test_openai_background_completion_window_discounts_every_token_rate_on_standard_processing(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    optional_params: Mapping[str, object],
    expected_factor: float,
) -> None:
    """A background Responses call is billed below Standard by the window its create request named, on input, cache
    read, cache write, and output (reasoning included) alike, and only on Standard processing. The row here has its
    own rates, where priority is twice Standard, so the factor is the only thing that moves."""
    monkeypatch.setitem(litellm.model_cost, "openai/windowed-test", dict(_WINDOWED_ROW))

    assert _windowed_responses_cost(optional_params) == pytest.approx(_WINDOWED_STANDARD_COST * expected_factor)


def test_a_background_responses_call_priced_without_a_call_type_keeps_its_completion_window_discount(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "openai/windowed-test", dict(_WINDOWED_ROW))

    cost: Final = _windowed_responses_cost({"background_options": {"completion_window": "8h"}}, call_type=None)

    assert cost == pytest.approx(_WINDOWED_STANDARD_COST * 0.5)


def test_openai_background_completion_window_discount_compounds_with_the_regional_uplift(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "openai/windowed-test", dict(_WINDOWED_ROW))

    cost: Final = _windowed_responses_cost({"background_options": {"completion_window": "8h"}}, data_residency="eu")

    assert cost == pytest.approx(_WINDOWED_STANDARD_COST * 0.5 * 1.5)


def test_a_row_without_completion_window_discounts_bills_a_windowed_call_at_standard(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/windowed-test",
        {field: rate for field, rate in _WINDOWED_ROW.items() if not field.startswith("background_")},
    )

    cost: Final = _windowed_responses_cost({"background_options": {"completion_window": "8h"}})

    assert cost == pytest.approx(_WINDOWED_STANDARD_COST)


@pytest.mark.parametrize(
    ("call_type", "background"),
    [
        pytest.param("aresponses", False, id="foreground_create"),
        pytest.param("acompact_responses", True, id="compact"),
    ],
)
def test_a_completion_window_only_discounts_a_call_the_provider_ran_in_the_background(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, call_type: CallTypesLiteral, background: bool
) -> None:
    """A caller can name a window on a call the provider never runs in the background, and that call is billed at
    Standard, so naming one cannot lower the spend a key is charged."""
    monkeypatch.setitem(litellm.model_cost, "openai/windowed-test", dict(_WINDOWED_ROW))

    cost: Final = _windowed_responses_cost(
        {"background_options": {"completion_window": "8h"}}, call_type=call_type, background=background
    )

    assert cost == pytest.approx(_WINDOWED_STANDARD_COST)


def test_gemini_cache_tokens_details_no_negative_values():
    """Ensure issue #18750 cache details remain non-negative after cost parsing."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    # Scenario from issue #18750: Image + text with explicit caching
    # Real Gemini response structure when using cached content
    completion_response = {
        "usageMetadata": {
            "promptTokenCount": 9660,
            "candidatesTokenCount": 7,
            "totalTokenCount": 9667,
            "cachedContentTokenCount": 9651,
            # Total tokens by modality (includes cached + non-cached)
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 9402},
                {"modality": "IMAGE", "tokenCount": 258},
            ],
            # Breakdown of cached tokens by modality
            "cacheTokensDetails": [
                {"modality": "TEXT", "tokenCount": 9393},
                {"modality": "IMAGE", "tokenCount": 258},
            ],
        }
    }

    usage = VertexGeminiConfig.calculate_usage(completion_response)

    prompt_details: Final = parse_prompt_tokens_details(usage)

    assert usage.prompt_tokens_details.text_tokens == 9402
    assert usage.prompt_tokens_details.image_tokens == 258
    assert usage.prompt_tokens_details.cached_tokens == 9651
    assert usage.prompt_tokens_details.cached_tokens_details == CachedTokensDetails(text_tokens=9393, image_tokens=258)
    assert prompt_details["text_tokens"] == 9
    assert prompt_details["image_tokens"] == 0
    assert prompt_details["text_tokens"] >= 0


def test_gemini_without_cache_tokens_details():
    """
    Test Gemini response without cacheTokensDetails (implicit caching or no cache)

    When cacheTokensDetails is not present, we should use promptTokensDetails as-is
    without subtracting anything.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    completion_response = {
        "usageMetadata": {
            "promptTokenCount": 264,
            "candidatesTokenCount": 15,
            "totalTokenCount": 279,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 6},
                {"modality": "IMAGE", "tokenCount": 258},
            ],
            # No cacheTokensDetails
        }
    }

    usage = VertexGeminiConfig.calculate_usage(completion_response)

    # Should use promptTokensDetails values directly
    assert usage.prompt_tokens_details.text_tokens == 6
    assert usage.prompt_tokens_details.image_tokens == 258
    assert usage.prompt_tokens_details.text_tokens >= 0

    print("✅ Gemini without cacheTokensDetails works correctly")


def test_additional_costs_only_for_azure_ai(_local_model_cost_map):
    """
    Test that _get_additional_costs is only called for azure_ai provider.

    completion_cost() guards the call with `if custom_llm_provider == "azure_ai"`.
    This test verifies that non-azure_ai providers get additional_costs=None
    (reflected by the absence of "additional_costs" in cost_breakdown),
    while azure_ai providers can include additional costs.
    """
    from litellm.cost.shared.provider_costs import get_additional_costs as _get_additional_costs

    # Non-azure_ai providers should return None
    result = _get_additional_costs(
        model="gpt-4o",
        custom_llm_provider="openai",
        prompt_tokens=100,
        completion_tokens=50,
    )
    assert result is None, "Non-azure_ai providers should have no additional costs"

    result = _get_additional_costs(
        model="claude-sonnet-4-20250514",
        custom_llm_provider="anthropic",
        prompt_tokens=100,
        completion_tokens=50,
    )
    assert result is None, "Anthropic should have no additional costs"

    result = _get_additional_costs(
        model="gemini-2.0-flash",
        custom_llm_provider="vertex_ai",
        prompt_tokens=100,
        completion_tokens=50,
    )
    assert result is None, "Vertex AI should have no additional costs"


def test_custom_pricing_applies_cache_read_input_cost():
    """
    Bug 1 reproduction: custom_cost_per_token with cache_read_input_token_cost
    should bill cached prompt tokens at the cache rate, not the full input rate.
    """
    usage = Usage(
        prompt_tokens=6074,
        completion_tokens=285,
        total_tokens=6359,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=3456,
            audio_tokens=0,
        ),
    )

    response = ModelResponse(
        id="test-id",
        created=1234567890,
        model="openai/gpt-5.4",
        object="chat.completion",
        choices=[],
        usage=usage,
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="openai/gpt-5.4",
        custom_llm_provider="openai",
        custom_cost_per_token={
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.000015,
            "cache_read_input_token_cost": 0.00000025,
        },
    )

    expected = (6074 - 3456) * 0.0000025 + 3456 * 0.00000025 + 285 * 0.000015

    assert cost == pytest.approx(expected)


def test_custom_pricing_applies_cache_creation_input_cost_via_prompt_details():
    """
    OpenAI-compatible providers report cache-write tokens under
    prompt_tokens_details.cache_creation_tokens. The custom-pricing helper must
    bill those at cache_creation_input_token_cost, not the full input rate.
    """
    pt_details = PromptTokensDetailsWrapper(cached_tokens=1000, audio_tokens=0)
    pt_details.cache_creation_tokens = 500

    usage = Usage(
        prompt_tokens=4000,
        completion_tokens=100,
        total_tokens=4100,
        prompt_tokens_details=pt_details,
    )

    response = ModelResponse(
        id="test-id",
        created=1234567890,
        model="openai/gpt-5.4",
        object="chat.completion",
        choices=[],
        usage=usage,
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="openai/gpt-5.4",
        custom_llm_provider="openai",
        custom_cost_per_token={
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.000015,
            "cache_read_input_token_cost": 0.00000025,
            "cache_creation_input_token_cost": 0.000003125,
        },
    )

    expected = (4000 - 1000 - 500) * 0.0000025 + 1000 * 0.00000025 + 500 * 0.000003125 + 100 * 0.000015

    assert cost == pytest.approx(expected)


def test_custom_pricing_applies_cache_creation_input_cost_via_cache_write_tokens_alias():
    """
    Some OpenAI-compatible providers (e.g. kimi-k2) emit cache-write tokens as
    `cache_write_tokens` rather than `cache_creation_tokens`. The cost
    calculator must mirror db_spend_update_writer and accept either name —
    otherwise daily aggregation counts the tokens but the per-request cost
    bills them at the full input rate.

    Drives `cost_per_token` directly with a SimpleNamespace usage stub so the
    `cache_write_tokens` alias survives the call (Pydantic's Usage init
    rebuilds prompt_tokens_details and drops dynamic attributes).
    """
    from types import SimpleNamespace

    from litellm.cost.dispatch import cost_per_token

    pt_details = SimpleNamespace(cached_tokens=1000, cache_write_tokens=500)
    usage_stub = SimpleNamespace(
        prompt_tokens=4000,
        completion_tokens=100,
        total_tokens=4100,
        prompt_tokens_details=pt_details,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )

    prompt_cost, completion_cost = cost_per_token(
        model="moonshotai/kimi-k2",
        prompt_tokens=4000,
        completion_tokens=100,
        custom_llm_provider="openai",
        usage_object=usage_stub,
        custom_cost_per_token={
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.000015,
            "cache_read_input_token_cost": 0.00000025,
            "cache_creation_input_token_cost": 0.000003125,
        },
    )

    expected_prompt = (4000 - 1000 - 500) * 0.0000025 + 1000 * 0.00000025 + 500 * 0.000003125
    expected_completion = 100 * 0.000015

    assert prompt_cost == pytest.approx(expected_prompt)
    assert completion_cost == pytest.approx(expected_completion)


# ---------------------------------------------------------------------------
# Bug 2 — db_spend_update_writer cache token extraction helpers.
# ---------------------------------------------------------------------------


def test_extract_cache_read_tokens_anthropic_top_level():
    from litellm.proxy.spend_tracking.savings import extract_cache_read_tokens as _extract_cache_read_tokens

    usage_obj = {
        "prompt_tokens": 100,
        "cache_read_input_tokens": 80,
        "prompt_tokens_details": {"cached_tokens": 80},
    }
    # Anthropic top-level value should win over prompt_tokens_details fallback.
    assert _extract_cache_read_tokens(usage_obj) == 80


def test_extract_cache_read_tokens_openai_compatible_fallback():
    from litellm.proxy.spend_tracking.savings import extract_cache_read_tokens as _extract_cache_read_tokens

    # Anthropic field absent — fall back to prompt_tokens_details.cached_tokens.
    usage_obj = {
        "prompt_tokens": 22583,
        "prompt_tokens_details": {"cached_tokens": 22016},
    }
    assert _extract_cache_read_tokens(usage_obj) == 22016


def test_extract_cache_read_tokens_zero_when_missing():
    from litellm.proxy.spend_tracking.savings import extract_cache_read_tokens as _extract_cache_read_tokens

    assert _extract_cache_read_tokens({}) == 0
    assert _extract_cache_read_tokens({"cache_read_input_tokens": None}) == 0
    assert _extract_cache_read_tokens({"prompt_tokens_details": {"cached_tokens": None}}) == 0


def test_extract_cache_creation_tokens_anthropic_top_level():
    from litellm.proxy.spend_tracking.savings import extract_cache_creation_tokens as _extract_cache_creation_tokens

    usage_obj = {
        "prompt_tokens": 100,
        "cache_creation_input_tokens": 50,
        "prompt_tokens_details": {"cache_write_tokens": 50},
    }
    # Anthropic top-level should short-circuit the fallback.
    assert _extract_cache_creation_tokens(usage_obj) == 50


def test_extract_cache_creation_tokens_openai_cache_write_alias():
    from litellm.proxy.spend_tracking.savings import extract_cache_creation_tokens as _extract_cache_creation_tokens

    # kimi-k2 emits cache_write_tokens.
    usage_obj = {
        "prompt_tokens": 1000,
        "prompt_tokens_details": {"cache_write_tokens": 200},
    }
    assert _extract_cache_creation_tokens(usage_obj) == 200


def test_extract_cache_creation_tokens_openai_cache_creation_alias():
    from litellm.proxy.spend_tracking.savings import extract_cache_creation_tokens as _extract_cache_creation_tokens

    # Other OpenAI-compatible providers emit cache_creation_tokens.
    usage_obj = {
        "prompt_tokens": 1000,
        "prompt_tokens_details": {"cache_creation_tokens": 300},
    }
    assert _extract_cache_creation_tokens(usage_obj) == 300


def test_extract_cache_creation_tokens_zero_when_missing():
    from litellm.proxy.spend_tracking.savings import extract_cache_creation_tokens as _extract_cache_creation_tokens

    assert _extract_cache_creation_tokens({}) == 0
    assert _extract_cache_creation_tokens({"cache_creation_input_tokens": None}) == 0
    assert _extract_cache_creation_tokens({"prompt_tokens_details": {"cache_write_tokens": None}}) == 0


def test_custom_pricing_anthropic_style_cache_tokens_not_double_counted():
    """
    Anthropic providers report cache tokens at the top level of Usage, and
    `prompt_tokens` EXCLUDES them. The helper expects `prompt_tokens` to
    include cache tokens, so cost_per_token must adjust before invoking it —
    otherwise regular_prompt_tokens goes negative and clamps to 0.
    """
    usage = Usage(
        prompt_tokens=2000,
        completion_tokens=100,
        total_tokens=2100,
        cache_read_input_tokens=1500,
        cache_creation_input_tokens=300,
    )

    response = ModelResponse(
        id="test-id",
        created=1234567890,
        model="anthropic/claude-3-5-sonnet",
        object="chat.completion",
        choices=[],
        usage=usage,
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="anthropic/claude-3-5-sonnet",
        custom_llm_provider="anthropic",
        custom_cost_per_token={
            "input_cost_per_token": 0.000003,
            "output_cost_per_token": 0.000015,
            "cache_read_input_token_cost": 0.0000003,
            "cache_creation_input_token_cost": 0.00000375,
        },
    )

    # Anthropic prompt_tokens=2000 excludes cache. After normalization the
    # helper sees 2000 + 1500 + 300 = 3800, of which 2000 are uncached.
    expected = 2000 * 0.000003 + 1500 * 0.0000003 + 300 * 0.00000375 + 100 * 0.000015

    assert cost == pytest.approx(expected)


def test_custom_pricing_without_cache_keys_preserves_legacy_behavior():
    """
    Backward compatibility: when custom_cost_per_token omits both cache rates,
    cached tokens must be billed at input_cost_per_token (matching the pre-fix
    behavior) so existing callers see no change.
    """
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=400,
            audio_tokens=0,
        ),
    )

    response = ModelResponse(
        id="test-id",
        created=1234567890,
        model="openai/gpt-5.4",
        object="chat.completion",
        choices=[],
        usage=usage,
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="openai/gpt-5.4",
        custom_llm_provider="openai",
        custom_cost_per_token={
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.000015,
        },
    )

    # All 1000 prompt tokens billed at input rate, regardless of cached_tokens.
    expected = 1000 * 0.0000025 + 100 * 0.000015

    assert cost == pytest.approx(expected)


def test_completion_cost_logs_the_rates_it_billed_at(monkeypatch):
    """A caller reporting the cost lines beside their per-token rates reads both off this one call.
    completion_cost infers the provider, and xai's inclusive tier thresholds put a request sitting
    exactly on 200k at the tier rate, which a lookup made without that inferred provider would miss.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setitem(
        litellm.model_cost,
        "xai/tiered-model",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
            "cache_read_input_token_cost": 3e-7,
            "input_cost_per_token_above_200k_tokens": 6e-6,
            "output_cost_per_token_above_200k_tokens": 3e-5,
            "cache_read_input_token_cost_above_200k_tokens": 6e-7,
            "litellm_provider": "xai",
            "mode": "chat",
        },
    )
    logging_obj = Logging(
        model="xai/tiered-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="billed-rates",
        function_id="f",
    )
    usage = Usage(
        prompt_tokens=200_000,
        completion_tokens=1_000,
        total_tokens=201_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=100_000),
    )

    litellm.completion_cost(
        completion_response=ModelResponse(model="xai/tiered-model", usage=usage),
        model="xai/tiered-model",
        custom_llm_provider=None,
        litellm_logging_obj=logging_obj,
    )

    rates = logging_obj.billed_token_rates
    assert rates is not None
    assert rates.input_cost_per_token == pytest.approx(6e-6)
    assert rates.cache_read_input_token_cost == pytest.approx(6e-7)
    assert logging_obj.cost_breakdown["cache_read_cost"] == pytest.approx(100_000 * rates.cache_read_input_token_cost)
    assert logging_obj.cost_breakdown["output_cost"] == pytest.approx(1_000 * rates.output_cost_per_token)


def test_completion_cost_logs_cache_and_reasoning_breakdown_for_custom_pricing():
    """
    A custom-priced deployment bills cache tokens at its custom cache rates, but the
    breakdown stored for the spend logs carried no cache or reasoning lines for it.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import CompletionTokensDetailsWrapper, CostPerToken

    logging_obj = Logging(
        model="openai/onprem-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="custom-pricing-breakdown",
        function_id="f",
    )
    response = ModelResponse(
        model="openai/onprem-model",
        usage=Usage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800, cache_creation_tokens=100),
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200),
        ),
    )

    total = completion_cost(
        completion_response=response,
        model="openai/onprem-model",
        custom_llm_provider="openai",
        custom_cost_per_token=CostPerToken(
            input_cost_per_token=1e-6,
            output_cost_per_token=2e-6,
            cache_read_input_token_cost=1e-7,
            cache_creation_input_token_cost=1.25e-6,
        ),
        litellm_logging_obj=logging_obj,
    )

    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown["cache_read_cost"] == pytest.approx(800 * 1e-7)
    assert logging_obj.cost_breakdown["cache_creation_cost"] == pytest.approx(100 * 1.25e-6)
    assert logging_obj.cost_breakdown["reasoning_cost"] == pytest.approx(200 * 2e-6)
    assert logging_obj.cost_breakdown["input_cost"] == pytest.approx(100 * 1e-6 + 800 * 1e-7 + 100 * 1.25e-6), (
        "input_cost carries the cache read and cache write costs, so adding them to it double counts"
    )
    assert logging_obj.cost_breakdown["input_cost"] + logging_obj.cost_breakdown["output_cost"] == pytest.approx(total)
    assert total == pytest.approx(100 * 1e-6 + 800 * 1e-7 + 100 * 1.25e-6 + 500 * 2e-6)


@pytest.mark.parametrize("custom_llm_provider", ["together_ai", "openai", "anthropic", "bedrock", "azure"])
def test_cost_per_token_per_second_pricing(monkeypatch, custom_llm_provider: str):
    """
    Models priced by input/output duration rates with no per-token rates
    must be billed as cost_per_second * response_time_ms / 1000 in cost_per_token,
    using only the input rate even when both are set, whether or not the provider has its own calculator.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model = f"test-per-second-pricing-{custom_llm_provider}"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_second": 0.02,
                "output_cost_per_second": 0.04,
                "litellm_provider": custom_llm_provider,
                "mode": "chat",
            }
        }
    )

    prompt_cost, completion_cost_value = cost_per_token(
        model=model,
        custom_llm_provider=custom_llm_provider,
        prompt_tokens=10,
        completion_tokens=20,
        response_time_ms=1500.0,
    )

    assert (prompt_cost, completion_cost_value) == pytest.approx((0.02 * 1.5, 0.0))


def test_azure_chat_uses_token_rates_when_output_cost_per_second_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model: Final = "test-azure-chat-token-and-output-second-pricing"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "output_cost_per_second": 0.4,
                "litellm_provider": "azure",
                "mode": "chat",
            }
        }
    )

    cost: Final = cost_per_token(
        model=model,
        custom_llm_provider="azure",
        prompt_tokens=10,
        completion_tokens=20,
        response_time_ms=1500.0,
    )

    assert cost == pytest.approx((10 * 1e-6, 20 * 2e-6))


def test_cost_per_token_ignores_cost_per_second_when_token_pricing_is_set(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model = "test-token-and-per-second-pricing-model"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cost_per_second": 0.02,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )

    prompt_cost, completion_cost_value = cost_per_token(
        model=model,
        custom_llm_provider="openai",
        prompt_tokens=10,
        completion_tokens=20,
        response_time_ms=1500.0,
    )

    assert prompt_cost == pytest.approx(10 * 1e-6)
    assert completion_cost_value == pytest.approx(20 * 2e-6)


@pytest.mark.parametrize(
    ("pricing_fields", "expected_rate"),
    [
        ({"cost_per_second": 0.02}, 0.02),
        ({"output_cost_per_second": 0.04}, 0.04),
        (
            {"cost_per_second": 0.05, "input_cost_per_second": 0.02, "output_cost_per_second": 0.04},
            0.05,
        ),
        ({"input_cost_per_second": 0.02}, 0.02),
    ],
)
def test_cost_per_token_resolves_per_second_rate_precedence(
    monkeypatch, pricing_fields: dict[str, float], expected_rate: float
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model: Final = "test-chat-per-second-rate-precedence"
    entry: Final = {**pricing_fields, "litellm_provider": "together_ai", "mode": "chat"}
    litellm.register_model(model_cost={model: entry})

    assert cost_per_token(
        model=model,
        custom_llm_provider="together_ai",
        prompt_tokens=10,
        completion_tokens=20,
        response_time_ms=1500.0,
    ) == pytest.approx((expected_rate * 1.5, 0.0))


def test_completion_cost_prefers_a_direct_row_over_the_together_size_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    model: Final = "openrouter/togethercomputer/direct-row-4b"
    litellm.register_model(
        model_cost={
            model: {
                "input_cost_per_token": 3e-08,
                "output_cost_per_token": 0.0,
                "litellm_provider": "openrouter",
                "mode": "chat",
            }
        }
    )
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=100, completion_tokens=0, total_tokens=100))

    assert litellm.completion_cost(completion_response=response, custom_llm_provider="openrouter") == pytest.approx(
        100 * 3e-08
    )


def _logging_obj_with_call_window(duration_ms: float) -> Logging:
    start_time: Final = datetime.datetime(2026, 9, 21, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=start_time,
        litellm_call_id="per-second-call-window",
        function_id="f",
    )
    logging_obj.model_call_details["start_time"] = start_time
    logging_obj.model_call_details["end_time"] = start_time + datetime.timedelta(milliseconds=duration_ms)
    return logging_obj


@pytest.mark.parametrize(
    ("stamped_response_ms", "total_time", "logged_duration_ms", "expected_seconds"),
    [(None, 0.0, 1500.0, 1.5), (3000.0, 0.0, 1500.0, 3.0), (None, 2500.0, 1500.0, 2.5), (3000.0, 2500.0, 1500.0, 3.0)],
)
def test_completion_cost_per_second_deployment_bills_the_call_duration(
    monkeypatch,
    stamped_response_ms: float | None,
    total_time: float,
    logged_duration_ms: float,
    expected_seconds: float,
):
    """
    A deployment priced only per second bills the stamped ``_response_ms`` when there is one,
    then the caller's explicit ``total_time``, and the logging object's start/end window otherwise
    (a streamed response is never stamped).
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    deployment_id = "per-second-openai-deployment"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "input_cost_per_second": 0.02,
                "output_cost_per_second": 0.04,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )
    response = ModelResponse(
        model="gpt-5.4-nano",
        usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )
    response._response_ms = stamped_response_ms

    cost = completion_cost(
        completion_response=response,
        model="openai/gpt-5.4-nano",
        custom_llm_provider="openai",
        custom_pricing=True,
        router_model_id=deployment_id,
        total_time=total_time,
        litellm_logging_obj=_logging_obj_with_call_window(logged_duration_ms),
    )

    assert cost == pytest.approx(0.02 * expected_seconds)


@pytest.mark.parametrize("mode", ["audio_speech", "video_generation", "realtime"])
def test_cost_per_token_leaves_media_second_rates_to_their_dedicated_paths(monkeypatch, mode: str):
    """
    A media-mode entry's per-second rates price audio or video seconds, which the dedicated
    transcription, speech, video, and realtime paths bill from the media itself, so a call that
    reaches the generic path with only a wall-clock duration must not bill them.
    """
    model = f"test-media-per-second-{mode}"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_second": 0.02, "output_cost_per_second": 0.4, "litellm_provider": "openai", "mode": mode},
    )

    assert cost_per_token(model=model, custom_llm_provider="openai", response_time_ms=2000.0) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("audio_seconds", "expected_cost"),
    [(0.0, (0.04, 0.0)), (60.0, (1.2, 0.0))],
    ids=["no_audio_length_bills_request_time", "audio_length_bills_audio_seconds"],
)
def test_cost_per_token_bills_transcription_second_rates(
    monkeypatch: pytest.MonkeyPatch, audio_seconds: float, expected_cost: tuple[float, float]
) -> None:
    model: Final = "test-transcription-per-second"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_second": 0.02, "litellm_provider": "deepgram", "mode": "audio_transcription"},
    )

    assert cost_per_token(
        model=model,
        custom_llm_provider="deepgram",
        response_time_ms=2000.0,
        audio_transcription_file_duration=audio_seconds,
    ) == pytest.approx(expected_cost)


def test_completion_cost_video_status_poll_bills_nothing_on_a_per_second_video_model(monkeypatch):
    """
    Polling a video job returns a ``VideoObject`` with no stamped duration, so the cost path falls
    back to the logging object's call window; on a video model priced per output second that
    window must not be billed, or every status poll would charge for the seconds it took to answer.
    """
    model = "test-veo-per-second-poll"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"output_cost_per_second": 0.4, "litellm_provider": "vertex_ai", "mode": "video_generation"},
    )
    video = VideoObject(id="video_1", object="video", status="completed", model=model, progress=100)

    cost = completion_cost(
        completion_response=video,
        model=model,
        custom_llm_provider="vertex_ai",
        call_type=CallTypes.video_retrieve.value,
        litellm_logging_obj=_logging_obj_with_call_window(2000.0),
    )

    assert cost == 0.0


def _batch_cache_usage() -> Usage:
    return Usage(
        prompt_tokens=11000,
        completion_tokens=200,
        total_tokens=11200,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=8000,
            cache_creation_tokens=2000,
            text_tokens=1000,
        ),
        cache_creation_input_tokens=2000,
        cache_read_input_tokens=8000,
    )


def test_batch_cost_calculator_vertex_regional_costs_uplift_over_global(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Regression for https://github.com/BerriAI/litellm/issues/46880: a Vertex batch
    on a regional location must cost the global batch times the model's
    regional_endpoint_uplift_multiplier, the same invariant the online path keeps.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    usage = Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000)
    global_prompt, global_completion = batch_cost_calculator(
        usage=usage, model="gemini-3.5-flash", custom_llm_provider="vertex_ai", vertex_location="global"
    )
    regional_prompt, regional_completion = batch_cost_calculator(
        usage=usage, model="gemini-3.5-flash", custom_llm_provider="vertex_ai", vertex_location="us-central1"
    )

    uplift = litellm.get_model_info("vertex_ai/gemini-3.5-flash")["regional_endpoint_uplift_multiplier"]
    assert global_prompt + global_completion > 0
    assert regional_prompt == pytest.approx(global_prompt * uplift, rel=1e-9)
    assert regional_completion == pytest.approx(global_completion * uplift, rel=1e-9)


def test_batch_cost_calculator_prices_multimodal_tokens_at_modality_rates():
    model_info: ModelInfo = {
        "input_cost_per_token_batches": 1e-7,
        "input_cost_per_audio_token_batches": 3.25e-6,
        "input_cost_per_image_token_batches": 2.25e-7,
        "input_cost_per_video_token_batches": 6e-6,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=64,
            image_tokens=10,
            video_tokens=6,
        ),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage,
        model="gemini-embedding-2",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(20 * 1e-7 + 64 * 3.25e-6 + 10 * 2.25e-7 + 6 * 6e-6)


def test_batch_cost_calculator_falls_back_to_text_batch_rate_for_modalities():
    model_info: ModelInfo = {"input_cost_per_token_batches": 1e-7}
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=64),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage,
        model="gemini-embedding-2",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(100 * 1e-7)


def _cached_audio_batch_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=1000, audio_tokens=1000, cached_tokens_details=CachedTokensDetails(audio_tokens=1000)
        ),
    )


def _cached_text_batch_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=1000),
    )


@pytest.mark.parametrize(
    ("audio_batch_cache_price", "usage", "expected_rate"),
    [
        pytest.param(None, _cached_audio_batch_usage(), 1e-7, id="cached-audio-bills-the-standard-audio-cache-price"),
        pytest.param(None, _cached_text_batch_usage(), 3e-8, id="cached-text-bills-the-standard-cache-price"),
        pytest.param(8e-8, _cached_audio_batch_usage(), 8e-8, id="an-explicit-audio-batch-cache-price-still-wins"),
    ],
)
def test_batch_cost_calculator_bills_cached_tokens_at_the_standard_cache_price_when_the_row_has_no_batch_cache_price(
    audio_batch_cache_price: float | None, usage: Usage, expected_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 3e-7,
        "input_cost_per_audio_token": 1e-6,
        "cache_read_input_token_cost": 3e-8,
        "cache_read_input_audio_token_cost": 1e-7,
        "input_cost_per_token_batches": 1.5e-7,
        "input_cost_per_audio_token_batches": 5e-7,
        "cache_read_input_audio_token_cost_batches": audio_batch_cache_price,
    }

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="gemini-2.5-flash", custom_llm_provider="vertex_ai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(1000 * expected_rate)


def _text_batch_prices() -> ModelInfo:
    return {"input_cost_per_token": 3e-7, "input_cost_per_token_batches": 1.5e-7}


def _uncached_audio_batch_usage(prompt_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=1000),
    )


@pytest.mark.parametrize(
    ("audio_prices", "expected_audio_rate"),
    [
        pytest.param({"input_cost_per_audio_token": 1e-6}, 5e-7, id="missing-audio-batch-price-halves-standard-audio"),
        pytest.param(
            {"input_cost_per_audio_token": 1e-6, "input_cost_per_audio_token_batches": None},
            5e-7,
            id="null-audio-batch-price-halves-standard-audio",
        ),
        pytest.param(
            {"input_cost_per_audio_token": 1e-6, "input_cost_per_audio_token_batches": 4e-7},
            4e-7,
            id="explicit-audio-batch-price-wins",
        ),
        pytest.param(
            {"input_cost_per_audio_token": 1e-6, "input_cost_per_audio_token_batches": 0.0},
            0.0,
            id="explicit-zero-audio-batch-price-wins",
        ),
        pytest.param({"input_cost_per_audio_token": 0.0}, 0.0, id="zero-standard-audio-price-halves-to-zero"),
        pytest.param(
            {"input_cost_per_audio_token_batches": 4e-7}, 4e-7, id="audio-batch-price-without-standard-audio-price"
        ),
        pytest.param({}, 1.5e-7, id="no-audio-prices-bill-the-text-batch-price"),
        pytest.param(
            {"input_cost_per_audio_token": None, "input_cost_per_audio_token_batches": None},
            1.5e-7,
            id="null-audio-prices-bill-the-text-batch-price",
        ),
    ],
)
def test_batch_cost_calculator_falls_back_to_half_the_standard_audio_price_for_uncached_audio(
    audio_prices: ModelInfo, expected_audio_rate: float
) -> None:
    model_info: Final[ModelInfo] = {**_text_batch_prices(), **audio_prices}

    prompt_cost, _ = batch_cost_calculator(
        usage=_uncached_audio_batch_usage(1000),
        model="gemini-2.5-flash",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(1000 * expected_audio_rate)


@pytest.mark.parametrize(
    ("audio_prices", "prompt_tokens", "expected_audio_rate"),
    [
        pytest.param(
            {"input_cost_per_audio_token": 1e-6, "input_cost_per_audio_token_above_200k_tokens": 4e-6},
            200_000,
            5e-7,
            id="at-threshold-halves-base-standard-audio",
        ),
        pytest.param(
            {"input_cost_per_audio_token": 1e-6, "input_cost_per_audio_token_above_200k_tokens": 4e-6},
            200_001,
            2e-6,
            id="above-threshold-halves-tiered-standard-audio",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token": 1e-6,
                "input_cost_per_audio_token_above_200k_tokens": 4e-6,
                "input_cost_per_audio_token_above_200k_tokens_batches": 2.5e-7,
            },
            200_001,
            2.5e-7,
            id="above-threshold-explicit-tiered-audio-batch-price-wins",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token": 1e-6,
                "input_cost_per_audio_token_above_200k_tokens": 4e-6,
                "input_cost_per_audio_token_above_200k_tokens_batches": 2.5e-7,
            },
            1000,
            5e-7,
            id="below-threshold-with-only-tiered-audio-batch-price-halves-base-standard-audio",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token": 1e-6,
                "input_cost_per_audio_token_above_200k_tokens": 4e-6,
                "input_cost_per_audio_token_batches": 4e-7,
            },
            200_001,
            4e-7,
            id="above-threshold-flat-audio-batch-price-wins-over-tiered-standard-audio",
        ),
    ],
)
def test_batch_cost_calculator_uncached_audio_fallback_follows_the_audio_price_tier(
    audio_prices: ModelInfo, prompt_tokens: int, expected_audio_rate: float
) -> None:
    model_info: Final[ModelInfo] = {**_text_batch_prices(), **audio_prices}

    prompt_cost, _ = batch_cost_calculator(
        usage=_uncached_audio_batch_usage(prompt_tokens),
        model="gemini-2.5-flash",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - 1000) * 1.5e-7 + 1000 * expected_audio_rate)


def test_batch_cost_calculator_halves_only_uncached_audio_in_a_mixed_modality_prompt() -> None:
    model_info: Final[ModelInfo] = {
        **_text_batch_prices(),
        "input_cost_per_audio_token": 1e-6,
        "input_cost_per_image_token": 2e-6,
        "input_cost_per_video_token": 3e-6,
        "cache_read_input_token_cost": 3e-8,
        "cache_read_input_audio_token_cost": 1e-7,
    }
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=300,
            image_tokens=100,
            video_tokens=100,
            cached_tokens=100,
            cached_tokens_details=CachedTokensDetails(audio_tokens=100),
        ),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="gemini-2.5-flash", custom_llm_provider="vertex_ai", model_info=model_info
    )

    text_cost: Final = 500 * 1.5e-7
    uncached_audio_cost: Final = 200 * 5e-7
    image_and_video_cost: Final = 200 * 1.5e-7
    cached_audio_cost: Final = 100 * 1e-7
    assert prompt_cost == pytest.approx(text_cost + uncached_audio_cost + image_and_video_cost + cached_audio_cost)


@pytest.mark.parametrize(
    ("audio_batch_prices", "prompt_tokens", "expected_audio_rate"),
    [
        pytest.param({}, 199_999, 5e-7, id="below-threshold-halves-base-standard-audio"),
        pytest.param({}, 200_000, 2e-6, id="at-inclusive-threshold-halves-tiered-standard-audio"),
        pytest.param({}, 200_001, 2e-6, id="above-threshold-halves-tiered-standard-audio"),
        pytest.param(
            {"input_cost_per_audio_token_batches": 4e-7},
            200_000,
            4e-7,
            id="at-inclusive-threshold-explicit-audio-batch-price-wins",
        ),
        pytest.param(
            {"input_cost_per_audio_token_above_200k_tokens_batches": 8e-7},
            199_999,
            5e-7,
            id="below-threshold-upper-only-audio-batch-price-halves-base-standard-audio",
        ),
        pytest.param(
            {"input_cost_per_audio_token_above_200k_tokens_batches": 8e-7},
            200_000,
            8e-7,
            id="at-inclusive-threshold-upper-only-audio-batch-price-wins",
        ),
        pytest.param(
            {"input_cost_per_audio_token_above_200k_tokens_batches": 8e-7},
            200_001,
            8e-7,
            id="above-threshold-upper-only-audio-batch-price-wins",
        ),
        pytest.param(
            {"input_cost_per_audio_token_above_200k_tokens_batches": 0.0},
            200_000,
            0.0,
            id="at-inclusive-threshold-upper-only-zero-audio-batch-price-wins",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token_batches": 4e-7,
                "input_cost_per_audio_token_above_200k_tokens_batches": 8e-7,
            },
            200_000,
            4e-7,
            id="at-threshold-flat-and-upper-audio-batch-prices-keep-the-flat-price",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token_batches": 4e-7,
                "input_cost_per_audio_token_above_200k_tokens_batches": 8e-7,
            },
            200_001,
            8e-7,
            id="above-threshold-flat-and-upper-audio-batch-prices-use-the-upper-price",
        ),
        pytest.param(
            {
                "input_cost_per_audio_token_batches": 0.0,
                "input_cost_per_audio_token_above_200k_tokens_batches": 8e-7,
            },
            200_000,
            0.0,
            id="at-threshold-zero-flat-and-upper-audio-batch-prices-keep-the-zero-flat-price",
        ),
    ],
)
def test_batch_cost_calculator_uncached_audio_fallback_uses_the_providers_inclusive_audio_threshold(
    audio_batch_prices: ModelInfo, prompt_tokens: int, expected_audio_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        **_text_batch_prices(),
        "input_cost_per_audio_token": 1e-6,
        "input_cost_per_audio_token_above_200k_tokens": 4e-6,
        **audio_batch_prices,
    }

    prompt_cost, _ = batch_cost_calculator(
        usage=_uncached_audio_batch_usage(prompt_tokens),
        model="grok-4",
        custom_llm_provider="xai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - 1000) * 1.5e-7 + 1000 * expected_audio_rate)


def test_batch_cost_calculator_without_a_text_batch_price_keeps_halving_the_text_price_for_audio() -> None:
    model_info: Final[ModelInfo] = {"input_cost_per_token": 3e-7, "input_cost_per_audio_token": 1e-6}

    prompt_cost, _ = batch_cost_calculator(
        usage=_uncached_audio_batch_usage(1000),
        model="gemini-2.5-flash",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(1000 * 1.5e-7)


def _cached_image_batch_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=1000, image_tokens=1000, cached_tokens_details=CachedTokensDetails(image_tokens=1000)
        ),
    )


@pytest.mark.parametrize(
    ("image_batch_cache_price", "text_batch_cache_price", "expected_rate"),
    [
        pytest.param(1e-6, 6.25e-7, 1e-6, id="the-batch-cached-image-price-wins"),
        pytest.param(None, 6.25e-7, 6.25e-7, id="without-it-cached-images-bill-the-batch-cache-price"),
        pytest.param(
            None, None, 2e-6, id="without-any-batch-cache-price-cached-images-bill-the-standard-image-cache-price"
        ),
    ],
)
def test_batch_cost_calculator_bills_cached_image_tokens_at_the_batch_cached_image_price(
    image_batch_cache_price: float | None, text_batch_cache_price: float | None, expected_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 5e-6,
            "input_cost_per_image_token": 8e-6,
            "cache_read_input_token_cost": 1.25e-6,
            "cache_read_input_image_token_cost": 2e-6,
            "input_cost_per_token_batches": 2.5e-6,
            "input_cost_per_image_token_batches": 4e-6,
            "cache_read_input_token_cost_batches": text_batch_cache_price,
            "cache_read_input_image_token_cost_batches": image_batch_cache_price,
        },
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=_cached_image_batch_usage(), model="gpt-image-2", custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(1000 * expected_rate)


_COST_MAP_ROWS: Final = TypeAdapter(dict[str, dict[str, object]])


def _rows_with_a_batch_cached_image_price() -> tuple[tuple[str, str, float, ModelInfo], ...]:
    rows: Final = _COST_MAP_ROWS.validate_json(
        Path(litellm.__file__).with_name("model_prices_and_context_window_backup.json").read_bytes()
    )
    return tuple(
        (name, str(entry["litellm_provider"]), rate, cast(ModelInfo, entry))
        for name, entry in rows.items()
        if isinstance(rate := entry.get("cache_read_input_image_token_cost_batches"), float)
    )


def _batch_cached_image_cost(name: str, provider: str, entry: ModelInfo) -> float:
    return batch_cost_calculator(_cached_image_batch_usage(), name, provider, model_info=entry)[0]


@pytest.mark.parametrize(
    ("usage", "modality_batch_cache_key"),
    [
        pytest.param(_cached_audio_batch_usage(), "cache_read_input_audio_token_cost_batches", id="cached-audio"),
        pytest.param(_cached_image_batch_usage(), "cache_read_input_image_token_cost_batches", id="cached-image"),
    ],
)
def test_batch_cost_calculator_bills_cached_modality_tokens_at_their_batch_cache_price_without_a_text_cache_price(
    usage: Usage, modality_batch_cache_key: str
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 5e-6,
            "input_cost_per_audio_token": 8e-6,
            "input_cost_per_image_token": 8e-6,
            "input_cost_per_token_batches": 2.5e-6,
            "input_cost_per_audio_token_batches": 4e-6,
            "input_cost_per_image_token_batches": 4e-6,
            modality_batch_cache_key: 1e-6,
        },
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="gpt-image-2", custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(1000 * 1e-6)


@pytest.mark.parametrize(
    ("usage", "modality_cache_key", "expected_prompt_cost"),
    [
        pytest.param(
            _cached_audio_batch_usage(),
            "cache_read_input_audio_token_cost_batches",
            1000 * 1e-6,
            id="cached-audio-batch-price",
        ),
        pytest.param(
            _cached_image_batch_usage(),
            "cache_read_input_image_token_cost_batches",
            1000 * 1e-6,
            id="cached-image-batch-price",
        ),
        pytest.param(
            _cached_audio_batch_usage(),
            "cache_read_input_audio_token_cost",
            1000 * 1e-6 / 2,
            id="cached-audio-standard-price-halved",
        ),
        pytest.param(
            _cached_image_batch_usage(),
            "cache_read_input_image_token_cost",
            1000 * 1e-6 / 2,
            id="cached-image-standard-price-halved",
        ),
    ],
)
def test_batch_cost_calculator_half_price_fallback_bills_cached_modality_tokens_at_their_own_cache_price(
    usage: Usage, modality_cache_key: str, expected_prompt_cost: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 5e-6,
            "cache_read_input_token_cost": 2.5e-6,
            modality_cache_key: 1e-6,
        },
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="gpt-image-2", custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(expected_prompt_cost)


def test_batch_cached_image_tokens_bill_the_rows_batch_cached_image_price_on_every_row_that_has_one() -> None:
    rows: Final = _rows_with_a_batch_cached_image_price()
    assert rows, "no cost map row prices Batch cached image input"

    mispriced: Final = tuple(
        (name, _batch_cached_image_cost(name, provider, entry), 1000 * rate)
        for name, provider, rate, entry in rows
        if _batch_cached_image_cost(name, provider, entry) != pytest.approx(1000 * rate)
    )

    assert mispriced == ()


def test_batch_cost_calculator_bills_long_context_cached_tokens_at_the_standard_long_context_cache_price() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1.25e-6,
        "input_cost_per_token_above_200k_tokens": 2.5e-6,
        "cache_read_input_token_cost": 1.25e-7,
        "cache_read_input_token_cost_above_200k_tokens": 2.5e-7,
        "input_cost_per_token_batches": 6.25e-7,
        "input_cost_per_token_above_200k_tokens_batches": 1.25e-6,
    }
    usage: Final = Usage(
        prompt_tokens=300_000,
        completion_tokens=0,
        total_tokens=300_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=300_000),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model="gemini-2.5-pro", custom_llm_provider="vertex_ai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(300_000 * 2.5e-7)


def _batch_and_standard_cached_audio_cost(model: str, provider: str) -> tuple[str, float, float]:
    batch_prompt_cost, _ = batch_cost_calculator(_cached_audio_batch_usage(), model, provider)
    standard_prompt_cost, _ = litellm.cost_per_token(
        model=model, custom_llm_provider=provider, usage_object=_cached_audio_batch_usage()
    )
    return model, batch_prompt_cost, standard_prompt_cost


def test_batch_cached_audio_never_costs_more_than_standard_on_any_row_with_a_batch_input_price(
    _local_model_cost_map: None,
) -> None:
    rows: Final = tuple(
        (name, entry["litellm_provider"])
        for name, entry in litellm.model_cost.items()
        if isinstance(entry, dict)
        and entry.get("input_cost_per_token_batches") is not None
        and entry.get("cache_read_input_audio_token_cost") is not None
    )
    assert rows, "no cost map row prices both Batch input and Standard cached audio"

    costs: Final = tuple(_batch_and_standard_cached_audio_cost(name, provider) for name, provider in rows)
    overpriced: Final = tuple(cost for cost in costs if cost[1] > cost[2])

    assert overpriced == ()


@pytest.mark.parametrize(
    ("image_batch_rate", "image_tokens", "expected_completion_cost"),
    (
        (5e-5, 80, 0.00408),
        (None, 80, 0.00328),
        (5e-5, 140, 0.006),
    ),
)
def test_batch_cost_calculator_prices_image_completion_tokens_at_image_batch_rate(
    image_batch_rate: float | None, image_tokens: int, expected_completion_cost: float
) -> None:
    model_info: Final[ModelInfo] = (
        {
            "output_cost_per_token_batches": 2e-6,
            "output_cost_per_image_token": 8e-5,
            "output_cost_per_image_token_batches": image_batch_rate,
        }
        if image_batch_rate is not None
        else {
            "output_cost_per_token_batches": 2e-6,
            "output_cost_per_image_token": 8e-5,
        }
    )
    usage: Final = Usage(
        prompt_tokens=0,
        completion_tokens=120,
        total_tokens=120,
        completion_tokens_details=CompletionTokensDetailsWrapper(image_tokens=image_tokens),
    )

    costs: Final = batch_cost_calculator(
        usage=usage,
        model="gemini-nano-banana-2.1",
        custom_llm_provider="vertex_ai",
        model_info=model_info,
    )

    assert costs[1] == pytest.approx(expected_completion_cost)


def test_batch_cost_calculator_merges_image_only_deployment_rate_with_global_pricing(
    _local_model_cost_map: None,
) -> None:
    model: Final = "gemini/gemini-3-pro-image"
    global_model_info: Final = litellm.get_model_info(model=model, custom_llm_provider="gemini")
    input_batch_rate: Final = global_model_info["input_cost_per_token_batches"]
    output_batch_rate: Final = global_model_info["output_cost_per_token_batches"]
    global_image_batch_rate: Final = global_model_info["output_cost_per_image_token_batches"]
    assert input_batch_rate is not None
    assert output_batch_rate is not None
    assert global_image_batch_rate is not None

    deployment_image_batch_rate: Final = 1e-6
    assert deployment_image_batch_rate != global_image_batch_rate

    text_tokens: Final = 300
    image_tokens: Final = 200
    usage: Final = Usage(
        prompt_tokens=1_000,
        completion_tokens=text_tokens + image_tokens,
        total_tokens=1_500,
        completion_tokens_details=CompletionTokensDetailsWrapper(image_tokens=image_tokens),
    )
    model_info: Final = ModelInfo(output_cost_per_image_token_batches=deployment_image_batch_rate)

    prompt_cost, completion_cost = batch_cost_calculator(
        usage=usage,
        model=model,
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    assert prompt_cost > 0
    assert completion_cost > 0
    assert prompt_cost == pytest.approx(usage.prompt_tokens * input_batch_rate)
    expected_completion_cost: Final = text_tokens * output_batch_rate + image_tokens * deployment_image_batch_rate
    global_rate_completion_cost: Final = text_tokens * output_batch_rate + image_tokens * global_image_batch_rate
    assert completion_cost == pytest.approx(expected_completion_cost)
    assert completion_cost != pytest.approx(global_rate_completion_cost)


def test_batch_cost_calculator_prices_cache_creation_tokens_at_cache_write_rate():
    """
    LIT-4008 regression: anthropic batch usage is dominated by cache tokens.
    Cache creation tokens must be priced at cache_creation_input_token_cost / 2,
    not folded into the base input rate, and must not also be billed as base
    input tokens.
    """
    from litellm.cost.batch.calculator import batch_cost_calculator

    model_info: ModelInfo = {
        "supported_openai_params": [],
        "input_cost_per_token": 3e-6,
        "output_cost_per_token": 15e-6,
        "cache_read_input_token_cost": 3e-7,
        "cache_creation_input_token_cost": 3.75e-6,
    }
    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=_batch_cache_usage(),
        model="claude-sonnet-4-5-20250929",
        custom_llm_provider="anthropic",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx((1000 * 3e-6 + 8000 * 3e-7 + 2000 * 3.75e-6) / 2)
    assert completion_cost_value == pytest.approx(200 * 15e-6 / 2)


@pytest.mark.parametrize("input_rate", (3e-6, 0.0))
@pytest.mark.parametrize(
    ("cache_pricing", "expected_write_rate"),
    [
        pytest.param({}, None, id="missing"),
        pytest.param({"cache_creation_input_token_cost": None}, None, id="null"),
        pytest.param({"cache_creation_input_token_cost": 0.0}, 0.0, id="free"),
        pytest.param({"cache_creation_input_token_cost": 3.75e-6}, 3.75e-6, id="paid"),
    ],
)
def test_batch_cost_calculator_preserves_cache_write_prices_and_defaults_only_when_unset(
    cache_pricing: ModelInfo,
    expected_write_rate: float | None,
    input_rate: float,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    model_info: Final[ModelInfo] = {
        "supported_openai_params": [],
        "input_cost_per_token": input_rate,
        "output_cost_per_token": 15e-6,
        "cache_read_input_token_cost": 3e-7,
        **cache_pricing,
    }
    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=_batch_cache_usage(),
        model="batch-pricing-fixture",
        custom_llm_provider="anthropic",
        model_info=model_info,
    )

    write_rate: Final = input_rate if expected_write_rate is None else expected_write_rate
    assert prompt_cost == pytest.approx((1000 * input_rate + 8000 * 3e-7 + 2000 * write_rate) / 2)
    assert completion_cost_value == pytest.approx(200 * 15e-6 / 2)


def test_completion_cost_bills_interactions_api_response():
    from litellm.types.interactions import InteractionsAPIResponse

    model_info = litellm.get_model_info(model="gemini-2.5-flash", custom_llm_provider="gemini")
    response = InteractionsAPIResponse(
        id="interactions/abc123",
        model="gemini-2.5-flash",
        status="completed",
        steps=[],
        usage={
            "total_tokens": 175,
            "total_input_tokens": 100,
            "input_tokens_by_modality": [{"modality": "text", "tokens": 100}],
            "total_cached_tokens": 0,
            "total_output_tokens": 50,
            "output_tokens_by_modality": [{"modality": "text", "tokens": 50}],
            "total_tool_use_tokens": 0,
            "total_thought_tokens": 25,
        },
    )

    cost = completion_cost(completion_response=response, custom_llm_provider="gemini")

    reasoning_rate = model_info.get("output_cost_per_reasoning_token") or model_info["output_cost_per_token"]
    expected = 100 * model_info["input_cost_per_token"] + 50 * model_info["output_cost_per_token"] + 25 * reasoning_rate
    assert cost == pytest.approx(expected)
    assert cost > 0


def test_completion_cost_bills_interactions_google_search_per_query():
    from litellm.types.interactions import InteractionsAPIResponse

    model_info = litellm.get_model_info(model="gemini-3-flash-preview", custom_llm_provider="gemini")
    response = InteractionsAPIResponse(
        id="interactions/search123",
        model="gemini-3-flash-preview",
        status="completed",
        steps=[],
        usage={
            "total_tokens": 680,
            "total_input_tokens": 103,
            "input_tokens_by_modality": [{"modality": "text", "tokens": 103}],
            "total_cached_tokens": 0,
            "total_output_tokens": 226,
            "total_tool_use_tokens": 0,
            "total_thought_tokens": 351,
            "grounding_tool_count": [{"type": "google_search", "count": 3}],
        },
    )

    cost = completion_cost(completion_response=response, custom_llm_provider="gemini")

    per_query_cost = model_info["search_context_cost_per_query"]["search_context_size_medium"]
    reasoning_rate = model_info.get("output_cost_per_reasoning_token") or model_info["output_cost_per_token"]
    expected = (
        103 * model_info["input_cost_per_token"]
        + 226 * model_info["output_cost_per_token"]
        + 351 * reasoning_rate
        + 3 * per_query_cost
    )
    assert model_info.get("web_search_billing_unit") == "per_query"
    assert cost == pytest.approx(expected)
    assert cost > 3 * per_query_cost


def test_completion_cost_bills_an_agent_interaction_at_its_agent_row():
    from litellm.types.interactions import InteractionsAPIResponse

    agent: Final = "deep-research-preview-04-2026"
    model_info: Final = litellm.get_model_info(model=agent, custom_llm_provider="vertex_ai")
    response: Final = InteractionsAPIResponse(
        id="interactions/agent123",
        agent=agent,
        status="completed",
        usage={
            "total_input_tokens": 1000,
            "input_tokens_by_modality": [{"modality": "text", "tokens": 1000}],
            "total_cached_tokens": 200,
            "total_output_tokens": 300,
            "output_tokens_by_modality": [{"modality": "text", "tokens": 300}],
            "total_thought_tokens": 100,
            "grounding_tool_count": [{"type": "google_search", "count": 3}],
        },
    )

    cost: Final = completion_cost(completion_response=response, custom_llm_provider="vertex_ai")

    assert model_info["key"] == f"vertex_ai/{agent}"
    assert cost == pytest.approx(
        800 * model_info["input_cost_per_token"]
        + 200 * model_info["cache_read_input_token_cost"]
        + 400 * model_info["output_cost_per_token"]
        + 3 * model_info["search_context_cost_per_query"]["search_context_size_medium"]
    )


def test_completion_cost_bills_interactions_video_output_at_video_rate():
    from litellm.types.interactions import InteractionsAPIResponse

    model_info = litellm.get_model_info(model="gemini-omni-flash-preview", custom_llm_provider="gemini")
    video_tokens = 5792 * 8
    response = InteractionsAPIResponse(
        id="interactions/video123",
        model="gemini-omni-flash-preview",
        status="completed",
        steps=[],
        usage={
            "total_tokens": 10 + video_tokens,
            "total_input_tokens": 10,
            "input_tokens_by_modality": [{"modality": "text", "tokens": 10}],
            "total_cached_tokens": 0,
            "total_output_tokens": video_tokens,
            "output_tokens_by_modality": [{"modality": "video", "tokens": video_tokens}],
            "total_tool_use_tokens": 0,
            "total_thought_tokens": 0,
        },
    )

    cost = completion_cost(completion_response=response, custom_llm_provider="gemini")

    expected = 10 * model_info["input_cost_per_token"] + video_tokens * model_info["output_cost_per_video_token"]
    assert model_info["output_cost_per_video_token"] != model_info["output_cost_per_token"]
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("video_count", [2, 3])
def test_completion_cost_multiplies_video_cost_by_generated_video_count(video_count: int) -> None:
    """Regression for LIT-6896: a Veo request for N samples generates N videos and must be billed N times."""
    from litellm.types.videos.main import VideoObject

    def _video(usage: dict[str, object]) -> VideoObject:
        return VideoObject(id="v", object="video", status="processing", model="veo-3.1-fast-generate-001", usage=usage)

    single_cost = completion_cost(
        completion_response=_video({"duration_seconds": 4.0, "video_resolution": "720p"}),
        model="veo-3.1-fast-generate-001",
        custom_llm_provider="vertex_ai",
        call_type="create_video",
    )
    multi_cost = completion_cost(
        completion_response=_video({"duration_seconds": 4.0, "video_resolution": "720p", "video_count": video_count}),
        model="veo-3.1-fast-generate-001",
        custom_llm_provider="vertex_ai",
        call_type="create_video",
    )

    assert single_cost > 0
    assert multi_cost == pytest.approx(single_cost * video_count)


@pytest.mark.parametrize(
    "batch_rate,expected_prompt,expected_completion",
    [
        (0.0, 0.0, 0.0),
        (1e-6, 1000 * 1e-6, 500 * 1e-6),
        (None, 1000 * 3e-6 / 2, 500 * 15e-6 / 2),
    ],
    ids=["explicit-zero", "explicit-nonzero", "unset"],
)
def test_batch_cost_calculator_honors_an_explicitly_zero_batch_rate(
    batch_rate: float | None,
    expected_prompt: float,
    expected_completion: float,
) -> None:
    """A batch rate configured as 0.0 means free, not unset.

    Gating the batch fields on truthiness read an explicit 0.0 as absent and
    charged half the standard rate for that token direction instead.
    """
    from litellm.cost.batch.calculator import batch_cost_calculator

    base_model_info: ModelInfo = {
        "supported_openai_params": [],
        "input_cost_per_token": 3e-6,
        "output_cost_per_token": 15e-6,
    }
    model_info: ModelInfo = (
        base_model_info
        if batch_rate is None
        else {
            **base_model_info,
            "input_cost_per_token_batches": batch_rate,
            "output_cost_per_token_batches": batch_rate,
        }
    )

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        model="claude-sonnet-4-5-20250929",
        custom_llm_provider="anthropic",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(expected_prompt)
    assert completion_cost_value == pytest.approx(expected_completion)


def test_combine_usage_objects_sums_mirrored_cache_write_fields_once():
    """
    cache_write_tokens and cache_creation_tokens mirror each other on
    PromptTokensDetailsWrapper, so field-iterating aggregation must sum the pair
    once: a single 50-token usage stays 50 and two combine to 100, not double.
    """
    single = Usage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        prompt_tokens_details=PromptTokensDetailsWrapper(cache_write_tokens=50),
    )
    combined = BaseTokenUsageProcessor.combine_usage_objects([single])
    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.cache_write_tokens == 50
    assert combined.prompt_tokens_details.cache_creation_tokens == 50

    anthropic_style = Usage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        cache_creation_input_tokens=50,
    )
    combined_pair = BaseTokenUsageProcessor.combine_usage_objects([anthropic_style, anthropic_style])
    assert combined_pair.prompt_tokens_details is not None
    assert combined_pair.prompt_tokens_details.cache_write_tokens == 100
    assert combined_pair.prompt_tokens_details.cache_creation_tokens == 100


def test_select_model_name_strips_unregistered_alias_prefix(_local_model_cost_map):
    """A router-facing model_name alias containing "/" whose leading segment is NOT a
    registered provider must not be double-prefixed into a non-existent cost key.

    Regression test for #38069: alias "vertex/claude-opus-5" (real deployment
    "vertex_ai/claude-opus-5") was re-prefixed into "vertex_ai/vertex/claude-opus-5",
    silently pricing every streamed request at $0.
    """

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="vertex/claude-opus-5",
    )
    response._hidden_params = {}

    selected = select_model_name_for_cost_calc(
        model=None,
        completion_response=response,
        custom_llm_provider="vertex_ai",
    )

    assert selected == "vertex_ai/claude-opus-5"


def test_select_model_name_strips_duplicated_region_segment(_local_model_cost_map):
    """A "region/model" alias whose leading segment repeats the request's region must
    resolve to the region-priced cost key instead of keeping the region segment twice."""

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="us-east-1/anthropic.claude-v2:1",
    )
    response._hidden_params = {"region_name": "us-east-1"}

    selected = select_model_name_for_cost_calc(
        model=None,
        completion_response=response,
        custom_llm_provider="bedrock",
    )

    assert selected == "bedrock/us-east-1/anthropic.claude-v2:1"


def _bedrock_response_with_private_model(model: str, region_name: str) -> litellm.ModelResponse:
    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model=model,
    )
    response._hidden_params = {"provider_response_model": model, "region_name": region_name}
    return response


def test_select_model_name_applies_region_to_private_provider_response_model(_local_model_cost_map):
    """A Bedrock stream carries its requested model as the private provider model and must keep the
    request's region in the cost key, exactly as the same request does without streaming."""

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    selected = select_model_name_for_cost_calc(
        model=None,
        completion_response=_bedrock_response_with_private_model("anthropic.claude-v2:1", "us-east-1"),
        custom_llm_provider="bedrock",
    )

    assert selected == "bedrock/us-east-1/anthropic.claude-v2:1"


def test_completion_cost_region_name_prices_mantle_on_the_regional_row(_local_model_cost_map):
    """completion_cost(region_name=...) must price a Bedrock Mantle call from the
    bedrock_mantle/<region>/<model> row when one exists, for the bare and the provider-prefixed
    model alike, and keep the flat row for regions without their own row."""

    response = litellm.ModelResponse(
        id="x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model="xai.grok-4.3",
        usage={"prompt_tokens": 38, "completion_tokens": 20, "total_tokens": 58},
    )
    gov = litellm.model_cost["bedrock_mantle/us-gov-west-1/xai.grok-4.3"]
    flat = litellm.model_cost["bedrock_mantle/xai.grok-4.3"]
    expected_gov = 38 * gov["input_cost_per_token"] + 20 * gov["output_cost_per_token"]
    expected_flat = 38 * flat["input_cost_per_token"] + 20 * flat["output_cost_per_token"]
    assert expected_gov != expected_flat

    for model in ("xai.grok-4.3", "bedrock_mantle/xai.grok-4.3"):
        assert litellm.completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="bedrock_mantle",
            region_name="us-gov-west-1",
        ) == pytest.approx(expected_gov)
        assert litellm.completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="bedrock_mantle",
            region_name="eu-west-1",
        ) == pytest.approx(expected_flat)
    assert litellm.completion_cost(
        completion_response=response, model="xai.grok-4.3", custom_llm_provider="bedrock_mantle"
    ) == pytest.approx(expected_flat)


def test_completion_cost_discount_matches_region_stripped_model(monkeypatch, _local_model_cost_map):
    """A discount pattern written against the bare model name must still match when the
    cost-selected name carries a <provider>/<region>/ prefix from a priced regional row."""

    response = litellm.ModelResponse(
        id="x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model="xai.grok-4.3",
        usage={"prompt_tokens": 38, "completion_tokens": 20, "total_tokens": 58},
    )

    monkeypatch.setattr(litellm, "cost_discount_config", {})
    undiscounted = litellm.completion_cost(
        completion_response=response,
        model="xai.grok-4.3",
        custom_llm_provider="bedrock_mantle",
        region_name="us-gov-west-1",
    )
    assert undiscounted > 0

    monkeypatch.setattr(
        litellm,
        "cost_discount_config",
        {"bedrock_mantle": 0.05, "bedrock_mantle/xai.grok-*": 0.20},
    )
    discounted = litellm.completion_cost(
        completion_response=response,
        model="xai.grok-4.3",
        custom_llm_provider="bedrock_mantle",
        region_name="us-gov-west-1",
    )

    assert discounted == pytest.approx(undiscounted * 0.8, rel=1e-9)


def test_cost_per_token_region_name_applies_to_provider_prefixed_model(_local_model_cost_map):
    """A provider-prefixed model must still find its bedrock_mantle/<region>/<model> row instead of
    composing the region key with the provider segment twice."""

    prompt_cost, completion_cost = litellm.cost_per_token(
        model="bedrock_mantle/xai.grok-4.3",
        prompt_tokens=38,
        completion_tokens=20,
        custom_llm_provider="bedrock_mantle",
        region_name="us-gov-west-1",
    )
    gov = litellm.model_cost["bedrock_mantle/us-gov-west-1/xai.grok-4.3"]

    assert prompt_cost + completion_cost == pytest.approx(
        38 * gov["input_cost_per_token"] + 20 * gov["output_cost_per_token"]
    )


def test_completion_cost_mantle_native_messages_prices_claude_from_the_bedrock_row(
    _local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    """Mantle's native Messages API answers with Anthropic's canonical model name and the proxy
    resolves a Mantle region for every call, so the first cost candidate is
    bedrock_mantle/<region>/claude-sonnet-5. When the model has no Mantle row of its own, that name
    must fall through to the deployment's bare Bedrock row instead of stopping on an unpriced
    capability rule at $0."""

    monkeypatch.delitem(litellm.model_cost, "bedrock_mantle/anthropic.claude-sonnet-5", raising=False)
    response = litellm.ModelResponse(
        id="msg_x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model="claude-sonnet-5",
        usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    )
    row = litellm.model_cost["anthropic.claude-sonnet-5"]
    expected = 100 * row["input_cost_per_token"] + 10 * row["output_cost_per_token"]
    assert expected > 0

    for region_name in ("us-east-1", None):
        assert litellm.completion_cost(
            completion_response=response,
            model="bedrock_mantle/anthropic.claude-sonnet-5",
            custom_llm_provider="bedrock_mantle",
            region_name=region_name,
        ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "response_model,mantle_row,deployment_models",
    [
        (
            "claude-haiku-4-5",
            "bedrock_mantle/anthropic.claude-haiku-4-5",
            (
                "bedrock_mantle/anthropic.claude-haiku-4-5",
                "bedrock_mantle/us-east-2/anthropic.claude-haiku-4-5",
            ),
        ),
        (
            "claude-opus-5-5",
            "bedrock_mantle/anthropic.claude-opus-5-5",
            ("bedrock_mantle/anthropic.claude-opus-5-5",),
        ),
        (
            "claude-sonnet-5-5",
            "bedrock_mantle/anthropic.claude-sonnet-5-5",
            ("bedrock_mantle/anthropic.claude-sonnet-5-5",),
        ),
    ],
)
def test_completion_cost_mantle_native_messages_prices_unversioned_claude_from_the_mantle_row(
    _local_model_cost_map, response_model, mantle_row, deployment_models
):
    """Mantle serves Anthropic's un-versioned Claude ids; the plain and region-prefixed deployment
    names must price from the model's own bedrock_mantle/ row instead of billing $0."""

    response = litellm.ModelResponse(
        id="msg_x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model=response_model,
        usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    )
    row = litellm.model_cost[mantle_row]
    expected = 100 * row["input_cost_per_token"] + 10 * row["output_cost_per_token"]
    assert expected > 0

    for model in deployment_models:
        assert litellm.completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="bedrock_mantle",
        ) == pytest.approx(expected), model


@pytest.mark.parametrize("model", ["anthropic.claude-opus-5-5", "anthropic.claude-sonnet-5-5"])
def test_completion_cost_region_without_its_own_row_prices_mantle_claude_from_the_mantle_row(
    _local_model_cost_map, model: str
):
    """The proxy resolves a Mantle region for every call. A region with no
    bedrock_mantle/<region>/<model> row must fall back to the model's own bedrock_mantle/ row, not to the
    bare Bedrock row that the bedrock provider family also matches."""

    response = litellm.ModelResponse(
        id="msg_x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model=model,
        usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    )
    mantle: Final[Mapping[str, float]] = litellm.model_cost[f"bedrock_mantle/{model}"]
    bedrock: Final[Mapping[str, float]] = litellm.model_cost[model]
    expected: Final = 100 * mantle["input_cost_per_token"] + 10 * mantle["output_cost_per_token"]
    assert expected != 100 * bedrock["input_cost_per_token"] + 10 * bedrock["output_cost_per_token"]

    for deployment in (model, f"bedrock_mantle/{model}", f"bedrock_mantle/us-east-1/{model}"):
        assert litellm.completion_cost(
            completion_response=response,
            model=deployment,
            custom_llm_provider="bedrock_mantle",
            region_name="us-east-1",
        ) == pytest.approx(expected), deployment
    assert (
        litellm.get_model_info(f"bedrock_mantle/us-east-1/{model}", "bedrock_mantle")["key"]
        == f"bedrock_mantle/{model}"
    )


@pytest.mark.parametrize("model", ["anthropic.claude-opus-5-5", "anthropic.claude-sonnet-5-5"])
def test_cost_per_token_gov_region_prices_mantle_claude_on_the_gov_row(_local_model_cost_map, model):
    """A bedrock_mantle/ deployment in us-gov-west-1 must price from the
    bedrock_mantle/us-gov-west-1/<model> row."""

    prompt_cost, completion_cost = litellm.cost_per_token(
        model=f"bedrock_mantle/{model}",
        prompt_tokens=38,
        completion_tokens=20,
        custom_llm_provider="bedrock_mantle",
        region_name="us-gov-west-1",
    )
    gov = litellm.model_cost[f"bedrock_mantle/us-gov-west-1/{model}"]

    assert prompt_cost + completion_cost == pytest.approx(
        38 * gov["input_cost_per_token"] + 20 * gov["output_cost_per_token"]
    )


def test_completion_cost_legacy_mantle_route_prices_after_router_registration(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    """The proxy registers every deployment under its provider-prefixed key at boot. A
    bedrock/mantle/<model> deployment with no row of its own must resolve to the bare Bedrock row
    there, otherwise the boot entry is a cost-less capability rule that shadows the priced row and
    every call on the deployment, /v1/chat/completions and /v1/messages alike, bills $0."""
    from litellm import Router

    monkeypatch.delitem(litellm.model_cost, "bedrock/mantle/anthropic.claude-sonnet-5", raising=False)
    Router(
        model_list=[
            {
                "model_name": "claude-sonnet-5",
                "litellm_params": {
                    "model": "bedrock/mantle/anthropic.claude-sonnet-5",
                    "aws_region_name": "us-east-1",
                },
            }
        ]
    )
    assert "bedrock/mantle/anthropic.claude-sonnet-5" not in litellm.model_cost

    response = litellm.ModelResponse(
        id="msg_x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model="claude-sonnet-5",
        usage={"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20},
    )
    row = litellm.model_cost["anthropic.claude-sonnet-5"]
    expected = 16 * row["input_cost_per_token"] + 4 * row["output_cost_per_token"]
    assert expected > 0

    for call_type in ("completion", "anthropic_messages"):
        assert litellm.completion_cost(
            completion_response=response,
            model="mantle/anthropic.claude-sonnet-5",
            custom_llm_provider="bedrock",
            call_type=call_type,
        ) == pytest.approx(expected), call_type


def test_select_model_name_keeps_base_model_free_of_region(_local_model_cost_map):
    """An explicit base_model keeps pricing on that model's own key even when the request carries a
    region with different regional rates, so the private provider model never widens region pricing."""

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    selected = select_model_name_for_cost_calc(
        model="my-bedrock-deployment",
        completion_response=_bedrock_response_with_private_model("moonshotai.kimi-k2.5", "ap-northeast-1"),
        base_model="moonshotai.kimi-k2.5",
        custom_llm_provider="bedrock",
    )

    assert selected == "bedrock/moonshotai.kimi-k2.5"


def test_completion_cost_base_model_ignores_regional_row(_local_model_cost_map):
    """A deployment with base_model set is priced from that model's own row even when the response
    carries a region whose regional row charges different rates."""

    response = litellm.ModelResponse(
        id="x",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        model="my-bedrock-deployment",
        usage={"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000},
    )
    response._hidden_params = {"custom_llm_provider": "bedrock", "region_name": "eu-central-1"}
    flat = litellm.model_cost["anthropic.claude-instant-v1"]
    regional = litellm.model_cost["bedrock/eu-central-1/anthropic.claude-instant-v1"]
    assert flat["input_cost_per_token"] != regional["input_cost_per_token"]

    assert litellm.completion_cost(
        completion_response=response,
        model="my-bedrock-deployment",
        custom_llm_provider="bedrock",
        base_model="anthropic.claude-instant-v1",
    ) == pytest.approx(1000 * flat["input_cost_per_token"])


def _chatgpt_responses_result(model: str) -> ResponsesAPIResponse:
    response: Final = ResponsesAPIResponse(
        id="resp-chatgpt",
        created_at=1700000000,
        model=model,
        output=[],
        usage=ResponseAPIUsage(input_tokens=1000, output_tokens=100, total_tokens=1100),
    )
    response._hidden_params = {"custom_llm_provider": "chatgpt"}
    return response


@pytest.mark.parametrize(
    ("base_model", "priced_row"),
    [
        ("base-model-cost-sol", "base-model-cost-sol"),
        ("openai/base-model-cost-sol", "base-model-cost-sol"),
        ("azure/base-model-cost-sol", "azure/base-model-cost-sol"),
    ],
)
def test_base_model_prices_deployment_whose_provider_row_has_no_rates(
    monkeypatch: pytest.MonkeyPatch, base_model: str, priced_row: str
) -> None:
    """A chatgpt/ deployment's own cost-map row carries no rates, so an explicit base_model must be
    priced from the base model's row instead of resolving back to the unpriced chatgpt/ row"""
    monkeypatch.setitem(
        litellm.model_cost,
        "chatgpt/base-model-cost-sol",
        {"litellm_provider": "chatgpt", "mode": "responses"},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "base-model-cost-sol",
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 8e-6,
            "litellm_provider": "openai",
            "mode": "responses",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/base-model-cost-sol",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 5e-6,
            "litellm_provider": "azure",
            "mode": "responses",
        },
    )
    row: Final = litellm.model_cost[priced_row]

    cost: Final = response_cost_calculator(
        response_object=_chatgpt_responses_result("base-model-cost-sol"),
        model="chatgpt/base-model-cost-sol",
        custom_llm_provider="chatgpt",
        call_type="aresponses",
        optional_params={},
        base_model=base_model,
    )

    assert cost == pytest.approx(1000 * row["input_cost_per_token"] + 100 * row["output_cost_per_token"])


@pytest.mark.parametrize("provider", ["chatgpt", "github_copilot"])
def test_bare_oauth_provider_model_is_priced_without_starting_its_device_login(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    from litellm.llms.chatgpt.chat.transformation import ChatGPTConfig
    from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig

    logins_started: Final[list[str]] = []

    def _start_login(self: object, *args: object, **kwargs: object) -> NoReturn:
        logins_started.append(provider)
        raise RuntimeError("the OAuth device login must not start for a cost lookup")

    monkeypatch.setattr(ChatGPTConfig, "get_openai_compatible_provider_info", _start_login)
    monkeypatch.setattr(GithubCopilotConfig, "get_openai_compatible_provider_info", _start_login)
    model: Final = f"{provider}/login-free-priced-model"
    row: Final = {
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 6e-6,
        "litellm_provider": provider,
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, model, row)
    response: Final = litellm.ModelResponse(
        model="login-free-priced-model",
        usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
    )

    rates: Final = cost_per_token(model=model, prompt_tokens=1000, completion_tokens=100)
    total: Final = completion_cost(completion_response=response, model=model)

    assert rates == pytest.approx((1000 * row["input_cost_per_token"], 100 * row["output_cost_per_token"]))
    assert total == pytest.approx(sum(rates))
    assert logins_started == []


def _azure_responses_result(deployment: str, served_model: str) -> ResponsesAPIResponse:
    response: Final = ResponsesAPIResponse(
        id="resp-azure",
        created_at=1700000000,
        model=deployment,
        output=[],
        usage=ResponseAPIUsage(input_tokens=1000, output_tokens=100, total_tokens=1100),
    )
    response._hidden_params = {"custom_llm_provider": "azure", "headers": {"X-MS-Served-Model": served_model}}
    return response


def _azure_served_model_rows(monkeypatch: pytest.MonkeyPatch) -> Mapping[str, float]:
    rates: Final = {"input_cost_per_token": 3e-6, "output_cost_per_token": 5e-6}
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/served-cost-sol-2026-01-01",
        {**rates, "litellm_provider": "azure", "mode": "responses"},
    )
    return rates


@pytest.mark.parametrize(
    "route", ["", "gpt5_series/", "o_series/", "responses/", "responses/gpt5_series/", "responses/o_series/"]
)
def test_azure_responses_deployment_name_is_priced_from_the_served_model_header(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """Azure's Responses API echoes the deployment name as `model`, so a deployment named unlike any cost-map
    row must bill at the rates of the model Azure reports serving, as the same deployment does on chat"""
    served_row: Final = _azure_served_model_rows(monkeypatch)

    cost: Final = response_cost_calculator(
        response_object=_azure_responses_result("team-suffixed-deployment", "served-cost-sol-2026-01-01"),
        model=f"azure/{route}team-suffixed-deployment",
        custom_llm_provider="azure",
        call_type="aresponses",
        optional_params={},
    )

    assert cost == pytest.approx(1000 * served_row["input_cost_per_token"] + 100 * served_row["output_cost_per_token"])


def test_azure_responses_deployment_named_like_a_priced_row_keeps_that_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment whose own name already resolves to rates keeps billing from that row, whatever model
    the served-model header names"""
    _azure_served_model_rows(monkeypatch)
    named_row: Final = {
        "input_cost_per_token": 7e-6,
        "output_cost_per_token": 9e-6,
        "litellm_provider": "azure",
        "mode": "responses",
    }
    monkeypatch.setitem(litellm.model_cost, "azure/named-cost-sol", named_row)

    cost: Final = response_cost_calculator(
        response_object=_azure_responses_result("named-cost-sol", "served-cost-sol-2026-01-01"),
        model="azure/named-cost-sol",
        custom_llm_provider="azure",
        call_type="aresponses",
        optional_params={},
    )

    assert cost == pytest.approx(1000 * named_row["input_cost_per_token"] + 100 * named_row["output_cost_per_token"])


def test_base_model_keeps_deployment_provider_row_that_declares_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the deployment's provider row for the base model declares its own rates, those rates
    still win over the base model's row from another provider"""
    monkeypatch.setitem(
        litellm.model_cost,
        "chatgpt/base-model-rated-sol",
        {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 4e-6,
            "litellm_provider": "chatgpt",
            "mode": "responses",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "base-model-rated-sol",
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 8e-6,
            "litellm_provider": "openai",
            "mode": "responses",
        },
    )
    deployment_row: Final = litellm.model_cost["chatgpt/base-model-rated-sol"]

    cost: Final = response_cost_calculator(
        response_object=_chatgpt_responses_result("base-model-rated-sol"),
        model="chatgpt/base-model-rated-sol",
        custom_llm_provider="chatgpt",
        call_type="aresponses",
        optional_params={},
        base_model="base-model-rated-sol",
    )

    assert cost == pytest.approx(
        1000 * deployment_row["input_cost_per_token"] + 100 * deployment_row["output_cost_per_token"]
    )


def test_base_model_prices_an_image_on_a_deployment_whose_provider_has_no_row_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/gpt-image-base-model-sol",
        {
            "input_cost_per_token": 5e-6,
            "output_cost_per_image_token": 3e-5,
            "litellm_provider": "azure",
            "mode": "image_generation",
        },
    )
    response: Final = ImageResponse(
        created=1000,
        data=[ImageObject(b64_json="aW1hZ2U=")],
        usage=ImageUsage(
            input_tokens=25,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=25),
            output_tokens=1_000,
            total_tokens=1_025,
        ),
    )
    base_model_cost: Final = completion_cost(
        completion_response=response,
        model="azure/gpt-image-base-model-sol",
        custom_llm_provider="azure",
        call_type="aimage_generation",
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="openai/image-alias-sol",
        custom_llm_provider="openai",
        call_type="aimage_generation",
        base_model="azure/gpt-image-base-model-sol",
    )

    assert base_model_cost > 0
    assert cost == pytest.approx(base_model_cost)


@pytest.mark.parametrize(
    "deployment_model, deployment_provider, base_model",
    [
        ("gemini/image-alias-sol", "gemini", "vertex_ai/gemini-image-base-model-sol"),
        ("openai/image-alias-sol", "openai", "gemini-image-base-model-sol"),
    ],
)
@pytest.mark.parametrize("call_type", ["aimage_generation", "aimage_edit"])
def test_base_model_on_a_vertex_ai_row_prices_an_image_like_a_vertex_ai_deployment(
    monkeypatch: pytest.MonkeyPatch,
    deployment_model: str,
    deployment_provider: str,
    base_model: str,
    call_type: str,
) -> None:
    vertex_row: Final = {
        "input_cost_per_token": 3e-7,
        "output_cost_per_image": 0.5,
        "output_cost_per_image_token": 3e-5,
        "output_cost_per_token": 2.5e-6,
        "litellm_provider": "vertex_ai-language-models",
        "mode": "image_generation",
    }
    monkeypatch.setitem(litellm.model_cost, "gemini-image-base-model-sol", vertex_row)
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-image-base-model-sol", vertex_row)
    response: Final = ImageResponse(
        created=1000,
        data=[ImageObject(b64_json="aW1hZ2U=")],
        usage=ImageUsage(
            input_tokens=25,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=25),
            output_tokens=1_000,
            total_tokens=1_025,
        ),
    )
    vertex_deployment_cost: Final = completion_cost(
        completion_response=response,
        model="vertex_ai/gemini-image-base-model-sol",
        custom_llm_provider="vertex_ai",
        call_type=call_type,
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=deployment_model,
        custom_llm_provider=deployment_provider,
        call_type=call_type,
        base_model=base_model,
    )

    assert vertex_deployment_cost > 0
    assert cost == pytest.approx(vertex_deployment_cost)


def test_base_model_keeps_the_deployment_providers_image_price_when_its_own_provider_prices_it_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-image-usage-priced-sol",
        {
            "input_cost_per_token": 5e-6,
            "output_cost_per_image_token": 4e-5,
            "litellm_provider": "openai",
            "mode": "image_generation",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "low/1024-x-1024/gpt-image-usage-priced-sol",
        {"input_cost_per_image": 0.02, "litellm_provider": "openai", "mode": "image_generation"},
    )
    response_without_usage: Final = ImageResponse(created=1000, data=[ImageObject(b64_json="aW1hZ2U=")])

    cost: Final = completion_cost(
        completion_response=response_without_usage,
        model="hosted_vllm/image-alias-sol",
        custom_llm_provider="hosted_vllm",
        call_type="aimage_generation",
        base_model="gpt-image-usage-priced-sol",
        quality="low",
        size="1024-x-1024",
    )

    assert cost == pytest.approx(
        litellm.model_cost["low/1024-x-1024/gpt-image-usage-priced-sol"]["input_cost_per_image"]
    )


@pytest.mark.parametrize(
    "config_name, config, expected_multiplier",
    [
        ("cost_margin_config", {"openai": 0.5}, 1.5),
        ("cost_margin_config", {"azure": 0.5}, 1.0),
        ("cost_discount_config", {"openai": 0.5}, 0.5),
        ("cost_discount_config", {"azure": 0.5}, 1.0),
    ],
)
def test_an_image_on_a_cross_provider_base_model_takes_the_deployment_providers_discount_and_margin(
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    config: dict[str, float],
    expected_multiplier: float,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/gpt-image-base-model-sol",
        {
            "input_cost_per_token": 5e-6,
            "output_cost_per_image_token": 3e-5,
            "litellm_provider": "azure",
            "mode": "image_generation",
        },
    )
    response: Final = ImageResponse(
        created=1000,
        data=[ImageObject(b64_json="aW1hZ2U=")],
        usage=ImageUsage(
            input_tokens=25,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=25),
            output_tokens=1_000,
            total_tokens=1_025,
        ),
    )

    def deployment_cost() -> float:
        return completion_cost(
            completion_response=response,
            model="openai/image-alias-sol",
            custom_llm_provider="openai",
            call_type="aimage_generation",
            base_model="azure/gpt-image-base-model-sol",
        )

    unadjusted: Final = deployment_cost()
    monkeypatch.setattr(litellm, config_name, config)

    assert unadjusted > 0
    assert deployment_cost() == pytest.approx(unadjusted * expected_multiplier)


@pytest.mark.parametrize(
    "margin_provider, expected_margin",
    [("hosted_vllm", 0.001), ("openai", 0.0)],
)
def test_a_fixed_margin_keeps_the_deployment_providers_image_price_when_the_base_models_provider_prices_it_at_zero(
    monkeypatch: pytest.MonkeyPatch, margin_provider: str, expected_margin: float
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-image-usage-priced-sol",
        {
            "input_cost_per_token": 5e-6,
            "output_cost_per_image_token": 4e-5,
            "litellm_provider": "openai",
            "mode": "image_generation",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "low/1024-x-1024/gpt-image-usage-priced-sol",
        {"input_cost_per_image": 0.02, "litellm_provider": "openai", "mode": "image_generation"},
    )
    monkeypatch.setattr(litellm, "cost_margin_config", {margin_provider: {"fixed_amount": 0.001}})

    cost: Final = completion_cost(
        completion_response=ImageResponse(created=1000, data=[ImageObject(b64_json="aW1hZ2U=")]),
        model="hosted_vllm/image-alias-sol",
        custom_llm_provider="hosted_vllm",
        call_type="aimage_generation",
        base_model="gpt-image-usage-priced-sol",
        quality="low",
        size="1024-x-1024",
    )

    assert cost == pytest.approx(
        litellm.model_cost["low/1024-x-1024/gpt-image-usage-priced-sol"]["input_cost_per_image"] + expected_margin
    )


def test_base_model_from_another_provider_prices_a_together_ai_call_under_its_own_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "meta.llama-sol-70b-instruct-v1:0",
        {
            "input_cost_per_token": 2.65e-6,
            "output_cost_per_token": 3.5e-6,
            "litellm_provider": "bedrock",
            "mode": "chat",
        },
    )
    response: Final = ModelResponse(
        model="my-finetune-sol", choices=[], usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
    )
    base_model_cost: Final = completion_cost(
        completion_response=response, model="meta.llama-sol-70b-instruct-v1:0", custom_llm_provider="bedrock"
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="together_ai/my-finetune-sol",
        custom_llm_provider="together_ai",
        base_model="meta.llama-sol-70b-instruct-v1:0",
    )

    assert base_model_cost > 0
    assert cost == pytest.approx(base_model_cost)


def test_select_model_name_unresolvable_alias_unchanged(_local_model_cost_map):
    """An alias that resolves to no known cost key keeps the legacy double-prefixed name."""

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="team/nonsense-model",
    )
    response._hidden_params = {}

    selected = select_model_name_for_cost_calc(
        model=None,
        completion_response=response,
        custom_llm_provider="vertex_ai",
    )

    assert selected == "vertex_ai/team/nonsense-model"


def test_completion_cost_keeps_custom_priced_slash_router_id(_local_model_cost_map):
    """A custom-priced router id containing "/" keeps its custom pricing instead of being
    rewritten to the built-in key its suffix happens to match."""

    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    litellm.register_model(
        model_cost={
            "vertex/claude-opus-5": {
                "input_cost_per_token": 7e-6,
                "output_cost_per_token": 8e-6,
                "litellm_provider": "vertex_ai",
            }
        }
    )

    selected = select_model_name_for_cost_calc(
        model="vertex_ai/claude-opus-5",
        completion_response=None,
        custom_pricing=True,
        custom_llm_provider="vertex_ai",
        router_model_id="vertex/claude-opus-5",
    )
    assert selected == "vertex_ai/vertex/claude-opus-5"

    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="vertex/claude-opus-5",
    )
    response._hidden_params = {"custom_llm_provider": "vertex_ai"}
    response.usage = litellm.Usage(prompt_tokens=100, completion_tokens=50)

    cost = litellm.completion_cost(
        completion_response=response,
        custom_llm_provider="vertex_ai",
        custom_pricing=True,
        router_model_id="vertex/claude-opus-5",
    )
    assert cost == pytest.approx(100 * 7e-6 + 50 * 8e-6, rel=1e-9)


@pytest.mark.parametrize(
    "priceless_entry",
    [
        {"litellm_provider": "vertex_ai", "mode": "realtime"},
        {
            "litellm_provider": "vertex_ai",
            "mode": "realtime",
            "input_cost_per_token": None,
            "output_cost_per_token": None,
            "input_cost_per_audio_token": None,
        },
    ],
    ids=["registered_without_price_fields", "registered_with_none_valued_price_fields"],
)
def test_realtime_priceless_deployment_entry_falls_through_to_priced_model(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, priceless_entry: dict
) -> None:
    """Regression for https://github.com/BerriAI/litellm/issues/31087 (router-registered priceless entries)."""
    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/some-unmapped-live-model",
        priceless_entry,
    )
    priced_model = "vertex_ai/gemini-live-2.5-flash-preview-native-audio-09-2025"
    priced_entry = litellm.model_cost["gemini-live-2.5-flash-preview-native-audio-09-2025"]

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "some-unmapped-live-model"}},
    ]
    combined_usage_object = Usage(prompt_tokens=8, completion_tokens=25, total_tokens=33)

    cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=combined_usage_object,
        custom_llm_provider="vertex_ai",
        litellm_model_name=priced_model,
    )

    expected_cost = 8 * priced_entry["input_cost_per_token"] + 25 * priced_entry["output_cost_per_token"]
    assert cost == pytest.approx(expected_cost, rel=1e-9)
    assert cost > 0


def test_realtime_explicitly_free_session_model_still_bills_zero(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/free-live-model",
        {
            "litellm_provider": "vertex_ai",
            "mode": "realtime",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
    )

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "free-live-model"}},
    ]
    combined_usage_object = Usage(prompt_tokens=8, completion_tokens=25, total_tokens=33)

    cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=combined_usage_object,
        custom_llm_provider="vertex_ai",
        litellm_model_name="vertex_ai/gemini-live-2.5-flash-preview-native-audio-09-2025",
    )

    assert cost == 0.0


@pytest.mark.parametrize("returned_model", ["cost-test-decider", "cost-test-decider-20261006"])
@pytest.mark.parametrize("explicit_model", [None, "openrouter/cost-test-decider"])
def test_decisions_cost_uses_mapped_model_when_vendor_echo_is_unmapped(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    returned_model: str,
    explicit_model: str | None,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openrouter/cost-test-decider",
        {
            "input_cost_per_token": 0.000002,
            "output_cost_per_token": 0.000004,
            "litellm_provider": "openrouter",
            "mode": "decisions",
        },
    )
    response: Final = DecisionsResponse(
        model=returned_model, answers={}, usage=DecisionsUsage(input_tokens=100, output_tokens=50)
    )
    response.set_hidden_params(
        {
            "custom_llm_provider": "openrouter",
            "provider_response_model": "openrouter/cost-test-decider",
        }
    )

    cost: Final = litellm.completion_cost(completion_response=response, model=explicit_model)

    assert response.model == returned_model
    assert cost == pytest.approx(100 * 0.000002 + 50 * 0.000004)


@pytest.mark.parametrize("region", ("us", "eu", "apac"))
@pytest.mark.parametrize("call_type", ("adecisions", "asystemone"))
def test_foundry_decision_data_zone_uses_regional_input_price(
    _local_model_cost_map: None, region: str, call_type: Literal["adecisions", "asystemone"]
) -> None:
    global_key: Final = "azure_ai/Microsoft-Decision-1.1"
    regional_key: Final = f"azure_ai/{region}/Microsoft-Decision-1.1"
    usage: Final = DecisionsUsage(input_tokens=100, output_tokens=50)
    response: Final = DecisionsResponse(model="Microsoft-Decision-1.1", answers={}, usage=usage)
    response.set_hidden_params({"provider_response_model": global_key})

    cost: Final = completion_cost(
        completion_response=response,
        model="azure_ai/my-data-zone-deployment",
        custom_llm_provider="azure_ai",
        base_model=regional_key,
        call_type=call_type,
    )

    assert cost == pytest.approx(usage.input_tokens * litellm.model_cost[regional_key]["input_cost_per_token"])


def test_completion_cost_prefers_private_provider_response_model(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/selected-cost-model",
        {
            "input_cost_per_token": 0.000002,
            "output_cost_per_token": 0.000004,
            "litellm_provider": "openai",
        },
    )
    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="requested-route",
    )
    response._hidden_params = {
        "custom_llm_provider": "openai",
        "provider_response_model": "selected-cost-model",
    }
    response.usage = litellm.Usage(prompt_tokens=100, completion_tokens=50)

    cost = litellm.completion_cost(
        completion_response=response,
        custom_llm_provider="openai",
    )

    assert response.model == "requested-route"
    assert cost == pytest.approx(100 * 0.000002 + 50 * 0.000004)


@pytest.mark.parametrize(
    ("base_model", "custom_pricing", "expected"),
    [
        ("openai/base-model", False, "openai/base-model"),
        (None, True, "openai/requested-route"),
    ],
)
def test_explicit_pricing_precedes_private_provider_response_model(
    base_model: str | None,
    custom_pricing: bool,
    expected: str,
) -> None:
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc

    response = litellm.ModelResponse(
        id="x",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        model="requested-route",
    )
    response._hidden_params = {"provider_response_model": "selected-cost-model"}

    selected = select_model_name_for_cost_calc(
        model="requested-route",
        completion_response=response,
        base_model=base_model,
        custom_pricing=custom_pricing,
        custom_llm_provider="openai",
    )

    assert selected == expected


def test_collect_and_combine_realtime_usage_stores_partitioned_text_tokens() -> None:
    """The combined usage that lands in spend logs keeps reasoning out of text_tokens for every turn."""
    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": "gpt-realtime-2.1-mini"}},
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "total_tokens": 307,
                    "input_tokens": 237,
                    "output_tokens": 70,
                    "input_token_details": {
                        "text_tokens": 43,
                        "audio_tokens": 0,
                        "image_tokens": 194,
                        "cached_tokens": 0,
                    },
                    "output_token_details": {"text_tokens": 70, "audio_tokens": 0, "reasoning_tokens": 52},
                }
            },
        },
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "total_tokens": 363,
                    "input_tokens": 300,
                    "output_tokens": 63,
                    "input_token_details": {
                        "text_tokens": 106,
                        "audio_tokens": 0,
                        "image_tokens": 194,
                        "cached_tokens": 0,
                    },
                    "output_token_details": {"text_tokens": 63, "audio_tokens": 0, "reasoning_tokens": 43},
                }
            },
        },
    ]

    combined = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(results=results)

    assert combined.completion_tokens == 133
    assert combined.completion_tokens_details is not None
    assert combined.completion_tokens_details.reasoning_tokens == 95
    assert combined.completion_tokens_details.text_tokens == 38
    assert combined.completion_tokens_details.audio_tokens == 0


def test_realtime_combine_sums_nested_cached_tokens_details():
    results: OpenAIRealtimeStreamList = [
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "input_tokens": 283,
                    "output_tokens": 0,
                    "total_tokens": 283,
                    "input_token_details": {
                        "text_tokens": 116,
                        "audio_tokens": 167,
                        "cached_tokens": 192,
                        "cached_tokens_details": {"text_tokens": 64, "audio_tokens": 128},
                    },
                }
            },
        },
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "input_tokens": 150,
                    "output_tokens": 0,
                    "total_tokens": 150,
                    "input_token_details": {
                        "text_tokens": 50,
                        "audio_tokens": 100,
                        "cached_tokens": 100,
                        "cached_tokens_details": {"audio_tokens": 100},
                    },
                }
            },
        },
    ]

    combined = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
        results=results,
    )

    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.cached_tokens == 292
    assert combined.prompt_tokens_details.cached_tokens_details is not None
    assert combined.prompt_tokens_details.cached_tokens_details.audio_tokens == 228
    assert combined.prompt_tokens_details.cached_tokens_details.text_tokens == 64
    assert combined.prompt_tokens_details.cached_tokens_details.image_tokens is None


@pytest.mark.parametrize("details_first", [True, False])
def test_realtime_combine_keeps_cached_split_when_only_one_usage_has_details(details_first: bool):
    with_details: Final = {
        "type": "response.done",
        "response": {
            "usage": {
                "input_tokens": 283,
                "output_tokens": 0,
                "total_tokens": 283,
                "input_token_details": {
                    "text_tokens": 116,
                    "audio_tokens": 167,
                    "cached_tokens": 192,
                    "cached_tokens_details": {"text_tokens": 64, "audio_tokens": 128},
                },
            }
        },
    }
    without_details: Final = {
        "type": "response.done",
        "response": {
            "usage": {
                "input_tokens": 150,
                "output_tokens": 0,
                "total_tokens": 150,
                "input_token_details": {"text_tokens": 50, "audio_tokens": 100, "cached_tokens": 100},
            }
        },
    }
    results: OpenAIRealtimeStreamList = (
        [with_details, without_details] if details_first else [without_details, with_details]
    )

    combined = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
        results=results,
    )

    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.cached_tokens == 292
    assert combined.prompt_tokens_details.cached_tokens_details == CachedTokensDetails(text_tokens=64, audio_tokens=128)


def test_usage_without_cached_tokens_details_omits_key():
    usage = Usage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=10),
    )

    dumped = usage.prompt_tokens_details.model_dump()
    assert "cached_tokens_details" not in dumped
    assert "cached_tokens_details" not in usage.prompt_tokens_details.model_dump_json()


UNMAPPED_OCR_MODEL: Final = "azure_ai/some-unmapped-ocr-model-for-testing"
MAPPED_OCR_MODEL: Final = "mistral/mistral-ocr-4-0"


def _ocr_response(model: str, pages_processed: int, credits: float | None = None) -> OCRResponse:
    return OCRResponse(
        pages=[OCRPage(index=index, markdown=f"page {index}") for index in range(pages_processed)],
        model=model,
        usage_info=OCRUsageInfo(pages_processed=pages_processed, credits=credits),
    )


def _ocr_logging_obj(litellm_params: dict[str, object]) -> Logging:
    logging_obj: Final = Logging(
        model=UNMAPPED_OCR_MODEL,
        messages=[],
        stream=False,
        call_type="ocr",
        start_time=None,
        litellm_call_id="test-ocr-custom-pricing",
        function_id="1234",
    )
    logging_obj.update_environment_variables(litellm_params=litellm_params, optional_params={})
    return logging_obj


@pytest.mark.parametrize("pages_processed", [1, 3, 10])
def test_ocr_cost_uses_deployment_per_page_pricing_for_unmapped_model(pages_processed: int):
    from litellm.cost.ocr.calculator import ocr_cost

    assert UNMAPPED_OCR_MODEL not in litellm.model_cost
    cost, _ = ocr_cost(
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=pages_processed),
        model_info={"ocr_cost_per_page": 0.004},
    )
    assert cost == pytest.approx(0.004 * pages_processed)


def test_ocr_cost_uses_deployment_annotation_only_pricing_for_unmapped_model():
    from litellm.cost.ocr.calculator import ocr_cost

    assert UNMAPPED_OCR_MODEL not in litellm.model_cost
    response: Final = OCRResponse(
        pages=[OCRPage(index=index, markdown=f"page {index}") for index in range(3)],
        model=UNMAPPED_OCR_MODEL,
        usage_info=OCRUsageInfo(pages_processed=3, pages_processed_annotation=2),
    )
    cost, _ = ocr_cost(
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        response=response,
        model_info={"annotation_cost_per_page": 0.01},
    )
    assert cost == pytest.approx(0.01 * 2)


def test_ocr_cost_annotation_only_override_keeps_mapped_per_page_rate():
    from litellm.cost.ocr.calculator import ocr_cost

    map_price: Final = litellm.model_cost[MAPPED_OCR_MODEL]["ocr_cost_per_page"]
    response: Final = OCRResponse(
        pages=[OCRPage(index=index, markdown=f"page {index}") for index in range(3)],
        model=MAPPED_OCR_MODEL,
        usage_info=OCRUsageInfo(pages_processed=3, pages_processed_annotation=2),
    )
    cost, _ = ocr_cost(
        model=MAPPED_OCR_MODEL,
        custom_llm_provider="mistral",
        response=response,
        model_info={"annotation_cost_per_page": 0.01},
    )
    assert cost == pytest.approx(map_price * 3 + 0.01 * 2)


def test_ocr_cost_uses_deployment_per_credit_pricing_for_unmapped_model():
    from litellm.cost.ocr.calculator import ocr_cost

    cost, _ = ocr_cost(
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=2, credits=4),
        model_info={"ocr_cost_per_credit": 0.25},
    )
    assert cost == pytest.approx(0.25 * 4)


def test_ocr_cost_unmapped_model_without_deployment_pricing_bills_zero():
    from litellm.cost.ocr.calculator import ocr_cost

    cost, _ = ocr_cost(
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=5),
        model_info={"id": "some-deployment-id"},
    )
    assert cost == 0.0


@pytest.mark.usefixtures("_local_model_cost_map")
def test_ocr_cost_deployment_pricing_overrides_cost_map_for_mapped_model():
    from litellm.cost.ocr.calculator import ocr_cost

    map_price: Final = litellm.get_model_info(MAPPED_OCR_MODEL)["ocr_cost_per_page"]
    assert map_price is not None
    override_price: Final = map_price * 10

    cost, _ = ocr_cost(
        model=MAPPED_OCR_MODEL,
        custom_llm_provider="mistral",
        response=_ocr_response(MAPPED_OCR_MODEL, pages_processed=2),
        model_info={"ocr_cost_per_page": override_price},
    )
    assert cost == pytest.approx(override_price * 2)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_ocr_cost_falls_through_to_cost_map_when_deployment_has_no_ocr_pricing():
    from litellm.cost.ocr.calculator import ocr_cost

    map_price: Final = litellm.get_model_info(MAPPED_OCR_MODEL)["ocr_cost_per_page"]
    assert map_price is not None

    cost, _ = ocr_cost(
        model=MAPPED_OCR_MODEL,
        custom_llm_provider="mistral",
        response=_ocr_response(MAPPED_OCR_MODEL, pages_processed=2),
        model_info={"id": "some-deployment-id"},
    )
    assert cost == pytest.approx(map_price * 2)


@pytest.mark.usefixtures("_local_model_cost_map")
def test_ocr_cost_ignores_deployment_credit_pricing_when_response_reports_no_credits():
    from litellm.cost.ocr.calculator import ocr_cost

    map_price: Final = litellm.get_model_info(MAPPED_OCR_MODEL)["ocr_cost_per_page"]
    assert map_price is not None

    cost, _ = ocr_cost(
        model=MAPPED_OCR_MODEL,
        custom_llm_provider="mistral",
        response=_ocr_response(MAPPED_OCR_MODEL, pages_processed=2),
        model_info={"ocr_cost_per_credit": 0.5},
    )
    assert cost == pytest.approx(map_price * 2)


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_completion_cost_ocr_reads_deployment_pricing_from_logging_metadata(metadata_key: str):
    logging_obj = _ocr_logging_obj({metadata_key: {"model_info": {"ocr_cost_per_page": 0.004}}})

    cost = completion_cost(
        completion_response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=3),
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        call_type="ocr",
        custom_pricing=True,
        litellm_logging_obj=logging_obj,
    )
    assert cost == pytest.approx(0.004 * 3)


def test_completion_cost_ocr_prefers_pricing_registered_under_router_model_id(monkeypatch: pytest.MonkeyPatch):
    deployment_id: Final = "ocr-deployment-priced-through-litellm-params"
    monkeypatch.setitem(
        litellm.model_cost, deployment_id, {"mode": "ocr", "litellm_provider": "azure_ai", "ocr_cost_per_page": 0.05}
    )
    logging_obj = _ocr_logging_obj({"metadata": {"model_info": {"mode": "ocr"}}})

    cost = completion_cost(
        completion_response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=3),
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        call_type="ocr",
        custom_pricing=True,
        router_model_id=deployment_id,
        litellm_logging_obj=logging_obj,
    )
    assert cost == pytest.approx(0.05 * 3)


def test_completion_cost_ocr_bills_request_level_pricing_for_direct_sdk_call():
    logging_obj = _ocr_logging_obj({"ocr_cost_per_page": 0.05})

    cost = completion_cost(
        completion_response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=3),
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        call_type="ocr",
        custom_pricing=True,
        litellm_logging_obj=logging_obj,
    )
    assert cost == pytest.approx(0.05 * 3)


def test_completion_cost_ocr_request_level_pricing_fills_in_deployment_model_info_without_ocr_pricing():
    logging_obj = _ocr_logging_obj({"ocr_cost_per_page": 0.05, "metadata": {"model_info": {"mode": "ocr"}}})

    cost = completion_cost(
        completion_response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=3),
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        call_type="ocr",
        custom_pricing=True,
        litellm_logging_obj=logging_obj,
    )
    assert cost == pytest.approx(0.05 * 3)


def test_completion_cost_ocr_ignores_deployment_pricing_without_custom_pricing_flag():
    logging_obj = _ocr_logging_obj({"metadata": {"model_info": {"ocr_cost_per_page": 0.004}}})

    cost = completion_cost(
        completion_response=_ocr_response(UNMAPPED_OCR_MODEL, pages_processed=3),
        model=UNMAPPED_OCR_MODEL,
        custom_llm_provider="azure_ai",
        call_type="ocr",
        custom_pricing=False,
        litellm_logging_obj=logging_obj,
    )
    assert cost == 0.0


def test_completion_cost_prices_responses_websocket_turns_per_service_tier():
    """Issue #41299: a session mixing default and priority turns must price each turn at
    its own returned service_tier, not the summed usage at a single tier."""
    events = [
        {"type": "response.created", "response": {}},
        {
            "type": "response.completed",
            "response": {
                "service_tier": "default",
                "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
            },
        },
        {"type": "rate_limits.updated", "rate_limits": {}},
        {
            "type": "response.completed",
            "response": {
                "service_tier": "priority",
                "usage": {"input_tokens": 60, "output_tokens": 10, "total_tokens": 70},
            },
        },
        {"type": "response.failed", "response": {"usage": None}},
    ]

    partition = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(events)
    assert tuple(partition.keys()) == ("default", "priority")
    assert len(partition["default"]) == 1
    assert len(partition["priority"]) == 1

    logging_obj = Logging(
        model="gpt-5.4",
        messages=[],
        stream=False,
        call_type=CallTypes.aresponses_websocket.value,
        start_time=time.time(),
        litellm_call_id="responses-ws-tier-test",
        function_id="responses-ws-tier-test",
    )
    normalized = logging_obj.normalize_logging_result(result=events)
    assert isinstance(normalized, LiteLLMRealtimeStreamLoggingObject)
    assert normalized.service_tier is None

    def _http_cost(input_tokens: int, output_tokens: int, service_tier: str) -> float:
        return completion_cost(
            completion_response=ResponsesAPIResponse(
                id=f"resp-{service_tier}",
                created_at=1700000000,
                output=[],
                service_tier=service_tier,
                usage=ResponseAPIUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                ),
            ),
            model="gpt-5.4",
            call_type=CallTypes.aresponses.value,
            custom_llm_provider="openai",
        )

    ws_cost = completion_cost(
        completion_response=normalized,
        model="gpt-5.4",
        call_type=CallTypes.aresponses_websocket.value,
        custom_llm_provider="openai",
    )

    assert ws_cost == pytest.approx(_http_cost(100, 40, "default") + _http_cost(60, 10, "priority"))
    assert ws_cost != pytest.approx(_http_cost(160, 50, "default"))
    assert ws_cost != pytest.approx(_http_cost(160, 50, "priority"))


_TIERED_BATCH_MODEL: Final = "lit-tiered-batch-model"
_FLAT_CACHE_BATCH_MODEL: Final = "lit-tiered-batch-model-without-cache-batch-rates"
_TIERED_BATCH_ENTRY: Final = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 8e-6,
        "cache_read_input_token_cost": 2e-7,
        "cache_creation_input_token_cost": 2.5e-6,
        "input_cost_per_token_above_272k_tokens": 4e-6,
        "output_cost_per_token_above_272k_tokens": 1.2e-5,
        "input_cost_per_token_batches": 1e-6,
        "output_cost_per_token_batches": 4e-6,
        "cache_read_input_token_cost_batches": 1e-7,
        "cache_creation_input_token_cost_batches": 1.25e-6,
        "input_cost_per_token_above_272k_tokens_batches": 3e-6,
        "output_cost_per_token_above_272k_tokens_batches": 7e-6,
        "cache_read_input_token_cost_above_272k_tokens_batches": 3e-7,
        "cache_creation_input_token_cost_above_272k_tokens_batches": 3.75e-6,
    }
)
_BATCH_RATE_PREFIXES: Final = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
)


@pytest.fixture
def _tiered_batch_models(_local_model_cost_map: None) -> None:
    litellm.register_model(
        model_cost={
            _TIERED_BATCH_MODEL: {**_TIERED_BATCH_ENTRY},
            _FLAT_CACHE_BATCH_MODEL: {
                key: rate
                for key, rate in _TIERED_BATCH_ENTRY.items()
                if not (key.startswith("cache_") and key.endswith("_batches"))
            },
        },
        persist_across_reloads=False,
    )


def test_batch_cost_calculator_bills_the_long_context_batch_tier_above_272k(_tiered_batch_models: None) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    usage: Final = Usage(prompt_tokens=300_035, completion_tokens=64, total_tokens=300_099)

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=usage, model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(300_035 * 3e-6)
    assert completion_cost_value == pytest.approx(64 * 7e-6)


@pytest.mark.parametrize("prompt_tokens", [272_000, 1_000])
def test_batch_cost_calculator_bills_the_flat_batch_rate_at_or_below_272k(
    _tiered_batch_models: None, prompt_tokens: int
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=64, total_tokens=prompt_tokens + 64)

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=usage, model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(prompt_tokens * 1e-6)
    assert completion_cost_value == pytest.approx(64 * 4e-6)


def test_get_model_info_exposes_every_registered_batch_rate(_tiered_batch_models: None) -> None:
    info: Final = litellm.get_model_info(_TIERED_BATCH_MODEL, custom_llm_provider="openai")
    batch_keys: Final = tuple(key for key in _TIERED_BATCH_ENTRY if key.endswith("_batches"))

    assert len(batch_keys) == 8
    assert {key: info[key] for key in batch_keys} == {key: _TIERED_BATCH_ENTRY[key] for key in batch_keys}


def test_regular_path_never_bills_the_batch_tier_keys(_local_model_cost_map, monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "lit-batch-tier-guard",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 8e-6,
            "input_cost_per_token_batches": 1e-6,
            "output_cost_per_token_batches": 4e-6,
            "input_cost_per_token_above_272k_tokens_batches": 5e-6,
            "output_cost_per_token_above_272k_tokens_batches": 9e-6,
        },
    )

    prompt_cost, completion_cost = litellm.cost_per_token(
        model="lit-batch-tier-guard", custom_llm_provider="openai", prompt_tokens=300_035, completion_tokens=64
    )

    assert prompt_cost == pytest.approx(300_035 * 2e-6)
    assert completion_cost == pytest.approx(64 * 8e-6)


# https://developers.openai.com/api/docs/pricing lists "-" for these models' Batch long context price (2026-11-13)
_OPENAI_MODELS_WITHOUT_A_LONG_CONTEXT_BATCH_PRICE: Final = frozenset({"gpt-5.5-pro"})


@pytest.mark.parametrize("prefix", _BATCH_RATE_PREFIXES)
def test_every_openai_entry_with_a_long_context_rate_and_a_batch_rate_declares_the_batch_tier(
    _local_model_cost_map: None, prefix: str
) -> None:
    undeclared: Final = [
        name
        for name, entry in litellm.model_cost.items()
        if isinstance(entry, dict)
        and name not in _OPENAI_MODELS_WITHOUT_A_LONG_CONTEXT_BATCH_PRICE
        and entry.get("litellm_provider") == "openai"
        and entry.get(f"{prefix}_above_272k_tokens") is not None
        and entry.get(f"{prefix}_batches") is not None
        and entry.get(f"{prefix}_above_272k_tokens_batches") is None
    ]

    assert undeclared == []


@pytest.mark.parametrize("prefix", _BATCH_RATE_PREFIXES)
def test_every_xai_entry_with_a_long_context_rate_and_a_batch_rate_declares_the_batch_tier(
    _local_model_cost_map: None, prefix: str
) -> None:
    undeclared: Final = [
        name
        for name, entry in litellm.model_cost.items()
        if isinstance(entry, dict)
        and entry.get("litellm_provider") == "xai"
        and entry.get(f"{prefix}_above_200k_tokens") is not None
        and entry.get(f"{prefix}_batches") is not None
        and entry.get(f"{prefix}_above_200k_tokens_batches") is None
    ]

    assert undeclared == []


_XAI_TIERED_BATCH_MODEL: Final = "xai/grok-4.3"


def test_xai_batch_tier_discounts_the_long_context_rate_like_the_flat_batch_rate(_local_model_cost_map: None) -> None:
    info: Final = litellm.get_model_info(_XAI_TIERED_BATCH_MODEL, custom_llm_provider="xai")
    flat_discount: Final = info["input_cost_per_token_batches"] / info["input_cost_per_token"]

    for prefix in ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost"):
        tier_discount = info[f"{prefix}_above_200k_tokens_batches"] / info[f"{prefix}_above_200k_tokens"]
        assert tier_discount == pytest.approx(flat_discount)
        assert info[f"{prefix}_above_200k_tokens_batches"] < info[f"{prefix}_above_200k_tokens"]


@pytest.mark.parametrize(("prompt_tokens", "tier"), [(200_000, "_above_200k_tokens_batches"), (199_999, "_batches")])
def test_xai_batch_cost_calculator_bills_the_200k_batch_tier_inclusively(
    _local_model_cost_map: None, prompt_tokens: int, tier: str
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    info: Final = litellm.get_model_info(_XAI_TIERED_BATCH_MODEL, custom_llm_provider="xai")
    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=64, total_tokens=prompt_tokens + 64)

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=usage, model=_XAI_TIERED_BATCH_MODEL, custom_llm_provider="xai"
    )

    assert prompt_cost == pytest.approx(prompt_tokens * info[f"input_cost_per_token{tier}"])
    assert completion_cost_value == pytest.approx(64 * info[f"output_cost_per_token{tier}"])


def test_batch_cost_calculator_ignores_malformed_batch_tier_keys():
    from litellm.cost.batch.calculator import batch_cost_calculator

    usage = Usage(prompt_tokens=300_035, completion_tokens=64, total_tokens=300_099)
    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 8e-6,
            "input_cost_per_token_batches": 1e-6,
            "output_cost_per_token_batches": 4e-6,
            "input_cost_per_token_above_272k_tokens_batches": 2e-6,
            "output_cost_per_token_above_272k_tokens_batches": 6e-6,
            "input_cost_per_token_above_lots_tokens_batches": 1.0,
        },
    )

    prompt_cost, completion_cost = batch_cost_calculator(
        usage=usage, model=_TIERED_BATCH_MODEL, custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(300_035 * 2e-6)
    assert completion_cost == pytest.approx(64 * 6e-6)


def _cached_usage(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )


def test_batch_cost_calculator_bills_cached_tokens_at_the_long_context_batch_cached_rate(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=_cached_usage(300_048, 300_045, 11), model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(3 * 3e-6 + 300_045 * 3e-7)
    assert completion_cost_value == pytest.approx(11 * 7e-6)


def test_batch_cost_calculator_bills_cached_tokens_at_the_flat_batch_cached_rate_at_or_below_272k(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, _ = batch_cost_calculator(
        usage=_cached_usage(1_000, 900, 4), model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(100 * 1e-6 + 900 * 1e-7)


def test_batch_cost_calculator_bills_cached_tokens_at_the_standard_cache_rate_without_a_cached_batch_rate(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, _ = batch_cost_calculator(
        usage=_cached_usage(300_048, 300_045, 11), model=_FLAT_CACHE_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(3 * 3e-6 + 300_045 * 2e-7)


def _cache_write_usage(prompt_tokens: int, cache_write_tokens: int, completion_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=cache_write_tokens),
    )


def test_batch_cost_calculator_bills_cache_write_tokens_at_the_long_context_batch_cache_write_rate(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=_cache_write_usage(300_048, 300_045, 4), model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(3 * 3e-6 + 300_045 * 3.75e-6)
    assert completion_cost_value == pytest.approx(4 * 7e-6)


def test_batch_cost_calculator_bills_cache_write_tokens_at_the_flat_batch_cache_write_rate_at_or_below_272k(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, _ = batch_cost_calculator(
        usage=_cache_write_usage(1_000, 900, 4), model=_TIERED_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(100 * 1e-6 + 900 * 1.25e-6)


def test_batch_cost_calculator_bills_cache_write_tokens_at_the_batch_input_rate_without_a_cache_write_batch_rate(
    _tiered_batch_models: None,
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, _ = batch_cost_calculator(
        usage=_cache_write_usage(300_048, 300_045, 4), model=_FLAT_CACHE_BATCH_MODEL, custom_llm_provider="openai"
    )

    assert prompt_cost == pytest.approx(300_048 * 3e-6)


_TWELVE_HOUR_BATCH_MODEL_INFO: Final = cast(
    ModelInfo,
    {
        "input_cost_per_token_batches": 1e-6,
        "input_cost_per_token_above_272k_tokens_batches": 3e-6,
        "cache_creation_input_token_cost_batches": 1.25e-6,
        "cache_creation_input_token_cost_above_272k_tokens_batches": 3.75e-6,
        "cache_creation_input_token_cost_above_12hr_batches": 2.5e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches": 7.5e-6,
        "output_cost_per_token_batches": 4e-6,
    },
)


def _twelve_hour_cache_write_usage(prompt_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=4,
        total_tokens=prompt_tokens + 4,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=0,
            cache_creation_tokens=500,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_30m_input_tokens=300, ephemeral_12h_input_tokens=200
            ),
        ),
    )


@pytest.mark.parametrize(
    ("prompt_tokens", "input_rate", "write_rate", "twelve_hour_rate"),
    [(1_000, 1e-6, 1.25e-6, 2.5e-6), (272_000, 1e-6, 1.25e-6, 2.5e-6), (300_000, 3e-6, 3.75e-6, 7.5e-6)],
)
def test_batch_cost_calculator_bills_12h_cache_writes_at_the_12h_batch_rate_for_the_crossed_tier(
    prompt_tokens: int, input_rate: float, write_rate: float, twelve_hour_rate: float
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    prompt_cost, completion_cost_value = batch_cost_calculator(
        usage=_twelve_hour_cache_write_usage(prompt_tokens),
        model="lit-12h-batch-model",
        custom_llm_provider="openai",
        model_info=_TWELVE_HOUR_BATCH_MODEL_INFO,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - 500) * input_rate + 300 * write_rate + 200 * twelve_hour_rate)
    assert completion_cost_value == pytest.approx(4 * 4e-6)


@pytest.mark.parametrize(
    ("prompt_tokens", "input_rate", "twelve_hour_write_rate"), [(1_000, 1e-6, 2.5e-6), (300_000, 3e-6, 7.5e-6)]
)
def test_batch_cost_calculator_bills_12h_cache_writes_once_when_only_the_12h_batch_key_exists(
    prompt_tokens: int, input_rate: float, twelve_hour_write_rate: float
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    model_info: Final = cast(
        ModelInfo,
        {
            key: rate
            for key, rate in _TWELVE_HOUR_BATCH_MODEL_INFO.items()
            if not key.startswith("cache_creation_input_token_cost_")
            or key.startswith("cache_creation_input_token_cost_above_12hr")
        },
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=_twelve_hour_cache_write_usage(prompt_tokens),
        model="lit-12h-batch-model",
        custom_llm_provider="openai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - 200) * input_rate + 200 * twelve_hour_write_rate)


@pytest.mark.parametrize(("prompt_tokens", "write_rate"), [(1_000, 1.25e-6), (300_000, 3.75e-6)])
def test_batch_cost_calculator_bills_12h_cache_writes_at_the_batch_cache_write_rate_without_a_12h_batch_key(
    prompt_tokens: int, write_rate: float
) -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    model_info: Final = cast(
        ModelInfo,
        {
            key: rate
            for key, rate in _TWELVE_HOUR_BATCH_MODEL_INFO.items()
            if not key.startswith("cache_creation_input_token_cost_above_12hr")
        },
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=_twelve_hour_cache_write_usage(prompt_tokens),
        model="lit-12h-batch-model",
        custom_llm_provider="openai",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(
        (prompt_tokens - 500) * (1e-6 if prompt_tokens <= 272_000 else 3e-6) + 500 * write_rate
    )


def test_batch_cost_calculator_prices_modalities_and_cached_tokens_together_in_the_crossed_tier() -> None:
    from litellm.cost.batch.calculator import batch_cost_calculator

    model_info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token_batches": 1e-6,
            "input_cost_per_token_above_272k_tokens_batches": 3e-6,
            "input_cost_per_audio_token_batches": 5e-6,
            "cache_read_input_token_cost_batches": 1e-7,
            "cache_read_input_token_cost_above_272k_tokens_batches": 3e-7,
        },
    )
    usage: Final = Usage(
        prompt_tokens=300_000,
        completion_tokens=0,
        total_tokens=300_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=64, image_tokens=10, cached_tokens=1_000),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage, model=_TIERED_BATCH_MODEL, custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(298_926 * 3e-6 + 64 * 5e-6 + 10 * 3e-6 + 1_000 * 3e-7)


def test_batch_cost_calculator_prices_cached_audio_at_its_batch_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_token_batches": 1e-6,
        "input_cost_per_audio_token": 6e-6,
        "input_cost_per_audio_token_batches": 3e-6,
        "cache_read_input_token_cost": 8e-7,
        "cache_read_input_token_cost_batches": 4e-7,
        "cache_read_input_audio_token_cost": 5e-7,
        "cache_read_input_audio_token_cost_batches": 2e-7,
    }
    usage: Final = Usage(
        prompt_tokens=40,
        completion_tokens=0,
        total_tokens=40,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=20,
            audio_tokens=20,
            cached_tokens=10,
            cached_tokens_details=CachedTokensDetails(text_tokens=5, audio_tokens=5),
        ),
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage,
        model="gemini-audio-batch-test-model",
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    expected: Final = (
        15 * model_info["input_cost_per_token_batches"]
        + 15 * model_info["input_cost_per_audio_token_batches"]
        + 5 * model_info["cache_read_input_token_cost_batches"]
        + 5 * model_info["cache_read_input_audio_token_cost_batches"]
    )
    assert prompt_cost == pytest.approx(expected)


QWEN3_NEXT_REGIONS: Final = ("ap-northeast-1", "ap-south-1", "ap-southeast-2", "eu-west-1", "eu-west-2", "sa-east-1")


@pytest.mark.parametrize("region", QWEN3_NEXT_REGIONS)
def test_cost_per_token_bedrock_qwen3_next_uses_regional_entry_not_us_rate(
    monkeypatch: pytest.MonkeyPatch, region: str
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    regional: Final = litellm.model_cost[f"bedrock/{region}/qwen.qwen3-next-80b-a3b"]
    us: Final = litellm.model_cost["qwen.qwen3-next-80b-a3b"]
    assert regional["input_cost_per_token"] != us["input_cost_per_token"]
    assert regional["output_cost_per_token"] != us["output_cost_per_token"]

    prompt_tokens, completion_tokens = 1000, 500
    prompt_usd, completion_usd = cost_per_token(
        model=f"bedrock/{region}/qwen.qwen3-next-80b-a3b",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        custom_llm_provider="bedrock",
    )

    assert prompt_usd == pytest.approx(prompt_tokens * regional["input_cost_per_token"])
    assert completion_usd == pytest.approx(completion_tokens * regional["output_cost_per_token"])


def test_cost_per_token_bedrock_nemotron_super_3_uses_eu_west_2_entry_not_us_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    regional_key: Final = "bedrock/eu-west-2/nvidia.nemotron-super-3-120b"
    regional: Final = litellm.model_cost[regional_key]
    us: Final = litellm.model_cost["nvidia.nemotron-super-3-120b"]
    assert regional["input_cost_per_token"] != us["input_cost_per_token"]
    assert regional["output_cost_per_token"] != us["output_cost_per_token"]

    prompt_tokens, completion_tokens = 1000, 500
    prompt_usd, completion_usd = cost_per_token(
        model=regional_key,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        custom_llm_provider="bedrock",
    )

    assert prompt_usd == pytest.approx(prompt_tokens * regional["input_cost_per_token"])
    assert completion_usd == pytest.approx(completion_tokens * regional["output_cost_per_token"])


GPT_REALTIME_2_FAMILY: Final = (
    "azure/gpt-realtime-2.1",
    "azure/gpt-realtime-2.1-mini",
    "gpt-realtime-2",
    "gpt-realtime-2.1",
    "gpt-realtime-2.1-mini",
)


def test_gpt_realtime_2_family_prices_audio_cache_writes_and_reads_alike(_local_model_cost_map: None) -> None:
    audio_cache_rates: Final = {
        model: (
            litellm.model_cost[model].get("cache_read_input_audio_token_cost"),
            litellm.model_cost[model].get("cache_creation_input_audio_token_cost"),
        )
        for model in GPT_REALTIME_2_FAMILY
    }

    # Azure publishes one cached-audio meter per gpt-realtime-2 deployment,
    # https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/, checked 2026-09-23
    assert all(read is not None and write == read for read, write in audio_cache_rates.values()), audio_cache_rates
    assert len(audio_cache_rates) == len(GPT_REALTIME_2_FAMILY)


GEMINI_LIVE_NATIVE_AUDIO_CASES: Final = (
    ("gemini-live-2.5-flash-native-audio", "vertex_ai"),
    ("gemini-live-2.5-flash-preview-native-audio-09-2025", "vertex_ai"),
    ("gemini/gemini-live-2.5-flash-preview-native-audio-09-2025", "gemini"),
)


@pytest.mark.parametrize(("model", "provider"), GEMINI_LIVE_NATIVE_AUDIO_CASES)
def test_gemini_live_native_audio_carries_no_cached_input_rate(
    _local_model_cost_map: None, model: str, provider: str
) -> None:
    # the Vertex pricing table prints N/A for cached input on every Live row,
    # https://cloud.google.com/vertex-ai/generative-ai/pricing, checked 2026-09-23
    assert litellm.get_model_info(model, custom_llm_provider=provider)["cache_read_input_token_cost"] is None

    prompt_usd, _ = cost_per_token(
        model=model,
        prompt_tokens=101_000,
        completion_tokens=0,
        custom_llm_provider=provider,
        usage_object=Usage(
            prompt_tokens=101_000,
            completion_tokens=0,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=100_000),
        ),
    )
    fresh_usd, _ = cost_per_token(
        model=model,
        prompt_tokens=101_000,
        completion_tokens=0,
        custom_llm_provider=provider,
        usage_object=Usage(prompt_tokens=101_000, completion_tokens=0),
    )

    assert prompt_usd == pytest.approx(fresh_usd), (
        "with no cached rate the cached tokens bill at the input rate, so a phantom discount cannot appear"
    )
    assert prompt_usd > 0


@pytest.mark.parametrize(("model", "provider"), GEMINI_LIVE_NATIVE_AUDIO_CASES)
def test_gemini_live_native_audio_declares_prompt_caching_unsupported(
    _local_model_cost_map: None, model: str, provider: str
) -> None:
    # the Vertex context-caching supported-model lists contain no Live model while 2.5 Flash is listed,
    # https://cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview, checked 2026-09-23
    assert litellm.get_model_info(model, custom_llm_provider=provider)["supports_prompt_caching"] is False
    assert supports_prompt_caching(model=model, custom_llm_provider=provider) is False
    assert supports_prompt_caching(model="gemini-2.5-flash", custom_llm_provider="vertex_ai") is True, (
        "control: the helper swallows a lookup error into False, so without this a broken lookup reads as a pass"
    )


@pytest.mark.parametrize(
    "model",
    ["gemini-live-2.5-flash-native-audio", "vertex_ai/gemini-live-2.5-flash-native-audio"],
)
def test_gemini_live_native_audio_limits_and_capabilities_match_vendor_model_card(
    _local_model_cost_map: None, model: str
) -> None:
    info = litellm.get_model_info(model)

    # the Vertex model card for gemini-live-2.5-flash-native-audio publishes these limits and flags,
    # https://cloud.google.com/vertex-ai/generative-ai/docs/models, checked 2026-09-23
    assert info["max_input_tokens"] == 131072
    assert info["max_output_tokens"] == 65536
    assert info["max_tokens"] == 65536
    assert info["supports_response_schema"] is False
    assert info["supports_url_context"] is False
    assert info["supports_pdf_input"] is False


def test_realtime_honours_deployment_custom_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a deployment's pricing override never reached realtime costing.

    `model_info` overrides are registered under the deployment's own model_id, and
    only `_select_model_name_for_cost_calc` knows to look there. The realtime branch
    discarded that result and priced by the model the session reported, so a config
    that zeroes a realtime deployment was billed at the public rate anyway. Audio is
    the bulk of a voice call, so the gap was most of the cost.
    """
    from litellm.types.utils import CompletionTokensDetailsWrapper

    model = "gemini-3.1-flash-live-preview"
    deployment_key = "deployment-id-for-a-zero-rated-realtime-group"
    paid = litellm.model_cost[model]
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_key,
        {
            **paid,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "input_cost_per_audio_token": 0.0,
            "output_cost_per_audio_token": 0.0,
            "cache_read_input_token_cost": 0.0,
        },
    )

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": model}},
        {
            "type": "response.done",
            "response": {"usage": {"input_tokens": 10, "output_tokens": 200, "total_tokens": 210}},
        },
    ]
    usage = Usage(
        prompt_tokens=10,
        completion_tokens=200,
        total_tokens=210,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=10, cached_tokens=0),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=20, audio_tokens=180),
    )

    paid_cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="gemini",
        litellm_model_name=model,
    )
    expected_paid = (
        10 * paid["input_cost_per_token"]
        + 20 * paid["output_cost_per_token"]
        + 180 * paid["output_cost_per_audio_token"]
    )
    assert paid_cost == pytest.approx(expected_paid, rel=1e-9)
    assert paid_cost > 0

    zero_rated_cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="gemini",
        litellm_model_name=model,
        custom_pricing_model=deployment_key,
    )
    assert zero_rated_cost == 0.0


def test_realtime_honours_a_provider_prefixed_zero_rated_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the override arrived provider-prefixed and was read as pricing nothing.

    `_select_model_name_for_cost_calc` hands back `<provider>/<model_id>`, so the name reaching
    the pricing guard carries a prefix the raw cost-map lookups cannot strip. The rates resolved
    correctly through `get_model_info`, then the guard rejected them as undeclared and the session
    billed the public rates. A zero-rated deployment must stay at zero however its name arrives.
    """
    from litellm.types.utils import CompletionTokensDetailsWrapper

    model = "gemini-live-2.5-flash-native-audio"
    deployment_key = "deployment-id-for-a-prefixed-zero-rated-realtime-group"
    paid = litellm.model_cost[model]
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_key,
        {
            **paid,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "input_cost_per_audio_token": 0.0,
            "output_cost_per_audio_token": 0.0,
        },
    )

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": model}},
        {
            "type": "response.done",
            "response": {"usage": {"input_tokens": 219, "output_tokens": 81, "total_tokens": 300}},
        },
    ]
    usage = Usage(
        prompt_tokens=219,
        completion_tokens=81,
        total_tokens=300,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=16, audio_tokens=203),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=23, audio_tokens=58),
    )

    paid_cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="vertex_ai",
        litellm_model_name=model,
    )
    assert paid_cost > 0

    zero_rated_cost = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="vertex_ai",
        litellm_model_name=model,
        custom_pricing_model=f"vertex_ai/{deployment_key}",
    )
    assert zero_rated_cost == 0.0


def test_unpriced_deployment_entry_still_falls_through_to_the_session_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard's own purpose must survive: an entry that prices nothing is not an override.

    Deployments are auto-registered under their model_id with no rates at all, and those must
    keep billing at the session model's public rates rather than silently costing nothing.
    """
    from litellm.types.utils import CompletionTokensDetailsWrapper

    model = "gemini-live-2.5-flash-native-audio"
    deployment_key = "deployment-id-with-no-declared-rates"
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_key,
        {key: value for key, value in litellm.model_cost[model].items() if "cost_per" not in key},
    )

    results: OpenAIRealtimeStreamList = [
        {"type": "session.created", "session": {"model": model}},
        {
            "type": "response.done",
            "response": {"usage": {"input_tokens": 219, "output_tokens": 81, "total_tokens": 300}},
        },
    ]
    usage = Usage(
        prompt_tokens=219,
        completion_tokens=81,
        total_tokens=300,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=16, audio_tokens=203),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=23, audio_tokens=58),
    )

    with_unpriced_override = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="vertex_ai",
        litellm_model_name=model,
        custom_pricing_model=f"vertex_ai/{deployment_key}",
    )
    without_override = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=usage,
        custom_llm_provider="vertex_ai",
        litellm_model_name=model,
    )
    assert with_unpriced_override == pytest.approx(without_override, rel=1e-9)
    assert with_unpriced_override > 0


def test_realtime_audio_only_override_bills_audio_at_the_deployment_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: an audio-only pricing override was never selected as the pricing key.

    The deployment-selection guard recognised only text, per-second, per-query and
    tiered rates, so a deployment that priced just the audio meters was passed over
    and the session kept billing the public rates for the exact tokens it priced.
    """
    from litellm.types.utils import CompletionTokensDetailsWrapper

    model = "gemini-live-2.5-flash-native-audio"
    deployment_key = "deployment-id-for-an-audio-only-realtime-group"
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_key,
        {
            "litellm_provider": "vertex_ai",
            "mode": "realtime",
            "input_cost_per_audio_token": 0.0,
            "output_cost_per_audio_token": 0.0,
        },
    )

    logging_object = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(
            prompt_tokens=203,
            completion_tokens=58,
            total_tokens=261,
            prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=203),
            completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=58),
        ),
        results=[
            {"type": "session.created", "session": {"model": model}},
            {
                "type": "response.done",
                "response": {"usage": {"input_tokens": 203, "output_tokens": 58, "total_tokens": 261}},
            },
        ],
    )

    public_cost = completion_cost(
        completion_response=logging_object,
        model=model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="vertex_ai",
    )
    assert public_cost > 0

    overridden_cost = completion_cost(
        completion_response=logging_object,
        model=model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="vertex_ai",
        custom_pricing=True,
        router_model_id=deployment_key,
    )
    assert overridden_cost == pytest.approx(0.0)


def test_realtime_session_falls_back_to_base_model_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a priced base_model was discarded for realtime sessions.

    The resolved base model only reached the realtime cost path when custom pricing
    was on, so a session reporting an alias unmapped in the cost map recorded zero
    instead of the base model's published price.
    """
    from litellm.types.utils import CompletionTokensDetailsWrapper

    base_model = "gemini-live-2.5-flash-native-audio"
    logging_object = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(
            prompt_tokens=219,
            completion_tokens=81,
            total_tokens=300,
            prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=16, audio_tokens=203),
            completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=23, audio_tokens=58),
        ),
        results=[
            {
                "type": "session.created",
                "session": {"model": "my-voice-alias"},
            },
            {
                "type": "response.done",
                "response": {"usage": {"input_tokens": 219, "output_tokens": 81, "total_tokens": 300}},
            },
        ],
    )

    aliased_cost = completion_cost(
        completion_response=logging_object,
        model="my-voice-alias",
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="vertex_ai",
        base_model=base_model,
    )
    base_cost = completion_cost(
        completion_response=logging_object,
        model=base_model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="vertex_ai",
    )
    assert aliased_cost == pytest.approx(base_cost, rel=1e-9)
    assert aliased_cost > 0


def test_base_model_does_not_override_transcription_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    base_model = "gpt-realtime-2"
    asr_model = "gpt-4o-transcribe"
    logging_object = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(),
        results=[
            {
                "type": "session.created",
                "session": {
                    "model": "my-voice-alias",
                    "audio": {"input": {"transcription": {"model": asr_model}}},
                },
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "usage": {
                    "type": "tokens",
                    "input_token_details": {"audio_tokens": 400, "text_tokens": 12},
                    "output_tokens": 30,
                },
            },
        ],
    )

    with_base_model = completion_cost(
        completion_response=logging_object,
        model="my-voice-alias",
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
        base_model=base_model,
    )
    asr_priced = completion_cost(
        completion_response=logging_object,
        model="my-voice-alias",
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
    )
    realtime_card = litellm.model_cost[base_model]
    billed_at_realtime = (
        400 * realtime_card["input_cost_per_audio_token"]
        + 12 * realtime_card["input_cost_per_token"]
        + 30 * realtime_card["output_cost_per_audio_token"]
    )
    assert billed_at_realtime != pytest.approx(asr_priced, rel=1e-9)
    assert with_base_model == pytest.approx(asr_priced, rel=1e-9)
    assert with_base_model > 0


def test_realtime_base_model_outranks_the_session_reported_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    from litellm.types.utils import CompletionTokensDetailsWrapper

    session_model = "gpt-realtime-mini"
    base_model = "gpt-realtime-2"

    def logging_object_for(session: str) -> LiteLLMRealtimeStreamLoggingObject:
        return LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(
                prompt_tokens=120,
                completion_tokens=60,
                total_tokens=180,
                prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=20, audio_tokens=100),
                completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=10, audio_tokens=50),
            ),
            results=[
                {
                    "type": "session.created",
                    "session": {"model": session},
                },
                {
                    "type": "response.done",
                    "response": {"usage": {"input_tokens": 120, "output_tokens": 60, "total_tokens": 180}},
                },
            ],
        )

    with_base_model = completion_cost(
        completion_response=logging_object_for(session_model),
        model=session_model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
        base_model=base_model,
    )
    base_priced = completion_cost(
        completion_response=logging_object_for(base_model),
        model=base_model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
    )
    session_priced = completion_cost(
        completion_response=logging_object_for(session_model),
        model=session_model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
    )
    assert base_priced != pytest.approx(session_priced, rel=1e-9)
    assert with_base_model == pytest.approx(base_priced, rel=1e-9)


def test_baseten_glm_5_3_fast_is_priced_from_registry(_local_model_cost_map: None) -> None:
    model: Final = "baseten/zai-org/GLM-5.3-Fast"
    prompt_tokens: Final = 1000
    completion_tokens: Final = 500

    prompt_usd, completion_usd = litellm.cost_per_token(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    entry: Final = litellm.model_cost[model]
    assert prompt_usd == pytest.approx(prompt_tokens * entry["input_cost_per_token"])
    assert completion_usd == pytest.approx(completion_tokens * entry["output_cost_per_token"])
    assert prompt_usd > 0
    assert completion_usd > 0


def test_completion_cost_charges_explicit_per_token_rates_over_registered_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "smoke-priced-model",
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "openai", "mode": "chat"},
    )
    response: Final = ModelResponse(
        model="smoke-priced-model",
        choices=[],
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="smoke-priced-model",
        custom_llm_provider="openai",
        custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
    )

    assert cost == pytest.approx(100 * 0.001 + 50 * 0.002)


def test_completion_cost_is_zero_when_explicit_rates_are_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "smoke-priced-model",
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "openai", "mode": "chat"},
    )
    response: Final = ModelResponse(
        model="smoke-priced-model",
        choices=[],
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="smoke-priced-model",
        custom_llm_provider="openai",
        custom_cost_per_token={"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
    )

    assert cost == 0.0


@pytest.mark.parametrize(
    ("requested", "served", "expected"),
    [
        (None, "priority", "priority"),
        ("priority", "flex", "flex"),
        ("priority", "default", None),
        ("priority", "standard", None),
        ("priority", "auto", "priority"),
        ("priority", "scale", "priority"),
        ("priority", None, "priority"),
        ("auto", None, None),
        (None, "Priority", "priority"),
        ("flex", "on_demand", "flex"),
    ],
)
def test_resolve_billable_service_tier(requested: object, served: object, expected: str | None) -> None:
    from litellm.cost.shared.response_usage import resolve_billable_service_tier as _resolve_billable_service_tier

    assert _resolve_billable_service_tier(requested=requested, served=served) == expected


def _served_tier_cost_model(monkeypatch: pytest.MonkeyPatch) -> str:
    model: Final = "served-tier-cost-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "input_cost_per_token_priority": 0.01,
            "output_cost_per_token_priority": 0.02,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    return model


def test_completion_cost_bills_base_when_served_default_overrides_requested_priority(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = _served_tier_cost_model(monkeypatch)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    setattr(response, "service_tier", "default")

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
        optional_params={"service_tier": "priority"},
    )

    assert cost == pytest.approx(100 * 0.001 + 50 * 0.002)


def test_completion_cost_bills_priority_when_served_tier_overrides_missing_request(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = _served_tier_cost_model(monkeypatch)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    setattr(response, "service_tier", "priority")

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(100 * 0.01 + 50 * 0.02)


def test_completion_cost_bills_base_when_gemini_serves_on_demand(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = _served_tier_cost_model(monkeypatch)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    response._hidden_params["provider_specific_fields"] = {"traffic_type": "ON_DEMAND"}

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
        optional_params={"service_tier": "priority"},
    )

    assert cost == pytest.approx(100 * 0.001 + 50 * 0.002)


def test_an_unpriced_provider_slug_does_not_bill_the_turn_at_zero(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    response_model: Final = "anthropic/claude-test-42161-response"
    reported_model: Final = "claude-test-42161-unmapped"
    monkeypatch.delitem(litellm.model_cost, reported_model, raising=False)
    monkeypatch.delitem(litellm.model_cost, f"anthropic/{reported_model}", raising=False)
    monkeypatch.setitem(
        litellm.model_cost,
        response_model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )
    response: Final = ModelResponse(
        model=response_model,
        choices=[],
        usage=Usage(prompt_tokens=38, completion_tokens=24, total_tokens=62),
    )
    response._hidden_params["provider_response_model"] = reported_model

    cost: Final = completion_cost(completion_response=response, custom_llm_provider="anthropic")

    assert cost == pytest.approx(38 * 0.001 + 24 * 0.002)


@pytest.mark.parametrize("reported_rate", (0.0, 0.01))
def test_a_priced_provider_slug_still_decides_the_rate(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, reported_rate: float
) -> None:
    response_model: Final = "anthropic/claude-test-42161-response"
    reported_model: Final = "claude-test-42161-reported"
    monkeypatch.setitem(
        litellm.model_cost,
        response_model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"anthropic/{reported_model}",
        {
            "input_cost_per_token": reported_rate,
            "output_cost_per_token": reported_rate * 2,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )
    response: Final = ModelResponse(
        model=response_model,
        choices=[],
        usage=Usage(prompt_tokens=38, completion_tokens=24, total_tokens=62),
    )
    response._hidden_params["provider_response_model"] = reported_model

    cost: Final = completion_cost(completion_response=response, custom_llm_provider="anthropic")

    assert cost == pytest.approx(38 * reported_rate + 24 * reported_rate * 2)


def test_custom_pricing_as_completion_cost_param():
    from litellm import Choices, Message, ModelResponse
    from litellm.utils import Usage

    resp = ModelResponse(
        id="chatcmpl-e41836bb-bb8b-4df2-8e70-8f3e160155ac",
        choices=[
            Choices(
                finish_reason=None,
                index=0,
                message=Message(
                    content=" Sure! Here is a short poem about the sky:\n\nA canvas of blue, a",
                    role="assistant",
                ),
            )
        ],
        created=1700775391,
        model="ft:gpt-3.5-turbo:my-org:custom_suffix:id",
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(prompt_tokens=21, completion_tokens=17, total_tokens=38),
    )

    cost = litellm.completion_cost(
        completion_response=resp,
        custom_cost_per_token={
            "input_cost_per_token": 1000,
            "output_cost_per_token": 20,
        },
    )

    expected_cost = 1000 * 21 + 17 * 20

    assert round(cost, 5) == round(expected_cost, 5)


def test_cost_ft_gpt_35():
    try:
        # this tests if litellm.completion_cost can calculate cost for ft:gpt-3.5-turbo:my-org:custom_suffix:id
        # it needs to lookup  ft:gpt-3.5-turbo in the litellm model_cost map to get the correct cost
        from litellm import Choices, Message, ModelResponse
        from litellm.utils import Usage

        litellm.set_verbose = True

        resp = ModelResponse(
            id="chatcmpl-e41836bb-bb8b-4df2-8e70-8f3e160155ac",
            choices=[
                Choices(
                    finish_reason=None,
                    index=0,
                    message=Message(
                        content=" Sure! Here is a short poem about the sky:\n\nA canvas of blue, a",
                        role="assistant",
                    ),
                )
            ],
            created=1700775391,
            model="ft:gpt-3.5-turbo:my-org:custom_suffix:id",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=21, completion_tokens=17, total_tokens=38),
        )

        cost = litellm.completion_cost(completion_response=resp, custom_llm_provider="openai")
        print("\n Calculated Cost for ft:gpt-3.5", cost)
        input_cost = model_cost["ft:gpt-3.5-turbo"]["input_cost_per_token"]
        output_cost = model_cost["ft:gpt-3.5-turbo"]["output_cost_per_token"]
        print(input_cost, output_cost)
        expected_cost = (input_cost * resp.usage.prompt_tokens) + (output_cost * resp.usage.completion_tokens)
        print("\n Excpected cost", expected_cost)
        assert cost == expected_cost
    except Exception as e:
        print(f"Error: {e}")
        pytest.fail(f"Cost Calc failed for ft:gpt-3.5. Expected {expected_cost}, Calculated cost {cost}")


def test_cost_azure_gpt_35():
    try:
        # this tests if litellm.completion_cost can calculate cost for azure/chatgpt-deployment-2 which maps to azure/gpt-3.5-turbo
        # for this test we check if passing `model` to completion_cost overrides the completion cost
        from litellm import Choices, Message, ModelResponse
        from litellm.utils import Usage

        resp = ModelResponse(
            id="chatcmpl-e41836bb-bb8b-4df2-8e70-8f3e160155ac",
            choices=[
                Choices(
                    finish_reason=None,
                    index=0,
                    message=Message(
                        content=" Sure! Here is a short poem about the sky:\n\nA canvas of blue, a",
                        role="assistant",
                    ),
                )
            ],
            model="azure/gpt-35-turbo",  # azure always has model written like this
            usage=Usage(prompt_tokens=21, completion_tokens=17, total_tokens=38),
        )

        cost = litellm.completion_cost(completion_response=resp, model="azure/chatgpt-deployment-2")
        print("\n Calculated Cost for azure/gpt-3.5-turbo", cost)
        input_cost = model_cost["azure/gpt-35-turbo"]["input_cost_per_token"]
        output_cost = model_cost["azure/gpt-35-turbo"]["output_cost_per_token"]
        expected_cost = (input_cost * resp.usage.prompt_tokens) + (output_cost * resp.usage.completion_tokens)
        print("\n Excpected cost", expected_cost)
        assert cost == expected_cost
    except Exception as e:
        pytest.fail(f"Cost Calc failed for azure/gpt-3.5-turbo. {str(e)}")


def test_cost_bedrock_pricing_actual_calls():
    litellm.set_verbose = True
    model = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    messages = [{"role": "user", "content": "Hey, how's it going?"}]
    response = litellm.completion(model=model, messages=messages, mock_response="hello cool one")

    print("response", response)
    cost = litellm.completion_cost(
        model="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        completion_response=response,
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
    )
    assert cost > 0


def test_whisper_openai():
    litellm.set_verbose = True
    transcription = TranscriptionResponse(
        text="Four score and seven years ago, our fathers brought forth on this continent a new nation, conceived in liberty and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure."
    )

    setattr(transcription, "duration", 3)
    transcription._hidden_params = {
        "model": "whisper-1",
        "custom_llm_provider": "openai",
        "optional_params": {},
        "model_id": None,
    }
    _total_time_in_seconds = 3

    cost = litellm.completion_cost(model="whisper-1", completion_response=transcription)

    print(f"cost: {cost}")
    print(f"whisper dict: {litellm.model_cost['whisper-1']}")
    expected_cost = round(
        litellm.model_cost["whisper-1"]["output_cost_per_second"] * _total_time_in_seconds,
        5,
    )
    assert round(cost, 5) == round(expected_cost, 5)


def test_whisper_azure():
    litellm.set_verbose = True
    transcription = TranscriptionResponse(
        text="Four score and seven years ago, our fathers brought forth on this continent a new nation, conceived in liberty and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure."
    )
    transcription._hidden_params = {
        "model": "whisper-1",
        "custom_llm_provider": "azure",
        "optional_params": {},
        "model_id": None,
    }
    _total_time_in_seconds = 3
    setattr(transcription, "duration", _total_time_in_seconds)

    cost = litellm.completion_cost(model="azure/azure-whisper", completion_response=transcription)

    print(f"cost: {cost}")
    print(f"whisper dict: {litellm.model_cost['whisper-1']}")
    expected_cost = round(
        litellm.model_cost["whisper-1"]["output_cost_per_second"] * _total_time_in_seconds,
        5,
    )
    assert round(cost, 5) == round(expected_cost, 5)


def _per_second_transcription(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str, response_object: Mapping[str, object]
) -> TranscriptionResponse:
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_second": 0.01, "litellm_provider": provider, "mode": "audio_transcription"},
    )
    return convert_to_model_response_object(
        response_object={"text": "What is the weather in Paris?", **response_object},
        model_response_object=TranscriptionResponse(),
        hidden_params={"model": model, "custom_llm_provider": provider},
        response_type="audio_transcription",
    )


@pytest.mark.parametrize(
    ("provider", "model", "measured"),
    [
        ("openai", "whisper-fake", {}),
        ("openai", "whisper-fake", {"_audio_transcription_duration": 2.4}),
        ("openai", "whisper-fake", {"duration": 2.4}),
        ("openai", "gpt-fake-transcribe", {"_audio_transcription_duration": 2.4}),
        ("azure", "whisper-fake", {"_audio_transcription_duration": 2.4}),
    ],
    ids=[
        "unmeasured_upload",
        "measured_upload",
        "verbose_json_duration",
        "gpt_transcribe_model",
        "azure",
    ],
)
def test_transcription_cost_bills_the_seconds_the_provider_billed(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str, measured: Mapping[str, float]
) -> None:
    transcription: Final = _per_second_transcription(
        monkeypatch, provider, model, {"usage": {"type": "duration", "seconds": 3}, **measured}
    )

    cost: Final = completion_cost(
        completion_response=transcription, model=f"{provider}/{model}", call_type="atranscription"
    )

    assert cost == pytest.approx(0.01 * 3)


def test_transcription_cost_bills_the_seconds_the_provider_metered_over_the_reported_audio_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcription: Final = _per_second_transcription(
        monkeypatch, "openai", "whisper-fake", {"usage": {"type": "duration", "seconds": 3}, "duration": 3}
    )
    transcription.set_audio_transcription_billed_seconds(7.0)

    cost: Final = completion_cost(
        completion_response=transcription, model="openai/whisper-fake", call_type="atranscription"
    )

    assert transcription.usage is not None and transcription.usage.seconds == 3
    assert cost == pytest.approx(0.01 * 7)


@pytest.mark.parametrize(
    ("measured", "expected_seconds"),
    [({"_audio_transcription_duration": 2.4}, 2.4), ({"duration": 2.4}, 2.4), ({}, 0.0)],
    ids=["measured_upload", "reply_duration", "nothing_known"],
)
def test_transcription_cost_without_provider_seconds_bills_the_measured_length(
    monkeypatch: pytest.MonkeyPatch, measured: Mapping[str, float], expected_seconds: float
) -> None:
    transcription: Final = _per_second_transcription(monkeypatch, "openai", "whisper-fake", measured)

    cost: Final = completion_cost(
        completion_response=transcription, model="openai/whisper-fake", call_type="atranscription"
    )

    assert cost == pytest.approx(0.01 * expected_seconds)


@pytest.mark.parametrize(
    ("model", "duration", "billed_seconds"),
    [
        ("whisper-large-v3-turbo", 2.4, 10.0),
        ("whisper-large-v3-turbo", 10.0, 10.0),
        ("whisper-large-v3-turbo", 12.4, 12.4),
        ("whisper-large-v3", 2.4, 10.0),
        ("whisper-large-v3", None, 0.0),
    ],
)
def test_groq_transcription_cost_applies_billed_duration_minimum(
    monkeypatch: pytest.MonkeyPatch, model: str, duration: float | None, billed_seconds: float
) -> None:
    """Groq documents a 10-second minimum at https://console.groq.com/docs/speech-to-text (2026-11-18)."""
    qualified_model: Final = f"groq/{model}"
    monkeypatch.setitem(
        litellm.model_cost,
        qualified_model,
        {"input_cost_per_second": 0.01, "litellm_provider": "groq", "mode": "audio_transcription"},
    )
    transcription: Final = convert_to_model_response_object(
        response_object={"text": "Hello", **({"duration": duration} if duration is not None else {})},
        model_response_object=TranscriptionResponse(),
        hidden_params={"model": model, "custom_llm_provider": "groq"},
        response_type="audio_transcription",
    )

    cost: Final = completion_cost(completion_response=transcription, model=qualified_model, call_type="atranscription")

    assert cost == pytest.approx(0.01 * billed_seconds)


@pytest.mark.parametrize(("provider", "model"), [("openai", "gpt-fake-transcribe"), ("groq", "whisper-large-v3-turbo")])
def test_custom_priced_transcription_deployment_bills_provider_seconds(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "priced-deployment",
        {"input_cost_per_second": 0.000075, "litellm_provider": provider, "mode": "audio_transcription"},
    )
    transcription: Final = convert_to_model_response_object(
        response_object={"text": "What is the weather in Paris?", "usage": {"type": "duration", "seconds": 2}},
        model_response_object=TranscriptionResponse(),
        hidden_params={"model": model, "custom_llm_provider": provider},
        response_type="audio_transcription",
    )

    cost: Final = completion_cost(
        completion_response=transcription,
        model=f"{provider}/{model}",
        call_type="atranscription",
        custom_pricing=True,
        router_model_id="priced-deployment",
    )

    assert cost == pytest.approx(0.000075 * 2)


@pytest.mark.parametrize(
    "deployment_id,deployment_rates,expected_cost",
    [
        ("per-second-only", {"input_cost_per_second": 0.0001}, 30 * 0.0001),
        ("zero-token-rate", {"input_cost_per_second": 0.0001, "input_cost_per_token": 0.0}, 0.0),
        ("token-rate", {"input_cost_per_second": 0.0001, "input_cost_per_token": 1e-6}, 500 * 1e-6),
    ],
)
def test_transcription_deployment_bills_seconds_only_without_a_declared_token_rate(
    monkeypatch: pytest.MonkeyPatch,
    deployment_id: str,
    deployment_rates: Mapping[str, float],
    expected_cost: float,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        deployment_id,
        {**deployment_rates, "litellm_provider": "openai", "mode": "audio_transcription"},
    )
    transcription: Final = convert_to_model_response_object(
        response_object={
            "text": "What is the weather in Paris?",
            "usage": {
                "type": "tokens",
                "input_tokens": 500,
                "output_tokens": 100,
                "total_tokens": 600,
                "input_token_details": {"audio_tokens": 500, "text_tokens": 0},
            },
        },
        model_response_object=TranscriptionResponse(),
        hidden_params={
            "model": "gpt-4o-transcribe",
            "custom_llm_provider": "openai",
            "audio_transcription_duration": 30.0,
        },
        response_type="audio_transcription",
    )

    cost: Final = completion_cost(
        completion_response=transcription,
        model="openai/gpt-4o-transcribe",
        call_type="atranscription",
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(expected_cost)


@pytest.mark.parametrize("model", ["gpt-4o-transcribe", "gpt-4o-mini-transcribe"])
def test_azure_transcription_without_usage_bills_only_tokens_while_openai_bills_the_measured_audio(
    _local_model_cost_map: None, model: str
) -> None:
    def cost_of_ten_seconds_without_usage(provider: str) -> float:
        transcript: Final = TranscriptionResponse(text="Good")
        transcript.set_audio_transcription_duration(10.0)
        return completion_cost(
            completion_response=transcript,
            model=f"{provider}/{model}",
            custom_llm_provider=provider,
            call_type="atranscription",
        )

    assert cost_of_ten_seconds_without_usage("openai") > 0
    assert cost_of_ten_seconds_without_usage("azure") == 0.0, (
        "Azure lists only token prices for this model, https://azure.microsoft.com/en-us/pricing/details/azure-openai/ "
        "(per the 2026-10-28 review)"
    )


def test_vertex_gemini_transcribe_bills_text_input_tokens_like_the_gemini_route(_local_model_cost_map: None) -> None:
    def cost_of(provider: str, text_tokens: int) -> float:
        transcript: Final = TranscriptionResponse(text="Four score and seven years ago")
        transcript.usage = Usage(
            prompt_tokens=440 + text_tokens,
            completion_tokens=59,
            total_tokens=499 + text_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=440, text_tokens=text_tokens),
        )
        return completion_cost(
            completion_response=transcript,
            model=f"{provider}/gemini-3.5-transcribe",
            custom_llm_provider=provider,
            call_type="atranscription",
        )

    assert cost_of("vertex_ai", 26) > cost_of("vertex_ai", 0)
    assert cost_of("vertex_ai", 26) == pytest.approx(cost_of("gemini", 26))


def test_gpt_image_2_azure_cost_tracking():
    azure_image_generation_response: Final = {
        "created": 1758585600,
        "data": [{"b64_json": "iVBORw0KGgo=", "revised_prompt": None, "url": None}],
        "output_format": "png",
        "quality": "low",
        "size": "1024x1024",
        "usage": {
            "input_tokens": 12,
            "input_tokens_details": {"image_tokens": 0, "text_tokens": 12},
            "output_tokens": 196,
            "output_tokens_details": {"image_tokens": 196, "text_tokens": 0},
            "total_tokens": 208,
        },
    }
    response: Final = convert_to_model_response_object(
        response_object=azure_image_generation_response,
        model_response_object=litellm.ImageResponse(),
        response_type="image_generation",
        hidden_params={"model": "gpt-image-2", "custom_llm_provider": "azure"},
    )

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model="azure/my-gpt-image-2-deployment",
        custom_llm_provider="azure",
        base_model="gpt-image-2",
        call_type="image_generation",
    )

    pricing: Final = litellm.model_cost["azure/gpt-image-2"]
    expected_cost: Final = pricing["input_cost_per_token"] * 12 + pricing["output_cost_per_image_token"] * 196
    assert round(cost, 8) == round(expected_cost, 8)


def test_replicate_llama3_cost_tracking():
    litellm.set_verbose = True
    model = "replicate/meta/meta-llama-3-8b-instruct"
    litellm.register_model(
        {
            "replicate/meta/meta-llama-3-8b-instruct": {
                "input_cost_per_token": 0.00000005,
                "output_cost_per_token": 0.00000025,
                "litellm_provider": "replicate",
            }
        }
    )
    response = litellm.ModelResponse(
        id="chatcmpl-cad7282f-7f68-41e7-a5ab-9eb33ae301dc",
        choices=[
            litellm.utils.Choices(
                finish_reason="stop",
                index=0,
                message=litellm.utils.Message(
                    content="I'm doing well, thanks for asking! I'm here to help you with any questions or tasks you may have. How can I assist you today?",
                    role="assistant",
                ),
            )
        ],
        created=1714401369,
        model="replicate/meta/meta-llama-3-8b-instruct",
        object="chat.completion",
        system_fingerprint=None,
        usage=litellm.utils.Usage(prompt_tokens=48, completion_tokens=31, total_tokens=79),
    )
    cost = litellm.completion_cost(
        completion_response=response,
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
    )

    print(f"cost: {cost}")
    cost = round(cost, 5)
    expected_cost = round(
        litellm.model_cost["replicate/meta/meta-llama-3-8b-instruct"]["input_cost_per_token"] * 48
        + litellm.model_cost["replicate/meta/meta-llama-3-8b-instruct"]["output_cost_per_token"] * 31,
        5,
    )
    assert cost == expected_cost


@pytest.mark.parametrize("is_streaming", [True, False])  #
def test_groq_response_cost_tracking(is_streaming):
    from litellm.utils import (
        CallTypes,
        Choices,
        Message,
        ModelResponse,
        Usage,
    )

    response = ModelResponse(
        id="chatcmpl-876cce24-e520-4cf8-8649-562a9be11c02",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Hi! I'm an AI, so I don't have emotions or feelings like humans do, but I'm functioning properly and ready to help with any questions or topics you'd like to discuss! How can I assist you today?",
                    role="assistant",
                ),
            )
        ],
        created=1717519830,
        model="llama3-70b-8192",
        object="chat.completion",
        system_fingerprint="fp_c1a4bcec29",
        usage=Usage(completion_tokens=46, prompt_tokens=17, total_tokens=63),
    )
    response._hidden_params["custom_llm_provider"] = "groq"
    print(response)

    response_cost = litellm.response_cost_calculator(
        response_object=response,
        model="groq/openai/gpt-oss-120b",
        custom_llm_provider="groq",
        call_type=CallTypes.acompletion.value,
        optional_params={},
    )

    assert isinstance(response_cost, float)
    assert response_cost > 0.0

    print(f"response_cost: {response_cost}")


def test_together_ai_qwen_completion_cost():
    input_kwargs = {
        "completion_response": litellm.ModelResponse(
            **{
                "id": "890db0c33c4ef94b-SJC",
                "choices": [
                    {
                        "finish_reason": "eos",
                        "index": 0,
                        "message": {
                            "content": "I am Qwen, a large language model created by Alibaba Cloud.",
                            "role": "assistant",
                        },
                    }
                ],
                "created": 1717900130,
                "model": "together_ai/qwen/Qwen2-72B-Instruct",
                "object": "chat.completion",
                "system_fingerprint": None,
                "usage": {
                    "completion_tokens": 15,
                    "prompt_tokens": 23,
                    "total_tokens": 38,
                },
            }
        ),
        "model": "qwen/Qwen2-72B-Instruct",
        "prompt": "",
        "messages": [],
        "completion": "",
        "total_time": 0.0,
        "call_type": "completion",
        "custom_llm_provider": "together_ai",
        "region_name": None,
        "size": None,
        "quality": None,
        "n": None,
        "custom_cost_per_token": None,
        "custom_cost_per_second": None,
    }

    response = get_model_params_and_category(model_name="qwen/Qwen2-72B-Instruct", call_type=CallTypes.completion)

    assert response == "together-ai-41.1b-80b"


@pytest.mark.parametrize("provider", ["gemini"])
def test_gemini_completion_cost(provider):
    """
    Check if cost correctly calculated for gemini models based on context window
    """
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")
    model_name = "gemini-3.8-flash"
    prompt_tokens = 128.0
    output_tokens = 228.0
    ## GET MODEL FROM LITELLM.MODEL_INFO
    model_info = litellm.get_model_info(model=model_name, custom_llm_provider=provider)

    ## EXPECTED COST
    input_cost = prompt_tokens * model_info["input_cost_per_token"]
    output_cost = output_tokens * model_info["output_cost_per_token"]

    ## CALCULATED COST
    calculated_input_cost, calculated_output_cost = cost_per_token(
        model=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=output_tokens,
        custom_llm_provider=provider,
    )

    assert calculated_input_cost == input_cost
    assert calculated_output_cost == output_cost


def test_vertex_ai_completion_cost():
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    prompt_tokens = 100

    model_info = litellm.get_model_info(model="gemini-3.8-flash")

    print("\nExpected model info:\n{}\n\n".format(model_info))

    expected_input_cost = prompt_tokens * model_info["input_cost_per_token"]

    ## CALCULATED COST
    calculated_input_cost, calculated_output_cost = cost_per_token(
        model="gemini-3.8-flash",
        custom_llm_provider="vertex_ai",
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
    )

    assert round(expected_input_cost, 6) == round(calculated_input_cost, 6)
    print("expected_input_cost: {}".format(expected_input_cost))
    print("calculated_input_cost: {}".format(calculated_input_cost))


def test_vertex_ai_medlm_completion_cost():
    """Test for medlm completion cost ."""

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    model = "vertex_ai/medlm-medium"
    messages = [{"role": "user", "content": "Test MedLM completion cost."}]
    predictive_cost = completion_cost(model=model, messages=messages, custom_llm_provider="vertex_ai")
    assert predictive_cost > 0

    model = "vertex_ai/medlm-large"
    messages = [{"role": "user", "content": "Test MedLM completion cost."}]
    predictive_cost = completion_cost(model=model, messages=messages)
    assert predictive_cost > 0


def test_vertex_ai_embedding_completion_cost(caplog):
    """
    Relevant issue - https://github.com/BerriAI/litellm/issues/4630
    """
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    text = "The quick brown fox jumps over the lazy dog."
    input_tokens = litellm.token_counter(model="vertex_ai/text-embedding-004", text=text)

    model_info = litellm.get_model_info(model="vertex_ai/text-embedding-004")

    print("\nExpected model info:\n{}\n\n".format(model_info))

    expected_input_cost = input_tokens * model_info["input_cost_per_token"]

    ## CALCULATED COST
    calculated_input_cost, calculated_output_cost = cost_per_token(
        model="text-embedding-004",
        custom_llm_provider="vertex_ai",
        prompt_tokens=input_tokens,
        call_type="aembedding",
    )

    assert round(expected_input_cost, 6) == round(calculated_input_cost, 6)
    print("expected_input_cost: {}".format(expected_input_cost))
    print("calculated_input_cost: {}".format(calculated_input_cost))

    captured_logs = [rec.message for rec in caplog.records]
    for item in captured_logs:
        print("\nitem:{}\n".format(item))
        if "litellm.litellm_core_utils.llm_cost_calc.google.cost_per_character(): Exception occured " in item:
            raise Exception("Error log raised for calculating embedding cost")


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_cost_hidden_params(sync_mode):
    litellm.return_response_headers = True
    if sync_mode:
        response = litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            mock_response="Hello world",
        )
    else:
        response = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            mock_response="Hello world",
        )

    assert "response_cost" in response._hidden_params
    assert isinstance(response._hidden_params["response_cost"], float)


def test_vertex_ai_gemini_predict_cost():
    model = "gemini-3.8-flash"
    messages = [{"role": "user", "content": "Hey, hows it going???"}]
    predictive_cost = completion_cost(model=model, messages=messages)

    assert predictive_cost > 0


@pytest.mark.parametrize("usage", ["litellm_usage", "openai_usage"])
def test_vertex_ai_mistral_predict_cost(usage):
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    if usage == "litellm_usage":
        response_usage = Usage(prompt_tokens=32, completion_tokens=55, total_tokens=87)
    else:
        from openai.types.completion_usage import CompletionUsage

        response_usage = CompletionUsage(prompt_tokens=32, completion_tokens=55, total_tokens=87)
    response_object = ModelResponse(
        id="26c0ef045020429d9c5c9b078c01e564",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Hello! I'm Litellm Bot, your helpful assistant. While I can't provide real-time weather updates, I can help you find a reliable weather service or guide you on how to check the weather on your device. Would you like assistance with that?",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1722124652,
        model="vertex_ai/mistral-large",
        object="chat.completion",
        system_fingerprint=None,
        usage=response_usage,
    )
    model = "mistral-large@2407"
    messages = [{"role": "user", "content": "Hey, hows it going???"}]
    custom_llm_provider = "vertex_ai"
    predictive_cost = completion_cost(
        completion_response=response_object,
        model=model,
        messages=messages,
        custom_llm_provider=custom_llm_provider,
    )

    assert predictive_cost > 0


@pytest.mark.usefixtures("_local_model_cost_map")
@pytest.mark.parametrize("call_type", ("speech", "aspeech"))
@pytest.mark.parametrize("model", ("speech-fixture", "openai/speech-fixture", "azure/speech-fixture"))
@pytest.mark.parametrize(
    ("pricing", "expected_cost"),
    (
        pytest.param({}, None, id="missing"),
        pytest.param({"input_cost_per_character": None, "input_cost_per_token": None}, None, id="null"),
        pytest.param({"input_cost_per_token": 0.0}, 0.0, id="free-tokens"),
        pytest.param({"input_cost_per_character": 0.0, "input_cost_per_token": 2e-6}, 0.0, id="free-characters"),
        pytest.param({"input_cost_per_token": 2e-6}, 100 * 2e-6, id="missing-character-rate"),
        pytest.param(
            {"input_cost_per_character": None, "input_cost_per_token": 2e-6}, 100 * 2e-6, id="null-character-rate"
        ),
        pytest.param(
            {"input_cost_per_character": 3e-6, "input_cost_per_token": 2e-6}, 1000 * 3e-6, id="paid-characters"
        ),
    ),
)
def test_registered_speech_prices_distinguish_unset_from_zero(
    call_type: str, model: str, pricing: ModelInfo, expected_cost: float | None
) -> None:
    provider: Final = "azure" if model.startswith("azure/") else "openai"
    litellm.register_model(
        {model: {"litellm_provider": provider, "mode": "audio_speech", **pricing}},
        persist_across_reloads=False,
    )
    compatibility_info: Final = cached_get_model_info_helper(model, provider)
    assert compatibility_info["input_cost_per_token"] == (pricing.get("input_cost_per_token") or 0.0)
    litellm.get_model_info(model)
    response: Final = ModelResponse(usage=Usage(prompt_tokens=100, completion_tokens=0, total_tokens=100))

    if expected_cost is None:
        with pytest.raises(ValueError, match="does not have 'input_cost_per_character' or 'input_cost_per_token'"):
            completion_cost(completion_response=response, model=model, prompt="a" * 1000, call_type=call_type)
        litellm.register_model({model: {"input_cost_per_token": 0.0}}, persist_across_reloads=False)

    assert completion_cost(
        completion_response=response, model=model, prompt="a" * 1000, call_type=call_type
    ) == pytest.approx(expected_cost or 0.0)


def test_completion_cost_anthropic():
    """
    model_name: claude-haiku-4-5
    litellm_params:
      model: anthropic/claude-haiku-4-5
      max_tokens: 4096
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "claude-haiku-4-5",
                "litellm_params": {
                    "model": "anthropic/claude-haiku-4-5",
                    "max_tokens": 4096,
                },
            }
        ]
    )
    data = {
        "model": "claude-haiku-4-5",
        "prompt_tokens": 21,
        "completion_tokens": 20,
        "response_time_ms": 871.7040000000001,
        "custom_llm_provider": "anthropic",
        "region_name": None,
        "prompt_characters": 0,
        "completion_characters": 0,
        "custom_cost_per_token": None,
        "custom_cost_per_second": None,
        "call_type": "acompletion",
    }

    input_cost, output_cost = cost_per_token(**data)

    assert input_cost > 0
    assert output_cost > 0

    print(input_cost)
    print(output_cost)


@pytest.mark.parametrize(
    "model, custom_llm_provider",
    [
        ("claude-sonnet-4-6", "anthropic"),
        ("claude-haiku-4-5", "anthropic"),
    ],
)
def test_completion_cost_prompt_caching(model, custom_llm_provider):
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    from litellm.utils import Choices, Message, ModelResponse, Usage

    ## WRITE TO CACHE ## (MORE EXPENSIVE)
    response_1 = ModelResponse(
        id="chatcmpl-3f427194-0840-4d08-b571-56bfe38a5424",
        choices=[
            Choices(
                finish_reason="length",
                index=0,
                message=Message(
                    content="Hello! I'm doing well, thank you for",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1725036547,
        model=model,
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(
            completion_tokens=10,
            prompt_tokens=114,
            total_tokens=124,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
            cache_creation_input_tokens=100,
            cache_read_input_tokens=0,
        ),
    )

    cost_1 = completion_cost(model=model, completion_response=response_1)

    _model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    expected_cost = (
        (
            response_1.usage.prompt_tokens
            - response_1.usage.prompt_tokens_details.cached_tokens
            - response_1.usage.prompt_tokens_details.cache_creation_tokens
        )
        * _model_info["input_cost_per_token"]
        + (response_1.usage.prompt_tokens_details.cached_tokens or 0) * _model_info["cache_read_input_token_cost"]
        + (response_1.usage.cache_creation_input_tokens or 0) * _model_info["cache_creation_input_token_cost"]
        + (response_1.usage.completion_tokens or 0) * _model_info["output_cost_per_token"]
    )  # Cost of processing (non-cache hit + cache hit) + Cost of cache-writing (cache writing)

    assert round(expected_cost, 5) == round(cost_1, 5)

    print(f"expected_cost: {expected_cost}, cost_1: {cost_1}")

    ## READ FROM CACHE ## (LESS EXPENSIVE)
    response_2 = ModelResponse(
        id="chatcmpl-3f427194-0840-4d08-b571-56bfe38a5424",
        choices=[
            Choices(
                finish_reason="length",
                index=0,
                message=Message(
                    content="Hello! I'm doing well, thank you for",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1725036547,
        model=model,
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(
            completion_tokens=10,
            prompt_tokens=114,
            total_tokens=134,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=100),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=100,
        ),
    )

    cost_2 = completion_cost(model=model, completion_response=response_2)

    assert cost_1 > cost_2


@pytest.mark.parametrize(
    "model",
    [
        "databricks/databricks-bge-large-en",
        "databricks/databricks-gte-large-en",
    ],
)
def test_completion_cost_databricks_embedding(model, monkeypatch):
    """
    Test completion cost calculation for Databricks embedding models using mocked HTTP responses.
    """
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    mock_response_data = {
        "object": "list",
        "model": model.split("/")[1],
        "data": [
            {
                "index": 0,
                "object": "embedding",
                "embedding": [
                    0.06768798828125,
                    -0.01291656494140625,
                    -0.0501708984375,
                    0.0245361328125,
                    -0.030364990234375,
                ],
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "total_tokens": 8,
            "completion_tokens": 0,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_response_data

    sync_handler = HTTPHandler()

    with patch.object(HTTPHandler, "post", return_value=mock_response):
        resp = litellm.embedding(model=model, input=["hey, how's it going?"], client=sync_handler)

        print(resp)
        cost = completion_cost(completion_response=resp)
        assert cost == resp.usage.prompt_tokens * litellm.get_model_info(model)["input_cost_per_token"]


@pytest.mark.parametrize(
    "model, base_model",
    [
        ("fireworks_ai/llama-v3p1-70b-instruct", "fireworks-ai-above-16b"),
    ],
)
def test_get_model_params_fireworks_ai(model, base_model):
    pricing_model = get_base_model_for_pricing(model_name=model)
    assert base_model == pricing_model


def test_cost_openai_prompt_caching():
    from litellm import get_model_info
    from litellm.utils import Choices, Message, ModelResponse, Usage

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    model = "gpt-4o-mini-2024-07-18"

    ## LLM API CALL ## (MORE EXPENSIVE)
    response_1 = ModelResponse(
        id="chatcmpl-3f427194-0840-4d08-b571-56bfe38a5424",
        choices=[
            Choices(
                finish_reason="length",
                index=0,
                message=Message(
                    content="Hello! I'm doing well, thank you for",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1725036547,
        model=model,
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(
            completion_tokens=10,
            prompt_tokens=14,
            total_tokens=24,
        ),
    )

    ## PROMPT CACHE HIT ## (LESS EXPENSIVE)
    response_2 = ModelResponse(
        id="chatcmpl-3f427194-0840-4d08-b571-56bfe38a5424",
        choices=[
            Choices(
                finish_reason="length",
                index=0,
                message=Message(
                    content="Hello! I'm doing well, thank you for",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1725036547,
        model=model,
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(
            completion_tokens=10,
            prompt_tokens=14,
            total_tokens=10,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=14,
            ),
        ),
    )

    cost_1 = completion_cost(model=model, completion_response=response_1)
    cost_2 = completion_cost(model=model, completion_response=response_2)
    assert cost_1 > cost_2

    model_info = get_model_info(model=model, custom_llm_provider="openai")
    usage = response_2.usage

    _expected_cost2 = (
        (usage.prompt_tokens - usage.prompt_tokens_details.cached_tokens) * model_info["input_cost_per_token"]
        + usage.completion_tokens * model_info["output_cost_per_token"]
        + usage.prompt_tokens_details.cached_tokens * model_info["cache_read_input_token_cost"]
    )

    print("_expected_cost2", _expected_cost2)
    print("cost_2", cost_2)

    assert cost_2 == _expected_cost2


@pytest.mark.parametrize(
    "model",
    [
        "cohere/rerank-english-v3.0",
        "azure_ai/cohere-rerank-v4.0-pro",
    ],
)
def test_completion_cost_azure_ai_rerank(model):
    from litellm import RerankResponse

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    response = RerankResponse(
        id="b01dbf2e-63c8-4981-9e69-32241da559ed",
        results=[
            {
                "document": {
                    "id": "1",
                    "text": "Paris is the capital of France.",
                },
                "index": 0,
                "relevance_score": 0.990732,
            },
        ],
        meta={
            "billed_units": {
                "search_units": 1,
            }
        },
    )
    print("response", response)
    cost = completion_cost(model=model, completion_response=response, call_type="arerank")
    assert cost > 0


def test_together_ai_embedding_completion_cost():
    from litellm.utils import EmbeddingResponse, Usage

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")
    response = EmbeddingResponse(
        model="togethercomputer/m2-bert-80M-8k-retrieval",
        data=[
            {
                "embedding": [
                    -0.18039076,
                    0.11614138,
                    0.37174946,
                    0.27238843,
                    -0.21933095,
                    -0.15207036,
                    0.17764972,
                    -0.08700938,
                    -0.23863377,
                    -0.24203257,
                    0.20441775,
                    0.04630023,
                    -0.07832973,
                    -0.193581,
                    0.2009999,
                    -0.30106494,
                    0.21179546,
                    -0.23836501,
                    -0.14919636,
                    -0.045276586,
                    0.08645845,
                    -0.027714893,
                    -0.009854938,
                    0.25298217,
                    -0.1081501,
                    -0.2383125,
                    0.23080236,
                    0.011114239,
                    0.06954927,
                    -0.21081704,
                    0.06937218,
                    -0.16756944,
                    -0.2030545,
                    -0.19809915,
                    -0.031914014,
                    -0.15959585,
                    0.17361341,
                    0.30239972,
                    -0.09923253,
                    0.12680714,
                    -0.13018028,
                    0.1302273,
                    0.19179879,
                    0.17068875,
                    0.065124996,
                    -0.15515316,
                    0.08250379,
                    0.07309733,
                    -0.07283606,
                    0.21411736,
                    0.15457751,
                    -0.08725933,
                    0.07227311,
                    0.056812778,
                    -0.077683985,
                    0.06833304,
                    0.0328722,
                    0.2719641,
                    -0.06989647,
                    0.22805125,
                    0.14953858,
                    0.0792393,
                    0.07793462,
                    0.16176109,
                    -0.15616545,
                    -0.25149494,
                    -0.065352336,
                    -0.38410214,
                    -0.27288514,
                    0.13946335,
                    -0.21873806,
                    0.1365704,
                    0.11738016,
                    -0.1141173,
                    0.022973377,
                    -0.16935326,
                    0.026940947,
                    -0.09990286,
                    -0.05157219,
                    0.21006724,
                    0.15897459,
                    0.011987913,
                    0.02576497,
                    -0.11819022,
                    -0.09184997,
                    -0.31881434,
                    -0.17055357,
                    -0.09523704,
                    0.008458802,
                    -0.015483258,
                    0.038404867,
                    0.014673892,
                    -0.041162584,
                    0.002691519,
                    0.04601874,
                    0.059108324,
                    0.007177156,
                    0.066804245,
                    0.038554087,
                    -0.038720075,
                    -0.2145991,
                    -0.15713418,
                    -0.03712905,
                    -0.066650696,
                    0.04227769,
                    0.018708894,
                    -0.26332214,
                    0.0012769096,
                    -0.13878848,
                    -0.33141217,
                    0.118736655,
                    0.03026654,
                    0.1017467,
                    -0.08000539,
                    0.00092649367,
                    0.13062756,
                    -0.03785864,
                    -0.2038575,
                    0.07655428,
                    -0.24818295,
                    -0.0600955,
                    0.114760056,
                    0.027571939,
                    -0.047068622,
                    -0.19806816,
                    0.0774084,
                    -0.05213658,
                    -0.042000014,
                    0.051924672,
                    -0.14131106,
                    -0.2309609,
                    0.20305444,
                    0.0700591,
                    0.13863273,
                    -0.06145084,
                    -0.039423797,
                    -0.055951696,
                    0.04732105,
                    0.078736484,
                    0.2566198,
                    0.054494765,
                    0.017602794,
                    -0.107575715,
                    -0.017887019,
                    -0.26046592,
                    -0.077659994,
                    -0.08430523,
                    0.18806657,
                    -0.12292346,
                    0.06288608,
                    -0.106739804,
                    -0.06600645,
                    -0.14719339,
                    -0.05070389,
                    0.23234129,
                    -0.034023043,
                    0.056019265,
                    -0.03627352,
                    0.11740493,
                    0.060294818,
                    -0.21726903,
                    -0.09775424,
                    0.27007395,
                    0.28328258,
                    0.022495652,
                    0.13218465,
                    0.07199022,
                    -0.15933248,
                    0.02381037,
                    -0.08288268,
                    0.020621575,
                    0.17395815,
                    0.06978612,
                    0.18418784,
                    -0.12663148,
                    -0.21287888,
                    0.21239495,
                    0.10222956,
                    0.03952703,
                    -0.066957936,
                    -0.035802357,
                    0.03683884,
                    0.22524163,
                    -0.029355489,
                    -0.11534147,
                    -0.041979663,
                    -0.012147716,
                    -0.07279564,
                    0.17417553,
                    0.05546745,
                    -0.1773277,
                    -0.26984993,
                    0.31703642,
                    0.05958132,
                    -0.14933203,
                    -0.084655434,
                    0.074604444,
                    -0.077568695,
                    0.25167143,
                    -0.17753932,
                    -0.006415411,
                    0.068613894,
                    -0.0031754146,
                    -0.0039771493,
                    0.015294107,
                    0.11839045,
                    -0.04570732,
                    0.103238374,
                    -0.09678329,
                    -0.21713412,
                    0.047976546,
                    -0.14346297,
                    0.17429878,
                    -0.31257913,
                    0.15445377,
                    -0.10576352,
                    -0.16792995,
                    -0.17988597,
                    -0.14238739,
                    -0.088244036,
                    0.2760547,
                    0.088823885,
                    -0.08074319,
                    -0.028918687,
                    0.107819095,
                    0.12004892,
                    0.13343112,
                    -0.1332874,
                    -0.0946055,
                    -0.20433402,
                    0.17760132,
                    0.11774745,
                    0.16756779,
                    -0.0937686,
                    0.23887308,
                    0.27315456,
                    0.08657822,
                    0.027402503,
                    -0.06605757,
                    0.29859266,
                    -0.21552202,
                    0.026192812,
                    0.1328459,
                    0.13072926,
                    0.19236198,
                    0.01760772,
                    -0.042355467,
                    0.08815041,
                    -0.013158761,
                    -0.23350924,
                    -0.043668386,
                    -0.15479062,
                    -0.024266671,
                    0.08113482,
                    0.14451654,
                    -0.29152337,
                    -0.028919466,
                    0.15022752,
                    -0.26923147,
                    0.23846954,
                    0.03292609,
                    -0.23572414,
                    -0.14883325,
                    -0.12743121,
                    -0.052229587,
                    -0.14230779,
                    0.284658,
                    0.36885592,
                    -0.13176951,
                    -0.16442224,
                    -0.20283924,
                    0.048434418,
                    -0.16231743,
                    -0.0010730615,
                    0.1408047,
                    0.09481033,
                    0.018139571,
                    -0.030843062,
                    0.13304341,
                    -0.1516288,
                    -0.051779557,
                    0.46940327,
                    -0.07969027,
                    -0.051570967,
                    -0.038892798,
                    0.11187677,
                    0.1703113,
                    -0.39926252,
                    0.06859773,
                    0.08364686,
                    0.14696898,
                    0.026642298,
                    0.13225247,
                    0.05730332,
                    0.35534015,
                    0.11189959,
                    0.039673142,
                    -0.056019083,
                    0.15707816,
                    -0.11053284,
                    0.12823457,
                    0.20075114,
                    0.040237684,
                    -0.19367051,
                    0.13039409,
                    -0.26038498,
                    -0.05770229,
                    -0.009781617,
                    0.15812513,
                    -0.10420735,
                    -0.020158196,
                    0.13160926,
                    -0.20823349,
                    -0.045596864,
                    -0.2074525,
                    0.1546387,
                    0.30158705,
                    0.13175933,
                    0.11967154,
                    -0.09094463,
                    0.0019428955,
                    -0.06745872,
                    0.02998099,
                    -0.18385777,
                    0.014330351,
                    0.07141392,
                    -0.17461702,
                    0.099743806,
                    -0.016181415,
                    0.1661396,
                    0.070834026,
                    0.110713825,
                    0.14590909,
                    0.15404254,
                    -0.21658006,
                    0.00715122,
                    -0.10229453,
                    -0.09980027,
                    -0.09406554,
                    -0.014849227,
                    -0.26285952,
                    0.069972225,
                    0.05732395,
                    -0.10685719,
                    0.037572138,
                    -0.18863359,
                    -0.00083297276,
                    -0.16088934,
                    -0.117982,
                    -0.16381365,
                    -0.008932539,
                    -0.06549256,
                    -0.08928683,
                    0.29934987,
                    0.16532114,
                    -0.27117223,
                    -0.12302226,
                    -0.28685933,
                    -0.14041144,
                    -0.0062569617,
                    -0.20768198,
                    -0.15385273,
                    0.20506454,
                    -0.21685128,
                    0.1081962,
                    -0.13133131,
                    0.18937315,
                    0.14751591,
                    0.2786974,
                    -0.060183275,
                    0.10365405,
                    0.109799005,
                    -0.044105034,
                    -0.04260162,
                    0.025758557,
                    0.07590695,
                    0.0726137,
                    -0.09882405,
                    0.26437432,
                    0.15884234,
                    0.115702584,
                    0.0015900572,
                    0.11673009,
                    -0.18648374,
                    0.3080215,
                    -0.26407364,
                    -0.15610488,
                    0.12658228,
                    -0.05672454,
                    0.016239772,
                    -0.092462406,
                    -0.36205122,
                    -0.2925843,
                    -0.104364775,
                    -0.2598659,
                    -0.14073578,
                    0.10225995,
                    -0.2612335,
                    -0.17479639,
                    0.17488293,
                    -0.2437756,
                    0.114384405,
                    -0.13196659,
                    -0.067482576,
                    0.024756929,
                    0.11779123,
                    0.2751749,
                    -0.13306957,
                    -0.034118645,
                    -0.14177705,
                    0.27164033,
                    0.06266008,
                    0.11199439,
                    -0.09814594,
                    0.13231735,
                    0.019105865,
                    -0.2652429,
                    -0.12924416,
                    0.0840029,
                    0.098754935,
                    0.025883028,
                    -0.33059177,
                    -0.10544467,
                    -0.14131607,
                    -0.09680401,
                    -0.047318626,
                    -0.08157771,
                    -0.11271855,
                    0.12637804,
                    0.11703408,
                    0.014556337,
                    0.22788583,
                    -0.05599293,
                    0.25811172,
                    0.22956331,
                    0.13004553,
                    0.15419081,
                    -0.07971162,
                    0.11692607,
                    -0.2859737,
                    0.059627946,
                    -0.02716421,
                    0.117603,
                    -0.061154094,
                    -0.13555732,
                    0.17092334,
                    -0.16639015,
                    0.2919375,
                    -0.020189757,
                    0.18548165,
                    -0.32514027,
                    0.19324942,
                    -0.117969565,
                    0.23577307,
                    -0.18052326,
                    -0.10520473,
                    -0.2647645,
                    -0.29393113,
                    0.052641366,
                    -0.07733946,
                    -0.10684275,
                    -0.15046178,
                    0.065737076,
                    -0.0022297644,
                    -0.010802031,
                    -0.115943395,
                    -0.11602136,
                    0.24265991,
                    -0.12240144,
                    0.11817584,
                    0.026270682,
                    -0.25762397,
                    -0.14545679,
                    0.014168602,
                    0.106698096,
                    0.12905516,
                    -0.12560321,
                    0.15034604,
                    0.071529925,
                    0.123048246,
                    -0.058863316,
                    -0.12251829,
                    0.20463347,
                    0.06841168,
                    0.13706751,
                    0.05893755,
                    -0.12269708,
                    0.096701816,
                    -0.3237337,
                    -0.2213742,
                    -0.073655166,
                    -0.12979327,
                    0.14173084,
                    0.19167605,
                    -0.14523135,
                    0.06963011,
                    -0.019228822,
                    -0.14134938,
                    0.22017507,
                    0.007933044,
                    -0.0065696104,
                    0.074060634,
                    -0.13231485,
                    0.1387053,
                    -0.14480218,
                    -0.007837481,
                    0.29880494,
                    0.101618655,
                    0.14514285,
                    -0.066113696,
                    -0.041709363,
                    0.21512671,
                    -0.090142876,
                    -0.010337287,
                    0.13212202,
                    0.08307805,
                    0.10144794,
                    -0.024808172,
                    0.21877879,
                    -0.071282186,
                    -8.786433e-05,
                    -0.014574037,
                    -0.11954953,
                    -0.096931055,
                    -0.2557228,
                    0.1090451,
                    0.15424186,
                    -0.029206438,
                    -0.2898023,
                    0.22510754,
                    -0.019507697,
                    0.1566895,
                    -0.24820097,
                    -0.012163554,
                    0.12401036,
                    0.024711533,
                    0.24737844,
                    -0.06311193,
                    0.0652544,
                    -0.067403205,
                    0.15362221,
                    -0.12093675,
                    0.096014425,
                    0.17337392,
                    -0.017509578,
                    0.015355054,
                    0.055885684,
                    -0.08358914,
                    -0.018012024,
                    0.069017515,
                    0.32854614,
                    0.0063175815,
                    -0.09058244,
                    0.000681382,
                    -0.10825181,
                    0.13190223,
                    0.009358909,
                    -0.12205342,
                    0.08268384,
                    -0.260608,
                    -0.11042252,
                    -0.022601532,
                    -0.080661446,
                    -0.035559367,
                    0.14736788,
                    0.061933476,
                    -0.07815901,
                    0.110823035,
                    -0.00875032,
                    -0.064237975,
                    -0.04546554,
                    -0.05909862,
                    0.23463917,
                    -0.20451859,
                    -0.16576467,
                    0.10957323,
                    -0.08632836,
                    -0.27395645,
                    0.0002913844,
                    0.13701706,
                    -0.058854006,
                    0.30768716,
                    -0.037643027,
                    -0.1365738,
                    0.095908396,
                    -0.05029932,
                    0.14793666,
                    0.30881998,
                    -0.018806668,
                    -0.15902956,
                    0.07953607,
                    -0.07259314,
                    0.17318867,
                    0.123503335,
                    -0.11327983,
                    -0.24497227,
                    -0.092871994,
                    0.31053993,
                    0.09460377,
                    -0.21152224,
                    -0.03127119,
                    -0.018713845,
                    -0.014523326,
                    -0.18656968,
                    0.2255386,
                    -0.1902719,
                    0.18821372,
                    -0.16890709,
                    -0.04607359,
                    0.13054903,
                    -0.05379203,
                    -0.051014878,
                    0.054293603,
                    -0.07299424,
                    -0.06728367,
                    -0.052388195,
                    -0.29960096,
                    -0.22351485,
                    -0.06481434,
                    -0.1619141,
                    0.24709718,
                    -0.1203425,
                    0.029514981,
                    -0.01951599,
                    -0.072677284,
                    -0.25097945,
                    0.03758907,
                    0.14380245,
                    -0.037721623,
                    -0.19958745,
                    0.2408246,
                    -0.13995907,
                    -0.028115002,
                    -0.14780775,
                    0.17445801,
                    0.11311988,
                    0.05306163,
                    0.0018454103,
                    0.00088805315,
                    -0.27949628,
                    -0.23556526,
                    -0.18175222,
                    -0.28372183,
                    -0.43095905,
                    0.22644317,
                    0.06072053,
                    0.02278773,
                    0.021752749,
                    0.053462002,
                    -0.30636713,
                    0.15607472,
                    -0.16657323,
                    -0.07240017,
                    0.1410017,
                    -0.026987495,
                    0.15029654,
                    0.03340291,
                    -0.2056912,
                    0.055395555,
                    0.11999902,
                    0.06368412,
                    -0.025476053,
                    -0.1702383,
                    -0.23432998,
                    0.14855467,
                    -0.07505147,
                    -0.030296376,
                    -0.07001051,
                    0.10510949,
                    0.10420236,
                    0.09809715,
                    0.17195594,
                    0.19430229,
                    -0.16121922,
                    -0.081139356,
                    0.15032287,
                    0.10385191,
                    -0.18741366,
                    0.008690719,
                    -0.12941097,
                    -0.027797364,
                    -0.2148853,
                    0.037788823,
                    0.16691138,
                    0.099181786,
                    -0.0955518,
                    -0.0074798446,
                    -0.17511943,
                    0.14543307,
                    -0.029364567,
                    -0.21223477,
                    -0.05881982,
                    0.11064195,
                    -0.2877007,
                    -0.023934823,
                    -0.15569815,
                    0.015789302,
                    -0.035767324,
                    -0.15110208,
                    0.07125638,
                    0.05703369,
                    -0.08454703,
                    -0.07080854,
                    0.025179204,
                    -0.10522502,
                    -0.03670824,
                    -0.11075579,
                    0.0681693,
                    -0.28287485,
                    0.2769406,
                    0.026260372,
                    0.07289979,
                    0.04669447,
                    -0.16541554,
                    0.040775143,
                    0.035916835,
                    0.03648039,
                    0.11299418,
                    0.14765884,
                    0.031163761,
                    0.0011800596,
                    -0.10715472,
                    0.02665826,
                    -0.06237457,
                    0.15672882,
                    0.09038829,
                    0.0061029866,
                    -0.2592228,
                    -0.21008603,
                    0.019810716,
                    -0.08721265,
                    0.107840165,
                    0.28438854,
                    -0.16649202,
                    0.19627784,
                    0.040611178,
                    0.16516201,
                    0.24990341,
                    -0.16222852,
                    -0.009037945,
                    0.053751092,
                    0.1647804,
                    -0.16184275,
                    -0.29710436,
                    0.043035872,
                    0.04667557,
                    0.14761224,
                    -0.09030331,
                    -0.024515491,
                    0.10857025,
                    0.19865094,
                    -0.07794062,
                    0.17942934,
                    0.13322048,
                    -0.16857187,
                    0.055713065,
                    0.18661156,
                    -0.07864222,
                    0.23296827,
                    0.10348465,
                    -0.11750994,
                    -0.065938555,
                    -0.04377608,
                    0.14903909,
                    0.019000417,
                    0.21033548,
                    0.12162547,
                    0.1273347,
                ],
                "index": 0,
                "object": "embedding",
            }
        ],
        object="list",
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=0,
            total_tokens=0,
            completion_tokens_details=None,
        ),
    )

    cost = completion_cost(
        completion_response=response,
        custom_llm_provider="together_ai",
        call_type="embedding",
    )
    assert cost == 0


def test_completion_cost_params():
    """
    Relevant Issue: https://github.com/BerriAI/litellm/issues/6133
    """
    litellm.set_verbose = True
    resp1_prompt_cost, resp1_completion_cost = cost_per_token(
        model="gemini-3.8-flash",
        prompt_tokens=1000,
        completion_tokens=1000,
        custom_llm_provider="vertex_ai_beta",
    )

    resp2_prompt_cost, resp2_completion_cost = cost_per_token(
        model="gemini-3.8-flash", prompt_tokens=1000, completion_tokens=1000
    )

    assert resp2_prompt_cost > 0

    assert resp1_prompt_cost == resp2_prompt_cost
    assert resp1_completion_cost == resp2_completion_cost

    resp3_prompt_cost, resp3_completion_cost = cost_per_token(
        model="vertex_ai/gemini-3.8-flash", prompt_tokens=1000, completion_tokens=1000
    )

    assert resp3_prompt_cost > 0

    assert resp3_prompt_cost == resp1_prompt_cost
    assert resp3_completion_cost == resp1_completion_cost


def test_completion_cost_params_2():
    """
    Relevant Issue: https://github.com/BerriAI/litellm/issues/6133
    """
    litellm.set_verbose = True

    prompt_tokens = 1000
    completion_tokens = 1000
    resp1_prompt_cost, resp1_completion_cost = cost_per_token(
        model="gemini-3.8-flash",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    print(resp1_prompt_cost, resp1_completion_cost)

    model_info = litellm.get_model_info("gemini-3.8-flash")
    input_cost_per_token = model_info["input_cost_per_token"]
    output_cost_per_token = model_info["output_cost_per_token"]

    assert resp1_prompt_cost == input_cost_per_token * prompt_tokens
    assert resp1_completion_cost == output_cost_per_token * completion_tokens


def test_completion_cost_params_gemini_3():
    from litellm.cost.chat.providers.vertex_ai import cost_per_character
    from litellm.utils import Choices, Message, ModelResponse, Usage

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    usage = Usage(
        completion_tokens=2,
        prompt_tokens=3771,
        total_tokens=3773,
        completion_tokens_details=None,
        prompt_tokens_details=None,
    )

    response = ModelResponse(
        id="chatcmpl-61043504-4439-48be-9996-e29bdee24dc3",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="Sí. \n",
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                ),
            )
        ],
        created=1728529259,
        model="gemini-3.8-flash",
        object="chat.completion",
        system_fingerprint=None,
        usage=usage,
        vertex_ai_grounding_metadata=[],
        vertex_ai_safety_results=[
            [
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "probability": "NEGLIGIBLE",
                },
                {"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"},
                {"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"},
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "probability": "NEGLIGIBLE",
                },
            ]
        ],
        vertex_ai_citation_metadata=[],
    )

    pc, cc = cost_per_character(
        **{
            "model": "gemini-3.8-flash",
            "custom_llm_provider": "vertex_ai",
            "prompt_characters": None,
            "completion_characters": 3,
            "usage": usage,
        }
    )

    model_info = litellm.get_model_info("gemini-3.8-flash")

    # gemini-3.8-flash has no per-character pricing, so cost_per_character
    # falls back to per-token pricing using usage.prompt_tokens / usage.completion_tokens
    assert round(pc, 10) == round(3771 * model_info["input_cost_per_token"], 10)
    assert round(cc, 10) == round(
        2 * model_info["output_cost_per_token"],
        10,
    )


@pytest.mark.asyncio
# @pytest.mark.flaky(retries=3, delay=1)
@pytest.mark.parametrize("stream", [False])  # True,
async def test_test_completion_cost_gpt4o_audio_output_from_model(stream):
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")
    from litellm.types.utils import (
        ChatCompletionAudioResponse,
        Choices,
        CompletionTokensDetailsWrapper,
        Message,
        ModelResponse,
        PromptTokensDetailsWrapper,
        Usage,
    )

    usage_object = Usage(
        completion_tokens=34,
        prompt_tokens=16,
        total_tokens=50,
        completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=28, reasoning_tokens=0, text_tokens=6),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=0, cached_tokens=0, text_tokens=16, image_tokens=0
        ),
    )
    completion = ModelResponse(
        id="chatcmpl-AJnhcglpTV5u84s1cTxWFeIkGKAo7",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content=None,
                    role="assistant",
                    tool_calls=None,
                    function_call=None,
                    audio=ChatCompletionAudioResponse(
                        id="audio_6712c25ce73c819080b41362648bc6cb",
                        data="GwAWABAAGwAKABwADQAWABIAFgAYAA0AFAAMABYADgAYAAoAEQAPAA0ADwAKABIACQAUAAUADQD//wwABAAGAAkABgAKAAAADgAAABAAAQAPAAIABAAKAAEACAD5/w4A/f8LAP3/BQAAAAQABwD+/woAAAALAPz/CwD5/wcA+v8EAP///P8HAPX/BQDx/wsA9P8HAPv/9//9//L/AgDt/wIA8P/2//H/7//4/+v/9v/p/+7/6P/o/+z/3//r/9//6P/f/9//5//b/+v/2v/n/9b/5v/h/9z/4P/T/+f/2f/l/9f/3v/c/9j/4f/Z/+T/2//l/+D/4f/k/+D/5v/k/+j/4//l/+X/5//q/+L/7v/m/+v/5v/q/+j/6P/w/+j/8P/k//H/4v/t/+r/5//y/+f/8P/l/+7/6//u/+7/6P/t/+j/7f/p/+//7v/q/+v/6f/r/+3/6P/w/+//9P/t/+z/7//q//b/8v/x//T/8P/0/+3/9P/u//b/9f/3//X/9P/+//H/+v/z//r/9P/9////+f8BAPn/BQD6/wQAAgADAAEABAADAAMABwAIAAYACgAMAAgAFAAKABUACAAVAA4ADwATAAoAGgAKABoACgAaABAAGQAbABcAHgARACQAEAAjABoAIAAaABsAIAATACQAGgAkABkAHwAgAB0AHwAcABwAGQAVABUAEQASAA4AEAAOAAoADgAGAAsABAAEAAEA//8AAPf/+P/v/+//7f/p/+f/4//k/93/2P/a/9f/2f/O/9T/yv/Q/8v/xf/J/8P/xv+6/8b/vf/C/77/vP+7/7z/w//A/8P/wf/E/8P/x//J/8z/zf/Q/9P/0v/Y/9n/4P/g/+f/6//r//D/8//9////BgAMAA4AEgAaAB8AKQAlADYALQA7ADwAPwBNAEAAYQBHAGYAVQBpAGgAYAB6AGAAjQBkAJEAcgCEAI4AfACfAHQAogB4AJ8AjACNAKIAgACuAIAApgCSAJIAnACFAKMAggCcAIwAhACNAH8AjQB2AIAAcQB0AHcAaQBwAF4AZgBTAGAAVABQAE8AQQBPAEEATAA5AD0AKAAyAC8AKwA6ACIALAAaACQAGgATAB8ADQAZAAcAEgAFAAcACQDw/wUA4v8AAOr/8P/y/9j/9P/D/+z/vf/T/83/uv/Y/6X/0v+Q/7j/iv+Q/5v/aP+p/1n/l/9C/2f/R/9H/2D/H/9p//T+Sf/u/iH/Dv/u/g7/tP4H/7n+Ff+//s/+rP6V/uH+pv4J/6j+uv6t/rT+9P7j/vD+1f7T/vT+JP8q/zP/D/8g/z//Zf+M/5D/dP+I/53/uf/8/8b/+P/N/w0APgAnAGkAHQBWADUAawCSAJAApABnAIQAeADBAMsAwwCdAI0ArwDbABkB4ADDAI0ApwDxAAUBDwGyAI8AfgCzAPUAzwCpAEcAVwBtALEAmwBDAA8AxP8rAAYAPgDP/4D/g/9V/53/S/8w/+T+4/7L/sb+if5U/h7+5/0H/vH94f2z/Sv9Nv0c/Sr9S/2k/Mz8Qvx//Lb8ZvyQ/MD77/vI+xD8Ifwb/Mr7qPu1+6r7bfzh+4z8z/s+/Mr8g/yI/aj8Pv15/aX9kP5G/pL+3P7o/tL/7f8vAKMApwBbAbwBJQKVAroC7QKZA60DtASsBBQFlAVYBY4GEQY+BwEHcAfcB7cHvghLCA8Jtwg7CXAJwgnqCQsKQQoGCowKLgr7CmkKlAp/CiwKxAofCkgKvAm6CXkJQAnoCHsIMQhwB1UHwgaoBvEFSQWXBBIEywMmA7UCswFcAXgALQC8/wL/sv6Y/Sr9pvw2/BP8ufvx+mP6fvki+Yv58/gu+Vr4n/fD9/72wveV94/3DPfl9Vr2i/aU97P3cfbR9Sf1JvUb95321vbS9T/0m/XS9ET2bPWe9FL02PMP9Vj1l/Up9N/zBfOR9Kn0EvXh9Cv0jfWp9Pz1IPVk9Qb2l/Yy+Dv4r/jE+HD5q/or/Jn8gf3N/dj+KgFqAosDfAN7A+cEuwbPCAEKGAowCt4KaAxMDtUPBRCWD0EQuxGhEzkVgxSMFGMU1hR9FnMW/hYKFjEVEhVRFV4VCBVYE+MRlhHQEFsRpg+lDvUMzwujC0sKFQpACJUHQgaWBRkFEARkA+IBVAGKAKwAvv9j/5r+Af7m/dr8Xf3Q/GL9vfxK/Hv8EvyB/H77BPys++T76PtK+877OvvU+iT6CvoX+i/6XvkG+cD4N/h5+P72DfeU9hT2RvZr9az1RfWL9Az0ifOs8+zzbPMq8+3y6PIB84nyS/LZ8bXx6fEL8kHy8PEq8Sfx5vB08YXx9vBb8enwgPG28UXxZfE28TXx/vFe8pPyK/NR8tDyQ/N88/D0tvRT9fT1GfZG95f3cvht+Rb6KvsN/A/9Sv4J/yAAzABAApIDVQQKBjgGvwepCLkJ0QpWCwMMdQyKDckPNxEoEt8ROA9LEQgSGxYbF3YVSxXXEpEVeBb0FrwW1hQoEy8UvhQDFzUW+BFcEE8NQRDLECcQhQ/zDNkLiQqPCfsIoQi8BlUG3QTxBQ0FJQOjAcj/kQDA/57/wv6q/qH+EP7w/Br8fvuC++b75vtS/ID7IfuT+mz6mfoD+nH5ffn++VX6KPpw+c74kPj8+Of4FfnQ+KH4vvhZ+A/5rPhn+AX4N/eu9/z3Z/gy+Or3qvc59/b2pvbb9tX23/Zu9jr2KfYc9q/1F/X+9EH0RfTO88rzY/S29Cn03vIY8rjxefLF8jPzuvIq8hPy6PFX8vHy7fIk8pLyCfLK88H0GPQE9s702vWe9RD2xvm5+Xz6n/k2+Qr9pQA4AGMBUf+TADsEVQZgCwEKiglGCRUKcg8QEgASEBIaEdoTRhUAFxMYnxbNFycWoxcrGaEZ6RlIGIUX0xaWFjAX4hZcFhAVBRMRE8ISvhJOEIwO9Q3vDPIMvQuWCqgJUwgqBzIG8gTyBIADCAPlAn0B4AHw/7//1P/N/k7/0/1Z/iX+wf6U/fD8Bf0A/VH+Of2y/Nn7uPyd/NH8B/wW/GP8+ftY/Cr7Kfu1+uv64/qZ+1n7K/rI+UL5Dvnt+O74N/gv+Iv3E/cC9jn2rfXQ9AX1KfMl82byPvL88kry6fGP8Bnwj+9G73rv/e/m72fv0u7R7VPuZe7F7pPuR+137jHuuO/38Knvdu+Y72XxgvKS8ibzQ/O/9FH3XPU49gD34vey+SL6rP2x/nv8RPw0/c/+6gNbA4kGgQlhCkwLzwYkCHYMexFmFVUWdxQaFcgUuBbqGsIcUh0yGfwYehs4IaYiGyBQG4EYXBqlG6Ue7hz9G6cYthYCFy4VVRXDEc8PHg5dDswP8w0/C5MHZgVtA4cD3AKbAo4BbgD9/nX9Z/1y+3z6wPkS+4/6Tfsb/AT6/vmR+Sf5mfn4+fz6F/yx/KP8dPoC+gL7X/xL/av8GPwG/Pj8dvxX/Pv7i/s8+0L7Hvsn+3v79/kS+vz4YPgg+Gz2WvcG+CP3VPe79IbzlfM+8ufyaPF/8c3xKPA88AHu6eww7YXrW+x07LDshu2v7Mnqfeqq6W3poOsL7Ifsx+vp6qjrI+vH6wTsSOpX7gLu1e5c8J7u0PGA8Jzy2fHc9CL2H/iP+U74Bv4i9+T8rPr+/IIAKwBtBhkG3QlaBXADGgTEC78QpRTtFh4TohREEYIWNxnVGzAgkxwaIdYi0iNPIzchVyFUIIghdiLAI9wkLyP6H54cuhvpGRkX+hUwFVUUKhQJEsUNfQu2BwUFAgNgA7QDnQI7Ahb/jv2B+gr5UPeA9yP6WfpT+yb65vnJ97P3ifcO+AT7fv1J/nn90f2p/Rn+W/60/6b/wgAFAuABEwLVA7UB0wGqAYEA1AI0/0sAIwBnAP0Bsf0//K37//n6+Qz4p/i6+IT34vXn8zHz+PEq8FjuG/CB75/wR+3B6zPrVekp6mHpOewd6+fpf+eD59voZeql6uXpLurZ6Snrwurz6wvswevA6oDs2OuA7qvvG+6U8BLtt/E08FnurfJr8k73MPky+Hf44vbY+oT+e/+rBekA5vmf+mT/rwqvEesROwmvA10HDQs3EjcYTxg/F7oWexliHZofDR/rG7AbnyGpJasnoSh8JU8lESVLI/AhuyD2IFohrSO5I4wgdRpSEw8QYBBJFMUT9xB9DMsIzwUzA5AB4P66/t/9i/wd/Hb6Tfk0+IH3mfcb+G722PX59c72bvkI+1H7Gfuj+7/6Ef2P/oMBoAJDAuUCIAHYArsCxQMoBfIGZQdsBqIFCgXQBKoEXgTwAQsBQwDu/rb+3v4c/oP7bfoF9+D0OPTK8+j0b/PV8u3u6+x97Ofsu+1G7Q3sXurJ6APp2Ofe55npE+kH7FHqTOq56rbooevp6BDrheqE7f3wZvDr8cTqkO0z7YTvdPSE7nHxrO1y8TDyxfBx9Lfudu1i7jnxFvUl+Qv2v/XF+ED6XvrO+mP8yv84Aj4FjgSwBEYElwGWBeMNWxNGE0ITIA9ZE4QXsxlLG30ajR3tHoAmViqFKoslBCBpHnUepyb/KFYtfy0tKYMiBhwJGREY+hkcG1wZARTaDw4KFQetBkwFXwN3APr7PfiN9c/2NfbW9mr3CfVO8tzw3O4x77X0xPev/DX8//lQ92/17vic/LsBpwT/BTsGWAYCCU0J3wp+CnEIhgeTBhQH5AhQCg4L7gpzBwwE4P+4/Fb8x/zi/Jn8Mvto9jHzfu6n7RPuley87MTq4ulD62bqL+km5+fkD+Xd5d3m7uft6K3qBu677rfsiOv06OfojewT76DzSPSn9fzzS/Kr8uXwp/C08ZTyjPXs+Rb7Ffl79MLv1epn61btzvBw9Q/1QfPe73LtKux964PsiO/R9Pv3K/q5+/j79/2S/v8BNQWICOwKlwpfDgMS5BQsGN0XhhbeFCUa6R9vKKwtRiiGJskkFCbeJgUjsyYmJDUvijKJLecslBvNFToSNBOpIGojHyXDG80MmQRM/fb6x/0wAFwCFQQ0+/T0I+zE6szq5uv68Wfvku897krr3++08rzzhvZz9Qf54PeW+XT9uwDNB7kLywxLC/4HXQXbBswKpRCqEWcRAhCBDVUNcApOB80DEwFQ/pr7IPso+xr65Ph19YrwBO0a6ZvmBeb45mvmGOWr5cPjGOQk4t7hgeIZ5KbmROdB6ePqLO317VTxRvIu8/TygfLO9cj4nfsV/SL+Iv4S/0L8tvlY+Ef3nfhV98D5B/iL+cD31/MD8Znsw+xK63Xs/O197nTuK+6z6Vjpe+jm6Rrt9+++8uXyy/Sv9YD4Mfs8/7QBcQb2CNoN8xA+Fj0aiBpZHh0cFx+SIFsiciYdJ+YpEywGKVoqIyfdJFsosCQ2KEcmMCNPJaEczB4RGXMYiha9D8wQwwt/EN0OxgltBp3/EQH0A6wIqQnQAn74uemJ5zrrYvWR+hP8f/q5+J31DvDY7eDq2vJE9x0CQgd2B3oDuvud/iQAzQjGCQAJgAisCIwLYgz2D8INUQvwBk8EuQJhAwUDUQKMBEMDzgDD92TvJumC5Xrp8esl71LwPuxX6DTjMuKK4P/gOOMe5XrqrO2T79rt0+1C7BvtAe/A8Mr0Hfgz/Ar+7/6n/w3+T/5r/pb+GgBw/zIBBAFTAQ4A3Pyv+Oj1ofH+8HTxKPOU9R30QvJx6srkC+BH30PkQuiG7Arueu5v7SvrP+oj6pLtcvCl9dn5BP5cADj/eQENAw8JrAycD28RrBK3FDIWHhlcG/AeHiD6Ic4ifyEBIUQf3B+UIB0gKSB+HcEefB0BHQQcshixFrMUTRIwEgETqhJNFM8Qlg/8Cp8IZQeHBdMIjQtpDsQO5AxeCEIH/wbwCGoNHQ3nBxH3iu7x56jvNf4wBdQQTgm0BGT0lepw6lbq/PTU/IsIhw7JDR4EKPqE9fP3zvxvBL4HDQc5BgQEyAT2BCYEMQDA/ez7tPvs+Zr5qfgl94v3GvS78NHqX+Qi4NjfXOUy6nfuDe+F61jpuObp5enmgert7yD3bvxr/hX9f/qi+Df3kvnA+2L+LgD8AAwCwwOABbIETgOq/9n8e/o2+Fb3GfYn91v3GfcT9nnz+u516WjkCeNJ5bzpKu3D7YHum+u86RDm6uTE5yXtyPQo+l394/z8+k/6xvsvAGAEuwd6CoEL3wsfDAgNgQ5IEZIQchGIEjMT3xQ3E+MRPRIyFG4WvhjeGX0a3xrgGQ4YhhfkF/sXORljGLMYoBqeGmEcFhw5HLcaDRg1Fe4ULRXVF6cXHRetGKMWjRSJD5EO4QzvDS8QEwsHDOgHNQGmAj36vvY07FjkcOEZ5ErwtfcZATH+Rvns7YPoQ+hQ7GXzS/tLA70K6BH0DBQKegKt/wgBQQRcCD0LcA0qDK4LDQpoB7sD+f4q+934t/XU8y3vBe556/Xq3emb5ijkSd6X3DXbjd5z4nLmQOom7jny0vQ39ub0s/Xp9m765v64AhsGFQa8BncFTQX8BNED+QJLAlMBTQAOAY8AHQG8/ZH5BPM77l/rHumB6rPqb+357QHtb+mE5Mbh2OAP4/Xnbeyo71zyBvPK88D0pvX29zv6wP34/t8BBQQfBI4G9waUChANdA6hC14HlgU+BH4GqQcwCkoMPg1vDKMLWQvQCycMTg13DmAPPhBKE2QXzhtxH2ggaSH8HpUcPxj8FnwYhxxXIlklCydXJeAisB5IG44YvRZvFEwVXxOaFdMUPxIUD+wKeAomB4UH1AMqAbT9Tvmt9yz4N/pC9vjwI+sC4+7dnNxp4dDx4ABmB5cIhgBE+jPwxO3S70D5uwZDDukY9BkMGoURCgpxBGECRgR0BW8GDQYRBCUDZQQLA2MAofhB8E7nueCX3CLcb96o4dHkWOe+58rlluL93vrdBuBC5oTuoPc1/e8B8QNSBRYF5wMUBAsELgb6BqwIfgmMCHoG9gMsAg0B9v12+f3zku/37ejti+9R73zu8euh6RHnh+WT5NDmqujL6q3st+2F8HrxEvQ59gf6RPyH/aT9cP40/zMAXAF8AvQE2gT3AyYAW/2h+yr8Bf66/rv+n/7K/SD9h/u4+Zb5n/m++jj8Wv9OA+AGBAngCvcN5hHREy8V6hUtGGEcDCB/JWEnwyjSJp0mtSWEJNwhth/9HhQeuhyFGnIZWxisFvISfxDDDdULLwnEB0YHHAh+CLYJWwqlC48MnAxyDUcKsQmtBdEF7QBJ+/L0IfBR78bw6/W1/skHiAjEApP4ePOz75jvmPCu9YX9LATgCZIMOgxaBon+jPnJ+lf+4ABE/wf+F/0t/p7/JgHoAKv9V/oh9vnz/+4N62fn4Ocv6ursXO+w72nu0OoC56Lk2eS65qrqYu9f9qv8mQGQAsYBpP+f/uf+C/+L/6n+2P+BAJICPwO0Ay4D5QDP/eb3ifNT7x/ud+4q8IvyGfQv9PHxXu9C7HzqWOk26XDrbu5U8mT0c/Vy9aL2EPg9+er5wvnO+rT7ff2E/jkAoAF2Av8AGP4r/Kv6qPqd+Tn5Kfor+2D89fsL/Cj7xfr0+Jf26vUm9ZH3+fj/+5T/ZgNRBowHfwf/BnUHOwnyDYoSKhfdGJsahxrEGuAYrRZ6FQYVNxb2FjUYhhieF1wVvxLnEboPOw+DDOkMuAtiDJkMYA1vEB8PKhAHDWgPnw5uELgSKBZnG7ob0BgLEL4JvACa/1/9JwDCAIcCjgSJBKkDz/7r/J34EPe/8ofyP/Rl9hn51fuOAXQFIwfpBO4BQP/r+kP4zPeX+lz/ZAMzBwsKjwm3Bo4B3PzB+F/1WfTL9FH2E/ZR9hD33veb91T0+fE17x3s2uhR5xLpXO1Y8Xj1d/mm+3n7cvgr9QXz9/Ka8631Ufjh+jP99/16/Q78d/lG93b1S/Qf9GT0Dfb/9sn3Zfgv+VH6D/qJ+Ev2EfTT8VXwJ/BQ8SD0Lvao95D4A/nD+Rf5xfem9dn06/Tx9Ub3+fim+//9p//G/93+pPwn+pr3HPgL+nr+aQJDBT4FqQJH/v76e/kS+TX6BfvE/DH9lf1q/W/+qP16/LX6MvuQ+2n82/vR/aMBoAXICQQMMg/gDl8NAQr3CKgJHQoNDIUNbBHSEV8QkgytCo0M9w0EEYMPJA8pBzsA+fiN+uYBfAh2EJsUJhzHG2UYSA7TB9wFiQjeDjsUgxlgGZgWrBBqDfMKogoRCkAK6AkFCX4HjwXgBPUEuwZvCHYJXgjSBY0Cvf8S/vj9r/+bA8YGIgnhCEgHwgQwAXL+1v0xAAwDZgVOBakEBAPAAB7/x/1v/X/83vv5+pP68fkh+W359/lN+xz8Dvw0+wL5oPbN9Cr1Z/Y9+JT5ffpx+7T6oPlH9132OPX19I70zPTd9U725vb19jH3FPcV9v3zRPKp8e3x4fLj8wv2fviw+Tn45/Uc9G3z+vNR9Dn2Cfkr/ND9qP5N/sj9bfvB93z1u/Qg9Yz0sPTT9FX2RPd++IP5Wfma90f13fP48V3xxvEB9dj6V/8GAnkBkv9E/Nb50vdY9/r4L/m8+sb7oP2P/mwASAB+AGr/3fy3/Gn79/uO/QcBDANrBGYDqQG+ANL+Av6h/xgBgQLOAbIAAAEbAxQFxgdPDHsO+BBhD84N8AkOBL39c/up/qcBdwVMBv8ISQj3BhQEiwQiBnEGeAYEBmIHbgeMCCUJTg1oEvcWARm6F/wSPA2lCBUGgwcdChMNaA8NECsP4w2VC7kIcgb0BGgEUgTTApUBhgGxAtQEIQgeC4UN/g2oCyIJiwfZBkMHyAh6Cj0NIw8UD6MNIAvsBwkGtgNVAp4CWwN5A/sDDwT5A7UDDwL2ABcAvv6o/Yj9qvw1/KL7k/uE/D39cf7b/2ABTQEmABn97voe+ir6nPud/FP/nQDh/0D9ffpK+K31FPPR74fwo/ED9L30CvT187TzXfOY8g/zQ/L78aPvR+/98PvyV/Rp9N70ePUw9rb0Rfbe+Ff7Ef3l+wv8mPvc+fn3OPg4+T/8oP4Y/+P/fgC+AIkAkv7s/Kr9b/y6+5H6gPmV+OL36fdv+V/6+flo+dv3zfUI9ff01/WB96X4b/oe+/n7pf26/kf/JALDBPwG/QZiBnIGcAQnAWH+MP4C/d37J/pE+X35XPl6+d360Pp9+vj6m/rv+gX7jfzZ/+gCMARXBawGHgYhBbAD9QPHBEIEPgPsAvADWQM/A4sCbwPaAhwCTwFPAtUDpAQkBjEJEQ3TDjoPqAzJDJkMzAwUDBgMjwsEDKUMLw3WDpcOlQ4JDSMLxQeQBgYEyAFAABYADgPBBRYKDg2PDlMNlQsPCdkG7QQ+BWQICwyaEOoRHxKlD4gOgAz0CysKDQdRBfQEMAh9CqYLtgudDGwJQgYrA+MB+wCO/ywC5wRHB4IFFwXKAnEBMgE1AjwEEwGR/q776vsb/Ov9YABwA84FzQXRBvAEvQNmAScANABLABj+t/pc90D1A/Xu9BD2/PdX+MP2qPXY8/HyK/Fn8Jfxj/RB+Nj64frc+A33qPUd9XL1dva+9p/1QfNS8dPvl+8I8H7xYvTO9lD3L/XZ8fnul+307ETuY/Aw8WXybvOe9SX30fgU+Rr5Gvgc98T2e/WY9dH2s/nE+3P+4v6s/c/6F/n1+dz6NvsX+7L8I/0Z/mL+tv4n/kn9Xv2x/H/77/gi+c74VPk5+YX6qPzJ/rcAWQC1AID+Bf2p+ir6XPtT/JH9mf4gAdkD/QZ+CBQKXQoCCUYHMgTKA9UD0gMxBeAICA1XDh4MxAhECJkF/gENAdYCTwXHBD8CMAScB1IJiQosC7kL4ApPBsoCIAFQ/7YA1wMgCmcRuhZDGKYWFhNbDwsMzAYYBGMDRQT4BCgGwwcOCY4I3QhHCpsL3AthCckGzgMKBLkE/Ae0C6ERExXJFNIRYQ2zCdQEmQF1/jb8r/lW+sX8mP/gAJoB6wJGAnD/8vtr+Vz3Bvb69nj7xADSA70FQwZqBvgEJQF//Br4dPWa8+ryIvPO9U74Pvz3/90Amv1o90Pz5O/B7Mzpq+vx7wH1wPmT/cgAHwFjAHUA5gBs/1b9q/qc+Yb6Av0SAOICPAPjAkMBMf5H+qz1VPLt8dDzD/XJ9wz6N/3O/qb/FwH0AigESwPwAHv9/fy7/tUBMQRXB0kKSQwICsUFEwJe/6L+rf2LAFIFMQmiBvkCYQJTAnwBO/44/9YA2wFgAo0D2gTGA0AEoQU6CQ0KsQmGCZcIcgZcArj/rv0d/W/9bwEbBqUHuAfyB6kI9ga9Asf/5f/DANUBJAXyCEIL2QupC9QM+AzjCuYHQQRAAHr9evs1+9n8VP4HAFwC2wUcCKoHdAWlA5MB7v9G/9f/iAA2AIsA6gEtAzgBXf7N+1/6Kvkj+Lz4VfkP+jf9sAGnAzEDDANmAxwD8QFTADj/GP5Q/db9BP+G/5v/tf4W/S3+/P6J/qP8tfr8+VH6pPuL+7X8cv1i/80Aof+L/cL67feM9q/3Ovk5+jb6V/qV+tf5x/i/+eH7df06/uT92f1t/PX5x/gJ+Jr4CvpC+1b6RviU9RP0hPQ99k75Dv17/lD+1PvF9471/PKZ8rjzJPkX/vUBlgTiAwQCYf44/6H/lv/B/pj7o/hc9iL2e/d6+5/+KQFvA7oCoAC7/HL5MviM+ML7NgDMA/UDZATRBWQH3wa2Bd8E7wB9/MD3ePUf9tz4Tf2yAn4G/QgfCjsGTQE3////OAHwAk4ECQfbCJkHfQf2CAgLOQsjCv8IMAe3A17/5f1O/nIAagMdBcUEOQN0Av8B8QJBAx4EKAQmA0gCLgLTA6IFMwcHCG4JPAkPBq0BbQAeASgCAQUgCKoJaQigBj4EwQKkAuoD8AWvBiIGfQRHAzgCmAKiBaYITwoZCzEL8wgOAwv9rfrG/Ln/2QJTBRkGJwX6Ae//6P+hADoBIwNiBDgE/wJi/9P7K/p1/Ff/+gADAXH/j/4e/fn7dPt//Iv9U/1q++T4Wfcr9V70EPcs/TkCQQQaBeIDWQKAAQAAZP4s/XD9P/z3+Ib1lPQA9cX1NPe2+F77w/t8+Zb2DPaR9k/4qvid+vn8d/4b/6f+mgCoAPcB7wDSAFYAkv4c/Un72fwr/an9I/7n/a/6xvcy9pHzMfHf8Fr0bPdp+Zj7E/81ArMBIAHjAKD/Af7J/Mf92P/jApEEwwajCF0IPwYdAn0A1/4p/in9NPzx+/T5ZPj69+T6SP1u//cAaQFJ/0P75vkU+Zv8DQEYBWUHKgcYBrUDbQPgArcCxgO3BuoHnwOq/p77n/uD/JD/eQRkB5AHAwVHAz0CfAC8/nr+fgFZBE8EugJkARoAvv93AisFqwW6A2QD9gI9AKr9Gf0K/xIBmwJRBekHKgd/BeEF+ggeCigIRATWAED+YfsB+Rr5qPxqAB4FJAqUC+kH1AOFAZ//s/6A/qj+Uf2Z/fH/IgKqBJEFQgZpCNcJXgjcAxEA2fyl+oX7lP75Ac4EpwUxBA8DhgE2/xT8Pvsj/Hn9av67/i4B6AE6AkgDvAMFAwUA0/2V/MT6kfrq+4L9nf5D/ysBowLQA7sD8QCK/j/96/v3+sb7nv0D/wcAWQKBBL4EtwIUATkBJ/9e/nf+aP3c+qv6uv1N/03+lfue+T34iPcN99D2iPhl+i38kwBsAlwDugOcAgkD+wLHAigCoQCc/sL8FP4UAWkAo//7/4QALv9E/DL7FfnH+HX6qPvD/eH/TgD+/cb9ov9o/wL+ef2t/mcAmgGnAFcA6QBNAGIAwAKSBVcE8gFBAWIBOQFIAHAA8wEOAwIDWgM7AhMAUP5E/AL8y/vo+6P9yv9uAW8BpQKSBQ4FQQKSAYgALP6/+x/7UfsG/Mz+ZADWAD8BlgP+BLcBdgBnASEBR/+3/OH9eP0J/kMAgwKPBBwD0QTqA0sD0QRHAoz/7/y2/Gj+zf6xAJ8D6AR0BdoECwV+ATb9IPym+iL9s/1q/Hb+ZgEWBEIEggXmB2EFqQIjAYX/v/4f/8L/ff+9Ax4HuQUBBD4E6AHJ/63/Df8y//z7Dvvo+9b8p/2y/wQCLATHBOUAFgDU/yoAqf5h/90C5gM4BH0CNgF5AVkAQ/4a/wv/wP5a/Aj7Mfs8+kn97fzR/Kf/awDnAYoB4v6G/iD7cPtlAToAbP2n/L39Jv9W/oEABwCp/oP+yP3e/mn+R/6w/AP9uf8+/3wAg/3++9L9Tf28/UsB2QHo/r//wgCo/6P+Uf7W+0D9t/59/0f/vfzB/Wj5PPgh/yL+vPji+pj+Yv/q/FX9NgBn/rP/GQEzAbwBwAKEAXr/RwFbBBkBPvzOAA4CCv0S++78Kfzv+Kv6t/0f/dn9Iv59/v39hP6dACT97//jB+7/bPysAv8BRgJA/QIAgQG3/ZH85P6yAhQAa/2zAVYCIf97A0b/d/+I/iP8SPyr/3cGZ/9z/QwFPgctA+b9mvtdAcP+mP3VAsH/1v/q/Yz9BP0+ArYDwfo2/ygAivtO/GH9iABg/W/+swdOBUv/NwTFBs3+HQDGBaYB6AAWBDz8Fv5tC4gCI//gBrUDzQHoA6EAyvkhArAA7/eDAo4IWQCp+vIAHQEP+MUCPgZL9c0COwnn/cH+4v7m/3f3qP8jCY79fQLVA1f7PfzSAawBUfuZ/XAFEgTZArQDmQQYAR8AxwJS/0j+6gHF/NX53wFgA0v8MP52Bhf9NAGVA9f9/f1x/TgGIv8O/S0FJP9U+w7/iAM/ApcCaQH3+jH7CQCt/Qb/mfzl+g0C4gag/5/+MAaMASb3mwAOAez50f/2/mv9Uv3REG7/JPWODzMC6vfpAOEHZQAD++/86vi9AmYCbvjpAYwDSfvy+9gAOPxw+qsDn/U0+kYEb//9+C/7fwed9x33bQPZAD39Cf0i9YT94AO5+S/92QKLAJn8gQM2/WT73gPU/ff2wfoaBU39Mvhz+IYCn/wH90cDk/tX+OP89QbB+AH3WA6g/LnuIQEN/FYDwAGD8DH6Dwt/9Srrn/7kBAP4svOqAzv2gv2GAlrvZf46CGX3a/Z4A1MDFvrE/uUInvcx+JMHLQA0/tH90viyBpX8gfcoAgn+Pv378jgELf1C9N8I+fxp9HT/uwht/a/2c/dO/1MAW/eO+4P+5vsk+CUHXvr98eMHhgVq8Yr7vgkkAb70BgBNAIz8PwSD+lIDFwei9S/4dQiOBjzvggACB2/6AvsEAlv+fftZA6v/zf1R+1wJlvZN/rICnPgFCE4CM/nE+aEKRvyt9o8IagRx9+cEuAYy+B4BKQcf+A79TwoR9gr+Jv9GBgr1XAag/3H0jxcp81n5+guZ+sH17gyMAvD3BvtUEgr5qO3VHILtbfbWFa3v7ACREFb8wgAXBDwB+gD//5H+PfchC5QE3O/JDJMGnvx++oELaQbI9sH46w+E+uvxcBdX+sb0QRGkAhH6mAT3/6wBsP7IA9EEKPybBwUBmP8h/QkIZvsDAokH2vzPAnsFEAY3914Gsw9n7pMZggWS4BckOv8F7xASRv8+/g3/mgX2AyT2DgK3ETT1swI0Dtv44//GCQn/4vWhD4gB6/ICGKD14PEvI8D00en7H4UALPUXDpj/pQF5Bzj1WwiWC9z15wwkBEP69AAyDF/4AP9fCxn7MAEGA4QBpwfo+4L4ABZm9wf/XQ2m+WgBnQkr/iT6NgmwBYD4dAxQADb4+BKG/sn4FQnkBCT5Dwj7CDD4wwWhDvf4Xvg8InzorvPBJl/wzfeUEMcDT/6ZAVH/xgF1A3wF/gEA/b4KhAKW+j4CFP/YC0r5CwOWBPj8QQYrAzYDM/FyHbD7EulWJqP1m/IdDkMJtPP1Av8Uh+nnDXgBO/vtCOb9IPkbAjwUJPIrALoOD/7I8x0NoxCA74ADKhOw9fXsiCkZ+QPcoiWi9TzyaRT/+Zj/sAIo/37+dgVsA0T9ufmgDjn8xwL0BBz2Ng4K+m76lQzT88IAZwzZ6osMzAWw80gIvQAxAnP4dRS084HulSJg7tz0whj59aH3UQ5x/a/4Cw/D9TP6ABfD8Y763A1m//vykguvBnXqAwgWFGzrufW3G3nw//+u/iH+AAiM9jEGMPzfB5z5QQXK+Vz5ARAh9Nn/gQMN/Ij//PlSCn761vX6DAr0DwZIABn7HwDXAcj9W/gWDB7zK/1dD5rwKvs1BHkHv+9f/0EQ7e+K/dYEU/oi+y8IFQJC58QQ4QkH47QWJvzy9l8MsfeC/wP6GA2t8WfsbB7y8l3t1hxA8I357Qkm+AMGg/ZaCID0RvY4EhTvpP40CQnyuP5eAvf7K/1U/jL7HAO7/O7+GvvjAx/4aQaS+6PvLRUr+83yVP0wD5z4f+XUGHP46vEqDoP36/y2BjP6sQLI/yb2Mgpp+lP9sPUEBCwKke8mA5IDA/yuAjH/hv5h+s8H5/PzAVb9/PsWBjD46/vpBLwDwPBnAr0GqPDPCs3zpvlEGvbo+vhlFE71pwPx8aYEGwoq6U0OjgAA8/4J3ANJ8cEHTgJh/c76KwArCZHrRQ4U+Jv+hwCM93wVnORL/1scYuk0864aXfhB7VcQTQe56e4LtwOY74sIUQcq9p73Dg0A/xbwyAW5BvL0zQAvBxnzOwSdBjLz6AdA/HD7XAiyACrrcAcSEATwFPzqA8MFevBAEMfyNfe7IBboCvqzCnsFQfUqAIYEO/T+DVP+IPmZBkD6iAaU+0n8VwW59s0Sf+Z/+9AtYspwEAkVxN+xE5P3tAO4/pr3oBvS4oT6CilM5rHwLh4F95P1xALPFW/p9v+9Gd7hrgYJCbH4RPz8/DIKafq3/tj9IgDACXf30Aal+XjzPhzj58f6bBpc7z71bAx3DdnybfsUENr65PVBHCHocQMNFZrmkQwZ/yL+4v+i+3AKPvZ5AHkFNwQ5+Fr6CRbI7rn99Bau7fQAbxgx3wwWmPvJ+l8Gs+tXGQX6xu3NFe71QQlK+n4DBAxK5r0hqu/q8y0VXAOB650JngaJ8RcEaQou96jsBSeh7JL5ngwu/SMD6vesDL7+pPXHB60F+vKi/7sUlviL6MUjdvYe8GkUSQFj7HkILxAk8BwACgsH/Eb7UwdsAH75dP6sDAD1LAMCA3T8IAvx7OwS2/yd8tYQtPq/A9b7oQImCjjqJBCbCuPrKg0ZBHD9hvQeDqsGvd3PH0n3JPfFEC32AAfp/rgFW/yN9jUNwfxxAJX/4fxsDZn8UfWEEgL+Xu4lFTf7qPBcDEMFPfFWA2MRSvkZ+f8JOQRU6pkVxfq07C8W/ftj9X0HvAIo/XX9PAN2ALQCqPhbCHEFm+1yEp72Kf5PDdTxig6f82sPG/4r5Vowl+QO8TkdAPW8+dkKYfjX/qoCvgnH7BAEVBjZ4acNnQSg8P4HKgov5rYSTAEo8qQMF/3c/Wn8hQc4/zPw8RHZ+w/5vAHcC2r2S/nEDWn9UPmbAuALrOxfA7cZ4uaa+H4bIexrA6AIJu+yFiHvygAIE4fhkAuvGwvN8hKVIC3PSRkKAdfskRF8AtfungMgENHye/zUB6IDffS7CLj90vo7A/v+wQNT/Tr4lg+S+Rf1aBBL/LDnQBamCmrjxxD1BNTyBgnHBeXwhwlxAjD3ZQx56M0bZvuQ7EYXa/UEBAUEr/VwB3UBqO9vEAX9M++/GAX1we+wFvP74fXrBkwCe/5l/SEG1vw+BK/6rQDLByL/pfeVCNz+xvYiEM3ygQC/BFT78Aeu+Of3xCuR1Nz8mCeF45zzYRld/VLkzxY4CWfj+QaaFyboMPw5FNT2uvVZBeEM1vAV+LURsP927tULMARVAGnyuQqdAiTn2xha+/HuOAsK/7z6Vg0h9kcAIQlT6TMUc/ow7/QU+vje77QCZQ/D+9juoQpXADz6xPt/AekMX+qQBBYPFO3x/2YQQfCg9qwdbeju/j8IoPXREC7k9v6kHzvl8fmqC2UDAvhI9HcUffPWAzv69gHlBuHutBOT5xYLpA9V104W3Aez6okOfv+d+dgEef7+/bsJTu1pAoYPEOiVEV73yPqJCiv91v539d8Q9/Y6+IEMuPr+9goI+P+q9lwLygPV794OCwZL7NoOFvp0+nYVN+sW/kkPu/pl8bEQpftx9lsLW/cd/ekF+P89+tL8kQ1L9o/+ggoz91T8UgFWBvgCxfhkAFgImfuCBWLsKRav+V30fg/v94P/bAIZ/J36tA4A850ENQKzAFgAJe5kI6vfFvvsG87n9QUiBnH4LAUDBWv0CwbaBBr01g1w9mf8hQJXAyb69P1TCJQB/vPW/KcNWfo778EUCflm988UbedrCnkWecvKI4MQ5tFsEFQYOuZt9W8gOuAdBYYVv+MnC5UFwfr8/DH+ivlqHLXfxgKyIcTW7A5dExPjag3+AkT3hAdf+68AaPw0Bgr2gAgFAvH3hgPF/tP8DgD9ACUCvQBL8wUVS/Iy+68KU/4zBafqbQ+lBfvnPg09CkXiJBMvCSHkYweAGrnh9/yGI77a3AxA/wQBzv/y9CIWlu7SCDABM/vTB5j+6/VDBmgLW/DvA34L7/Ux9Sod/O8o8CEl5Oj//eINYfp/B8T3uwb2/uP9l/0JBQf8KwBkALr3bw349ab2/BRi/trsiw2FAir/BP2M/ToD4AQFB5XrigtJA7r85/q5BeQCWfxk/h0BeQQ7934MX/y2+0IGHgkD8OcPpQHm6ywfOu1gADEIgPBvB8wQJ97mATwswNQCARskst84/8wfyOStA+YLbfXWBycAlfiiCW4JueQgD+4JT+8rBnkA7PvAAd8Gm/gq+1EPEvqL8dwVS/nx9jAPv/SOBt7/pPw7A/wGl/rhAxAC8Po9AGcFggCV7Y4K2gjX8MMAPBJb8sjz2xyHAa7ffRe0DRbiDhN/9WT9hw75+b7vkA30BZTvCBFS6ocJ+RFy6oUE1AtO9Fj3+Bh67JT+ihD58tQFHgHS/Db7yAyc7WcMNv/m75wW2+2H/6cSZfBg8sAhhPKV8/0RtfkH9CgMcwfB6vcMu/+G/PERr+j1AOseqODu+gkdV/X06JwZmAzs0wAVYh/609oLwxeH7oP6JQ/G99QAewTa+lUAe/yiBnv10AjK/l33+QqXAyz4zf2zCBIAb/a6CUQIjfBcBE8Ol/qr6HkaewIr6gUCEhMS9i737Q8W8EYP3v4l7LcR7wWQ8bX5bhgv9OHu2RWqCZTmegCbFpH64vFVBlIM8PFC/u8J7foCA3LzMw2dBwfjdQ6YF4Dmw/NJKbj3X+h6GjL7jfNaCzr88vv2CaDzGf0vHIHfMAh3FwToEQPrB/YGu++dB7/7ZgZb/LL9ZQFY++8N1fJmB0759gbMAAv01wlDAVAEJPAZDxMA7O4YEW0M0+LO/5EpL98++18bd+tE+aoUhgHF5bQTcwQm89wIbPqTBhUCbvGRCoADzfaGBJMB/wIBAAQAUfu4DfHzC/10CRX2uQnt+cX7IA5I+Qj27BD++Wb13hGg/4zzzAQ1//4Bd/Ul/EkcMNyYEDQK1+ypDpL7zAC18qUPJfqH/E8EPf9SA5f7Qgbp9WsLQvdP+1kFRQVd+kvzwxsr+8vqbhmn/xHq3hNA/vjwfQV0Ci71If0eEAnxev3GCzzy4gR0CznrFgm3DCbvfQPrBZH+9ACb988ErxOS6n74qB9n6ab9TRG06Y0Kyv8F/FACN/2kAxMA1P2zBh0G6PATCTcEV/qd9jcSZP+a5CUcXPeR+YwKQvguBZ751QTXBlbyBwTqBlD8+AAjAGkCUv12/o4AAf1UBV//0Pf0Bv39jgSDBUj0pAQgBEn7YQcz/X/3ABpW5fD35iTm44z8CxEY99H69ghdDK3pbQjZAGD9awcX+qr7Cgm6CALj/hYADMvndgNIDZr+5uxUEwoASO6sEqL7D/yb/1oHKQG28hcIuAeh8swI4AN37Y8OmQIL+MX9yADxA2AAFfnEBXkBVfNjCiUCcPeMAzcFovWmCO3/S/ZKDtD5FP0JBFQBxf+m+50KLfuF93YRGfVc+3H/8g6++cvj1ypk9cPhohq/+lT3iwcA+WT6mwiY/u36JwJFA+r5vgA7AJP5kQ4x9Tf6/BJV61wNXf94+00IQuZOIpj5PN8aKT75xuUdF+T8MfWpC4X4kfjQCcP5KPxGCJf73P7c/A8Js/XK/6AMtPNq9n4J2Al38WkEVwaV+dkCCgHI9D8LiAAJ8uUKzv4E9gQNd/xR9UEOmPqp/+sARfn+Byz+FvzDAHr/UAWt9sIDRhGr5FsGSg2U7W4HuPzQ/70CmvdMBDIBEfxj/o3+Cga6AAL0lwJLC8X0y/5lCfT76f51AWwG1PDBD4QDe+tvDz/7pv4N/lQEb/phA0kE6vTTBr0DCv/27TEMwgyd7Yv5SRRw/7HqzA3F/pn82P/a/fEGgu+0CcQNJ+E8BcgVXe0z/u0EKf54AdMBeQHA8Q8UjwXn6TUHGgyh77gF0wdT7ej/ew/n+KHxBwWPFk3gcQOTJy7WBfgKKYDxYuUuFykIAulJDoH/sfAaDgT/BvgcBw/6GQDTEHjr/fazHHH/TN9kENUSKul9+f0VNvV+9uAKwvURBRr7wgNJ/m72KgqM/nT+hfvlBk0Hqe7tAbsR4fLr+OUW6/DK+u4SJAKu6sAEchzS36v/Ixqk6zD9KQyb+578iQfg8twHixCl53wBPwzS/zjygQYrCQz2jgEdA7gKle+kAzIR/+oLCBwExf9x/VkBSQJr/lAGX/TwCKIJ/e1s/UccR+mD+88XgPLYAFoFx/wa/ZgH7AHl+kUGzQCM9t0N6QAh6/4Wjv5q8AYKXA1z+G3pyx8x9SX2CRNw+gX8JQneArrxdAVSBbz/Gv4cBHoFJf5rAu8IgvWr9pUZnfop9H0BVg309uH5BQ6v91sJV/uZ/n8Ky/XRAC4DiwM/+af+fweB9mgCygpJ9Tb7SRM69JL9kwXF/z//Yf9ABon49QeD/t35QwaMAwfz7gOFD9zttf9/DkIBp/Mx+NQZPfqL8L4RRfmq+ZkGe/sx+y779Az2/G/s4Rqj9UH3+RFx9rb+nP3tDYfuYP83E/Tw1/gFEtz+LfbtARYJuQDl7nAPk/qaAAMCwPbKCkb6BwNS+DIDGAsD9RED7/4HBcAD2/TACTMCc/bnCcoEouwMCk4FQvlz/u0FWAOZ86oNEgTh6gAO3Q2U8T/zfhGLAa7yBguF/b/5Jg7o+nXzAgu4BPn4+vwRDAX90/H4EG7/m+1RE3oAbPGjCUYOhPBe+ccRLv7t9dr88BMF8RL7MBDM9xX8bAVVA5fz5goWAhP7V/zBA24IV/LKBGIOzPLF+p4MdgGP7x0EaRCN7pj+cBLj9Bj5uRP5/pDpgQ53DxjlvQifBKr6Lf7zBMsCh/UXDen+7fqzAU4CEf0oALAAKwDtAeH76ABhAZQCZ/ma/3IIVv4G9hYF1g4D8k/5oxei7n7+gQ/38xr/WAifAJL6WQOwARz4TQpb/q3yIBSY+G32wQ1h+Xf9HwS1BvX2BQWA/kcEZQM992IESQEGBOrzWwelAbj3fgs/+64AF/f3COz+9vmxD1f1rvcmCfwL7usCBnoM6/e9+mkKIPd6AvkIAfCBBycD3wdT9YcGPAAG/XsB7gOs/VD1Ngs4BFzzgQFnC8zzSf7zD7D1tvuuC2b8UvhgD7j9y/G1BAUPfPIj+G4WK/Nf+UoXMvSP9OISfADV7xoDGgt59Tr+Ugoh9PUDtAU++z4AuAAFAEb+lf18BAkEQO5OCVsScuL0Cu8SF+8X/SwJsf+Z9s8DHAVd+H8CxAOb+OMBHgQ7AMT3hgOGCgHv1P21GDHsoe9WF30Bx+sEEAsGueqrClsJJfpW9nMM1/4q8oEOw/8785sKPwWd+DIBkAZk/AH/8wZk9Z0HHA4e6W8DgxEM/zX2j/pfDgP4OfzjBHL57AUrBn/rhwYFE473IPD2CS8LO/GhBH4Hj/zD+gQIwf5d8l4dC/Zz5BYdOgo16JL40B4U9RvtnRMwAPD1Dw4JAePu3g58B4jvowTMCS//UPdMBJUFkPgNCcD96PjaDUr5cvYWD4n95vPZC6wElvD5CUkFP+8ZAY8VUuzv+JsT5/oW/NAC+f20BAX/AfztBEUADwFB+34BVwbs+XUC/P37/aIEmf0d/LwEbwGEAmj6Uf4lEPv42PQCD3YDWfTtAh8EQwDo+HQBpf+UBCr8Tv3GAhgA2wGh/NECAf9z/HgEhAC/+4X+xAFyAJP6RAK/ALn7oQqI8M8C2w1G74MD6gq/9db+Jwnv/U79CwW0/ZUAgQD4AL4AqvtL/c4LI/v1+mYD9v+BCG/y7AHLDMv3mvqRCQ39HftjBQ3/vftC/1EE+veN/9UEIwVj/ff0oAfeDP3vNf25BYYBQP7D96YKFfrG+AUVLu/P9PwfffgA5jQV/wuo6DIHPAkF+S0CPQOr+lUH4wE0+eH/kwL9Cazup/4eDuH0Rv3FDJz2BfouDj34AwETAzT/vgBy+1cEgQFmAgb1hABVDzHzP/nrCF4CgvyF/ykAUAEYAc799gT2/c8Cn/5y+hsM0vuv+e4HU/15/UgDhfy1Brb5kvrFC2/5bP8UBrL6tP9XAsoACwIh/fT9RweG/YX3zAfSAqr0Fgie/MH4LQzV/7j18ganBVf4zQC++ToNFvwe84UEFglu/qr1PPwKCxwEm/FZAYQObvUn/7UOme1RApIL7PjB+2cH1QkB9aX+bwwT/JH7BAOm/gj5ywChBn3z+wHbCJr0sQCHC7D2g/1NCAH6wP1eAoj9IwCJ/CYAUwJt/b4Dlgb98GwCUgrL9u8C0vyH/pwJNvrf95MMdQPi9ScD5wV++y4BkQGO+agBAwD0/dACtfdqApYE6PtR/rUFtf0m+zIHgvz89icHbAP69mMEoP6PAar46P2lCeb6UfnXAMwJc/sb/iMBzf9E/usBHgEJ/KL9xgjD9l//sAac+8r+pwIb/uUB+vvIATwGZPUm/+UJM/vB+NcEcgJ2/cv/OgLA/b39GQJO+kIBIgYl+6T8TQStBrX2yv96Bpj4ff0LB435jf/dBCb6mgQ1/xT+9AIr/CP/NgMuAqb5swC6BSX6oPxxC43/cfbXBtEBu/qd/RYJePz+8+cNtAOu7akEGAs8+AP+Qwif/tX8MwHs/oYAdP5v+6gEbAQw+AAA9ATL/YECt/4k/LgGs/v7/MsAYADiA/v7jwTG/pz8FAaa/Q8ADgBN/lQA9QQw/EYAnwNq/UH9SP+9AMcAiv4g/moJqfyS+uQHOv68+eYBtP/RAQ38yvzsAicAmfz0/6YAJv5yBnb41QCqB+76ifqzB8MBW/bxADUIqfm++skGPQTG9CH5DxbU84n2yQ8tANPxogAiEhX0i/ZjEq763PRYB+IEF/Q2AEoMPfnY9NsL6Qm96rwByg3I9gL6+gthAcvuswqzA6LzEwn6BZL6TfxPAwUCK/2r/179zv4B/pQHyP3h9xcNG/5S9MUDDwf0/UP8gAIsAHj8OP43Bpv/8/lKAX8ETv8Z+6AGVQEA+bcAMQVd/hcAwAL4+F8AFwlG+3P6Fgv+BOT2P/zJC4P/OvKXCOoGrfi79+8GYARE+t/+Dgip/Kz3Tg5Y/Nz5RAVeAQD8Af4SBpL8uABnAe/8XgPm/yYEUwDV/L0A+gHs/6D/mAGq/XIChABP+8YEHgZp/4H0OQUiDKH1NfvdB6//gfqhA7IDWfvF/Y4FI/8M+hMFrAKU+0MAsQJvAWv5MATTBXj7ZvsbA/UN+/V7/MUHIf7Q++wCLwOm/P//vv7qBNP/d/i9A48Jofz18moHrAgJ9/n7YQUIAB/8PQM2Apj8Sf9GBPb/vv6gAi0BTvwxBIwAYPq4BiwBBPvg/kMHFv/j9owAuAcFAR7zxfxLDrL+9vO0B90Dbvpb/5wC6P7H+vQCvACK+0QA3v+iAD3+QP+OAnH9v/7PAwH/yP6t/4YAAP+KAssAi/kw/7EC4AC//rb8Hv8MAyf8xvtuA+v+ofjb/zIAlP5p/zD9hgOL/HX7XwL5/439Ff/q//H/sP3tAHQALv9V/XT8KQar/j37JP8DBG/9//fnAyIBKftw/wgCffxZ/KQEEwFS9pgC3gVl+TX9PAPs/bb9fgKE/wP6EQGoA2n7XP03AMsA//th/+gBGwDT/8f9xgE7Arn8qgA2AIP/bwIq/p/+5AAoAi/8hgBpBAn8BgASAqz7kP0BAXsD3fwp+m8Hlf9J+3UEPf9P+oQC9ASV+vv9hwa2ANr5JAF/BCwAy/6R/fUDiwFk/Q0C1QT6/CEAwANI/YYCAQDV/ykAvf2dAuMEFPty/GgHJAFs/en7tAKBBUz+M/2dAsL/kvx8BUL8SPkXCFMCIvm6AbIDy/5i/gUB+AAxAFUAIQAuAXgCogDA/xoBrgDXARMBigEj/lj/jwaA+j38Vwnc/0L80AHfAP8Ahf+6AG/+g/8cBN38df/eBdX9H/0JBRgCd/1z/34BKgDZ/c7/GwKA/zgBYASX/hr9CgeIAMX4HwYoA2b7CwJ+BIX+wv5yAhYAqf6+/gsDegGk/TUBgwIW/4D/VgFUA6H/hfzkAp8DnPzV/ccHnABW+gYEwQLs/e0AMQA7/O0AKALy/nr//P2rARgE3fvh/eIDZP4F/T8BIQIY/pv/swM9/Ej92gW7ASf8EQGoBXz8mPwUBH0Ay/wm/1QB3QFUARX9AAH+AFT9yABlAOr9pP4NAJX/5/65/74A3f75/ncA6AACAeH9EP/tAGsARgCV/uQA9wH5/kT80gH6BIn80f+5A0H/2f8rAgz/p/7eAk0ACP+GAUIBev9FAUMAPwAhA3b/eP0ZAwICxf0d/gUD6ACt/KABAQHV//j+KQFCAIH+AAHO/3r/dQHSABD+zwFeAZb/M/9JAIwARP9oAFb/HAMcAEj8QwGUAsP/yP3vAJABJf4h/08CYv6a/IoBawEd/c39CQOv/836BAD0AsP///uf/ngACQCj/rn9EQA+/6r+d/4dAJv+a/3cAEkApvx+ARIEzvw0/vABPQDC/Z3/7AHy/In8mgEG/1P8jADU/yP9DP8KAVv/H/1BAacAZPzAABoBzP16/fb9lwFiAWT8eP6CA1EA6fsx/6kDev4d+z8BWAIv/p7+HgHuABb+Qv95AUf/X//CAPj+7f3J/78CL/8p+xQBKQMP/Wf6qADNAkz9a/2/ABkBBgDN/Y39xAGhAHv9n/9zABADZf8k/TAA3QBVAET8fP4UAZr+8/2P/xkCQ/87/i0A7/4Y/lIBcAHK/G79ngFfAQz8iv4vAocAOP7j/h8CWf8M/+f/Jf+y/qQAHAAQ/Cb+twJlAKH7/v9nA2r/Cv5TAZUBpf6r/ycBwv+4/8AATQF2AI7/JQDrAagAcv8nAS4B9//+/xICswCZ/iIB1QHq/xQADAG1AI//5/8UAR0BAgCV/xMASv/1//MAuv+K/4AAswBPAMX/lf/8ABEBVP8QAG4B2v/K/9IBaAEeAHYBIAOkAAP/rgEsAcb+Pv9uALEA4P9MAS8Bwv96AH0AswDKADcAK/67/2UBTv7R/XcAHwG6/av+5QIiAW7+Bv+uACsAcf/z/0H/uP/nABIA8f7tAP4A+P4QAJsA2v8GAKgAOf/C/kUA3AAa/9b9rf97AGb+tv0dACoANf4H/vD+jv+D/uj8a/1U/4P/dP1//qr/+v2l/V7+g/7u/eH9pv1E/pL+sv6r/5/+x/2y/sX/9f3u/L3+lf7h/e3+V/++/hX/6v7y/UT+Rf89/uj8If6d/8T+4v3Z/jT/w/5X/gX/pf+p/yT/r/79/7EAq/8R/93/QQAvAHIAwgCWAFsAvwDHAPoAbAEvAVIA8ADdAfgAKAGQAaIAwABxAd4A9f9ZAPkAyAB3AAEBuQFGAYAAaACTAY4BCgD9/+QAMAGFAIAAIAFfAaIAagDXAdABgQCwAJEB+ABfAP8AfgFoAMn/egHiAf3/eACIAgoBmf61AIoDkgDq/YYAzALeAL3+qwDmAbQAk/9aAGABwwD1/5IA8QGgABAAbQEsASP/s/8eAjQBLP9MADAC8ADV/wEBwgGOAKL/6QBQARAASAATAcIANwCWAFYBGAFNAAgAcwHaAaUAzAAEAsgB0wCSAdIB7QClAL4B5QGDAJMAigGmAWkALQAKARsBmgA9AP4AJwGJAI4AoQCeAFkApADJAIMAdQBYAMMA5gB2AHEA5AAkAXUAjQBSAUQBVACDAIEBIQFmAFcAIQFSAfMAjgAXATICjQH6/7IA/gK+AYj/ygCHAmcBAACUABABzgBfAFQAjACNAGsA0QDNALH/CwCxAQcB8P4CAO4BHgEAAL8AhwH/AKMAwgDWAK4AigABAesASgCRAIsB+QDE/14AQAGDADX/QQBsASMAR/9rADgBYwDC/4UAcgGwAM3/uACGATYAZP+CAIIAUv9G/zcA2P9C/+b/XgAyAP//AQAVACUA0P9X/+X/EgBX/2f/HwATAFj/e//I/57/c/9c/1b/If9A/1b/MP8N/17/V//M/tD+Qf9w/9f+mf4f/3z/Gf+s/hH/SP/K/mj+wf4G/5r+ev7N/pr+f/7u/hT/gv6X/m3/iP/l/pH+cP+z/9n+nf5Y/8H///6y/mP/tv/x/qn+Uv9o/9r+vv41/0f//P72/iT/IP8B/+f+AP8g/xX/F/82/1D/Qv9O/1z/Sf8q/1b/Z/81/2j/xf+Z//n+Iv8LAO7/u/6T/hEAhABR/9P+w/+SAMX/9v5Q/wUA9/8Y/+j+Xv/N/23/+/4s/5L/4/9//2j/yf/r/6H/fv+s/3j/Uf+S/8r/mv9q/9H/DADV/4j/rP/l/67/bP+L//n/6/+t/+j/LwAaANH/+/8aANv/wv/h/w4A1f+1/9T/9P/n/83/7v/r/+T/4v8LAPr/xf/I/+v/9//N/9T/BQApAAkADABGADsAEgD5/yIADgDo//b/8f/m/9X/6//0/+j/7P/q//r/9/8PADAAIAASACgAPQArABkAHQAYABQAFAAEAPj/9v8DAPn/9v8TACAAIgAjAFIAXgA9AD0AMgAuAB0AGAD//+z/EwAuABsAEABDAFEAKgAwAEoAPQAlACoAKQASAB8AMwAlABgALQBGAEIAQgBZAGAAUgBCAEoAQAAmAB4AFwAWABMAIgAgABcAHAArACUACwAbACcAIQAcAC0AOAAqACsAMgAyACwALgA2ADYANwA1ADkAPAA4ADUANQA1ADAAMgA3ADQALwA4ADcAKgAkACwAMAAiACUALgApABUAFAAQAAIA/v8CAAgAAwAHABYAIAAbACEAMQApACMAIgAwACMAIAArACYAGgAUACAADgAIABEAHwAXAAkAHQAWAA8ABQATABAABwAKAAYACAD8/wUAAAADAAYACwAMAAoAEwAXAB0AEQASABMAFgAKAAsAGAAUABUACwAPAA4AEAASABMAFQAUABoAGAASAA8AFAANAAYABgAGAAQABAADAAYAAgAKAAsACwARABQAGAARABEAEAANAAgABAADAAQAAwAFAA4AEQATABUAEQAQAA4ADwAMAAkACwAIAAMA///8//z/AAAEAAMAAwACAAkABgAIAAsABgAFAAkABgAHAAQABgACAAUAAgABAAUAAgAHAAYACQAGAAkABQACAAAABAABAP//BAAAAAAA//8DAAAAAgAGAAgABwABAAQABQAEAAEA/v8BAP3//f/9//z//f/8//z/+f/5//r//v/9//z/AQD///////8CAAEA/v/9/wAA/v/8//7//f/7//z/+f/6//r/+//4//n/+f/8//v/+P/5//r/+//8//v//f/7//z//P/6//z//P/7//r/+v/7//7/AQAAAP//AAD//////v8BAP3///////3//P/6//3////+//n//P/4//n/9f/3//j/9v/1//P/9f/1//T/+P/2//f/9f/3//v/+//8//r/+//7//3//P/6//v//P/6//r//v8AAP///v/8//3//v/9//z//P/6//r//v////z/+//+/wAA//8AAP3/AQD///7///8DAP7/BgABAAEACQAHAAMABgAFAAUABwAHAAcAAQABAAUABAAEAAYABQAHAAQABAAEAAMABQAGAAYA//8AAAEAAwAAAAEABQAFAAEAAQACAAMABgAIAAYABAABAAMABQAGAAQAAwACAAMABgAHAAMACAAHAAQAAwABAAIABAAEAAQAAwAHAAEA//8AAAIABQAGAAAAAwD9////AgAEAAAAAgAFAAAAAgABAAEAAgAEAAUAAQADAAQABQADAAUAAwAHAAQABwAIAAQABAADAAMABwAFAAYAAwAFAAcABgAJAAYACAAHAAsABQAHAAkACQAKAAYACAAHAAkACgAOAAwADAAMAAsAEAAMAA0ADAAOAA0ADwAOAA4ADQAQABIADQATABEAFgARABMAEQAUAA4AFQATABIAFgAVABQADwAQABEAEwASABIADgAPABEAEgASABEAEgARABAAEAARAA0AEgAUABMAEQATABEAFQASABQAFQAVAA4AEQARABEAFAAVABAAEQARAA8AEAAPABIAFAAWABIAFAAQABUAEwAXABgAEQAUABQAFAASABQAFAAUABEAEAARABAAFAATABMAEwARABAADwAQABEAEQASABIAEAAPABAAEQAUABQADwASAA8AEAANABAAEAASAAwAEgARAA8AEAAPAA8ADgANAAwADAANABAADgANAAwADQAOAAsACwAPAA8ADQAMABAADAAQAA8ABgAKABAADQAOAAwADQAHAAwACwAMAA0ACQAKAA0ACQAGAAcABwAJAAcACQAKAAsACAAKAAcACwAKAAgAAgAFAAoACQALAAsADQAJAAwABgAGAAcACQAKAAoABQAEAAMABAAGAAUACAAFAAgADAAKAAIAAwABAAIAAQAEAAMAAwABAPz/AwAFAAEAAwACAAMABgAGAAUAAQABAAQAAgAFAAcABAADAAMABgADAAMAAQAGAAQAAAACAAIABgAGAAUAAQACAAEABAAAAAAABgAGAP7/AAAAAP7/AwADAAEAAAADAAYAAQAFAAIABAABAAIAAwADAAEAAgAFAAQABAAEAAQABQABAAIABQAFAAMAAwAFAAQAAQAAAAMAAAAIAAUA/////wYAAAAEAAQAAgD//wEAAgAAAP7/BQAEAP//AQD+/wEAAAAAAP//AQADAAEA/v/+/wAA/v8AAAIA/v/7//7/AAAAAP/////9//z/AAABAP///v/6//7/+//8//r/+P/4//n//P/9//3//v/9//z//f/7//7//P8BAPn////4//n//f/9//X//P/7//j/+//8//f/+P/6//n//P/6//v/+f/5//v/+f/3//f/+v/7//r//P/4//f/9v/2//j/+/////f/+f/2//r/+v/6//n/+v/6//b/+f/3//j/+f/3//j/9//z//T/9P/6//b/9//0//n/9P/0//r/9v/9//f/+P/x//b//f/6//X//f/7//b/+//2//b/+P/6//r/+//8//f/+P/1//n/+P/6//f/+v/4//r/+f/7//X//f/4//X/+v/1//X/9//7//n/+f/4//z/+f/9//z/9v/4//z/+P/8//3/+f/1//j/9//6//n/+v/7//z//v/7//n/+P/0//f//P/9//n/9v/1//n/+f8AAP//9//4//3/+v/8/wAA/f/7//r/+//9//n//f/1//n/+P/5//j/+v/8//r/+P/2//r/+//6//j/+P/5//r/+v/+//j/+f/4//n//v/6//j/+//8//b/+P/3//r//P/+/wAA+P/8//n/+//5//r////7//f/+v////3//v/6//3//v/8//z/+v/9//3//f/7//z//f/9//n/+//1//j//f/9//j//P/7//n/+P/6//f/+f/6//v/+v/7//n/+v/7//7//v////v/AAD8//z//P/5//b//P/6//f/+//6//n/+v/7//7/+//+//f////4//n/+v/2//r//f8GAPv/+P/y/wEA+f/9/wAA+f/7////+f/8//3//v/7//z/+//6//z/9//8//r//v/5//v/+f/1//X/+P/+//n/+P/0//b/+v/6//v/+P/4//n//P/7//v/+f/4//7//f////7/+f/5//v/+//7//r/+P/5//r/+f/5//v////7//v/+v/3//j/+f/3//v/9//7//n/+P/5//3//f/5//T/+v/6//X/+f/6/wEA+/8CAP3/AQD8//7//v/8//v/AQADAPr/+f/1//v/+/8GAAQA/P/7//7/AAD8/wAA/P8BAAAA/v/+//3/AAD6//7/+v8BAP3/+//9/wAA/P/8//7/9v/4//3//v8DAP3//P/3//7/+v/+//7//v///wAA/v/+//7//P8AAP//+v/4//v/AAD///n/AAD///v/AAD8//7/+v8AAP7/+/8AAP///v/6//r/BAD9//r/+P/6//z//f8EAAAA/P/1////AAAGAP3/AAD///3//v8AAPn////9///////5//z//v8AAP7/AgABAAMA+v/+//z//P/5//7//P///wEA+//+//v/AAD7//v///////n/+//6//j/AQAAAPn/+P/3//n///8CAPj//P/5//z/+f/9//b/+v/3//v//f8CAPn//f/4//X/AAD5//f/9v////z/9f/6//7////3//r////8//j/9v////z/+v/8/wEAAAD7//3/9//7//b/AAD9//r/+f/2//r//P//////+//9//7/+//8//r/+f/5//z/+//8//7/+f/6//3/+//8////AQAAAPz//P/5//v/+/8EAPn/+//8/////v/9////AgACAP7/AAD/////AAAFAP///v/6/wEAAAACAP7/+f/+/wYA//8BAAYABgAFAAQA//8CAAAABQAFAP//AwACAAMAAwADAAIAAwABAAEAAQAAAAAA/v8CAP7/+//8/wEA//8AAAAAAAAAAAIA//8CAAMAAAD9/wIA/P/+////AgAGAAEA/f/6//3///8DAP7/AwD9//3/AwAEAPv//f/5//n/AQACAP7//f8BAP//AwAEAAAAAgD8/wIA/f8EAP//AQAAAAAABgD5//7/+/8IAAAA+//8/wgAAQADAAQA/v8CAAMAAQABAAQABwAEAAIABAADAAEA//8CAAIAAAABAAIAAgADAP//AwAAAAMABQAIAAIAAwAFAAAAAwACAAQABAAGAAQA/f8BAAQA//8DAAMA/v/7/wIA/P8BAP//AwD//wEA/f8AAAYAAwAHAAQABAD+//7/AAD//wIAAwAKAAYABgAEAAcAAwACAAQAAgAGAAgAAwD+//7/CgAFAAQAAQAFAAcAAgAGAAQABQAAAAQAAAAGAP3/BQAEAAQACgAHAAIAAgADAAEAAwADAAIAAQACAAMAAwAKAAYABgACAAcABwAMAAAABwAAAAIAAwAGAAAAAgAAAP3/AgABAP7//v8CAAEABQADAAUAAwABAAAA//8BAAUAAwACAAUACQAIAAQA/v8AAAQABQAHAAMABwACAAQABQADAAEABAAHAAMABAADAAIAAQABAAIA//8CAAIABAAAAAYABAALAPz/AwD//wIABgADAP//BQAIAAUA/P8AAAEABAAFAAEAAQD5/wAA//8DAAEA/v/9//////8AAAIAAgABAAUAAgADAAUAAgAEAAIAAQD+//z/AwABAP///P8CAAIA/v/9/wEAAAD9/wAAAgADAP7/AgD//wAAAAD///3//f8EAAEA///7//3//////wIA/v8DAP//AwD9////AwAEAPr//f/8//r/AwADAAAA/v/7//7///8DAP3/AQD7//r/AQD///j/AAABAAEA/P////3/AAD+//z////8////+/8FAAMA/P/7/wAAAQD+/wAA/f/9//3/+v/6//z//v/8//7//P/+//7//v///wAA+//6//v/9//5//r//v/9//v//f/8//v//v8BAAIA/v8DAAAA///6//z////9//r//P8CAP///v/8//3//P////7/+f/4//3//v8AAPz/+P/9//r//f/8//z//f/z//j/9//9//r/+v/7/wEA+P/7//z/+P/6//7//f/7//z/+v/8//v//P/+//3///8AAAAA/v/7//v/+v/5//z/+v8AAPv/+//2//7//P8AAP3/9f/6///////9//3/AAD+//3/+v/8//n/+v/8//3/+//6//3/+P/+//f//f/6//v/AQD9//v/9////wAA//8AAP7////5//r//P/+//n//f////z//f/5//3/+/8AAAIAAQAEAAEA+v/3//3//v/+//z/AAABAPr//f/7//7///8CAAIA/v///wAA/v///////P/7//3/+/8BAAIAAQD9/wAA+//+//z//f/+/wAA/f/7//3///8EAP3/AAD8//7/BwAIAPv/AQD7//3//v8CAPz//////wEAAwACAP7///8AAPz/AQD+/wEA/P8CAAQA//8CAAIABAACAAAAAwABAAAAAgD/////AAACAP7/AgABAAQABQAFAAEAAAAAAP7//f8CAAAAAgADAAMAAQD8/wAAAAAFAAEA/////wIA/v8AAAMAAwABAAcABQACAAIAAQAGAAAA/v8AAAUACAAEAAMABgAEAAUACAAGAAMAAwAEAAUAAgAFAAMABwADAAEA//8BAPz/AQABAAEABQD+/wEA/v8GAAIA/f8AAAYAAAD//wAA///9/wEAAQADAAEA///+/wUAAwAGAAMA///9/wQAAQAJAAcAAAD//wcABAAIAAcAAgAAAAYABAAFAAQABgAGAAMAAQD//wQAAwAJAAMABAD9//7/AgAFAP7/AgAKAAYACAADAAQABAAFAAYAAAAGAAgABQAEAAcACgAHAAMABgAGAAUACQAKAAUABQADAAIA/f8AAAMACQALAAgAAwD//wMABAAHAAUAAwADAAYAAAAGAAcAAwD//wcAAwAFAAUAAQAFAAUABAD+/wEABQAAAAAAAAAEAAEAAAD+/wMA/v8CAAQA/v8AAAMAAwACAAIABwAEAAAA//////7/AgADAAAAAgD///////8CAP7//P/9/wIAAQACAAAAAwACAAEAAAD///7///8EAP7/AAD4//z//f8AAAAA/v8CAP///P/7////AgACAP////8AAPz//P/+//z//P/8//3//P/8//3//v/4//j//P/7//3/+////////////wAA/P/9/wEA/v////v//f/5//n/AQAAAPn/+//4//r//v////n/+//6//3//v8AAPv////7//j//f/7//n/+//9//v/+v/4//z//P/6//z/+P/5//n/+f/7//r////3//v/+//8//r/9f/3//v/+P/7///////+/wEAAQD9//7//P/8//f/9v/3//f/+f/5//X/9//2//j/+f/6//n//P/8//f/+v/3//r//f/9//z/+v/7//n/+f/6//v/+f/7//j//P/9/wAA/P////r//v/9//z/BQD8//n/+/////7/+/8CAAAA///5//7/+//9//n//P/8//z/AQD///n/+v/5//z/+/8AAPz//f/7//b/+//4//b//P8AAAEA/v8CAP3/+//5//3/+//8//7//v8DAPv/AwD3//3//P8BAP7/9v/4/wUA/v8BAAIA/v/+///////9/wEA/f/+//3//f/8//7/AgADAP7/AAABAP//AQABAP3/AwD//wAA/P/8/////f8DAAAA/v/+/wEA/v/7//7//P/+//7/AAACAAMAAgABAAMAAQADAAMA//8BAP//AQADAAAABQD+/wEAAAAEAAMA//8BAAIA/v///wEA/v/+//7/AAACAAAA///+/wAA/P/9//7//f/9//////8AAP7/AAD9//////8EAAIA/P/6/wEAAgACAAEA+//6/wQAAgAFAAIA///6/wIA/f8CAAEA/v/+/////v/7/wEA/v8BAAAA///9//3/BQD+//r//P/+//3///8BAP/////6//7//f8BAP3/AQD9/wAA/v8EAAAAAQAAAAEABQACAP///v8BAP3/AQABAAMA//8BAAAA+//6//7/AQAEAAQAAwACAAAAAAD+///////8//7//v8EAAUAAgD//wEA+f8AAPz//P/5/wIA/v//////+v/+//7////+/wEAAQAAAP7/AAD+/////f/8////+//+//3//f/9//7//f8AAAEA/v/8///////+//r//P/7//r/+//+////AQD+////+//6//3/+f8BAPr//v/6//z/AgD+//v//P/8//j/+P/8//z/+v/8/wAA/v/8//v//P/8//v/+//8//3/+v/8//7//v/7//z//P8AAP3//v/+//v//v/2//f//v////f//v/5//n/AAAEAPr/+//6//v/+v/5//v/+//8//v/+//6//r//P8AAAAA/P/4//3//f/5//v/+/8AAPr/+//6//////////3//v/8//7/+v/9//z/AAD9//v////9//v//f8AAPz//f/4//3/+v/+//3/9v/9//3//v/8//7/AAD8//v//v/9//v//f////3//P/6//v///////v//P/9////AwAFAP7////6//7//f8BAP7/AwAAAP7/AgD+//z//P8FAAMAAAD+/////v/7//v//f8CAAIA/v////////////7//f/+////AQABAP//AgACAP/////9//r//f/8//z//v8AAP7///8BAAQAAgAEAAEAAwAEAAIA/f8AAP//AgD///3/AQACAP////8BAP7////9/////P/+//7/+v/6/wIA/v8DAAEA+v/9/wAA/f/+/wEA/f/9//3/AQADAAMABgADAAIA/v8EAAQABAACAAUAAwAEAP////////z/AQACAAIA//8BAAAAAAD+/wAA/P8BAAEA/f8AAAEAAwAAAAAA/v8CAAAABAD//wQAAQAEAAIA+P/7/wQAAQADAAUABAAEAAQAAAABAAMABgAHAAAA/P///wAAAQABAP//AwAAAP3/AQD///////8DAAIAAwADAAQAAwD9////AQAEAP7//P8BAAEAAwD+/wIAAwAGAAAA9//+/wUABAAFAAQABgAAAAIAAQAEAAEA/f/9/wEA+//6//7///8CAAAA/v/+/wIAAgADAPz////9//v//f8BAP3/AwACAAQAAwADAP//AQAAAP//AwACAAEA//8CAAAA//8AAAEA/f/9/wIACAAEAP///f///////P8DAP7////6//3/AQABAP3/AQD///7/BwABAAAA+v/+//////8AAAUA//8AAAEA+//9/wEAAwABAAEAAAD///v//P8CAP///v8AAP//AAD8/wAA/v8EAP3/AgAAAPv//f/7//3//f8EAAIA/f/8/wQA//8AAAAA/v8BAAEAAQADAAEAAwD+//7//v/+//3/AQADAAIA/v/9/wAAAgACAAIAAAD///z//P/+//z//f/9/wMAAgD9//z//v8BAPz/AAD//////v/+//7/+/8BAAIAAQABAAMAAQABAAAABAAAAAAAAQABAAEA/f/8////BAAGAPz////9//3/AQD9//7//P/+//3/9//8//7/AgD9//3//v////3//f8BAAIA/f/8//z//f8AAP7////9//3//f////3//f///wEA/v/+////AAACAP7//f/9////AQD+//3/AwADAAIA/f8DAP7//v/9////BAD//wAAAAAEAAAAAwABAAMA/v/+/wAA/v///wEAAQD9//3/+//4//n/+/8DAP7//P/6/wEA/v/7/wEAAgAGAP/////7////AQAFAPv/AgD8//v/AAAAAPj/AQAAAP3/AAADAAEAAAACAAMAAwABAAEAAgD+/////v8BAP3/AQD+////AQD///7//v8AAP7/AAD9/wEAAAACAAAA/v///wMA/P/+/wIA/v/+//3///8AAP7/AwAAAAMAAgAFAAEA+v/8/wEABAADAAAA/f/9/////v8FAAMA/v/7/wIAAAABAAMA/v8DAP3//v/+//3/AwD9//////8BAP7//v8BAAAA/P/8//3////9/////P8AAAAA///+/wAA/v/8//7/AgABAAAA/f////3/AgABAP7////7////AQAGAP7/AQD9//z/AgAAAP3//f8BAAIAAwAEAAEAAgAAAP//AQD+/wAA/v8CAAMA/f8CAAMAAwD8/wEABAACAP7/AgACAP3/AAD9//7//v///////////////f8AAAIA/v8FAAAABAD///7/AgAAAPr/AwD///z/AQAEAP///v///wIAAAAFAPz/AwD8//3////8//z/AgAIAAEA/v/6/wQA/v8DAAIA+v/5/wIA//8DAAIA/////wAA///+/wAA/f///wAAAQD/////AAD+//3//f8BAP7////9//7//v/9/wEAAwAHAAIAAwD+//////8AAP7/AgAEAAEAAAAAAP//AAAAAAIAAAACAP/////////////9/wAA//8AAP3//v/7/wEA+v8BAAEA+f/7/wAA/f/5//n//f8AAPz////9/wAAAgAGAP7/AgAAAAAA////////AAAFAP///f/7/wIA//8HAAUA/P/8/wQABwAGAAQAAAABAAQA//8DAAIABAD9/wIA/f8CAAAA/v8BAAEA/f/9////+//9////AwADAAAAAAD7/wEA+/8BAP/////+/wAA/P/8//3//f8BAAAA/f/6////BAAJAPz/AgD9//v/AwABAP3///8CAP3//v////7//f/8//v/AwD///7/+//6//7//v8HAAEA///6////AAABAPz/AQAEAP///P/8//z//v/+/wQAAAD//wAAAgD+//3/BQADAAEA/f8AAPz/+//5//7/+////wIA/P////7/AAD7//z/AQABAPz//v/+//v/BAABAPz//v////7///8DAP3//f/4//3//P/9//r/+v/6//7/AgAGAP7/AAD6//j/AAD9//r/+//8//7//f8DAAAAAgD7//3/BgADAP7/+f8AAP7/+////wMAAwD9//////8BAPb/AgD9//7//v/9//r//P8AAP///P/7//v/+/////z/+P/2//7//P/8//3/+P/7/wAA/f8CAAAA/v/9/////P/5//v/+P8AAPv/+v/9/////v/8//////8AAP//AAD//wEA/P8BAPz//P/2//v/+/8AAP3/+f/9/wEA/P/7/wIAAwAKAAEAAAD9//7/BgABAPz///8FAP7/AQABAAEA/v/8/wAA/P8CAP3///8BAP/////+//3//P/+//z/AgABAAMAAAABAAEA/P8AAAEA/P/7//v/AQADAP3/+//8/////f8CAP3/BQD//wEAAwAFAP7/AgD9//z/AQACAP///P8DAAIABAABAAEAAQABAAIA+/8DAAIABQAAAP//BQD8//////8IAAQA/P/8/wkAAAAEAAUA/f/9/wMA/v8DAAUACAACAAEAAQAAAAAAAAAEAAEA///6//3/AwADAP7//v/+/wAAAQAIAPz//f/8//r/AQD+////AgACAP///P8CAAIA//8DAAIAAAD8/wEA/v////3////+////+v/8/wIAAAAEAAMAAgD+//7//P/8////AQAGAP/////+/wIA/P8BAAIA/v8BAAYAAAD8////BgAAAAIA+/8BAAEAAgACAAEAAAD5////AAAIAPz/AwD+/wAABQAFAP7/AAABAP7/BgAEAP//AAD+/wIA//8IAAIAAQD+/wIAAQAFAP7/BAACAAUABQAFAAAAAwD+//v/AAAAAP7//P/+//3/BQACAAMAAQADAAAA/P/9/wQAAwACAAQABwAEAAIA/f/+/wEABAAEAAIAAwD+/wIABAAGAP3/BAADAAEABAAFAAIABAAFAAQAAAD+//7/AAADAAYABQALAAEAAgD5/wAAAwACAP7/AwAEAAIAAQACAAEAAwAFAAEA/P/5//7/AAACAAEA/f/6//v//P8DAAEA///4/wQA///+/////P8BAP/////8//3/AQD9//r/+///////+f/5//r//f/6////BQADAP7/AAD+/wAAAwAAAP///f8AAP7//P/+/wAAAQAAAAEA/P/+//v//v/4//v/AAADAPr////7//v/AAAAAPz//v/9//3//v////z//f/9//3///////v/AwD//wEA/v/+//z/AQABAP3//v/6////+v8DAAQAAAD+///////7/wAAAAAGAP//AQD8//7/BAABAP3/+//+//7/AAABAP7////9//z/+f/4//z///8DAAAA/f/9////AAAAAAIAAQAFAAAA///7//7/AwD+//v/AAAJAAMA/v/7/wEAAAADAAAA+v/4/wIAAQAEAP7/+P/9//3//////wAAAAD8//3//f/9//3///8CAAIA/v/7//7//f8AAAEAAQADAAAA/f/9//7/AAADAAAAAQABAAIAAAAAAP7/+f/3//7//P8DAAAA/v/7/wIA/v8AAP7/+v8BAAAAAwD/////AQAAAPr//f8AAP///////wAA/f8DAAIA+//7//7/AQD///3//f/6/wAA+v8AAAEAAAAAAAIAAgD7//z/AQAAAAAA/f8DAAIA/f/7/wAA/P/+/wAAAAAEAP//+//5////AgACAP3/AQAAAPn////+/wAA//8DAAQA//8BAAQAAwABAP///v/8//7//v8EAAUAAwD//wIA/P/+////AAADAAEAAAD8////AwAHAP//AQD8//z/BQAFAPz/AQD///3///8BAP7///8BAAIABgADAAAA///8//v//v8AAAAA/f/8/wAA//8CAP//AgACAP7/AQAAAAEAAQD7//z//P8CAP3/AQD+/wEABAADAAAA//8CAP3//f///wEAAgAFAAIAAAD9/wEA/v///wEAAAADAAEA//8AAP//AQD6//3/AQAAAAEA/f8EAAAA/f/7/wAAAwABAP3/AAABAAEABAACAP7/AgADAAEA/f8DAP//BQD///3///////z///8BAP//AQD9/////v8DAAMA/P/+/wQAAAAAAP//AAD9////+//8//r/+P/4/wAAAAACAP///P/+/wMA/v8DAAQA///9//////8DAP7//v/8/wAAAQACAAEAAgAEAAEA///5//3/AAAFAAAAAQD7//z/AgADAP3//v8CAAEAAQABAP3//f/9/wEAAQADAAEAAAACAAMAAwAFAAEABQADAP7/BgACAAAAAAADAAEA+P/6/wIAAgAEAAUA/f/7//7///8CAAEAAAACAAMA/v8BAAAAAQD7/wEA//8DAAAA/f8BAAIA///5//3/AAACAP7//v8AAAAAAQD8//7/+/8CAAAA+//7/wMAAAAAAAIABQAGAAIAAgD9//z/AgD///7/AQD///3///8EAAEA+//7/////v8CAPz/AQD9////AgABAPz///8DAP7/AwD8//z/AQAAAP//AQAHAAAA/f/7////AQABAAEA///+//3/AQAFAP7////5//v///////z////9//3///8AAP7//P/9////AQACAAEAAAADAAEA/f/9/wAAAQD//wAAAgACAP///f/6//z/BQABAP3/+//+/wIAAwACAP7/AQD9//j/+//9//z///8BAAAA/P/9//7//v/9//7/+v/8//v//f//////BAD8/wAA/P8CAAAA+f/8/wIA/f/9/wAA//8BAAEAAwD///////8AAPz//f/9//3//f/6//v/+//+//7//v8AAAIAAgADAP3//v/7////AQACAAEAAAD//////f///wMAAQACAP7//f8AAAEA/v8AAPz////7//z/BAACAPz////9//7/BAAGAAEAAAD9//z/+/8CAPz////7////BAAAAPr///8BAAEAAgADAAAA/f/9//v/+/////r/AwACAAMAAwACAP7////9/wAAAAAEAAIAAwADAP7/AwD9/wEAAQAHAAMA+P/3/wIA/P8DAAQA/P/7/wEA/f/9/wEA+/8DAAAAAwD+//7/BgAEAP3/AwADAAAA/v8BAP//AwACAAUAAgAAAAAA/P8BAAAAAAD//wMAAgADAAAA+//7/wEAAwABAAEAAAD9/wEA/v8DAAAA//8BAAQAAAACAAIAAQD//wIA/f8AAAMAAQADAAEA///8/wAAAQACAP3/AAACAPv/AQD9/wAAAAADAAIA//8DAAYAAQD9//////8BAPz//P8CAAMAAQD8/wIAAgAGAAIAAAD8/wQABAAHAAUAAAD9/wQA/v8CAAEAAgAAAAMA+////wQAAQAGAAIABQD8/wMABQAEAP3/AQABAPv/AwD+//3//f8AAAIA/f8AAAEAAQD9//z/+//+//7///8EAAQABQAAAP7/+//9//7//f8CAAAA/v8CAAEAAgD5//7/AQAEAP3///////7//P/4/wAAAAADAP3/AQABAAYABQAIAP//+P/8//v/AAD8/wAAAQADAAEA+/8CAP3/BQD9/wIAAwADAPv/AgABAP7/+f/+//z/+v8AAAIA/P/6/wIA/v8FAAAA/v///wIA/f/9////AAD7//z/+/8AAAEAAgABAAIA/v/9//z//P8CAP7/AQABAAAAAwD8/wAA//8EAAAA+/8BAAMAAAD9/wQAAwACAP////////7/AgD///3/+v///wEABAAFAAIA///8//3///8BAPn/AAD+////BAACAP7/BAD8//3///8GAP////8BAAEABQD9/wAA/f8CAAAA+//+/////f/9/wAA/v8AAAEAAwD//////f8AAPv/+v/+/wIAAQD///7/+//7//7//v8CAPz//P/3//v/AwAGAP7/AgABAP3/AAD9//z/AAD+//3/+//8//z//f/9//7///////3/AQABAAEA////////AAD///z/AAD+//7//v8BAAQA/////////P/5//v//f////3/AgAGAAUAAgABAAAA//8CAAEA/f/8////AAADAAMA/v8CAAQAAQACAAAAAAD6//7//f8BAP3//v/6/wEA/f/8//z///8BAP3//P/8/wAAAgAHAP7////8/wEABAAGAPv/AAD9//z/AgADAPz/AwD+//v///8CAP7//f/8/wEAAwAEAP7//v/7//3///8CAAAAAAAAAAIA/v/7//3/AQAFAAMAAAD//wEA//8DAAEA///+//////8BAAQAAAAAAAMAAQACAP7//v/7//7//f8BAAEABAD+/wIAAgACAAEA/P8CAAEA////////AgD//wAA//8AAAAAAQAEAAEAAgABAAAAAAACAAAAAgD//////f/7//z/AAAHAAYAAgD//wQA/v8BAP/////+/wAAAgAAAAEAAAAAAAAAAgABAAAAAAD//////f/+//7/AAD+//7//f8DAAIA/v/9/wMA//8BAAMA/v8CAAQAAAABAP//BAD6//7//f8CAAEA/f8BAAEAAAD8//3///8BAP3/AwAFAAQAAAACAAEA/v//////+P/7//////8DAAMABQD8/wMA/v8DAAIABAADAAQA/v///////P/8//7/AgD//wEAAwAEAP7/+//8//3/BAACAAAA/v/7//v//v8BAP///v8AAAAAAAABAP//AAD9/wEA/v8EAP/////+//7/BgD//wEA/v8HAAIA/v/+/wQAAwADAAMA/P/9//////////3/AQADAP7//v/8//7/AgACAP3//f/9/wAAAAAFAP3////7//3///8BAPv//P/9/wAABQAGAAIAAgD9////AAAAAP////8DAAEA/f/6//7//f8FAAIA+//8/wIA/f///wEAAgAAAP7/AQD9//7/BAAFAP/////9////AgABAP///////wEA/P8BAP7/AAD//wAA///7//3///8DAP//AAD9/wEAAAAFAAMA///+/wMAAgD+//3/+P/8//n//v//////AQD8/wEA/f8EAAMA/P8CAAEAAQD+//7/AAAAAPv////+////AgACAPv//f/9//7/BAACAAEAAAD9/////P/+//7/AAACAAAAAwD//////P/6////AwAJAAAAAQD6/wIAAwAFAP3/AAD///3/AwADAP7///8AAP/////+//////8AAP//AQD9/wEA/P/+/wEA/v8FAAEAAgD8/wAABAABAP7/BgAGAP7/AgD6//////8DAAQAAQAFAAQA///7/wAAAAADAP3/AAD+/wAAAgAEAPr/AQD6//v/AwABAP7/AQACAAMAAgADAAEAAgAAAP3/+v/6//3//f8DAAEA/f/6/wAA/v///wAAAAAAAAIAAQAAAP7//v/9////BAAFAP///P/6//7/AAAHAAYA/f///wEA/v///////v/4//3//f8GAAEAAgD9/wMA+//5//z/+//+//3//f/5//z/AgACAP3//v/9//3/AAACAP3////+////AAD///7/AAADAP///v/8////AQAEAAUA/P/+/wAAAAAAAP//BAADAPz//P8AAP7/AAD9////AgD+//7/+v8AAAAA///+/wAABAAFAP///v/5//z/AgABAP7//f/+//7//P//////AAD//wEAAAADAP//AwAEAAUABgADAP7/AQACAAAAAAD+//7/AQD+//3//P/8////AgADAAMA/v8AAP7/AQAAAP//AAD8/wAA//8GAP7/+//5/wQA//8BAAMA/v///wUAAAABAAAAAgD+/wEAAAAAAAEA+/8BAAIABAAAAAMAAAD8//3//v8DAP///f/8//3///8BAAIA///+////AQAAAAIA//8AAAMABAACAAMAAQAAAP7/AAD///3///8AAAAA//8CAAQABAACAAIAAQD+//7/AAD9/wAA/v///////f8AAAEAAgD+//r/AAD///r//////wQAAAAHAAMABAAAAAAAAgAAAAAAAgAIAAEA/f/3/wEA//8HAAUA+//+/wMAAgD+/wAA/f8BAP//AAAAAP3/AQD9/////f8DAP//+//7/wAA+/8AAAAA+//9/wIAAgAFAP///P/6/wIA/f///////v/+/wAA//8AAAEAAAADAAEA/f/8//z/AQACAPz///8BAAAABgABAAAA/f8AAP///v8DAAEAAgD7//z/BAD///n/+v/8//7/AAAEAAEA/P/6/wEA/v8DAP//AAABAAAAAAAAAPz/AQABAAIAAgD+/wAAAgADAAMABAACAAYAAAADAP///P/6/wEA/P8AAAMA/v8BAP//AwAAAAEABAADAP3//v/8//z/BAAEAPv//v/9////AwAGAP3/AAD6//7//v8AAPr//////wMABQAGAAAAAQD///v/AgD5//z/+v8BAAAA9//7/wMAAwD9/wEAAgABAAAA/f8BAAEAAAABAAMAAwAAAP///P/8//n/AwADAP/////7//7///8CAAMA/f///wAA/P/7//3////+////AgACAAIA/P/+//3//f/+/wAAAwADAAAAAAD9//////8DAPv//P/9/wAAAAD//wEABQADAP7////+//3/AAADAP/////6/wEAAQADAAAA+f/+/wQA/P///wQABgACAAMA/f8CAP////8BAPz/AgD8////AgABAAAAAgABAP3/AAD+//3/+/8AAP7/+f/5/wEA//8AAP7//P/+/wMAAAACAAAA///6/wIA+v8BAAEA//8CAAAA+v/5//3//v8AAP//AgD+//7/BwAGAPz/+//2//n/AwAFAP7///8AAP7/AgACAP7////6/////P8EAP//AAD+/wAABAD4//n/+f8DAPr/+//4/wQA/f///wEA/P8BAAAA///+/wQABgADAAAAAgACAP7//P///wEAAAAAAAAA/f////3/AgAAAAEABAADAP7/AAABAPv///8AAAAAAAACAAAA+//9/////P8BAP//+P/3////+//+//7/AQD8/wAA+v/9/wEA//8FAAMA///5//v/AAD+//7/AAAEAAAAAQABAAQAAQAAAAIA//8CAAUA///8//n/BAD9//v/+v///wMAAQAGAAIAAgD9/wAA//8GAPz/BgADAAIABwACAP3//v/+//7/AgADAAEA/v/9//3//f8EAAIAAQD9/wEAAwAKAP7/BAD7/wAABAAGAPz/AAD9//r///////v//P////7/AwABAAIAAAD8//v//P/8/wIA///9/wEABQAHAAMA+//9/wEABAADAP//AwD//wAAAAAAAPz/AgADAAAABAACAAEA//8AAAEA/P8AAAEAAQD8/wIAAgALAPv/AAD8////BAACAPz/BAAFAAEA+f/7//3/AAAFAP7//v/0/////f8FAAEA+//7/wEA/P/7//7///8AAAUAAAACAAMAAgACAAAA///8//r/AwABAAEA/f8BAAAA/P/+/wAA/f/7/wEAAwAHAP7/AQD9//7/AgAAAP7//v8HAAUAAgD+/wAA///9/////f8CAP//BAD+/wAABQAEAPv//f////z/AgADAAUAAAD+/wEA//8GAP3/AwD+//7/BQAAAPn/AgAEAAIAAAABAP7/AAD+//z/AAD//wIA+/8BAAIA/P/9/wAAAgAAAAMAAgABAP7//P/8//3////+/wAA/v8BAAEAAgACAAEA/f/6//3/+v/9////AgABAP//AAD///7///8CAAQAAgAHAAIAAAD6//3/AgABAPz///8DAAAAAQACAP//AQABAP7//P/7//3///8CAP3/+f////7/AQABAAEAAAD0//v/+v8CAP////8BAAYA+//+/////P/9/wIAAQD+/wAA//////7///8CAAIABAADAAEA/f/8//z/+v/7//7//f8CAP///v/7/wEAAQADAP//+P/8/wEAAAD+//7//v/9//7//P////z/+//8/wAA/f/+/wAA+/////r//v/6//3/AgAAAP7/+v///wAAAgADAAAA///6//v///8AAPv//v8AAP3//f/6//7/+/8BAAQAAgAHAAQA/v/6//7////+//z/AAABAPr//P/5//3//v8AAAEA/f8AAAEA/v/+/wAA///+//3//P8BAAMABAD//wMA/f8BAP7///8BAAEA///8//3/AAAFAAAAAwD9//7/BgAHAPz/AQD9////AAAEAP3/AAABAAEAAgABAP3//v////v//f/9/wEA/P8AAAMA/v8AAAEAAQD///v/AQD+//7////7//v//f8BAP3/AQAAAAMABAAFAAEAAQD//////P8BAP//AgACAAEA///6////AAADAAAA/v/+/wEA/v8BAAMAAwD//wMAAQAAAP///P8CAP///f///wMABQABAP//AgABAAEABQADAAAAAAACAAIAAAADAAEABAD///3/+//+//r/////////AQD7//////8EAAEA/f///wMA/f/9//7//f/8/wIAAAABAP///P/9/wEAAAADAAAA/f/8/wMA//8IAAUA/P/6/wIAAAAEAAIA/P/9/wEAAAABAAAAAgACAP/////7/////v8EAP7/AAD6//v///8BAPn//f8FAAAAAgD9/wAAAAAAAAIA/P8CAAMA/////wEABwAFAP//AgABAAAABAAIAAIAAwAAAP//+P/6//3/AgAHAAMA/f/4/////v8CAAEA/v8AAAQAAAADAAIA/v/5/wAA/v8AAAEA/v8DAAMAAQD8//7/AgAAAP///f8CAP///f/7/wEA/P8BAAMA/v///wIAAQAAAAEABwAFAP/////9//v/AwADAAAAAgAAAP//AAAEAAEA/v/+/wQAAQADAP//AwAAAAAAAQAAAP7/AQAEAP7/AQD6////AgACAAIAAAAFAAAA/P/6////AgADAAAAAAACAP//AgABAP7//v/8//z/+//+/wAAAAD8//3/AAD///7//P//////AgADAAIA//8CAAQA//8CAAAAAAD8//z/AgAAAPv//P/6//3/AgACAPv//P/7////AwAFAP//BQD///z/AwABAP3//v////3//f/+/wIAAAD+////+v/+//z//v///wEABwD//wEAAAACAP3/+P/7/wAA/P///wIAAgABAAMABAAAAAAA/f/+//v/+//8//3////9//n/+//4//7///8AAP7/AQAAAPr//v/7//7/AgACAAAA//////3//P/+/wEA/v8AAPz///8BAAMA//8CAP3/AAD+//7/CAABAP3/AAACAAEAAAAGAAIAAgD8//3/+v/+//r//v8AAAIABwAFAP//AAD//wAA/v8CAP3//v/8//f//v/7//n/AQAEAAQAAQAFAP///v/6//3//v//////AAAFAP3/BAD6/wAA//8CAP//9P/2/wQA/P8DAAQAAAD//wAAAAD//wQA//8AAP//AAD+//3/AwAEAP7/AAACAAAAAQACAP//AwAAAAIA/v/9//7//f8DAAAAAAAAAAMAAgD+/wAA/v/+////AgACAAEAAQD//wIAAAACAAMA//8CAAAAAAACAAAAAwD9/wAA/v8DAAMA//8DAAQAAAD+/wEA/////wAAAgAEAAAAAAD9/////v8BAAAA/f/+/wEA//////3////9//3//f8DAAEA/P/7/wEAAgADAAEA/P/8/wQAAwAFAAEA///4/wEA+/8DAAIA/v8BAAIA/f/8/wIA//8DAAAAAQD9//3/BQD///v//P/+//3/AgACAAEA///5//3///8DAP7/AQD8/////f8EAAAAAgACAAIABQABAP3//f////3/AQADAAEA//8AAAAA/f/6////AgAEAAMAAwADAP///v/9//7//v/7//3//f8FAAcABAACAAMA+v/+//r//v/8/wMAAQABAAEA+/8AAP3/AAD+/wEAAwABAP3/AQACAAIA/v8AAAEA/P8BAAAAAAD8/////v8EAAMA///9/wIAAQAAAP7/AQD///7//f8AAAEABQABAAEA/P/8////+/8EAP3/AAD8/wAABAABAP7/AQAAAP3//v8CAAAAAAAAAAMAAQAAAP3///////7///8AAP///P/+/wIAAwD//wAA/v8CAAAAAgADAP7/AgD7//z/AwAEAPn/AwD8//z/AgAIAP3////7//z//v/7//v//P//////AQABAP///v8AAAEA///8////AAD+/wAA//8DAP3//v/8/wEAAQADAP7/AAD+////+v/9//3/AQABAP7/AgAAAP////8FAAAAAAD5/wAA/f8AAAAA+f8AAP7/AQD9//7/AwD+//n////+//z//v8AAP7//v/8//3///8CAP////8AAAIABQAGAP//AgD9/wAA/v8DAP7/BAAAAP//AwD+//3//v8HAAMAAQD+/wAA/v/8//3///8EAAMA///+/wAAAAD+//z//v8AAP7/AQAAAP//AQAAAAAAAAD+//3////9//v//f////3/AAACAAUAAQACAP//AQABAAAA+/8BAP//AgD///7/AgAAAAAA//8CAP7////+/wEA/f8AAAIA+//6/wIA/f8CAAEA+v/9//7//v8AAAMAAAD/////AwADAAEAAwD//////P8CAAMAAgAAAAUABAAFAAAAAQD///z/AQABAAAA/f8AAAAAAQD+/wAA+////////f8AAAAAAQD+/wEA/v8DAAEAAwD+/wQAAgAEAAEA+f/6/wIAAQADAAMAAgADAAMA/v8AAAMABAAHAP7/+//9/wAAAgADAP//AwABAP7/AQD9//z//v8CAAEAAgAFAAYABAD9/wEAAgADAP3/+v///wAAAwD+/wEAAQACAP7/9////wMABQAFAAQABgAAAAEAAgADAP///f/6/wAA+v/7//3//P8BAP///f/9/wMAAgAEAPz/AQD9//v//v////r/AAACAAUAAgAEAP//AgD/////BAADAAAA//8DAAAA/v/+/wEA/P/8/wEABgADAAAA/f/+/////v8EAP7//v/5//7/AgACAPz/AAD+//3/BgAAAP//+f/+///////+/wMA/f/+////+v/9/wAAAgD//wEAAAAAAPv//P8BAP7///8AAP7/AQD6//7//P8DAPz/AgD///v//f/8//v//P8DAAEA/v/+/wIAAgABAAAA////////AAACAAAAAQD8//3//P/+//7/AAACAAIA/v8AAAIAAQD//wIAAAD///z//f////v/+//9/wIABAD///7//v8AAPr/AAD//////f/7//z/+f8AAAEAAAACAAQAAQAAAP3/AgD+////AQADAAEA/v/9////BwAHAAAAAQD+//3/AAD9//3//f/+//3/+f/9//7/AQD///7//f///wAA/v8AAAIA/P/9//r///8BAP/////8//z//P8AAP////8AAAIAAAD9//7/AAABAP7//v/+/wAAAgAAAP7/AgABAAMAAAAFAP//AAD9////AwABAP//AQAFAAAABgABAAMA//8AAAIAAQACAAMAAQD8//7//f/7//v//f8DAP///v/8/wIA///9/wAAAAAFAP7/AAD7/wEAAwAGAPr/AwD6//n/AwABAPf/AAAAAP3///8CAAEA//8AAAMAAAAAAAEAAgD//wAAAAAEAP3/AgD+////BAABAP////8AAP7/AAD8/wMAAQAFAAEA+//9/wMA+//+/wMA/v/+//z//f/9//3/AwAAAAMAAwAEAP///P/7/wAABAAEAP///v/8//////8HAAUA/v/8/wIAAAD//wIA/v8EAP3//v/+//3/BAD8//7/AAD///3///8EAAEAAAD+//7/AAD7/////f8DAAEA/v/+/wAA/f/7////AwABAP///f/8//z/AQAAAPz//v/7////AwAGAP7////7//z/AAD///7//v8BAAEAAgADAAAAAgD///7/AgD9/wAA/v8EAAMA/P8DAAMAAgD6/wAABAACAP3/AwACAP7/AgD+//7///8AAP///f////7//f8BAAIA//8FAAAABAD+//7/AQD///n/AwD9//z/AgAEAAAA//8AAAIAAQAEAPz/AgD9//3/AAD9//3/AgAIAAEA///6/wcAAgADAAIA+//7/wIA//8DAAIAAQAAAP//AAD+/////f///wAAAQAAAAAAAAD9//3//P8DAAAA///+/wAA///9/wEAAwAGAAEABAAAAAAAAQABAP//AwAEAAIA//8AAP//AQABAAIAAgADAAEAAQD+/////v/7//7//f8AAP//AQD+/wMA/f8BAAIA+v/8/////f/5//n//f8AAP3/AQD+/wEAAgAGAP//AwABAAEAAAD//wAAAwAHAAAA/P/6/wMA//8IAAcA/v/7/wIABgAFAAMA/v8AAAMA//8CAAEAAwD8/wIA/f8DAP///P///wIA/f/+/wEA/P/+/wAAAwAEAAAA///8/wIA/f8DAP//AAD9/wAA/f/+/////v8CAAAA/v/6//7/BAAKAP3/AwD9//7/BwAFAP3//v8BAPz///8AAAAA///+//z/AwD///7//f/7/wAAAAAKAAMAAAD6/wAAAgABAPv///8FAAEA/v/+/wAAAgABAAUAAAAAAP//AgAAAAAACAAFAAMA//8CAP3//P/7/wAA/f8AAAMA/v8CAAAAAgD9//3/BAAFAP//AQD///3/BQACAPz///8AAAAAAgAFAP7//v/5//7//f/9//v//P/9/wEABAAHAAAAAgD9//n/AAD+//3//f8AAAEA//8DAAIABAD8//3/BQADAAAA/P8EAAIA/P///wUABQACAAMAAQABAPr/BAABAAEAAAD8//v//f8AAAAA/f////7//v8BAP7//P/5/////v////3/+P/6/////P8BAAMAAAAAAAIA///7//3//P8BAPz/+v/+////AAD//wEAAQABAAAAAQD+/////P8BAP3//f/3//7//v8CAP//+v/9/wEA/P/7/wIAAgAJAAEAAAD+//7/BQD9//v//v8FAP7/AQD/////+//5//7/+/8AAPz//v////7//v/9//3//f/9//v/AgD//wEA//8AAAEA/P///wAA/f/8//z///8CAPz/+f/7//7//P8AAPz/BQAAAAAAAwAFAP7/AQD8//z/AQABAP7//P8CAAEAAwABAAEAAAD//wEA/P8CAAAABAABAP//BQD6//7//v8FAAIA+v/6/wYA//8DAAMA/P/7/wAA/P8CAAMABwACAAEAAAD+//7///8CAAEA/v/8//7/AwADAPz//P/7//7/AQAHAPz//f/8//v/BAD/////AwAEAAEA/f8DAAMA//8CAAEAAAD8/wAA/f////7////9/wAA+//9/wIAAQAFAAMAAQD9//v//P/8//3///8FAP/////+/wMA/f8AAAEA/P/+/wUA///+////BgAAAAEA+v///wAAAAABAAEA///4//7/AAAHAPv/AwD+/wAABgAHAP7/AAD///3/BQADAP3////7/////v8GAAIAAQD//wMAAwAGAP7/AQABAAIAAgABAP3/AAD7//r/AAAAAPz//f/9//v/AwD//wAAAAACAP7/+v/7/wEA///+/wIABgAEAAIA/P/8////AgADAP//AgD9/wAAAgAEAPv/AgABAP3/AgABAP7/AQACAAIA/v/9//3///8BAAQAAwAKAP//AAD4//3/AQAAAPz/AQABAAAA/v////7/AAAFAAIA/P/3//z//v8AAAAA/P/6//z//P8CAP///v/5/wQA/v/9/////P////3//v/7//z/AgD+//z//v8BAAAA+v/7//z//f/7////BAAEAAAAAQD+/wEAAwABAP///v8BAAEA/v/+/wEAAgACAAEA/f////v//v/4//v/AQAFAP3/AwAAAAAABAACAP//AAD///7///8AAP3//v//////AQAAAPz/BAAAAAIAAAAAAP7/AgACAP7/AAD8/wEA/P8FAAUAAgAAAAMAAwD//wMAAQAGAAEAAgD9////AwACAP///v///wAAAgADAAAAAQD+//3//P/5//z///8CAAAA/f///wIABAADAAUAAQAHAAEAAQD9////BQD///z/AAAJAAIA/v/9/wMAAgAEAAEA+//4/wIAAgAGAAAA+v8AAP//AQAAAAIAAgD9//7///8AAP7/AAACAAIA/f/8/wAA//8BAAQAAwAEAAEA///9//7//v8CAAEAAgABAAIAAAD9//z/+v/4/////f8FAAEA///9/wMAAAABAP7/+/8BAP//AwAAAP//AAD///r//P8AAP///v8AAAAA/v8CAAIA+v/7//z/AQD+//3//v/5////+f8AAAAAAAABAAIAAgD7//z/AAD//////f8EAAMA/f/6/wAA/f/+/wEAAgAIAAAA/P/4//7/AgABAP7/AQACAPr////+/////v8AAAMA/v8CAAQABAAEAAMAAAD8//7//f8DAAQAAgD+/wMA+//9//3/AAAEAAEAAAD6/wAABAAIAAAAAgD8//v/BAAEAPz/AQABAP////8DAP////8AAAIABQADAAEA///+//7//////wEA/P/9/wAA/v8AAAAAAwACAP3/AQD+///////7//7//v8FAP//AgD//wEABAACAAAA//8CAP///v8AAAAAAgAFAAIAAAD9/wEA//8BAAAAAAACAAEA//8AAP//AAD7/////////wEA/v8FAAEA/f/8/wEAAwAAAP3/AgABAAEABAADAP7/AgACAAIA/v8EAP//BQAAAP3//v/+//v//v8BAP//AQD9/wAA//8DAAEA+//+/wQA/v/////////8/////P/9//v/+v/6/wIAAgAEAAAA/P/+/wMA//8DAAMA///8/wAAAAAEAAAA/f/8/wAAAQABAAAABAAEAAEA/v/4//z/AAAFAP//AAD6//r///8DAPv//v8DAAEAAgAAAP7//f/+/wAAAAABAAAAAAABAAEAAgAEAAIABQAEAP//BgADAAEA//8CAAAA9v/5/wEAAQADAAQA/P/7/wAAAAAEAAMAAgABAAMA/P//////AAD6/wEA/v8CAAAA/P8CAAQAAQD7////AgAEAAAA//8AAP//AAD8////+/8DAAEA/P/7/wMA//8AAAMABQAGAAIAAgD9//3/AwACAAAAAwAAAP3///8EAAIA/P/8/wEAAAAFAP3/AQD+/wAAAgABAPv/AAADAPz/AgD7//3/AQABAAAAAAAGAAIA/f/6/wAAAwADAAEAAQD///7/BAAGAAAA///7//z//v8AAP7/AAD9//7///////z//P/+/wAAAgADAAEAAAABAAEA/P/9////AgAAAAAAAwACAP///P/6//3/BAAAAP3//P/9/wIAAwADAP3/AwD+//n//v/+//3///8BAP//+//9/wAAAAD9/////f/+//z//f////7/BAD7/wAA/P8DAAEA+P/8/wQA/v///wIA//8AAAEAAwD/////AQACAP3////+//z////7//z/+//+/wAA/v8AAAEAAwACAPz/AQD9////AQACAAAA/v/+//7//v8BAAQAAQADAP7//v8BAAIA/f/+//r//v/6//z/BgADAP3/AAD+//7/AwAEAAEA///9//z/+f8BAPz////8////BAAAAPn/AAAAAAEAAQADAAAA/P/7//r//P/+//z/BAAEAAQAAwADAAAAAAD//wAAAQADAAMAAwACAPz/AQD8/wAAAAAHAAMA9//2/wIA/P8EAAUA/P/8/wIAAAD//wMA+/8CAAAAAwD+//3/BQAEAP3/BAAEAAEA//8CAAEAAwABAAMAAgAAAAAA/f8EAP///P/8/wMAAQACAAAA/P/9/wMABAACAP///v/7/wAA+/8CAAEA/v///wIA/P/9///////+/wAA/P8AAAIAAQADAAEA///8/wAAAwADAPz///////r/AwD//wEAAAACAP///v8CAAYAAgD+/wAAAQADAP3//P8AAAAA/v/6/wAAAgAFAAIA///7/wIAAgAGAAMA/v/6/wMA/v8DAAIAAAAAAAUA+v/+/wQA/v8EAP7/AQD5/wEABgAEAP3/AQADAP7/BQABAAAA/v8AAAIA/P8DAAAAAwD7//v/+//+//z/AAADAAEABQAAAP3//P/+/////v8DAP///f8CAAAA///y//7/AwAIAP7//f///////P/3//////8EAP//AwABAAYABwAJAP3/9f/6//f////7/wEAAwADAAMA+f8CAP3/AwD9/wIABAACAPv/AwABAP7/+v/+//3/+f///wMA/v/8/wQA/f8EAP///////wIA/v/9/wAAAQD7//z//f///wEABAACAAEA/P/9//3/+/8DAP3/AAABAAEABQD8//7/AQAGAAAA/f8EAAIAAAD6/wIAAQACAP7///8BAAAABgADAAAA+//+/wEAAgADAAIA///+////AQADAPr/AAD9////BgAFAP//BwD9//3/AAAJAP3////+//7/AwD7//7//f8DAAAA/f8CAAIAAAD+/wAA/P/+/wAAAQAAAAAA/f8BAP3/+v/+/wQAAgAAAP7/+v/8//7//v/+//z//f/6//3/AgAFAP7/AQABAP7/AAD9//7////+//3/+v/6//r//v/+////AAAAAP7/AgAAAAAA//8AAP/////9//r//v8AAP////8BAAQAAQABAAAA///7//7/AAD///v/AwAGAAUAAQAAAAEAAQAGAAQA/v/8//////8CAAMAAAAEAAUAAgABAP7//v/5//z//P8AAP//AQD+/wEA///+//3///8CAPz/+//8////AAADAP7////+/wQABAAIAP3/AgD9//n/AgD///z/AwAAAPz///8EAAEA///7/wIAAwAEAP///f/+//z//v///wEA/v8AAAIA/P/8//7/AQACAAMAAgABAAAAAAABAAAAAQD//wAAAQABAAMA/////wIAAwAFAP/////8//z//v//////AgD8/wEAAgAAAP///f8DAAIA///9/wAAAgAAAP////8AAAAAAgACAP//AgAAAP7//v8BAAEAAwADAAMA/f/8////AQAIAAUAAQAAAAQA/f///wEA/v8AAAEABAABAAEAAgD8//3/AAAEAAAA//8AAAQA///+/wEAAQACAP7//f8CAAAAAgD//wMA//8BAAQA/f8CAAMAAgAAAP7/BQD7//7//v8DAAIA/P8BAAIAAQD7//z//v8CAP//AwAFAAUAAgADAAAAAAAAAP7/+v/9////AAACAAQABAD+/wMA/f8CAAAAAgADAAIA+////////////wAAAAD9////BQAIAAAA/P/8//3/AgACAP7////5//v/AgAEAAAA////////AAADAAAAAAD9/wAA//8EAAIAAgABAP3/BAD9////+/8EAAIA/P/+/wIAAwABAAEA/f/+//3/AwABAPz/AAACAPz//f/7//v///8BAP3/+//9/wAAAQAEAP7/AQD8//z//v8AAPr/+//7//3/AgAFAAEAAAD9/wAAAAD//////v8CAP///P/7/////P8EAAEA+//7/wAA+v/+/wEAAgAAAAAAAQD7//v/BAADAP3//f/8//3/AQACAAAAAQABAAEA/v8DAP7/AAD+/wEA///7////AQADAP//BAABAAIAAAABAAEAAAAAAAIAAAD///7/+v/9//r//v8BAAEAAgAAAAMA/v8AAAMA/v8DAP7/AQD8//z/AgADAPz/AQD+/wAABAADAP3///////v/AgABAAAAAQD9/wEAAAABAP//AQACAAIAAwACAAAA/f/5//3/AgAHAAAAAQD9/wEABAAHAP//AgAAAPz/AQAAAP3/AAAAAAAA/v/8//////8FAAAA/f/7/wMA/P/+/wIA/f8FAAEAAQD7////BAADAPz/BgADAPv/AwD+//v///8AAP3/AAAFAAIA/v/6/wEA/P8AAPz//v/8//7/AQAEAPr/AAD8//z/BwACAP3/AAADAAIAAQACAAIAAQABAP///P/+//////8FAAEA/f/5//7//v8BAP7//v///wQAAgACAP///P/7/wAAAwADAP3/+f/4//3/AAAIAAYA/P/9/wAA/v8BAAEA///+//////8DAP7/BAD7/wAA/P/7//3//v8DAAEA///7//3/AAAAAP///v/9//3/AAADAAAAAAD9////AAAAAPz///////z////+//z/AAADAAQA//8BAP///v/8//v/AwACAP3///8CAAEAAQD/////AQD7//r/+v/+/wEAAAAAAAEAAgAEAAEA///4//7/AwABAP7/AAAAAPz/+v/9//7/AAAAAAEA//8CAAAAAQADAAUABgAEAAEAAgACAAEAAAD8//v/AQD8//r//P/9//3/AAACAAQA//8CAP3/BAAAAAAAAQD//wEA//8HAP7/+//5/wUAAAABAAMA/v///wUAAAACAAEABAABAAEA///+////+v8AAP7/AQD+/wEA///7//v///8FAAAA///9////AgACAAAA/P/+////AAD+/wIA//8CAAEAAgADAAEAAQD///7///////3//v8AAAIAAAAAAAEAAQD+/wIAAAD////////+/wEA/P/+/wAA/P/+/wAAAQD9//r///////r//v/+/wMA/v8GAAEAAwAAAP//AgAAAP//AwAFAP7/+//2//7//P8GAAYA/f/+/wMABAD/////+/8AAP3//f/9//3/AQD8/wEA/v8EAAAA/P/+/wIA/P8AAAMA+v/9/wMABQAGAP///f/6/wMAAAACAP//AAD+/wMA/f/+/wAA/v8DAAQA/P/6//3/AwAEAP3/AQAAAP7/BQD///3/+/////3//f8DAAEAAQD7//r/BQD+//r/+v/7//3/AAAJAAUA/v/4/wAAAgAIAAAAAAABAAEAAQAAAPv/AQD+/wEA///8//7/AAABAAAABQAEAAUAAQAFAAAA/P/7/wMA/P8CAAUA/v8BAP7/AgD//wEABAADAP//AQD+//z/BAAEAP3//v/9//3/AgAFAP3/AAD6/////v8BAPv/AAD//wMABAAJAAEABAD///r/AgD4//z/+/8DAAIA/f8DAAYABAD9/wEAAwD///3/+/8DAP///v8CAAUABQAAAP//+//7//j/BAACAP///v/8//7//////wEA/P////7/+//7//v//v/7//7//v8AAP//+v/9/////P/8////AgACAP/////8/////v8EAP3//f/9/wAAAQAAAAAAAwABAP3/AQD///3///8DAP/////8/wEAAQADAP//+P/8/wQA/v8AAAYABgAGAAMA/v8BAP7/AgABAPz/AQD8//3///8AAAAAAQD///7///8AAP///f8BAP7/+//5/wEA/f////7//f///wMA//8AAAAA/v/9/wMA/P8DAAEAAQACAAAA+P/6//z//P//////AwD+//7/BwAJAP3//v/4//j/AwADAP3//P8AAP7/AwAEAP/////6/////P8EAP7/AwABAAEABwD6//z/+/8HAP3/+v/4/wYA//8BAAEA+//+/wAA//8AAAQABgADAP//AgAAAP3/+v/9/wEA//8BAAAA//8BAP//AwD//wIABAAEAP7//f////r/AAD//wIABAAFAAUA/v8BAAEA/f8BAAAA/v/5////+v/9//3////8/wIA+//+/wEA//8FAAIAAgD8//z////7//z//v8FAAAAAAAAAAMAAAD9/////P///wIA/P/9//r/BgD//wEA+//+/wMAAQAFAAEAAAD6/////v8GAPn/AwAAAAEABQADAP3//v/+//v/AgABAP///f/8//7//v8HAAQAAAD6////AwAIAPz/AgD9/wIABAAHAP3////5//j///////f/+v/9//r/AQD//wAA//8AAP7/+v/9/wIA/v/7//7/AwAEAAEA+f/5/wAAAwADAP3/AgD6//3//v8AAPr/AAADAP//BAACAAEA////////+///////AQD8/wAAAQAMAPr/AQD6////AQD+//n/AgADAAEA9//7//z/AAAFAP//AAD2/wAA/P8CAP//+v/8/wAA/f/9//7//P/8/wIA//8AAAMAAwAFAP///f/4//f/AwD9//7//f8CAAIA/P8AAAEAAAD8/wAAAQAGAP//AwD+/wAABAAAAP7/+/8FAAIA/v/8/wAAAQD//wAA/f8DAP7/AwD9/wAABwAFAPr//v/+//3/AAAFAAUAAwD/////AAADAP3/AgAAAP7/AQD///r/BAABAAIA/v8DAP//BAAAAPz/BAD//wIA+P8EAAMA/v8BAAMABQD+/wMAAwAFAP7////7//3/AgADAAIAAQABAAAAAwAEAAEA/P/6//z/+f/5//z/AAADAAAA/f8AAAAAAwADAAQAAgAGAAAAAgD8/wEAAwD///z///8EAP3///8CAAAAAAACAAAA/v/8/wAABAADAP7/+f8BAPz/AgACAAIAAADz//z/+/8GAAEA/f8AAAcA+//9/wEA+//+/wUAAwABAAAAAAD9//7///8CAAEAAwAFAAIAAQD8//3/+v/6//3//v8EAP7//f/6/wIAAAADAAAA9//7/wEAAAD////////+/////v8BAP7/+//9/wAA/v/9/wAA/P8BAPv/AQD9/wAAAwD///7/+f/9//7/AwAGAAEAAQD6//v/AQD+//j//v8CAAAA/P/5//7//P8CAAUAAwAJAAUA/f/5/wAAAQAAAP7/AQABAPr//P/3//z///8AAAIAAQAFAAMAAAAAAAIAAAD9//v/+f8AAAEAAQD//wQA/P8BAP7//v8AAAIAAQD6//3/AwAIAP7/AQD7//z/CAAHAPv/AgD9/////v8FAP3//v8AAAEABAABAP7/AAABAPz//f/9/wAA/P8BAAQA/P8AAAIABAADAPz/AQD9/wAA///4//z//P8CAP7/AgD//wMABgAGAAAA//////3//f8EAAIABgAGAAQA///6//3///8DAP3//f/9/wAA/P8BAAMAAQD+/wIA///8//3//v8GAP///f8BAAUABQD///3/AQAAAAAABAAFAAAAAQACAAIAAAADAP//BgD///v//P////r/AAAAAAAAAgD9/wAA//8GAAAA/P/7/wQA+//8/////v8AAAQAAAABAP///P/7/wAAAAAEAP///P/9/wIA/v8HAAUA/P/5/wEA//8DAAIA/P/8/wEAAgACAP//AgAAAP7//f/6/wAA/v8FAP3/AAD5//r//v8AAPf/+/8DAAAABAD//wAA//8AAAIA/f8BAAEA///9/wAABgAGAAAABQADAAAABgAIAP//AAAAAPz/9//6//3/AwAIAAQA/v/7/wEAAAADAAEA/v///wUA/f8CAAIA/P/4/wEA/v8BAP///P8EAAYABQD9//7/AwABAP///f8BAPz/+v/8/wIA+f8AAAIA/f///wMAAAD+/wAABwAGAP///v/7//r/BAAEAAAABAABAAAA//8GAAEA/f/9/wIAAgADAAAABAAFAAAAAAD+//7///8DAP7/AQD6////AwAEAAMAAQAIAAIA/P/4//3/AwADAAAAAgADAP7/AQACAAAA+//7//z//P8AAAIAAAD7//3/AQD///z/+//+//7/AQACAAEA/v8BAAIA/v8DAP//AQD7//z/BQAGAPz//P/4//r/AgACAPv//P/6/wAABAAHAP3/BAD+//v/BAAAAPr/AAAAAPz/+//9/wIA///9/wEA/f8CAP7/AAACAAEABgD5/wAA/v8FAAEA+f/7/wMA/P/9/wAA/////wMABQAAAAEA//8AAPr//P/9//z/AAD+//v/+v/5//////8AAP//AwABAPr////7////AgACAAEAAAABAP///v/+/wEA/f8BAPz///8BAAMA//8EAP3/AgD+//z/CAABAPr///8AAP////8EAAIA///7//z/+/8AAPv/AAAAAAIABwAEAP3//v/8//7///8DAP7//v/9//n////8//r/AgADAAMAAAAEAP///v/8//7/AAABAAIAAgAGAP7/AgD4////AAAGAAEA9P/1/wYA/v8DAAYA/////wIA/////wQA/v////3/AAD+//z/AgADAP7/AwAEAAIAAgADAAEAAwAAAAAA+//6/////P8FAAAA/f/8/wEA///9/////P/+/wAAAgACAAAAAAD//wEA/v8BAAIA/v8AAP////8AAP3/AgD9/////f8AAAEA//8DAAMA///+/wEA/v/9//3//v8BAP7/AgD//wAA/v////7//f///wEA///+//3//v/9//z//P8BAAAA/f/6/wEAAgADAAEA/P/7/wIAAgAEAP///f/2////+/8CAAEA/f///wQA/P/8/wEA/v8CAAAAAAD8//7/CQACAPz//f/+//7/AQADAAEAAAD7//3//f8DAP7/AwD9//3//f8CAAAAAAACAAAABAAAAP7/+//+//7/AQACAAIA//8BAP//+//2//7/AQAFAAIA//8AAP7//f/6//3///8AAP3//f8BAAYABgAFAAAA+f////v//v/6/wEA////////+P8BAP//AgAAAAQABQACAP3/AgABAAAA/v8BAAIA+////////P/7/////P8EAAIAAAD+/wMAAQD///3/AAD9//3//P8BAAIABQACAAMA+//8//7/+f8CAP7/AQD+/wEABwABAP7/AQADAP////8EAAEAAAD+/wQAAAABAP7/AAAAAAAAAgACAP7//P8AAAIAAgD///////8BAAAAAQADAP3/BAD8////BQAGAP7/BgD///7/AwAJAP3//f/8//z/AAD7//7//v8CAAAA/f8AAAAA/////wAA/f/9/wEAAQAAAAEA/v8CAP///P/8/wEAAgABAP3/+//8/////v////v/AAD+//7/AgADAP//AQADAP/////7//////8AAP7/+v8AAAAAAgD+////AAD8//r/AAD///z/+//+//7//f/7//v///8BAAAAAAAAAAMABQAFAP/////7//3//f8AAP7/BwAIAAUAAAD9//7///8HAAQA///+/wEA///+/wAAAAAFAAQAAAAAAP3/AAD9//3//f//////AgABAAEAAAD+//3///8BAPr/+//6//z/AAADAP7////+/wIAAgAFAPv/AQD8//r/AAABAP7/BAAAAPz/AQADAAAA/f/6//7/AgADAP///f////3//f/7/////P////7/+f///wIABAACAAUAAgAAAAAAAgAEAAAAAgD9/wEAAAACAAQA/v/+/////v8AAPz////9//z/AAABAAEAAQD9/wEAAwACAAAA/P8DAAMA///+////AwD+/wAA/f8AAAEAAQABAAMAAwAEAAEA/P/+/wIAAQACAAEA+//+/wQAAwAGAAcABgAHAAUA///9//3/AAACAP7/BQACAAAAAQD7//7//v8EAP7//f/+/wEA/f/8/wAA/v8FAP////8CAP//AgD5/////P8FAAMA9//+/wkABAADAAEAAwD8//3//f8AAAAA/f///wEAAAD9//v//f8BAP7///8CAAUAAQAFAAAAAAD+//z//P////7////9/wEAAwD//wEA/P////3/AwAFAAEA+v/8//7/AAABAAIAAgD//wMACAAHAAAA/P//////AQADAAQAAQD9//3/AQABAAAA/v/+//z/AAAFAAQAAAAAAAIAAgADAAIAAAAAAPz/AgD+//7//P8CAAMA//8CAAEAAwAAAAEA//8AAP3/AgD///v/AgADAPz//P/5//b/+/////v/+f/7////AAADAP7/AAD9//7/AAABAPz//f/8//3/BAACAP3//v/7//z//f8AAAAA//8AAAAA////////+/8DAP7/+f/8/wMA+////wIAAwAAAP//AgD6//n/BAAEAPz//v/5//z/AgAFAP//AQD//wAAAAAHAP7/AgD9/wAA///9//7/AQAEAAEABgAAAAMAAQADAAEA/P/+/wMA//8AAP//+P/7//r//v/+/wAAAwAAAAIA//8AAAAA/P8BAP7/AQD8//3/BAAGAP7/AQD//wAAAgAAAP3//P/+//z/AAD//wQAAgD+/wEAAAACAAEABAAEAAEAAwAAAP7/+//5//3/AQAGAAEAAQD9/wEAAQAFAAEABAABAPv/AQD///z//v/8//7//f/9/////P8BAP7//f/8/wIA+v/8/wEA/P8FAAEAAQD6//7/BgACAP7/BAAFAP3/BAD+//////////7//v8IAAUA///5/wEAAAAGAP3/AAD7//7/AwAGAPj/AAD8//3/BQAAAP//AQAEAAIAAwAFAAMA///+/////P///////v8DAP///f/4//v/+//9//3///8CAAYAAwABAP7//P/6//7/AQAGAPz/+f/6/wAAAAAHAAcA+v/+/wEA/v///wAAAAD9/////v8CAP7/AgD6/wAA+v/6//j/+/8BAAAA/v/6//7///8BAP///v/6//3/AQAEAP3//v/7//z/AQAAAPv////8//j/+//8//z/AAACAAQA//8BAP7////6//r/BgAGAPz//v8BAP//AgD+//3/AgD8//z//P8BAAIAAAD+//7/AQADAP7//v/1//v/AgD///r/AQAAAPv/+P/8//v//////wAA/P8DAAIAAwAEAAYABwAEAP//AQACAAAAAgAAAP7/AgD9//3//P/+////AAADAAQA/v/9//3/BAAAAAEAAAABAAMAAgAGAPz//P/4/wUA/v8AAAUAAAADAAkAAQD+/wAABgADAP///P/8//3//P8EAP7/BwD+/wEA//8BAPj///8DAP7//f/8//7/AAAFAAIA+//5/wMA/f8BAAQA//8AAAcABQAHAAIA/v/7////AAAAAPz/+/8AAAYAAQABAAIACAADAAIA/v/7//////8AAAEA/P/9//z/+//7//7/AQD+//n/AQABAPv//P/6/wIA/v8JAP//AwD6//r/AAACAPz/BAAFAP7////7//z//f8CAAQA/P/+/wMABAABAAEA/f8DAAQAAQD///7/AQD9/wQAAAACAP3/+/8BAAIA/////wIA+//5/wIABAAIAP7////+/wgABAD+//z//v///wEA/v8BAP///f8FAAUA/f/5//7/AwAFAP3/AAD9/wAACQD///3//f8AAPn/+/8BAAAAAgD9//v/AgD9//3/+//+/wIAAAAKAAYAAAD1//3/AQAJAP3//v/+/wEABAD///v/AQD//wEA+//5//3//f8DAAEABgADAAQAAAACAAEA/v/8/wIA+/8BAAQAAgAEAP//AgD9/wAAAQAFAPv////6//3/CQAGAP3///////3/AgAEAPv/AAD7/wIA//8DAPr/AgD//wAAAwAKAP//BQD9//n/AQD3//z/+/8HAAIA+P/9/wUA///6/wQAAgADAP7//v8CAP3///8CAAUABwACAP7/+//2//r/AwADAP7/+//5/wEA/f8BAAMA+////wUA/v/+//3////9//7//f/7/wIA/v8EAAAA///6//r/BQADAP3////9//3///8CAP///P/+/wQA/P8AAAMAAgD///7/BAAAAP3/AAACAP///v/+/wEAAAAAAP7/+f/+/wIA//8DAAcABQAEAAIA/f8DAAEAAwABAP3/AAD8//3//f///wAAAQD+//v/AAAAAAEA+P8BAP7/+v/7/wYA//////z/+////wUAAAD8//3/AAD9/wIA+v8CAAAAAgACAAAA9//3//3//f8EAAEABQD///v/BAALAP3/AAD4//n/BAACAP3/+P////z/AwAEAAAA///4/////v8IAAIAAwD+/wAAAgD9//r//v8DAPv//v/7/wQA//8DAAIA/v8BAAIA///+/wcABAADAP//BAACAP3/+v/9/////P8AAAEA/f/6//z/AAACAAEABAAFAAEA//////v//v/9//7/AgABAAEA/P8AAAAA+/////z/+v/3/wAA/f///wAAAgD+/wIA+v8AAAQAAQAFAAEAAAD3//v/AQABAPz/AQAEAAEAAgAEAAQAAAAAAAAA9v/4/wIA/v8DAAAACAD+/wIA+f/9/wEA//8CAAIA///7/wAAAQAHAPr/AAD6//3/CQAEAP7/AAD7//n/AQAGAP7//P/5//r//P8EAAAAAgD8////BAAJAP//AgD9/wQABQAGAPz/AQD8//r/AwABAPr//P8AAP3/AgD///3/AgD///v//P8BAAUAAQD+/wEABQAHAAIA+//8/wAAAgADAP7/BAD9//7//f/9//r//f8DAPz/AQAAAAEA//8BAAUA//8BAAAAAAD+/wAA//8KAP3/AQD9////AgD9//r/AgADAAAA+//9/wAAAAAGAAIA/f/x//7//P8FAAEA+f8BAAAA+//8/wEA//8AAAEAAgD//wIABQAEAP///f/9//r/AwD7////+/8DAAAA/P///wAAAQD7//3//P8EAP7/BAD//wIAAgD//wEA//8FAAIA/v/9/wEA/v8AAAAA///8/wAAAAD//wAA/v8AAP3/////////AwAFAAIAAQD//wAAAQAHAPn/AAD+/wAABQABAPr/AwACAAAAAAD+/wAAAQADAAAAAwADAAUA//8AAAIAAQACAAEAAQAAAAEAAgAEAAAAAQD9//r//P/+/wIAAQABAAEAAwADAAEAAAD+//3//P/4//3/+f/+//3/+/8CAAEAAQD+/wIABgALAP//BgD7//7/AwABAPf//v8AAAEA//8HAAEABAAAAP7/AQD8//z/AQAFAP7/+/8AAAAAAQABAAQAAwD8/wAA/v8DAAAA/f8CAAIA+v/5//7/AAABAAMAAwACAP//BAD+/wAA/f8EAAIAAQD//wEA///9//3/9v/8/wIABAAFAAMAAgD///z//v8AAPv//f8BAAAABAD//////f/+//n//f8BAPr//P/9/wAA/v8CAAMA+/////7/AgD8////AgD+/////f////7/AgABAP///f/6//n/AQD+//7//P8BAAEA/v/8/wEAAAAAAAIABAALAAIA/P/5////BAD7//r///8AAPn/AQD///7//P/6////+v8EAAQABAADAAMAAgD8//r//f8BAAEAAQABAAYA/v/9//7/AgAEAP3/AAD4//v/AgACAPz//v/9//v////+//v/BQADAP//+/8BAP7/AAD//wEA//////7//v8CAAAA///9/wEA/P///wIA/v8BAAMAAwAAAPr////+/wAAAQD7//7///8GAP//BAABAAUABAAHAAIAAQABAAAA/v////7/AgAFAAAAAgD8/wIA/f8BAP3/AQADAAMAAAD+////AAD+//3//f/9/////v8GAP///v/9/wIABQADAPz/AwD+////BAAGAP3/AwABAAEABAAFAPr/BAD///3/+//+//3/AAAEAAQAAAD6/wIAAQAEAAAA+v/+/wEA+//8/wEAAwAAAAIA//////j//P/5/wEAAgAFAP7/+/8AAAUA//8AAAUA/f/9//7//v8CAAAA/v/9/wEAAQAAAP//AwABAAEAAQD///z//v8AAP3/AAD+//////8EAP////8AAAEAAQAAAP3//P/9//3/AgD+//3//v/8//v///8HAAAABAACAP7/BQD///3//P8DAP7/9P/4////AQD9/wIA/P/8////AAAEAAEAAgD//wAA+//8//z/AAD9/wAA/P8AAP7/+////wAAAQD7//7/BAAFAPz///8CAP7////+/wIA+v8CAAIA+v/9/wMAAQAAAAQACAAEAAAAAAD9//r/AwABAP//AQAAAP////8EAAAA/P/7/////v8HAP7/BwD+////AwAAAPf/AAD///v/AgD///7/////////AAAFAP7//v/4////AgABAAAABAADAAAABAAEAAEAAAD8//v//P/9//3/AAABAP///f/9//3//f/9//7/AAACAAMAAgACAP///v/9//7///////7//v8BAAEA/f/5////BAAFAPz////6////BAAEAPr/BAAAAPr/AQAAAP3/AQAAAP//+///////AwD//wAA//8AAP////8BAP//AgD5////+P8AAAEA+P/8/wMA/f/7//3//f8BAAEABwAAAP7/AwAEAPz/AQD///z/AAAAAAAA/f///////v8AAAAAAwACAP///v/7////AwAEAAAA///9/////v8CAAMA//8CAAIAAAACAAMA/f8BAP3//v/7//v/AQAAAPv/AAD9////AwAAAAIA/v8CAPz//v////3/+//8/wEAAAACAP3/AAD+/wAAAQAHAP7//f/4//r/AgABAPv/BAAHAAIABAD/////AAD+/wAA/f8BAAMABAD///3/AAACAAAAAwAEAAEA/f/4/wAA/f8HAAQA+P/6/////f/9/wQA/f///wAABQACAP7/BgAGAAAABAACAP7/+//8//7/AQABAAMAAgACAAMAAQADAP//AQABAAEAAAD+//////8AAAAAAwADAAEABQADAP///P/9//z////+//7/+v/9/wEAAQAHAAIAAwD+//7/AwACAPz////9/wAABAAEAP7/AAD9//r/AQD7/wAA/P8FAAMA+v///wgACAD//wIAAgAFAPr/AQABAP//AgD8//3/AgACAAIAAAD//wEAAgAGAP//+//5/wIA//8DAAIA/////wQA/f8BAAQA/v8BAAEA///7/wAAAQAEAP///////wEABAACAAEAAAAAAAAAAAD//wAA//8AAPz//v/8//z//v8DAAEA//8AAAAA/f/8/wAA/v8FAP7///8AAAAABAD2//3/AQAKAP7/AAAAAP///P/5/wEA//8GAP//BAACAAQABAAGAP7/+f/9//f////6//7//v8BAAMA+v8EAP//AQD8/wIABAAEAPr//P/+/////f/+//v/AAD//////P/+/wAAAQAAAP7/AAAAAAAA+///////AQD8//r/+f/+////AAABAAAAAAD8//v///8AAPz/AAD///////8AAAMAAQADAP7//P/+/wAA/f/9/wMAAQACAP//AAD///7/AwADAAMA/f/+/wAAAwACAAAA/f/9//7/AgAFAP3/AQD//wAACAADAP7/BgD///z//v8FAAAA//////7/AQD8//7//P8AAP3//f///////f/8/wEA//8EAAMABAD+//3//v////3//v8DAAAA/v/+/wAA+f/+/wAA+v/8/wIA//8AAP//AgAAAAEA/f8BAP7//v/8/wIA/v/8//////8BAPv/AQD6//7/BgAJAP3/BAD+//r/BQAGAPz/AgD6//r///8IAAIAAQD+/wMABQAEAP///v8AAAAAAQD///z/AQD+//7/AgABAP3///////3/AgD///7///8BAP///f8AAAIAAAD//wEAAwAEAAAA///9//7/AgADAP7/AAD8//3/AgACAPn//f////3/AQADAP7/AQABAAQAAAABAPz///8BAP//AAAHAP7/AwD7//7/AAD///3//////wEAAAABAP///f8CAAAA/f/5//3//f/+/wAA/f/+//3//v8BAP//AQD9/wMAAQAAAAAA/v8BAAAA///8/wAAAgAAAP7/AwAHAAIAAAD9//z///8AAP7/AwABAAEAAwD//wEAAQADAAMAAAAAAAIAAQAAAAEAAAAEAAIAAQD////////8//z//f8CAP//BQADAAMAAgACAAAAAwAGAAMAAgACAAAA/f8CAAEAAQAAAP//AwD+/wAAAwD//wAABAAFAAAAAAAAAAMAAAACAAIAAwABAAAA/v8CAP////8BAAIAAgD+/wAA/f8DAAEAAQD///7/BQAAAP//AQACAAAA/v/7//7//P/+//3/+v/+/wAAAgACAAQAAgAHAAAABAD///3//v/+//r/AAAFAAUAAQAAAAMAAgACAAEA/v/7/wEA/f8DAP3//P/+/wAA/v/7/wEAAwAEAAEA///+//7/AQAEAP3//f/5//z/AQAEAAEAAwADAP//AgD//wAA/v////////8AAAEAAAAAAP3/+//7/wEAAAACAAEAAAAAAP//AQD///3//f8AAP7/AwD//////f8BAPj//v////z//v/8//z//P8EAAMA/P/+/wAAAgD9//7/AAD+//z//P/+//z/AQABAAAA///9//7/AgD//wEA/f8DAAQA/P/9/wIAAAD///7///8FAAAA/v/8/wAABAD+//3////+//j/AAD//////f/8/wAA/f8DAAQABAAEAAMA/v/9//z/AQAAAP////8BAAMA///9//3/BAAFAP7/AAD8//7/AwACAAEAAAD+//3//P////z/AQD///7///8AAP////8AAAIAAwAFAAAAAAD+//////////3//f/+/wAAAAABAP//AgABAP3/AgD//wAA///7/////v8BAP7/BAACAAQAAwAFAAAAAAD8//3/AgADAP//AQAEAP//BQABAAIA/v/+/////v8DAAEAAQD+/////v/7//v//v8DAP7//v/+/wEA/f/8/wAA//8EAAAAAgD8/wEABAAHAPv/BAD+//v/AgABAPj/AwAAAPv//v8BAAAA//8AAAIAAAD//wIAAQAAAAAA/f8BAP3//v/7////BQADAP//AAAAAPz////8/wEAAQADAP//+////wMA/v8AAAMA/v/7//3//v8BAP3/AQD9/wIAAQACAAAA/P/9/wAAAwAAAPz//P/9//3/AAACAAIA/v/+/wAAAAAAAAAA/f8CAPz//f////7/BQD+////AAD///3//v8FAAEAAQABAP7/AgD7/wEA/f8EAAMA/f///wIA///8/wEAAAAAAP7///////7/AwABAP7//f/8////AgACAP/////8//r//P////3//v/+/wEAAwAFAP//AgABAP3//v/5////+/8DAAIA+/8AAAMAAgD8/wEAAwACAP3/AQABAP7/AQD9//3/AAD///7//f8EAAEA//8AAAAAAAACAP3/AgD+//3/AQACAPv/BQD9//7/AQACAP3/AQAAAP//AQACAP7///8AAAIAAAD//wMAAwACAAAAAQADAAUAAAD9////AAD///////8BAP//AgABAP3////7//z/+/8AAP//AwAAAP7///////z///8EAAAA///8/wAA/v/9//////8BAAEAAgACAAMAAAD/////AgACAP////8AAAEAAQD+//7//f8BAP//AgD9//3/AQD9//3//f////7////9/wEA+////wIA+f/8////AAD///z//P/8//7/AQD+//////8DAP//AgAAAP////8AAP7//v8AAP3//////wAAAgADAAIA/f/7/wAABAAFAAAA/v/9/wEA/v8CAAAA/v/+/wAA//8BAAAA/P8CAP///v/9/wAAAAD///3/AQD///3/AQD//wEA/v8BAP3/AAD//////f8AAAEA/f8BAP7////8////AwAIAP///f/6//7/BAAEAPv/AAAAAPv/AQD+////AAAAAP///////wEAAAD9/wEA//8IAAIABAABAP//AAD8//7//P8HAAEA/P/8/wEAAQD9/wYAAQAEAAIABAACAAAABgABAP3///8BAPz/+v/7/wAA/P///wQAAQAEAAEAAgD+//3/AQAEAP7/AQD9//7/BAACAP7/AwACAP//AgABAP3//f/9/wAA/f/9/////P/+/wAAAwAHAAEAAwD9//z/AQD///3//v///wEAAgACAP///P/7//3/AwAEAAEA/P////7///8BAAIACQAEAAIAAAD+//v/BAAEAAIAAQD8//7//v8BAAEA/f///wAA/f8DAAIA///+/wEAAgD9//7/+v8AAP7/AAABAAAABAD//////v///wAA/f8CAAEA/P/7/wIAAAAAAAAAAgACAP7/AQD//wAA/v8FAP///f/7/wEAAgAEAAQA/f///wEA/P8AAAQAAAACAP//AAAAAAEABAD8//v///8FAP7/BAABAP///f/5/////f8CAP//AwADAAMA/v8AAP7//P/+//r/AgD9////AQAAAAIA/f8CAAAA/v///wIABAAEAP7/+f/9//3//f////3/AQD//wAAAAD///3/AgD///z/AQAAAP//+v8AAAIAAgD9//7/+////wAA/////wEAAAD+//7/AAD///3///8AAAAA///+/wQA/v8BAP///P/+/wEA/////wMAAQAAAPz///8BAAAAAwADAAEA/f/+/wEA/f8AAP3//v/9//7/AQABAPr/AQABAP7/AwACAAAABgAAAP///v8AAP7//f8AAAAAAAD8/////P8CAP7/+//8//7//f/8/wEA/f8EAAMAAwD8//3//v8CAP3//f8AAAEAAwD//////P8BAP///f/+/wEA/v/9/wEAAwADAP//AQADAP//AAD//////v/5//z/AQABAPr//f/7////CAAIAP3/AgD4//n/AQADAPz/AQD9//v//f8BAAIAAgABAAUAAgADAAEAAAD///7/BQADAPz/AQABAP7////9//v/AwACAAEA//8AAAEAAgAHAAEA/v/5/wIA//8AAP///////wAA+//9/wEAAQACAAAAAQD+//v/AgD///z/+/8BAAEAAQAEAAAAAQD9/wQA/v8CAPr/AgAAAP3/BAAGAP3/AgD9//v/AQADAP3////7/wAAAgABAP////8DAAEAAQABAAAAAAD8////AAD9//z/AQADAAEAAgD9/wMA/v8AAP///v//////AwAAAAMAAQAAAPz///8EAP///P/4//r//v8AAP3/AgD//wEAAgAAAAEA/f8CAAIA/v///wEAAQD+//7/+//9//3/AQACAP//AAD8//v/AgAFAP7/BQD//wEA/v8AAP7/AwAMAAQA///+/wQA/v8CAAEA/v///wEABAD//wEABQD///3/AgAEAP//AAD//wIA/P8AAAAA///+/wAA/v8FAAIA/v/+/wIA//8AAAQA//8DAAMAAQD+//v/AQD7//z/+v/+/wAA/P///wAAAAD///7///8BAP//AAADAAIAAAACAAAA////////+v/9////AQAEAAUABAD//wMA/v8EAAEAAwAAAAMA/f8AAP3/+//+////AQD8/wIABQAIAAAA/v/9//z/BgAFAAIA///9//v///8BAP///v8AAAIAAAAEAAIABAD+/wIAAwAGAAAAAQD///r/AQD7////+v8FAP///f/8/wEAAAD//wAA+//+//3/AwAAAPz/AgACAPz//f/6//n///8DAP7//P/8////AQAHAPv/AQD6//z/AgACAPz//P/6//z/BAAHAAAA/v/8/wEAAwD///7/AAAFAAEA+//5//7/+v8EAAMA/P8CAAYA/P/8/wAAAwD8//7/AAD6//v/BQACAP7////7//3/AAADAP7//P/+/wEA//8BAP7/AAD//wEA/v/+/wAA/v////v/BQAAAAEA/v8BAAMAAAAFAAMABAD8//3//P/9//j//f8CAAEABAABAAUAAgAAAAIA/P8FAP3/AAD7//z/AgADAPv//f/+/wEAAgACAP3/AQAAAPz/BQAAAAEAAgD5//z//f8CAPz/AQABAAAABgACAAIA/f/7//z//f8GAAEA/////wMAAAAAAAAAAAD9//r////+//z//v///wAAAQD9//7///////z//P8CAAIA+//+/wIAAAADAAAAAQD6//3/CAAEAP3/BAADAP7/AwADAAAAAwD///7//f8EAAIAAwD9/wAA/f8AAP3//f8BAAEAAQD///v//P/7//3/BQD//wEA//8FAP//AAACAAMAAQAAAAIA/v8CAAAAAAACAAEAAAD8//z/+v/9//3//f8AAAMAAQD///7//f/6//3/AQACAP///f/+//////8BAAMA/v8CAAAA//8AAP7/AgABAP////8DAP//BAD9/////P/5//v//f8FAAEAAQD8//3/AwACAP7//v/9//3//v8CAP7/AgD9//7//v8AAPz/AQABAPz//f/6//v//v8DAAMA/v/+/wEA/f/9//3/AgADAP//AQD///7/AgD+//3/AAAAAP7/+////wYAAgACAAEAAQACAAMA/f/4//z/BAABAP7/AQD///z/+//+//7////+//////8DAAIAAQACAAYABgAIAAAABQABAP//AAD8//r////9//v//f/+/////f///wIAAAACAP3/AQD8//7/AQABAAEAAQAGAP3////7/wIA/////wEA/f8BAAUAAAD+////AwABAP///P/9//z//v8EAAEABgABAAMA//8AAPv/AQACAP3/+//6//z//v8DAAEA/f///wAA/f/7/wEAAAACAAMABQAFAAAAAQD+//7/AQAAAP7//P8BAAQAAgAAAAAABAABAAMA/v/9//7////+/wEA/v8AAAAA/P/8////AAD9//n/AQAAAPz//v/8/wAA/P8GAAAAAgD8//z/AgABAPz/AgACAP3//v/8//7//f8CAAMA/v/9/wEAAgD+/////v8GAAIAAAD9//3/AgD8/wAA//8DAP///v8CAAIA/f///wEA/P/7/wAAAgAEAP///f/9/wQAAAD///r////9/wIA/f///wAA/v8GAAMA/P/5//7/AgAHAPv/AgD7//v/BgD///z//P8BAPz//f8CAP//AAD8//z/AQD8//z/+//9//7/AQAKAAQA///2////AgAHAP///f///wAAAQD+//n////8/wEA///7////AAADAP//BgAGAAQAAgAEAAEA/v/7//7//P8BAAUAAAAAAAAAAQAAAAEAAwAEAP//AQD+//7/CAAFAP/////9//3/BAAFAPz////4//7//v8FAPz/AgD//wEABAAJAP//BAD+//v/BAD6//z/+/8GAAIA+/8CAAMAAwD6/wEAAgD///3//P8JAAIA/P/+/wcABgACAP//+P/3//v/AgAFAAEA/P/5/wAA/v///wIA+//+/wEA/f/9//v//v/7//3//v///wEA/f8CAAEA/v/7//7/AgADAP//AAD///7/AAACAP7//P/+/wMAAAABAAMAAwABAAAABQABAP7//v8BAP7///8AAAEAAAAAAP7/+v/9/wEA//8CAAUABQAFAAMA/v8AAP//AgD///3/AAAAAP///v//////AQD9//z/AAACAAIA+/8CAP3//f/6/wQA/v/+//3/+/8AAAQA///8//7/AAD8/wEA/P8DAAEAAgAEAAAA+P/4//7//v8DAP//BQD9//r/BwAMAP3/AAD3//f/AwABAP7/+v8BAP//BQAGAAAA///2//7//f8IAAAAAgD//wEABgD8//v//v8EAPv/+//7/wMAAAACAAEA/P///////v///wUABAAEAP//AwABAP7//P/+/wEAAAADAAEA/v/9//3////+/wAAAgADAP///v8AAPz/AQD//wEAAwACAAEA+f///wAA/v8CAAAA///4////+f/9//7////+/wIA+v/9/wEA/v8GAAQAAwD9//v/AAD+//z//v8FAAAAAAD//wIA/v///wAA+/8AAAQA/v////z/BQD9////+f/9/////v8CAAIAAAD7/wEAAQAHAPn/AQD7//3/BgAEAPv//P/7//r/AgAHAAEAAQD8//z//v8GAAMAAQD8/wEABwAKAP//AwD9/wMABAAGAPz//v/8//v/AAD+//n/+/////3/AwAAAAAA///9//v/+////wMA///7//3/BAAFAP//+v/6/wAAAwAGAP7/AgD5//z////9//f//P8CAP3/AwAEAAMA////////+/////7/AAD6////AAAMAPn/AQD8/wAAAwD+//f/AQADAAAA9//8//3/AgAIAAEA///y/wAA+/8DAP//+//+/wEA/f/8/wAA/v///wMAAAAAAAQAAwACAP7//f/5//j/AwD//////v8DAAEA/f/+/////f/5//3///8EAP//AwAAAAEABAAAAAAA/v8GAAIA/f/5////AAAAAAEA/f8DAP//AgD7////BQAEAPr///////7/AQAFAAUAAwD/////AAAEAP3/BAABAP//BAAAAPv/AwABAAEA/f8BAP//AgD///z/AwABAAMA/P8DAAMA/v8BAAIABAD//wEAAgADAP///v/9//7/AQABAAEA//////////8DAAIA/v/7//3//P/7//z/AAABAP3///8BAP7/AAABAAQAAwAJAAIABAD+/wEAAgD///z///8FAP////8CAAAAAAACAP/////8/wAAAwAEAAAA+v8CAP3/AgABAAMAAgD2//v/+/8DAP7//f8AAAUA+f/8/wEA/f/+/wIAAQAAAAAA///8//3//f8DAAIAAwAEAAIAAQD8//z/+v/7//7///8GAP///v/6/wIAAQADAAEA+v///wMAAwAAAP//AQD+/////P////v//P/+/wEA/f/7////+/8CAPr/AAD5//3/BQACAP3/9//8//z/AwAEAAAAAQD7//3/AQD+//n//v8DAAAA/v/5/wEA/f8CAAQABAALAAQA/f/4////AQAAAP3/AAAAAPv//v/7//7/AAAAAAEAAAADAAEA/v/9/wQAAQD///7//P8AAP///v/7/wIA+v8AAP7/AQAAAAIA///5//v///8FAP3/AQD7//3/CAAHAPv/AgD+//7//P8DAP3//v//////AAAAAP//AQABAP7//f/8//7/+f8AAAUA/f/9////AwADAPv/AQD//wEAAgD7//3//v8DAP7/AQAAAAMABQAGAAAA/f/9//z/+v8CAAAABQAFAAUAAAD6//7///8DAP3//v/9/wAA/P8AAAEAAQD+/wIA///9//3//f8JAAAAAAADAAcACAD///7/AQABAAAABQAFAP//AAABAAQAAgAEAAAABgAAAP7//P////v/AgABAP//AAD7/wEA/f8FAAEA/v/8/wQA+v/7/wEAAQAAAAMAAQABAP7/+//7/wAAAgAGAAAA/P/8/wMA//8HAAYA+f/4/wEA/f8DAAQA/f/8/wMAAAAAAP//AwAAAP7//v/7/wAA/v8HAPz/AQD5//v/AAABAPj/+/8CAP7/AwD+/wAA/v///wIA/f8CAAAA/v/+////BgAEAP//BQADAAEABQAGAAAAAAAAAP7/9v/6//3/BAAFAAQA/f/6////AAADAAAA/////wYA/v8EAAMA/v/6/wQA/f8AAP//+/8DAAQAAgD7//7/BAACAP////8CAPz/+f/7/wIA+P/+/wEA/P/+/wIA//8AAAEACAAFAAAA/v/9//r/AgACAAAAAwAAAP//AAAHAAIA///+/wMAAAAFAP7/AwABAAAAAAAAAPz///8EAP3/AwD6//7/AAABAAEAAAAIAAEA/f/5/wAAAgAFAAIAAwADAP3/AgAAAP///P/9//3//v8CAAIA///6//z////+//3/+v8AAP//AwADAAEA//8AAAIA/v8DAP7/AQD6//v/BAAHAP3//f/6//v/AwAEAPz//f/7/wEAAwAHAP3/AwD9//n/BAD9//n//v8AAPn/+v/+/wMAAQD9/wEA/v8EAAAAAQAAAAAABgD7/////P8AAAAA+v///wQA//8BAAIAAQD//wEAAwD9/////f8BAPz//v/+//7/AgABAPz//P/6/wAA//////7/AgAAAPn////7////AQACAAAA/v/+//z//f/+/wIA/v8EAP7/AAABAAIA/v8DAPv/AAD9//r/CAD+//r//v8BAP////8GAAUAAwD+////+f/8//r///8AAAIABwAFAP3//v/8/wAA//8EAP7//f/8//X//f/4//n/AgAFAAUAAQAGAAIA/v/7//7//f8AAAAAAgAGAP3/BAD2//7//v8FAAAA9P/2/wgA/v8EAAcA/v///wAAAAD8/wIA/v8BAP7/AQD///z/AgABAPr/AQABAP//AAAEAAAABAD//wEA/P/7/wAA/f8HAP///P/7/wMA///+/wEA/P/+/wAAAQACAP//AAD+/wIAAQACAAQA//8CAAAAAAAAAPz/AQD8/wAA//8EAAQA//8DAAMAAAD//wEA///+//3//v8AAP//AQABAAEA/v////7//f/+///////+//z//f/9//v//v8BAP///f/5////AQABAAEA+//8/wQAAgAHAAAA/v/2/wAA/P8DAAEA/P8AAAMA/f/5/////f8BAAAA////////CQABAP7//P////7/AQACAAMAAAD7//3//v8EAP7/AgD8//7//v8FAAAABAADAAIABgACAP7//f////3/AAACAAEA/f////7/+//4//7///8DAAEAAQABAP7////6//3////+//3//f8CAAQABAAEAAIA+f////r//v/6/wIAAAAAAAEA+f8BAP7/AQAAAAMABQABAP3/AAABAAAA+////wEA/P////7//P/8/////v8GAAMAAAD9/wIA///+//z////8//3/+/8AAAIACAADAAQA/P/9//7/+P8EAPz/AgD9/wEABwACAP3/AQAAAPz//P8BAAEA/////wUAAgABAP7//v8AAP////8BAP///f/+/wIAAQD+/wAA//8DAAAABAAFAAAABAD8//3/AwAEAPr/AwD9//z/AgAIAP7////8//3//v/8//3//P8AAP////8AAP////8BAAEA/P/6//7/AAD+/////v8DAP7//v/9/wEAAQADAP7//v/8////+v/9//z/AAABAP7/AwADAAEAAQADAP7////4/wAA/f8CAAIA+/8CAP7/AQD6//7/AgAAAPn/AAD///r/AAABAAAAAAD8//v///8DAP//AAABAAIABQAFAAAAAgD+/wIA/v8EAP//BgACAAEAAgD+//3//f8HAAMA///+//7//v/5//v/AAAGAAQAAQAAAP//AQABAP7/////////AQADAAEAAgACAAEAAgD+//r/+//+//r//P8AAAAAAAABAAUAAAACAP//AQACAP7//P/9//3////+//z//////////v8AAP7////+/////v///wAA+v/4/////f8CAAAA+v8AAAEAAAABAAUAAAABAAIABAACAAAAAQD9/////P8DAAQABAABAAQAAQADAP7/AAD9//3/AgAFAAMA/v8BAAAAAgD8////+////wEA/P///wIAAwAAAAIA/f8BAAEAAwD9/wMAAQAGAAIA+P/7/wQAAwADAAUAAQAEAAQA//8AAAQACAAHAP///v8BAAEAAgACAP7/AgD9//z/AAD8//3//v8EAAEAAgAFAAQAAwD6////AQAHAP3//f8CAP7/BAD+/wEA//8EAP//9f/+/wQAAwAEAAMABQD//wIAAgAEAP///P/6////+f/6//3//f8DAAIAAAD+/wIAAgAFAPz/AQD9//v//v8AAPz/AAAAAAMA//8DAP7/AQD+//3/AwABAP///f8EAAEA/v/+/wMA/f/9/wAABwAEAAEA/v8BAAEA/v8FAP/////6////AwAFAAAAAwAAAP3/BwAAAP//+f/7//z//f/9/wMA//8CAAEA+//8/wAAAQD+/wEAAAABAPv//f8AAP3///8AAP7/AgD7//3/+/8DAPr/AQD9//j/+//8//z/+/8EAAMA/v/+/wMAAAD+/////f8AAP7/AAAAAP3/AwD9//7//f8AAAAAAAADAAQA/f///wIAAQABAAMAAgAAAPr//f/9//z//P/+/wQABwABAP7///////f////+//z/+v/4//z//P8FAAQAAwABAAMAAAABAP3/BAD+//7/AgAFAAQA/v/7////BgAGAP//AQD9//z/AQD//wAA//////3/9v/8//7/AQD///z//f/+//7//P/+/wEA/P/+//v//f//////AAD//wAA//8BAAAA/v8AAAMAAAD///7/AAAAAP///v/+/wEAAAD+//3/AwACAAUAAgAIAAAA/f/6//7/BQAEAP//AQACAPz/BgACAAEA/P///wEAAAACAAIAAgD8/////P/7//n/+v8CAPz//f/6/wEA/v/8/wAAAAAFAP//AAD6/wEAAwAHAPj/AgD5//j/BAABAPb/AgD///n//f8EAAQA//8AAAQAAgACAAMAAwAAAP7//P////r//v/8/wEABgAFAAIAAgABAP7/AAD8/wAA/v8DAAAA/P8BAAUA/v/+/wIA///9//z//P/+//3/AgD//wMAAgAEAAAA+f/3////AgACAPv/+f/4//7//f8FAAUA/f/8/wMAAAD+/wEA/v8GAAAAAQD+//3/BwD///7/AAD9//r///8DAAEA/v/9//z/AAD9/wAA/f8BAAEAAAD//wAA/f/8////BAAEAAEA/f/7//r/AQAAAPv//f/4//3/AgAGAP3/AAD6//r/AgABAP7///8DAAQAAwAEAP//AgD+//z////6////+/8DAAUA/P8CAAMAAQD3////BQAEAP7/BQAEAP3/AgD9//3//v////7//P///wAA/v8AAAIAAgAHAAAABAD///7/AgAAAPj/AwD7//v/AAAEAP///v///wEAAQADAPz/BAD+/wEAAQD9////BAAKAAIA/v/6/wYAAAADAAIA+//6/wUAAgAGAAMAAgACAP7////7//z/+v/8////AAAAAAAAAAD9//3/+/8CAP7//f/9/wEA/v/9/wEABAAGAAEABAD//wAAAAADAAAABQAFAAEAAAABAP//AAD+//3//P8AAAAAAQAAAAAA///8/wEA//8DAAAAAAD7/wIA+f///wIA+v/8/wEA///7//r//P/+//z/AAD9////AQAGAP7/AwAAAP//AQD//wAAAQAFAP///f/7/wMAAAAHAAYA/f/7/wAABAAEAAEA/f///wEA/P//////AQD8/wIA/f8CAAAA/f8BAAAA+v/6//7/+//+////BAAFAAEAAAD8/wAA/P8DAP//AQD+/wEA/f//////+/8BAAAA/v/6//7/BQAIAPz/AAD9//7/BQABAP3//f////z//f///wAAAAD9//z/AwD+//7//P/5//3//f8JAAMAAgD8/wEAAQAAAPz///8HAAIA+//5//3//////wQA///+/wAAAgACAP//BwADAAMA/f8AAP7//P/8/wIA/P/+/wIA//8BAP//AgD+////AwAFAAAAAgD///7/BQADAP//AAABAAAAAgAGAAAA/f/5//7//f/+//z//v///wEAAgAHAAEABAD+//n/AQD9//7//v8AAAIAAAAFAAIAAQD4//3/BQAFAP///P8FAAIA/P8AAAYABwACAAEAAAAAAPr/BQADAAMAAgD///3///8AAAEA/f////v//f8BAP7//v/6/wAAAAAAAP7/+f/8/wIA//8DAAQAAQAAAAYAAQD8//z/+v////3/+f/9/wEAAwADAAQABAACAAAAAQD///7/+v8CAP7//f/3//3//v8DAAEA/P///wQA/v/9/wQABAAKAAEAAAD+//7/BgD+//r//P8BAPz///8AAAAA/P/6////+/8BAPz/AAABAP///v/9//7//v8AAP7/AgD//wIA//8AAAEA/P8AAAAA+v/8//z///8AAP3/+v/8//7//P8AAP3/BgD/////AwAHAAIAAgD5//r///8BAP3/+/8DAAIABwACAAIA/v///wAA+P8BAAAAAwAAAP//BgD8//7//f8EAP//9//5/wcA//8EAAQA/f/7//7//P///wIABQABAAAA/v/9////AAADAAQAAQD///7/AQACAP3//f/6//3/AQAHAP7//f/9//v/BAD/////AQAAAP7//P8DAAMAAAAEAAEAAQD8/////P/+//z//P/8/////P/9/wMAAgAHAAMAAQD8//v//P/6//z//v8GAAIA/v/+/wMA/v8BAAEA/P/9/wQA/f/+//7/BQD+/wIA+v/9//7//v///wAA/v/4//7//v8GAPv/AwD+/wAAAwADAP3/AAADAPz/BQADAP///P/5//3/+f8FAAMAAwAAAAUABQAHAP3/AAAAAAIAAwABAPv//f/7//r/AAD///r/+//7//r/BAABAAAAAAABAP7/+//9/wMAAAD+/wAAAwAEAAIA/P/7//7/AwAFAP7/AQD6//7/AwAFAPr/AAD+//z/AgADAP3//////wEA/v////z//f///wEABAAKAP7/AAD3//3/AgADAPr/AAAAAAAA//////3/AAAGAAIA/f/4//z//f/+//7/+//6//v/+/8CAP///f/3/wIA/v/9//7//f8CAAAA/f/7//v/AQD7//r//v8DAAIA+//8//z////6//7/AwACAAEAAgACAAMABgACAAAA+////wEA/f///wEAAgD//wAA/P////v////7//z/BAAGAP7/AwD+////AgADAP7/AAD+//3///8AAP7/AAADAAIAAQAAAP7/BAABAAIAAAAAAAAAAwADAP//AQD9/wMA+v8CAAIA/////wIABAAAAAQAAwAKAAMAAwD9////BQADAP7//f/9//3/AAACAP//AAD//////P/3//z//f8BAAAA+////wEAAwABAAIAAQAIAAAAAgD+/wAABgD///z/AQALAAMA/P/9/wIAAQADAAMA/f/5/wMAAQAGAP3/+P////3/AAD+/wIAAgD8//3/AAABAP//AgAFAAIA+//7/wAA/P8AAAUABQAIAAMA///9//////8CAAAA/////wIA///+//3/+//4/////P8EAAEA/v/7/wQAAQD///z/+f/+//3/AQD///7///////v//f8AAAEA//8BAAEA/f8DAAIA+f/6//3/AgD//wAA///7/wAA+/8CAAEAAgABAAIAAgD6//v/AAD//wAA/P8FAAUA/P/4//7//P/9////AwAJAAIA/f/4////AQD///v/AAABAPr/AAD+/wEA/v8CAAMA/f8BAAIAAQAAAAEAAAD9//7//P8DAAMAAwAAAAQA/P/+//7/AAADAAEA///3//3/AQAFAP3/AAD9//z/BgAGAP3/AwAAAP7//f8AAP3//v///wAABgAEAAEA///+//7///8BAAAA+v/6/wAA//8AAP//AwAEAP//AQD+/wEA///6//3//f8FAP//BAAAAAAABAACAAAA//8DAP///f///wEAAgAFAAQAAAD+/wIA//8AAAAA//8AAP3/+///////AQD6//3/AAD//////P8EAAEA/f/8/wEABAABAP//AgACAAMAAwABAP3///8BAAAA/f8EAAIACAABAP7////+//n///8CAP//AgD9/wAAAAAFAAUA/f/+/wUA/P/+/////v/8/wAA/P/+//3/+//8/wMAAgADAAAA/P/+/wMA/v8DAAMA///8////AAAFAAAA///+/wEAAQABAAEAAwAFAAIA///3//v///8DAP//AAD7//v/AQADAPv//f8BAAAAAQABAP3//f/9/wIAAQABAP//AAABAAIAAwAFAAEABAADAP//BgACAAIAAAAEAAEA9v/4/wAAAQAEAAUA/v/7/wAAAAAEAAEA//8AAAQA/f////7////3/////f8CAAAA+/8BAAMAAQD7////AgAGAAEA//8AAAAAAAD8//7/+v8BAP//+//6/wEA/v8AAAIAAwAEAAEAAQD9//3/BAABAAAAAQD+//z//v8HAAQA/P/8/wEAAQAEAP3/AgD//wAABAACAPz/AAADAP7/BAD8//7/AgABAAAAAwAIAAIA/P/6////AQACAAAAAAAAAAAABAAIAAEAAgD6//z/AQABAP//AgAAAP3//f/+//v/+v/8////AAACAAAA//8CAAEA/P/+////AgD//wEAAgAEAAAA/P/5//z/BAD+//v/+//+/wIAAgAEAAAAAwD+//v//v/9//3///8DAP//+//9/wEAAQD+/wAA/f8AAP3///8CAAEABgD7////+/8EAAMA+P/7/wMA/f/+/wEA/v8AAAIABgABAP7///////v//f////3/+//5//7//P8AAAAA/v/9/wIAAAABAPz//f/8//7/AAD+/wAA//////////8DAAYABAAEAAEA//8CAAIA/f8AAPv//v/5//3/BgAEAPz/AAD/////BAAFAAEA/f/7//n/+P8AAPz//v/6/wAABAAAAPj//v8AAP//AgABAAAA+v/6//v/+/8AAPz/BAADAAIABAABAP//AAD//wEAAQAEAAQAAwACAPz/AgD7////AAAHAAQA9v/2/wEA/f8EAAQA/P/5/wEA/f/8/wEA+v8DAAAAAwD9//3/CAAFAP3/BAAEAP//+/8AAP//AQACAAMAAgD/////+/8CAP7//P/9/wMAAQAAAAAA/P/9/wQABQAEAP///v/7////+v///////f///wMA//8AAAAAAAD//wAA+//+/wEA//8DAAIAAQD8/wEAAQABAPr//P/9//f////7//////8CAAQA/v8FAAkAAgD8//7/AAADAPz/+f8AAAAAAAD7/wIABAAHAAMAAAD7/wMAAwAIAAUA/v/7/wIA/f8DAAIAAgAAAAUA/f8BAAUAAAAEAAAAAQD7/wEABAADAPz/AAABAPz/AAD9//z/+/8AAAMA/v8CAAAAAgD9//z/+//8//r//f8CAAAAAwD/////+//8//////8EAAEA//8DAAIAAgD2//7/AgAFAPv//f/9//7//P/2/wEAAQAHAP//AgAAAAYABwAJAPv/9P/6//j/AQD9/wEAAgAEAAMA+v8CAP//BgD9/wEAAwABAPr/AgABAP7/+P/8//z/+v8AAAMA/P/6/wMA/f8DAAAA//8AAAMA/v/+/wAAAQD4//v//P8BAAIAAgADAAQA///9//3//f8DAP7/AQADAAMABQD9/wIAAQAFAAAA+/8CAAQAAQD7/wMAAwAEAAEAAAABAP//AwAAAP7/+f/9/wEAAgAFAAMA///8//3/AgACAPj/////////BAADAAEABQD8//z/AAAFAP7//v8AAP//AwD8/////f8AAAAA/P8BAAAA/v/9//////8BAAIAAwABAP///P8AAPz/+//9/wIAAQD///3/+//8//7/AAADAP3//P/3//z/AwAHAP7/AQABAP7/AgD+//3/AAAAAP7//f/8//7/AQAAAAIAAAAAAP//AQD//wAAAAADAAMABAAAAPz/AAAAAAAAAAABAAQAAAABAAAA///7//7/AgABAPz/AgAFAAQAAQAAAAAA//8EAAAA/v/8/wIAAwAHAAgAAQAFAAYAAgABAP3/AQD7//3//P8AAP//AAD+/wQA/v/8//z///8BAPz/+f/4////BQALAAQAAgD7/wMABgAKAPn////7//n/BgAFAPv/BAD+//z/AAAFAAAAAAD9/wMABAAGAAAAAAD+//3///8BAAIA/////wIA/P/8//7/AgADAAEAAQD9////AAAFAAEAAQD//wIA//8BAAQA/P/9/wIAAAADAP7//f/7//3//f8AAAAABAD9/wAAAgD///7/+v///wAA/f///wAABAAAAAEA///+//7/AQAFAAAAAQD+//7/AgAFAAIABQABAAEA/v/+//3/AwAJAAUAAQD+/wMA+/8CAAAA///+/wIAAQD9/wAAAAD9////BAAGAAIAAQAAAAAA+//9/wAAAAD///7//f8DAAAA///9/wMA//8CAAUA//8EAAMA///+//3/BAD5//z//P8BAP//+////wEAAAD7//z//v8BAPz/AwAEAAMAAQACAAMAAAAEAAEA+f/7/wAA//8CAAIAAQD6/wQA/f8GAAMABAADAAMA+//+/////P/+////AgD//wAAAwAEAP7/+v/7//z/BgADAAEA/f/5//v//f8CAAAA//8AAAAAAAAAAP//AQD9/wMAAQAIAAIAAAD///v/AwD8//z/+/8FAAEA/f/8/wMAAgABAAEA/v/9//7/AQABAPz/AgAEAAEA/v/6//3/AAADAP3/+//7/wAABQAKAPz/AAD5//z/AQAEAPn//f/9/wAACAAIAAEAAgD9/wEAAgACAAAAAAAEAAEA/f/4//3/+v8FAAIA+f/5/wMA+v/9/wAAAwAAAAIAAwD7//z/BgAGAAAAAAD7//z/AAD///3//f/9/////P8FAP7/AAABAAIA/f/6//3/AAADAP7/BAD9/wIA/v8EAAQA//8AAAUAAwD+//3/+P/8//j//f/+/wAAAgD8/wMA//8FAAYA/f8DAAAAAAD9//3/AQACAP3/AQD//wQABAACAPz///////3/BAACAAIAAAD7/wAAAAACAP//AAACAP7/AQD///7/+//1//z/AgALAAAAAAD4/wIABQAHAP7/AAD+//r/AgABAPz//v///wAA///+/wAAAAACAP//AAD+/wMA/f/+/wEA/f8GAAIAAgD7/wEABwACAP3/BgAIAP3/BAD6/wAA//8BAAEAAAAIAAYAAAD4/////f8AAPv////+/wEAAgAFAPn/AAD4//v/BgABAPz/AAAFAAMAAgAFAAEAAQD//wAA/P/8//3//v8FAAAA/P/4//3//f/+//3//f/+/wQAAQABAP///f/7////BQAHAAAA+//6/wAAAQAIAAgA/P///wAA/v8AAAEAAAD5//3//P8EAP7/AgD8/wIA/P/6//z//v8BAAAA/v/5//3/AAACAP//AAD9//3/AQADAP7/AAD+//7//v//////AAADAP///f/7//7//v8DAAYA/P/9/wIAAAD///3/BAADAP3//v8AAP//AgD9//3/AQD9//v/+f8BAAMAAAD+//7/BAAEAP///v/5//3/AQD///z//v////3//P8AAP//AgACAAIAAAADAAAAAQACAAUABwACAP7/AAADAAIAAAD8//7/AQD+//7/+//6////AQAEAAMA/v/+////AwACAAIAAQD//wIAAAAEAP3/+//6/wUA//8BAAUAAQACAAYA////////BQD//wAA/v/+//7/+P8AAAAABQD//wQAAQAAAPz///8EAP///f/8//3/AAADAAEA/P/5/wEAAAABAAQA/v8AAAMABAAEAAIA///+//7/AAABAPz//f///wIAAAABAAMABQAAAAMAAgABAAEA/v/9/wIA/v/9//7//P/+/wAAAgD+//r/AAD///r//f/8/wIA//8IAAMABAD+//3/AwACAP3/AQAFAP7//v/5//7/+/8DAAIA+v/+/wEAAwD+////+/8BAAAAAQAAAP7/AAD8/////f8DAP///P///wMA+//+/wAA+v/8/wEABAAGAP///v/9/wQAAAD+//3////9/wAA/f8AAAAA/v8DAAQA/f/7//7/AwAFAP3//v/+////BgD///z/+//+//3//f8EAAIABAD9//v/AwD9//n/+v/+////AAAFAAQA/P/4/wEA//8GAP////8CAAMAAgD+//v///8BAAEA///7//7//v8BAP//AgD//wQAAAAFAAEA/P/8/wIA/f8BAAMA//8AAP3/AQD//wEABAAEAP//AQD9//7/BAAEAPz////+//7/BQAGAP//AgD6/////v8CAPv/AgABAAUABAAHAP//AQD+//n/AQD5//3//P8FAAMA+v/9/wQAAAD5/////f/+//z//P8BAAAAAQADAAUABQAAAP7/+//8//n/AwAFAP///v/6/wAAAAACAAQA+//9////+v/5//v//v/8//7/AgABAAEA/P8BAP///f/8//7/AwD///z//v/+/////f8CAP7//v///wIA///+/wAABAADAP//AgABAP//AAACAP7//f/7/wEA//8AAAAA/P///wQA/v8BAAUABgAEAAIA/v8BAP//AAACAP7/AgD9///////+//7///8BAP//AgD//wAA+v8BAP//+//5/wEA/v////7/+//9/wMAAAABAAEAAQD6/wMA+v8BAAAAAAACAAAA+v/5//3//v8AAP7/AQD+//3/BQAHAP3//f/4//n/AwACAP3//f////3///8CAP3//v/5//////8FAP7/AQAAAAIABQD8//z/+/8FAPz//v/6/wMA/f8BAAIA//8CAAEAAQD//wQABQADAP3/AQAAAP3/+//+/wAAAAADAAIA/v/9//3/AAABAAEAAwADAAAAAAAAAP3////9/wAAAQADAAIA/P/9/////f8BAP//+//4////+v/9//3////9/wEA/P///wQAAAAFAAMAAAD7//v////+//7/AAACAP//AQAAAAIAAAABAAEA/P/+/wEA/P/+//z/BQD//wAA/P///wQAAgAEAAEAAAD6//////8HAPz/BQABAAIACQAAAPv//f/8//v///8CAAAA/v///////f8CAAEAAwD//wEAAwAJAP3/AwD9/wEAAwAFAPz/AAD8//z/AAD+//r/+/////3/AgACAAMAAgD///3//f/9/wEA/v/9////BAAFAAEA+//6////AQACAPz/AQD9//7//v/+//v/AAACAP3/AQD//////f///wEA/f8AAAEAAgD9/wEAAAAKAPr/AAD7////AwD+//r/AgAFAAEA+v/8//7/AAADAP///f/0//7//f8EAAAA/P/+/wEA/v/+/wEA/v/+/wAA/v///wMAAQACAP///v/7//n/AwD//wEAAAADAAAA/f///wAA/v/8/wEAAQAGAP//BAABAAIAAgD+//7//v8EAAEA///7//7//f/9/wAA/v8BAP7/AwD9////AgACAPv///8CAAAAAgAEAAYAAgD+/wEAAQAEAP7/AgD///7/BAAAAPv/AwAEAAIAAQABAP7/AAD+//3/AwABAAMA/v8DAAMAAAADAAIABAABAAEAAQD///3//f/9//3//v/+/wEA/v/+/wEABAAEAAEA/v/7//v/+f/7//3///////////8AAP//AQABAAIAAQAGAAEAAwD9////AwAAAPz/AAAEAAIAAAABAP//AAAAAP7////9////AwAGAAAA+v8AAP3/AQADAAIAAQD1//v/+v8DAAEA//8AAAUA/P/+/wEA/////wMAAwD////////9/////v8FAAQAAwADAAMA///8//z/+f/7////AQAGAAIAAgD8/wMAAgADAAAA+/8AAAMAAwAAAAEAAQD+//7//P8AAP3/+//+/wAA/v/+/wEA/P8AAPn//v/6//7/BQACAP3/+///////AgACAAAAAQD7//v///////v///8BAP///v/8/wAA/v8DAAQAAwAGAAMA+v/4//z/AAD8//3///8AAPv//f/7//7/AAD//wAA/v8EAAIA/////wMAAQD+//v//P8AAAEAAgD//wIA+/8AAP7/AQAAAAEA///6//z///8EAP//AgD9//7/BAADAPr/AwD///7//f8BAP3///8AAAEAAAAAAAAA//8DAP///v/8/wAA/P8BAAQA//8AAAIABAAEAP7/AQD8//7////9//7//v8CAP7/AQD+/wEAAwAEAP//AAD///////8FAAEABQAFAAMAAQD6//z///8DAP7//f/6/wAA+////wIAAwABAAQAAQD//wAA/v8EAP///f/+/wMABQAAAP//BAACAAIABgAFAP//AQACAAMAAwAFAAEABgABAP7/+//+//z/AQABAAIAAwD9/wAA/v8EAAAA///+/wIA+//9/wEAAQD//wMA//8AAP3//f/+/wMAAgAGAAAA/f/8/wIA//8FAAQA+//6/wEA/v8DAAIA/v/+/wMAAQAAAP//AwACAP/////7//////8EAP3////6//3///8CAPr//f8DAP//AwD9/////f///wAA/f8BAAEA/////wIABwAEAP//AwAAAP7/AgAEAP7////+//7/+f/9//3/AgAEAAIA/f/6//////8EAAIAAAAAAAUA/v8CAAIA/f/5/wEA/f8AAAAA/v8EAAMAAQD8////BgADAP////8DAP7//P/9/wIA+/8CAAMA/v/+/wMA/v///wEABwADAP///f/9//z/AwACAAEABAABAAAAAAAEAAEA/f/9/wMAAQAFAP7/AwABAAAAAgABAP3/AAAEAP7/AgD5//3/AQABAAAA/v8DAAAA/f/6/wEAAwAEAP//AAAAAP3/AgACAP///f/7//3//f8AAAEAAAD7//7/AQAAAP3//P8AAP//AQAAAAAA/P///wEA/v8DAAAABAD+//7/AwADAPv/+//6//v/AwADAPz//P/7/wEABAAHAP//AwD8//r/AwAAAPz/AQACAP7//P/+/wEAAAD9/////v///wAAAAACAAIABQD8/wEA/v8AAAAA+//8/wEA/v///////v/+/wAAAgD//wIA/v8BAPv//v/9//3/AQD///3//f/9/wIAAQABAAAAAgD///r//f/6//7/AQABAAAAAAD///z//P///wMAAAADAP7//////wEA/v8DAPv////9//z/CQAAAPz///8BAAAA//8EAAMAAQD9////+v/9//v/AAAAAAIABgAFAP/////9/wAA/v8CAAAA/f/7//j//v/7//r/AAAEAAQAAgADAAAAAQD8//7//P8BAAMAAwAGAP//AwD5//3///8FAAEA9//2/wUA/f8FAAYA/f/8/wEAAAD//wIA/f/9////////////AgACAP7/AQABAP7/AQACAP//AgD//wMAAAD+/wEA/f8EAP7//f/+/wIAAAD8/wAA/v/+////AwACAAEAAwAAAAMAAQACAAMA//8BAP///v////7/AwABAP//AAAAAAAAAQADAAAA/v/8////AQABAP7//v////7/AAD9////+/8AAP3/+//9/wEAAQD+//7//v////z///8CAAAAAAD7/wAAAgABAAEA/f/9/wIAAQAEAAEAAQD7/wAA/v8BAP//+//9/wAA+//7/wEAAAAAAP///v////7/AwD///3//f/+/wAAAgACAAEAAAD8//7/AAACAPz/AAD9/////v8EAP//AwABAAEABQD///7//v8BAP//AAADAAIAAAAAAAAA/P/4////AgAIAAMAAgABAP7//P/8/wAA///9//////8FAAYAAgAAAAEA+v////v//f/5/wQAAQABAAIA/f8AAP///v///wEAAgD///7//////wIA/f8CAAEA/v8AAAAAAQD+//////8DAAEA///+/wIA///9//3/AgD9//3//P8AAAEABAABAAEA+//7//3/+P8BAPr/AQD+//7/AgD9//7/AAABAPz/+v///////P/7/wIA///+//3//v//////AAABAAAA/v///wAA/v/8//////8EAAAAAAABAP//AAD8//7/AgADAP7/BAD+//z/AgADAPz//v/8//7////9//7//v8BAAAA/v8BAAAA/v/+/wAA////////AwD//wEAAAADAAAA///8/wIAAAACAP7///////7//P/6//v//v8BAAEAAgADAAIAAQABAAAAAQD+/wAA/v8BAAEA/f8AAP//AgD9////BQACAPv/AAD+/wAAAQABAP3//v/7//r///8CAP7//v8AAAIAAgAAAP3/AQD+/////v8CAP7/AwABAAAA///9//z//v8HAAUA/f/9/wAA///+//////8CAAIA/v/9//7/AgD9/////v////////8EAAMABAAAAP//AgD9//v//f8AAP3/AAACAP///v///wQAAQACAP//AAD//////v8CAP7/AgABAP7/AgD9/wMAAAABAAEA//8AAP///////wEAAAD9//////8DAAIA/P8BAAEAAQABAAIAAAD9/wEAAwAFAAQABAAAAAEA/f8BAAEAAgD+/wEA//8AAP7///////z/AQD///7///8BAP//BAACAAAA+////////v////7/AAD7/wEA/v8BAAEA//8BAAMA///9////+v/8//3///8CAP//AQABAAAA//8AAAMAAwAHAAIAAAD8//7///8AAPv/AAD///3/AQD9//v//v8EAAEAAQD//wMAAwACAAEA//8EAAEA/v8AAAIAAAD6/wEAAAADAP//+P///wUAAwD//wMABgD//wAAAAAEAP/////7////+v/8//7//f8FAAUAAgAAAAUAAgAGAAAAAgABAP3/AAD8//z//////wIAAwAGAAIAAgAAAAEABAAAAP///f8DAP///v/+/wAA/P/+/wAABQD+/wEA/f8EAAIA/v8CAAIA///4//z//f////v/AAAAAPz/BQD//////P8AAAUAAAAEAAUAAAD8//7//P///wEAAwABAAAABAACAPz//f8AAP7//v/+////AwD+/wAA/f8CAPn/AAD8//r//P/8//3/+v8AAP7/+v/9//7////+/wIAAQD+////AAADAP7/AAD//wEA/v///wAA/f/7////AAAFAAIAAQAAAAMA//8AAAMAAAACAAEA/v8AAAIABgACAP///v////z/AAD6//z//v8AAP///v8BAAIAAQADAAQA/f8AAP3/AQABAP///v/9//3//f////3/AAAAAP///v/7//3/AAD//wAA+//9//7/+f/8//3/AQD+/////v/+//3///8CAP///P/8/wAA/f8AAAIA///7/wAA//8CAP7/+//9/wAAAQAAAAEAAgAAAAAA/v8CAAIAAQAAAAEAAgABAAQA/v8BAAAAAQAAAAAAAQABAAEAAAAEAAIAAgD+/wAA/v////7//f/8//7//f/9/wQAAgAFAP///P/5//7/AgADAP///v/+////AQAFAP3////9////BQADAAIABAACAAAA/v8BAAEAAgACAAAAAAD+/wAA//8CAAIA/v8AAP7///8AAP///f/+//////////3//P/7//z//f////z//f/5/wAA//8CAAIA+////wQAAgABAAAA///6//z/+f/9/wIAAQADAAIAAwAAAP7////7//3//f8EAAEA/v8AAAAAAAD//wUA//8DAP3/AAD+/wEAAQABAPz//P8BAPv/AQD6//3/AAAAAP7//v/////////+////AQD+/wEA/v8AAAAA+v8AAAEA/v8AAAAAAQD9////AQACAAAAAAADAAEAAgD//wEAAgABAAEAAAACAAAA/f/9/wIA/f8AAAEA//8AAAIA//8AAAEA///9//////8BAP7////7/////v////7//P/8/wAAAAD//wIA/P////7/AwACAAAA//8AAP///v8DAP///f/6//7///8CAAEA/P/8/wEA/v/////////+/wAAAgACAAEAAgD//////v8CAAMAAAABAAEAAwADAAEA/v/8/wAAAAAEAAMAAQD//wEAAAD+////AAD//wIAAwAEAAEA/v/+/wEA//8AAAIA///+//7/+/8BAP//AQD+//z//v///////v8CAP//AgAAAAAAAQABAAMAAQADAAIAAAD//wAAAAABAAIAAgADAAEA/v/8//z//f/7//z//f////v/+v/8//7//P/8//3//v/9//7//f/7//v//f8AAAAA//8AAAEAAQACAAEAAQABAP////////3//P8AAAAAAwADAAIABAACAAIAAwACAAEA//8BAP7/AAD9////AQABAAMA/v8AAP7//P/8//3/AAD+//7//f////////8AAP7/AAD9//7/AgAAAP7///8CAAAA//8AAP//AAAAAAAA/v8AAAIAAQAAAP///v/6//3//f//////AQD//wIAAQD///////8AAP7////+/wAA///9//7//P/+/////v///wIA/v/+/wEAAQD8//3//////wAA///////////9////AAABAAEA///+/wAA////////AAABAAIAAAABAP7//P/8//z//f/5//j/+//5//r//P/7//z//P/8//7//v///wEAAgACAAAA///9/wAA/f///wEA/f/9//3//f/9//v//f/6//z////8//7//P/9////AgD//wAAAAAAAAEAAgAAAAIAAAADAPz////8//3//v8BAAAA///+//z/AQD///r/AQAAAAEAAgAKAAUACgAFAAwADgANAAoACQANAAoAAgAFAAcACQALAA0ABwAWABcADAAVABgAGwAFAPn/8v/z/yAA//8AAAwAAwANAOb/2v/J/87/yP/d/7v/BgD6/6n/",
                        expires_at=1729286252,
                        transcript="Yes.",
                    ),
                ),
            )
        ],
        created=1729282652,
        model="gpt-audio-1.5",
        object="chat.completion",
        system_fingerprint="fp_4eafc16e9d",
        usage=usage_object,
        service_tier=None,
    )

    cost = completion_cost(completion, model="gpt-audio-1.5")

    model_info = litellm.get_model_info("gpt-audio-1.5")
    print(f"model_info: {model_info}")
    ## input cost

    input_audio_cost = model_info["input_cost_per_audio_token"] * usage_object.prompt_tokens_details.audio_tokens
    input_text_cost = model_info["input_cost_per_token"] * usage_object.prompt_tokens_details.text_tokens

    total_input_cost = input_audio_cost + input_text_cost

    ## output cost

    output_audio_cost = model_info["output_cost_per_audio_token"] * usage_object.completion_tokens_details.audio_tokens
    output_text_cost = model_info["output_cost_per_token"] * usage_object.completion_tokens_details.text_tokens

    total_output_cost = output_audio_cost + output_text_cost

    assert round(cost, 2) == round(total_input_cost + total_output_cost, 2)


@pytest.mark.parametrize(
    "response_model, custom_llm_provider",
    [
        ("azure_ai/Llama-3.3-70B-Instruct", "azure_ai"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "bedrock"),
    ],
)
def test_completion_cost_model_response_cost(response_model, custom_llm_provider):
    """
    Relevant issue: https://github.com/BerriAI/litellm/issues/6310
    """
    from litellm import ModelResponse

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    litellm.model_cost = litellm.get_model_cost_map(url="")

    litellm.set_verbose = True
    response = {
        "id": "cmpl-55db75e0b05344058b0bd8ee4e00bf84",
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {
                    "content": 'Here\'s one:\n\nWhy did the Linux kernel go to therapy?\n\nBecause it had a lot of "core" issues!\n\nHope that one made you laugh!',
                    "refusal": None,
                    "role": "assistant",
                    "audio": None,
                    "function_call": None,
                    "tool_calls": [],
                },
            }
        ],
        "created": 1729243714,
        "model": response_model,
        "object": "chat.completion",
        "service_tier": None,
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 32,
            "prompt_tokens": 16,
            "total_tokens": 48,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }

    model_response = ModelResponse(**response)
    cost = completion_cost(model_response, custom_llm_provider=custom_llm_provider)

    assert cost > 0


def test_select_model_name_for_cost_calc():
    from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    args = {
        "model": "Mistral-large-nmefg",
        "completion_response": ModelResponse(
            id="127f24aed4984b4c9a4c5e32ad3752f3",
            created=1734406048,
            model="azure_ai/mistral-large-latest",
            object="chat.completion",
            system_fingerprint=None,
            choices=[
                Choices(
                    finish_reason="length",
                    index=0,
                    message=Message(
                        content="I'm an artificial intelligence and do not have an LLM (Master",
                        role="assistant",
                        tool_calls=None,
                        function_call=None,
                    ),
                )
            ],
            usage=Usage(
                completion_tokens=15,
                prompt_tokens=8,
                total_tokens=23,
                completion_tokens_details=None,
                prompt_tokens_details=None,
            ),
            service_tier=None,
        ),
        "base_model": None,
        "custom_pricing": None,
    }

    return_model = select_model_name_for_cost_calc(**args)
    assert return_model == "azure_ai/mistral-large-latest"


def test_cost_calculator_with_base_model():
    resp = litellm.completion(
        model="bedrock/random-model",
        messages=[{"role": "user", "content": "Hello, how are you?"}],
        base_model="bedrock/anthropic.claude-sonnet-5",
        mock_response="Hello, how are you?",
    )
    assert resp.model == "random-model"
    assert resp._hidden_params["response_cost"] > 0


@pytest.mark.parametrize("base_model_arg", ["litellm_param", "model_info"])
def test_cost_calculator_with_base_model_with_router(base_model_arg):
    from litellm import Router

    model_item = {
        "model_name": "random-model",
        "litellm_params": {
            "model": "bedrock/random-model",
        },
    }

    if base_model_arg == "litellm_param":
        model_item["litellm_params"]["base_model"] = "bedrock/anthropic.claude-sonnet-5"
    elif base_model_arg == "model_info":
        model_item["model_info"] = {
            "base_model": "bedrock/anthropic.claude-sonnet-5",
        }

    router = Router(model_list=[model_item])
    resp = router.completion(
        model="random-model",
        messages=[{"role": "user", "content": "Hello, how are you?"}],
        mock_response="Hello, how are you?",
    )
    assert resp.model == "random-model"
    assert resp._hidden_params["response_cost"] > 0


@pytest.mark.parametrize("base_model_arg", ["litellm_param", "model_info"])
def test_cost_calculator_with_base_model_with_router_embedding(base_model_arg):
    from litellm import Router

    litellm.turn_on_debug()

    model_item = {
        "model_name": "random-model",
        "litellm_params": {
            "model": "bedrock/random-model",
        },
    }

    if base_model_arg == "litellm_param":
        model_item["litellm_params"]["base_model"] = "cohere.embed-english-v3"
    elif base_model_arg == "model_info":
        model_item["model_info"] = {
            "base_model": "cohere.embed-english-v3",
        }

    router = Router(model_list=[model_item])
    resp = router.embedding(
        model="random-model",
        input="Hello, how are you?",
        mock_response=[1, 2, 3],
    )
    assert resp.model == "random-model"
    assert resp._hidden_params["response_cost"] > 0


def test_cost_calculator_with_custom_pricing():
    resp = litellm.completion(
        model="bedrock/random-model",
        messages=[{"role": "user", "content": "Hello, how are you?"}],
        mock_response="Hello, how are you?",
        input_cost_per_token=0.0000008,
        output_cost_per_token=0.0000032,
    )
    assert resp.model == "random-model"
    assert resp._hidden_params["response_cost"] > 0


@pytest.fixture
def isolated_pricing_registry(local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "open_ai_chat_completion_models", set(litellm.open_ai_chat_completion_models))
    monkeypatch.setattr(litellm, "models_by_provider", dict(litellm.models_by_provider))


_CUSTOM_PRICING_MODEL: Final = "migration-custom-pricing-chat"
_CUSTOM_PRICING_RATES: Final = MappingProxyType({"input_cost_per_token": 0.0000008, "output_cost_per_token": 0.0000032})
_CUSTOM_PRICING_EXPECTED_COST: Final = 7 * 0.0000008 + 4 * 0.0000032


def _custom_pricing_chunk(choices: list[dict[str, object]], usage: dict[str, int] | None = None) -> str:
    chunk: Final = {
        "id": "chatcmpl-custom-pricing",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": _CUSTOM_PRICING_MODEL,
        "choices": choices,
        **({"usage": usage} if usage is not None else {}),
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _custom_pricing_upstream(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        body: Final = "".join(
            (
                _custom_pricing_chunk(
                    [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "I am ready to help."},
                            "finish_reason": None,
                        }
                    ]
                ),
                _custom_pricing_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                _custom_pricing_chunk([], {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}),
                "data: [DONE]\n\n",
            )
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-custom-pricing",
            "object": "chat.completion",
            "created": 1,
            "model": _CUSTOM_PRICING_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "I am ready to help."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11},
        },
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_pricing_registry")
@respx.mock
async def test_custom_pricing_matches_response_usage(async_mode: bool) -> None:
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    request: Final = {
        "model": f"openai/{_CUSTOM_PRICING_MODEL}",
        "messages": [{"role": "user", "content": "How are you?"}],
        "api_key": "sk-test",
        **_CUSTOM_PRICING_RATES,
    }

    response: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)

    assert len(route.calls) == 1
    assert response._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("async_mode", (False, True))
@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_pricing_registry")
@respx.mock
async def test_router_call_bills_the_deployment_prices_when_its_id_is_its_model_name(
    async_mode: bool, stream: bool
) -> None:
    litellm.register_model(
        {f"openai/{_CUSTOM_PRICING_MODEL}": {**_CATALOG_ROW, "litellm_provider": "openai"}},
        persist_across_reloads=False,
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {
                    "model": f"openai/{_CUSTOM_PRICING_MODEL}",
                    "api_key": "<API_KEY>",
                    **_CUSTOM_PRICING_RATES,
                },
                "model_info": {"id": _CUSTOM_PRICING_MODEL},
            }
        ]
    )
    request: Final = {
        "model": "priced-deployment",
        "messages": [{"role": "user", "content": "How are you?"}],
        "stream": stream,
        **({"stream_options": {"include_usage": True}} if stream else {}),
    }

    response: Final = await router.acompletion(**request) if async_mode else router.completion(**request)
    if stream:
        _ = [chunk async for chunk in response] if async_mode else list(response)

    assert response._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


@pytest.mark.parametrize("rate", (0.0, 0.001))
@pytest.mark.parametrize("cache_field", ("cache_read_input_token_cost", "cache_creation_input_token_cost"))
@pytest.mark.usefixtures("isolated_pricing_registry")
@respx.mock
def test_router_cache_only_pricing_preserves_uncached_token_charges(rate: float, cache_field: str) -> None:
    litellm.register_model(
        {_CUSTOM_PRICING_MODEL: {**_CUSTOM_PRICING_RATES, "litellm_provider": "openai", "mode": "chat"}},
        persist_across_reloads=False,
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cache-priced-deployment",
                "litellm_params": {
                    "model": f"openai/{_CUSTOM_PRICING_MODEL}",
                    "api_key": "sk-test",
                    cache_field: rate,
                },
                "model_info": {"id": "cache-only-deployment"},
            }
        ]
    )

    response: Final = router.completion(
        model="cache-priced-deployment", messages=[{"role": "user", "content": "How are you?"}]
    )

    assert response._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


@pytest.mark.usefixtures("isolated_pricing_registry")
@respx.mock
def test_streamed_custom_pricing_cost_matches_non_streamed_cost() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    request: Final = {
        "model": f"openai/{_CUSTOM_PRICING_MODEL}",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "sk-test",
        **_CUSTOM_PRICING_RATES,
    }

    non_streamed: Final = litellm.completion(**request)
    rebuilt: Final = litellm.stream_chunk_builder(
        list(litellm.completion(**request, stream=True, stream_options={"include_usage": True})),
        messages=request["messages"],
    )
    streamed_cost: Final = completion_cost(rebuilt, custom_cost_per_token=_CUSTOM_PRICING_RATES)

    assert rebuilt.choices[0].message.content == non_streamed.choices[0].message.content == "I am ready to help."
    assert non_streamed._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)
    assert streamed_cost == pytest.approx(non_streamed._hidden_params["response_cost"])


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_stream_wrapper_response_cost_updated_after_exhaustion(async_mode: bool) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    request: Final = {
        "model": f"openai/{_CUSTOM_PRICING_MODEL}",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "sk-test",
        "stream": True,
        "stream_options": {"include_usage": True},
        **_CUSTOM_PRICING_RATES,
    }

    stream: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)
    assert stream._hidden_params["response_cost"] == 0.0

    chunks: Final = [chunk async for chunk in stream] if async_mode else list(stream)

    assert stream._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)
    assert chunks[-1]._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_stream_wrapper_prices_the_recovered_usage_when_the_stream_build_fails(async_mode: bool) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    request: Final = {
        "model": f"openai/{_CUSTOM_PRICING_MODEL}",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "sk-test",
        "stream": True,
        "stream_options": {"include_usage": True},
        **_CUSTOM_PRICING_RATES,
    }

    with patch.object(litellm, "stream_chunk_builder", side_effect=Exception("assembly failed")):
        stream: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)
        _ = [chunk async for chunk in stream] if async_mode else list(stream)

    assert stream._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.asyncio
@respx.mock
async def test_stream_wrapper_unpriced_model_leaves_response_cost_none() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    request: Final = {
        "model": "openai/totally-unpriced-model-xyz",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "sk-test",
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    stream: Final = await litellm.acompletion(**request)
    async for _ in stream:
        pass

    assert stream._hidden_params.get("response_cost") is None


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.asyncio
@respx.mock
async def test_stream_wrapper_keeps_the_proxy_cost_headers_at_stream_start() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    stream: Final = await litellm.acompletion(
        model=f"openai/{_CUSTOM_PRICING_MODEL}",
        messages=[{"role": "user", "content": "Hi"}],
        api_key="sk-test",
        stream=True,
        stream_options={"include_usage": True},
        **_CUSTOM_PRICING_RATES,
    )

    headers: Final = cost_headers(
        stream_response_cost_header_value(False, stream._hidden_params, stream.logging_obj), stream.logging_obj
    )

    assert all(
        headers[name] is not None
        for name in (
            "x-litellm-response-cost-input",
            "x-litellm-response-cost-output",
            "x-litellm-response-cost-original",
            "x-litellm-response-cost-tool-usage",
        )
    )


def _primary_overloaded(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "overloaded", "type": "server_error", "code": "500"}})


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.parametrize("primary_fails", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_router_stream_takes_the_serving_streams_final_cost(async_mode: bool, primary_fails: bool) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    respx.post("https://primary.example/v1/chat/completions").mock(side_effect=_primary_overloaded)
    priced: Final = {"model": f"openai/{_CUSTOM_PRICING_MODEL}", "api_key": "sk-test", **_CUSTOM_PRICING_RATES}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": (
                    {"model": "openai/primary-fails", "api_key": "sk-test", "api_base": "https://primary.example/v1"}
                    if primary_fails
                    else priced
                ),
            },
            {"model_name": "fallback", "litellm_params": priced},
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    request: Final = {
        "model": "primary",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    stream: Final = await router.acompletion(**request) if async_mode else router.completion(**request)
    assert stream._hidden_params["response_cost"] == 0.0
    _ = [chunk async for chunk in stream] if async_mode else list(stream)

    assert stream._hidden_params["additional_headers"]["x-litellm-attempted-fallbacks"] == int(primary_fails)
    assert stream._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


_ROLE_ONLY_CHUNK: Final = _custom_pricing_chunk(
    [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
).encode()


class _StreamThatDiesBeforeAnyContent(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield _ROLE_ONLY_CHUNK
        raise httpx.RemoteProtocolError("peer closed connection mid-stream")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _ROLE_ONLY_CHUNK
        raise httpx.RemoteProtocolError("peer closed connection mid-stream")


def _primary_dies_mid_stream(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_StreamThatDiesBeforeAnyContent())


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_router_stream_that_falls_back_mid_stream_bills_the_fallbacks_final_cost(
    async_mode: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    callback: Final = ResponseCostCapture()
    monkeypatch.setattr(litellm, "_async_success_callback" if async_mode else "success_callback", [callback])
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    respx.post("https://primary.example/v1/chat/completions").mock(side_effect=_primary_dies_mid_stream)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/primary-dies",
                    "api_key": "sk-test",
                    "api_base": "https://primary.example/v1",
                },
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": f"openai/{_CUSTOM_PRICING_MODEL}",
                    "api_key": "sk-test",
                    **_CUSTOM_PRICING_RATES,
                },
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    request: Final = {
        "model": "primary",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    stream: Final = await router.acompletion(**request) if async_mode else router.completion(**request)
    chunks: Final = [chunk async for chunk in stream] if async_mode else list(stream)

    await GLOBAL_LOGGING_WORKER.flush()

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "I am ready to help."
    assert await asyncio.to_thread(callback.success_event.wait, 10.0)
    assert callback.success_cost == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)
    assert stream._hidden_params["response_cost"] == pytest.approx(_CUSTOM_PRICING_EXPECTED_COST)


def _primary_breaks_after_content(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        text=_custom_pricing_chunk(
            [{"index": 0, "delta": {"role": "assistant", "content": "I am"}, "finish_reason": None}]
        )
        + f"data: {json.dumps({'error': {'message': 'overloaded', 'type': 'server_error', 'code': '500'}})}\n\n",
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.asyncio
@respx.mock
async def test_router_stream_continued_on_its_fallback_reports_the_cost_it_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback: Final = ResponseCostCapture()
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    respx.post("https://primary.example/v1/chat/completions").mock(side_effect=_primary_breaks_after_content)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/primary-breaks",
                    "api_key": "sk-test",
                    "api_base": "https://primary.example/v1",
                    **_CUSTOM_PRICING_RATES,
                },
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": f"openai/{_CUSTOM_PRICING_MODEL}",
                    "api_key": "sk-test",
                    **_CUSTOM_PRICING_RATES,
                },
                "model_info": {"supports_assistant_prefill": True},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
        enable_mid_stream_fallback_continuation=True,
    )

    stream: Final = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    _ = [chunk async for chunk in stream]
    await GLOBAL_LOGGING_WORKER.flush()

    assert await asyncio.to_thread(callback.success_event.wait, 10.0)
    assert callback.success_cost is not None
    assert callback.success_cost > _CUSTOM_PRICING_EXPECTED_COST
    assert stream._hidden_params["response_cost"] == pytest.approx(callback.success_cost)


def _middle_breaks_after_more_content(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        text=_custom_pricing_chunk(
            [{"index": 0, "delta": {"role": "assistant", "content": " ready"}, "finish_reason": None}]
        )
        + f"data: {json.dumps({'error': {'message': 'overloaded', 'type': 'server_error', 'code': '500'}})}\n\n",
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.asyncio
@respx.mock
async def test_router_stream_continued_twice_reports_each_cut_leg_once(monkeypatch: pytest.MonkeyPatch) -> None:
    callback: Final = ResponseCostCapture()
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_custom_pricing_upstream)
    respx.post("https://primary.example/v1/chat/completions").mock(side_effect=_primary_breaks_after_content)
    middle_route: Final = respx.post("https://middle.example/v1/chat/completions").mock(
        side_effect=_middle_breaks_after_more_content
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/primary-breaks",
                    "api_key": "sk-test",
                    "api_base": "https://primary.example/v1",
                    **_CUSTOM_PRICING_RATES,
                },
            },
            {
                "model_name": "middle",
                "litellm_params": {
                    "model": "openai/middle-breaks",
                    "api_key": "sk-test",
                    "api_base": "https://middle.example/v1",
                    **_CUSTOM_PRICING_RATES,
                },
                "model_info": {"supports_assistant_prefill": True},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": f"openai/{_CUSTOM_PRICING_MODEL}",
                    "api_key": "sk-test",
                    **_CUSTOM_PRICING_RATES,
                },
                "model_info": {"supports_assistant_prefill": True},
            },
        ],
        fallbacks=[{"primary": ["middle", "fallback"]}],
        num_retries=0,
        enable_mid_stream_fallback_continuation=True,
    )

    stream: Final = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    _ = [chunk async for chunk in stream]
    await GLOBAL_LOGGING_WORKER.flush()

    assert middle_route.called
    assert await asyncio.to_thread(callback.success_event.wait, 10.0)
    assert callback.success_cost is not None
    assert stream._hidden_params["response_cost"] == pytest.approx(callback.success_cost)


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@respx.mock
async def test_provider_billed_stream_wrapper_takes_the_reported_cost(async_mode: bool) -> None:
    reported_ticks: Final = 1_234_000
    respx.post("https://api.x.ai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text="".join(
                (
                    _custom_pricing_chunk(
                        [{"index": 0, "delta": {"role": "assistant", "content": "Hi."}, "finish_reason": None}]
                    ),
                    _custom_pricing_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                    _custom_pricing_chunk(
                        [],
                        {
                            "prompt_tokens": 7,
                            "completion_tokens": 4,
                            "total_tokens": 11,
                            "cost_in_usd_ticks": reported_ticks,
                        },
                    ),
                    "data: [DONE]\n\n",
                )
            ),
            headers={"content-type": "text/event-stream"},
        )
    )
    request: Final = {
        "model": "xai/grok-4.3",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "xai-test",
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    stream: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)
    _ = [chunk async for chunk in stream] if async_mode else list(stream)

    assert stream._hidden_params["response_cost"] == pytest.approx(reported_ticks / USD_TICKS_PER_DOLLAR)


@pytest.mark.usefixtures("isolated_pricing_registry")
@pytest.mark.asyncio
@respx.mock
async def test_cached_stream_wrapper_stays_free(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: Final = litellm.Cache(type="local")
    monkeypatch.setattr(litellm, "cache", cache)
    upstream: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=_custom_pricing_upstream
    )
    request: Final = {
        "model": f"openai/{_CUSTOM_PRICING_MODEL}",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "sk-test",
        "stream": True,
        "stream_options": {"include_usage": True},
        "caching": True,
        **_CUSTOM_PRICING_RATES,
    }
    first: Final = await litellm.acompletion(**request)
    async for _ in first:
        pass
    await GLOBAL_LOGGING_WORKER.flush()
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    assert cache.cache.cache_dict

    cached: Final = await litellm.acompletion(**request)
    assert cached._hidden_params["response_cost"] == 0.0
    async for _ in cached:
        pass

    assert upstream.call_count == 1
    assert cached._hidden_params["response_cost"] == 0.0


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_pre_priced_stream_wrapper_keeps_its_cost(async_mode: bool) -> None:
    started: Final = datetime.datetime(2026, 1, 1, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        call_type="acompletion" if async_mode else "completion",
        start_time=started,
        litellm_call_id="pre-priced-stream",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini", litellm_params={}, optional_params={}, custom_llm_provider="openai"
    )
    every_round_cost: Final = 0.0123
    stream: Final = litellm.CustomStreamWrapper(
        completion_stream=MockResponseIterator(
            model_response=ModelResponse(
                model="gpt-4o-mini",
                choices=[Choices(index=0, message=Message(role="assistant", content="done"), finish_reason="stop")],
                usage=Usage(prompt_tokens=7, completion_tokens=4, total_tokens=11),
            )
        ),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        response_cost=every_round_cost,
    )

    update_response_metadata(
        result=stream,
        logging_obj=logging_obj,
        model="gpt-4o-mini",
        kwargs={},
        start_time=started,
        end_time=started + datetime.timedelta(seconds=1),
    )
    assert stream._hidden_params["response_cost"] == every_round_cost

    _ = [chunk async for chunk in stream] if async_mode else list(stream)

    assert stream._hidden_params["response_cost"] == every_round_cost


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("fireworks_ai/accounts/fireworks/models/custom-migration-model", "fireworks_ai"),
        ("vertex_ai/meta/llama-custom-migration-model", "vertex_ai"),
        ("azure/custom-migration-model", "azure"),
        ("mistral/mistral-large-latest", "mistral"),
    ],
)
def test_custom_cost_uses_test_owned_rates_across_providers(model: str, provider: str):
    response: Final = litellm.ModelResponse(
        model=model,
        choices=[],
        usage=litellm.Usage(prompt_tokens=9, completion_tokens=4, total_tokens=13),
    )
    rates: Final = MappingProxyType({"input_cost_per_token": 0.002, "output_cost_per_token": 0.004})

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider=provider,
        custom_cost_per_token=rates,
    )

    assert cost == pytest.approx(0.034)


@respx.mock
def test_fireworks_completion_cost_uses_registered_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "fireworks_ai/accounts/fireworks/models/migration-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
    )
    respx.post("https://api.fireworks.ai/inference/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-fireworks",
                "object": "chat.completion",
                "created": 1,
                "model": "accounts/fireworks/models/migration-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Going great"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
            },
        )
    )

    response: Final = litellm.completion(
        model=model, messages=[{"role": "user", "content": "Hey, how's it going?"}], api_key="fw-test"
    )

    assert completion_cost(completion_response=response) == pytest.approx(0.018)


def test_azure_embedding_cost_uses_registered_base_model_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/migration-embedding-model",
        {
            "input_cost_per_token": 0.002,
            "output_cost_per_token": 0.0,
            "litellm_provider": "azure",
            "mode": "embedding",
        },
    )

    cost: Final = response_cost_calculator(
        response_object=EmbeddingResponse(
            model="text-embedding-3-small",
            data=[{"embedding": [1, 2, 3]}],
            usage=Usage(prompt_tokens=10, completion_tokens=10),
        ),
        model="text-embedding-3-small",
        custom_llm_provider=None,
        base_model="azure/migration-embedding-model",
        call_type="aembedding",
        optional_params={},
        custom_pricing=False,
        prompt="Hello, world!",
    )

    assert cost == pytest.approx(0.02)


def test_azure_common_deployment_uses_registered_base_model_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/migration-pricing-model",
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "azure",
            "mode": "chat",
        },
    )
    response: Final = ModelResponse(
        id="chatcmpl-migration",
        choices=[Choices(finish_reason="stop", index=0, message=Message(content="done", role="assistant"))],
        created=1,
        model="migration-deployment",
        object="chat.completion",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    cost: Final = response_cost_calculator(
        response_object=response,
        model="migration-deployment",
        custom_llm_provider="azure",
        call_type="acompletion",
        optional_params={},
        base_model="azure/migration-pricing-model",
    )

    assert cost == pytest.approx(0.02)


def test_azure_tts_cost_uses_test_owned_character_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "migration-tts-model"
    monkeypatch.setitem(
        litellm.model_cost,
        f"azure/{model}",
        {
            "input_cost_per_character": 0.01,
            "output_cost_per_character": 0.0,
            "litellm_provider": "azure",
            "mode": "audio_speech",
        },
    )

    cost: Final = response_cost_calculator(
        response_object=TranscriptionResponse(text=""),
        model=model,
        custom_llm_provider="azure",
        call_type="aspeech",
        optional_params={},
        prompt="hello",
    )

    assert cost == pytest.approx(0.05)


def test_speech_cost_with_custom_pricing_bills_the_reported_usage() -> None:
    usage: Final = Usage(
        prompt_tokens=10,
        completion_tokens=1000,
        total_tokens=1010,
        completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=1000),
    )
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(200, content=b"RIFF....WAVE", headers={"content-type": "audio/wav"})
    )
    response.usage = usage
    rates: Final = MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-5})

    cost: Final = completion_cost(
        completion_response=response,
        model="vertex_ai/gemini-3.1-flash-tts-preview",
        call_type="speech",
        prompt="Say hello",
        custom_cost_per_token=dict(rates),
    )

    assert cost == pytest.approx(
        usage.prompt_tokens * rates["input_cost_per_token"] + usage.completion_tokens * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("override_location", ("litellm_params", "model_info"))
@pytest.mark.parametrize("call_type", ("speech", "aspeech"))
@pytest.mark.parametrize("deployment_rate", (7e-6, 0.0))
@pytest.mark.usefixtures("isolated_pricing_registry")
def test_speech_cost_bills_the_deployment_per_character_rate(
    deployment_rate: float, call_type: str, override_location: str
) -> None:
    list_rate: Final = 3e-6
    deployment_id: Final = "speech-fixture-deployment"
    override: Final[dict[str, float]] = {"input_cost_per_character": deployment_rate}
    no_override: Final[dict[str, float]] = {}
    litellm.register_model(
        {
            "openai/speech-fixture": {
                "litellm_provider": "openai",
                "mode": "audio_speech",
                "input_cost_per_character": list_rate,
            }
        },
        persist_across_reloads=False,
    )
    litellm.Router(
        model_list=[
            {
                "model_name": "speech-alias",
                "litellm_params": {
                    "model": "openai/speech-fixture",
                    "api_key": "sk-test",
                    **(override if override_location == "litellm_params" else no_override),
                },
                "model_info": {
                    "id": deployment_id,
                    **(override if override_location == "model_info" else no_override),
                },
            }
        ]
    )

    cost: Final = completion_cost(
        completion_response=None,
        model="openai/speech-fixture",
        custom_llm_provider="openai",
        call_type=call_type,
        prompt="a" * 1000,
        custom_pricing=True,
        router_model_id=deployment_id,
    )

    assert cost == pytest.approx(1000 * deployment_rate)


def test_moderation_cost_uses_test_owned_token_rate() -> None:
    prompt: Final = "moderation input"
    rates: Final = MappingProxyType({"input_cost_per_token": 0.001, "output_cost_per_token": 0.0})

    cost: Final = completion_cost(
        completion_response=None,
        model="omni-moderation-latest",
        custom_llm_provider="openai",
        call_type="moderation",
        prompt=prompt,
        custom_cost_per_token=rates,
    )
    expected_cost: Final = litellm.token_counter(model="omni-moderation-latest", text=prompt) * 0.001

    assert cost == pytest.approx(expected_cost)


def test_vertex_predictive_cost_uses_test_owned_token_rate() -> None:
    model: Final = "vertex_ai/migration-llama"
    messages: Final = [{"role": "user", "content": "price control"}]
    rates: Final = MappingProxyType({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002})

    cost: Final = completion_cost(
        model=model,
        messages=messages,
        custom_llm_provider="vertex_ai",
        custom_cost_per_token=rates,
    )
    expected_cost: Final = litellm.token_counter(model=model, messages=messages) * 0.001

    assert cost == pytest.approx(expected_cost)


def _silent_wav_base64(seconds: int) -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(bytes(seconds * 16000 * 2))
    return base64.b64encode(buffer.getvalue()).decode()


def test_predictive_cost_prices_input_audio_at_the_audio_token_rate(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "openai/cc-spoken-question-chat"
    audio_rate: Final = 1e-4
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "input_cost_per_audio_token": audio_rate,
        },
    )
    question: Final = {"type": "text", "text": "What does the audio say?"}
    clip: Final = {"type": "input_audio", "input_audio": {"data": _silent_wav_base64(2), "format": "wav"}}
    spoken: Final = [{"role": "user", "content": [question, clip]}]
    text_only: Final = [{"role": "user", "content": [question]}]

    audio_cost: Final = completion_cost(model=model, messages=spoken) - completion_cost(model=model, messages=text_only)

    assert audio_cost == pytest.approx(
        (litellm.token_counter(model=model, messages=spoken) - litellm.token_counter(model=model, messages=text_only))
        * audio_rate
    )


def _spoken_alone(clip: Mapping[str, object]) -> Mapping[str, object]:
    return clip


def _spoken_in_tool_result(clip: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "tool_result", "tool_use_id": "toolu_01", "content": [clip]}


@pytest.mark.parametrize(
    ("model", "provider", "place"),
    [
        ("openrouter/google/gemini-cc-spoken-question", "openrouter", _spoken_alone),
        ("gemini/gemini-cc-spoken-question", "gemini", _spoken_in_tool_result),
    ],
)
def test_predictive_cost_prices_all_gemini_input_audio_at_the_audio_token_rate(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    provider: str,
    place: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> None:
    audio_rate: Final = 1e-4
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": provider,
            "mode": "chat",
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "input_cost_per_audio_token": audio_rate,
        },
    )
    question: Final = {"type": "text", "text": "What does the audio say?"}
    clip: Final = {"type": "input_audio", "input_audio": {"data": _silent_wav_base64(2), "format": "wav"}}
    spoken: Final = [{"role": "user", "content": [question, place(clip)]}]
    text_only: Final = [{"role": "user", "content": [question]}]

    audio_cost: Final = completion_cost(model=model, messages=spoken) - completion_cost(model=model, messages=text_only)

    assert audio_cost == pytest.approx(
        (litellm.token_counter(model=model, messages=spoken) - litellm.token_counter(model=model, messages=text_only))
        * audio_rate
    )


class _SpokenTurn(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: str
    content: list[dict[str, object]]


def _as_pydantic_turns(messages: Sequence[Mapping[str, object]]) -> list[BaseModel]:
    return [_SpokenTurn.model_validate(message) for message in messages]


@pytest.mark.parametrize("reshape", [tuple, _as_pydantic_turns], ids=["tuple", "pydantic"])
def test_predictive_cost_prices_input_audio_the_same_for_tuple_or_pydantic_messages(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    reshape: Callable[[Sequence[Mapping[str, object]]], Sequence[object]],
) -> None:
    model: Final = "gemini/gemini-cc-spoken-question"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "gemini",
            "mode": "chat",
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "input_cost_per_audio_token": 1e-4,
        },
    )
    clip: Final = {"type": "input_audio", "input_audio": {"data": _silent_wav_base64(2), "format": "wav"}}
    spoken: Final = [{"role": "user", "content": [{"type": "text", "text": "What does the audio say?"}, clip]}]

    assert completion_cost(model=model, messages=reshape(spoken)) == pytest.approx(
        completion_cost(model=model, messages=spoken)
    )


def test_predictive_cost_leaves_input_audio_uncounted_when_the_token_counter_is_disabled(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "openai/cc-spoken-question-chat"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "input_cost_per_audio_token": 1e-4,
        },
    )
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    question: Final = {"type": "text", "text": "What does the audio say?"}
    clip: Final = {"type": "input_audio", "input_audio": {"data": _silent_wav_base64(2), "format": "wav"}}

    spoken_cost: Final = completion_cost(model=model, messages=[{"role": "user", "content": [question, clip]}])

    assert spoken_cost == completion_cost(model=model, messages=[{"role": "user", "content": [question]}])


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_pricing_registry")
@respx.mock
async def test_custom_pricing_cost_reaches_success_callback(async_mode: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "migration-callback-pricing-model"
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": 0.0001,
                "output_cost_per_token": 0.0002,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        },
        persist_across_reloads=False,
    )
    callback: Final = ResponseCostCapture()
    if async_mode:
        monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    else:
        monkeypatch.setattr(litellm, "success_callback", [callback])
    response_data: Final = {
        "id": "chatcmpl-priced",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "response"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
    }
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=response_data)
    )
    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "price control"}],
        "api_key": "test-openai-key",
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
    }
    response: Final = await litellm.acompletion(**request) if async_mode else litellm.completion(**request)
    await GLOBAL_LOGGING_WORKER.flush()

    assert await asyncio.to_thread(callback.success_event.wait, 10.0)
    assert len(route.calls) == 1
    assert response.choices[0].message.content == "response"
    assert callback.success_cost == pytest.approx(0.018)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_failure_completion_cost_reaches_failure_callback(
    async_mode: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    callback: Final = ResponseCostCapture()
    monkeypatch.setattr(litellm, "success_callback", [callback])
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    monkeypatch.setattr(litellm, "failure_callback", [callback])
    monkeypatch.setattr(litellm, "_async_failure_callback", [callback])
    failure: Final = litellm.InternalServerError(
        message="scripted failure",
        llm_provider="openai",
        model="gpt-6-sol",
    )

    if async_mode:
        with pytest.raises(litellm.InternalServerError):
            await litellm.acompletion(
                model="gpt-6-sol",
                messages=[{"role": "user", "content": "fail"}],
                mock_response=failure,
            )
    else:
        with pytest.raises(litellm.InternalServerError):
            litellm.completion(
                model="gpt-6-sol",
                messages=[{"role": "user", "content": "fail"}],
                mock_response=failure,
            )

    assert callback.failure_cost == 0.0


@pytest.fixture
def model_item():
    return {
        "model_name": "random-model",
        "litellm_params": {
            "model": "openai/my-fake-model",
            "api_key": "my-fake-key",
            "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
        },
        "model_info": {},
    }


@pytest.mark.parametrize(
    "custom_pricing",
    [
        "litellm_params",
        "model_info",
    ],
)
@pytest.mark.asyncio
async def test_cost_calculator_with_custom_pricing_router(model_item, custom_pricing):
    from litellm import Router

    if custom_pricing == "litellm_params":
        model_item["litellm_params"]["input_cost_per_token"] = 0.0000008
        model_item["litellm_params"]["output_cost_per_token"] = 0.0000032
    elif custom_pricing == "model_info":
        model_item["model_info"]["input_cost_per_token"] = 0.0000008
        model_item["model_info"]["output_cost_per_token"] = 0.0000032

    router = Router(model_list=[model_item])
    resp = await router.acompletion(
        model="random-model",
        messages=[{"role": "user", "content": "Hello, how are you?"}],
        mock_response="Hello, how are you?",
    )
    # assert resp.model == "random-model"
    assert resp._hidden_params["response_cost"] > 0


def test_json_valid_model_cost_map():
    import json

    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

    model_cost = litellm.get_model_cost_map(url="")

    try:
        # Attempt to serialize and deserialize the JSON
        json_str = json.dumps(model_cost)
        json.loads(json_str)
    except json.JSONDecodeError as e:
        pytest.fail(f"Invalid JSON format: {str(e)}")


def test_batch_cost_calculator():

    args = {
        "completion_response": {
            "choices": [
                {
                    "content_filter_results": {
                        "hate": {"filtered": False, "severity": "safe"},
                        "protected_material_code": {
                            "filtered": False,
                            "detected": False,
                        },
                        "protected_material_text": {
                            "filtered": False,
                            "detected": False,
                        },
                        "self_harm": {"filtered": False, "severity": "safe"},
                        "sexual": {"filtered": False, "severity": "safe"},
                        "violence": {"filtered": False, "severity": "safe"},
                    },
                    "finish_reason": "stop",
                    "index": 0,
                    "logprobs": None,
                    "message": {
                        "content": 'As of my last update in October 2023, there are eight recognized planets in the solar system. They are:\n\n1. **Mercury** - The closest planet to the Sun, known for its extreme temperature fluctuations.\n2. **Venus** - Similar in size to Earth but with a thick atmosphere rich in carbon dioxide, leading to a greenhouse effect that makes it the hottest planet.\n3. **Earth** - The only planet known to support life, with a diverse environment and liquid water.\n4. **Mars** - Known as the Red Planet, it has the largest volcano and canyon in the solar system and features signs of past water.\n5. **Jupiter** - The largest planet in the solar system, known for its Great Red Spot and numerous moons.\n6. **Saturn** - Famous for its stunning rings, it is a gas giant also known for its extensive moon system.\n7. **Uranus** - An ice giant with a unique tilt, it rotates on its side and has a blue color due to methane in its atmosphere.\n8. **Neptune** - Another ice giant, known for its deep blue color and strong winds, it is the farthest planet from the Sun.\n\nPluto was previously classified as the ninth planet but was reclassified as a "dwarf planet" in 2006 by the International Astronomical Union.',
                        "refusal": None,
                        "role": "assistant",
                    },
                }
            ],
            "created": 1741135408,
            "id": "chatcmpl-B7X96teepFM4ILP7cm4Ga62eRuV8p",
            "model": "gpt-4o-mini-2024-07-18",
            "object": "chat.completion",
            "prompt_filter_results": [
                {
                    "prompt_index": 0,
                    "content_filter_results": {
                        "hate": {"filtered": False, "severity": "safe"},
                        "jailbreak": {"filtered": False, "detected": False},
                        "self_harm": {"filtered": False, "severity": "safe"},
                        "sexual": {"filtered": False, "severity": "safe"},
                        "violence": {"filtered": False, "severity": "safe"},
                    },
                }
            ],
            "system_fingerprint": "fp_b705f0c291",
            "usage": {
                "completion_tokens": 278,
                "completion_tokens_details": {
                    "accepted_prediction_tokens": 0,
                    "audio_tokens": 0,
                    "reasoning_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
                "prompt_tokens": 20,
                "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
                "total_tokens": 298,
            },
        },
        "model": None,
    }

    cost = completion_cost(**args)
    assert cost > 0


def _live_session_results(*events: dict[str, object]) -> OpenAIRealtimeStreamList:
    return cast(OpenAIRealtimeStreamList, list(events))


def _live_logging_object(
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    metered_usage: RealtimeMeteredUsage | None = None,
) -> Logging:
    model_call_details: dict[str, object] = {"start_time": start_time, "end_time": end_time}
    if metered_usage is not None:
        model_call_details[REALTIME_METERED_USAGE_KEY] = metered_usage
    return cast(Logging, SimpleNamespace(model_call_details=model_call_details))


_SCRIBE_CLIP_SECONDS: Final = (60.0, 30.0)
_SCRIBE_KEYTERMS_ADDON: Final = "elevenlabs/scribe_v2_realtime/keyterms"


def _scribe_session_cost(addon_models: tuple[str, ...]) -> float:
    return handle_realtime_stream_cost_calculation(
        results=_live_session_results(
            {
                "type": "session.created",
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"transcription": {"model": "scribe_v2_realtime"}}},
                },
            },
            *(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "usage": {"type": "duration", "seconds": seconds},
                }
                for seconds in _SCRIBE_CLIP_SECONDS
            ),
        ),
        combined_usage_object=Usage(),
        custom_llm_provider="elevenlabs",
        litellm_model_name="scribe_v2_realtime",
        litellm_logging_obj=cast(
            Logging, SimpleNamespace(model_call_details={REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY: addon_models})
        ),
    )


def test_realtime_transcription_addons_bill_their_rate_on_every_transcribed_second(_local_model_cost_map: None) -> None:
    addon_rate: Final = litellm.get_model_info(_SCRIBE_KEYTERMS_ADDON)["input_cost_per_second"] or 0.0
    base_cost: Final = _scribe_session_cost(())

    assert addon_rate > 0
    assert base_cost > 0
    assert _scribe_session_cost((_SCRIBE_KEYTERMS_ADDON,)) - base_cost == pytest.approx(
        sum(_SCRIBE_CLIP_SECONDS) * addon_rate
    )


def test_realtime_keeps_first_reported_session_model_for_pricing(_local_model_cost_map: None) -> None:
    first_model: Final = "gpt-realtime-2"
    later_model: Final = "gpt-realtime-mini"
    combined_usage: Final = Usage(prompt_tokens=120, completion_tokens=60, total_tokens=180)
    first_model_cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": first_model}}),
        combined_usage_object=combined_usage,
        custom_llm_provider="openai",
        litellm_model_name="unmapped-realtime-alias",
    )
    first_model_with_later_update_cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results(
            {"type": "session.created", "session": {"model": first_model}},
            {"type": "session.started", "session": {"model": later_model}},
        ),
        combined_usage_object=combined_usage,
        custom_llm_provider="openai",
        litellm_model_name="unmapped-realtime-alias",
    )
    later_model_cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.started", "session": {"model": later_model}}),
        combined_usage_object=combined_usage,
        custom_llm_provider="openai",
        litellm_model_name="unmapped-realtime-alias",
    )

    assert first_model_with_later_update_cost == pytest.approx(first_model_cost)
    assert first_model_cost != pytest.approx(later_model_cost)


def test_live_session_charges_latest_closed_voice_usage(_local_model_cost_map: None) -> None:
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 12}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
        {"type": "session.closed", "usage": {"seconds": 16}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )

    assert rate > 0
    assert cost == pytest.approx(16 * rate)


def test_live_session_uses_last_reported_duration_when_wall_clock_is_short(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=5)),
    )

    assert cost == pytest.approx(15 * rate)


def test_live_session_uses_latest_cumulative_usage_snapshot_not_sum(_local_model_cost_map: None) -> None:
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 12}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )

    assert cost == pytest.approx(15 * rate)


def test_live_session_ignores_non_finite_usage_snapshot_after_finite_one(_local_model_cost_map: None) -> None:
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
        {"type": "session.usage.updated", "usage": {"seconds": float("nan")}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )

    assert cost == pytest.approx(15 * rate)


def test_live_session_ignores_non_finite_closed_usage_snapshot(_local_model_cost_map: None) -> None:
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
        {"type": "session.closed", "usage": {"seconds": float("inf")}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )

    assert cost == pytest.approx(15 * rate)


def test_live_session_skips_non_finite_rate_for_next_candidate(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "live-non-finite-rate",
        {"input_cost_per_second": float("nan"), "litellm_provider": "openai", "mode": "realtime"},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "live-fallback-rate",
        {"input_cost_per_second": 0.25, "litellm_provider": "openai", "mode": "realtime"},
    )
    litellm.get_model_info.cache_clear()
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "live-non-finite-rate"}},
        {"type": "session.usage.updated", "usage": {"seconds": 4}},
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="live-fallback-rate",
    )

    assert cost == pytest.approx(4 * 0.25)


@pytest.fixture
def _xai_voice_test_model(_local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "grok-voice-test",
        {
            "litellm_provider": "xai",
            "mode": "realtime",
            "input_cost_per_second": 0.0013333333333333333,
            "input_cost_per_text_message": 0.004,
        },
    )
    litellm.get_model_info.cache_clear()


def test_xai_realtime_server_vad_bills_wall_clock_audio(_xai_voice_test_model: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": "grok-voice-test"}}),
        combined_usage_object=Usage(),
        custom_llm_provider="xai",
        litellm_model_name="grok-voice-test",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=30)),
    )

    assert cost == pytest.approx(30 * 0.0013333333333333333)


def test_xai_realtime_push_to_talk_bills_only_metered_audio(_xai_voice_test_model: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    metered: Final = RealtimeMeteredUsage(
        push_to_talk=True, audio_seconds_sent=2.0, audio_seconds_received=3.0, text_messages=0
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": "grok-voice-test"}}),
        combined_usage_object=Usage(),
        custom_llm_provider="xai",
        litellm_model_name="grok-voice-test",
        litellm_logging_obj=_live_logging_object(
            start_time, start_time + datetime.timedelta(seconds=600), metered_usage=metered
        ),
    )

    assert cost == pytest.approx(5 * 0.0013333333333333333)


def test_xai_realtime_bills_text_messages(_xai_voice_test_model: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    metered: Final = RealtimeMeteredUsage(
        push_to_talk=False, audio_seconds_sent=0.0, audio_seconds_received=0.0, text_messages=1
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": "grok-voice-test"}}),
        combined_usage_object=Usage(),
        custom_llm_provider="xai",
        litellm_model_name="grok-voice-test",
        litellm_logging_obj=_live_logging_object(
            start_time, start_time + datetime.timedelta(seconds=30), metered_usage=metered
        ),
    )

    assert cost == pytest.approx(30 * 0.0013333333333333333 + 0.004)


def test_zoom_ai_voice_agent_bills_session_time_without_its_transcriptions(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results(
            {"type": "session.created", "session": {"model": "voice-agent"}},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "What is the capital of France?",
                "usage": {"type": "duration", "seconds": 2.592},
            },
            {"type": "response.done", "response": {"usage": {"input_tokens": 49, "output_tokens": 8}}},
        ),
        combined_usage_object=Usage(prompt_tokens=49, completion_tokens=8, total_tokens=57),
        custom_llm_provider="zoom_ai",
        litellm_model_name="voice-agent",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=90)),
    )

    assert cost == pytest.approx(90 * litellm.model_cost["zoom_ai/voice-agent"]["input_cost_per_second"])


def test_zoom_ai_voice_agent_bills_the_tier_the_session_reports(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    byol_rate: Final = litellm.model_cost["zoom_ai/voice-agent-byol"]["input_cost_per_second"]
    assert byol_rate != litellm.model_cost["zoom_ai/voice-agent"]["input_cost_per_second"]

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": "voice-agent-byol"}}),
        combined_usage_object=Usage(),
        custom_llm_provider="zoom_ai",
        litellm_model_name="voice-agent",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=90)),
    )

    assert cost == pytest.approx(90 * byol_rate)


def test_zoom_ai_byol_session_also_bills_the_llm_tokens_at_the_byol_model_rates(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "byol-test-llm",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 4e-06},
    )
    litellm.get_model_info.cache_clear()
    start_time: Final = datetime.datetime(2025, 1, 1)
    logging_obj: Final = _live_logging_object(start_time, start_time + datetime.timedelta(seconds=90))
    logging_obj.model_call_details[ZOOM_AI_BYOL_LLM_KEY] = "openai/byol-test-llm"

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results(
            {"type": "session.created", "session": {"model": "voice-agent-byol"}},
            {"type": "response.done", "response": {"usage": {"input_tokens": 36, "output_tokens": 12}}},
        ),
        combined_usage_object=Usage(prompt_tokens=36, completion_tokens=12, total_tokens=48),
        custom_llm_provider="zoom_ai",
        litellm_model_name="voice-agent-byol",
        litellm_logging_obj=logging_obj,
    )

    assert cost == pytest.approx(
        90 * litellm.model_cost["zoom_ai/voice-agent-byol"]["input_cost_per_second"] + 36 * 1e-06 + 12 * 4e-06
    )


@pytest.mark.parametrize(
    ("custom_rates", "llm_token_cost"),
    (
        ({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}, 0.0),
        ({"input_cost_per_token": 2e-06, "output_cost_per_token": 5e-06}, 36 * 2e-06 + 12 * 5e-06),
        ({}, 36 * 1e-06 + 12 * 4e-06),
    ),
)
def test_zoom_ai_byol_custom_token_rates_win_over_the_byol_model_rates(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    custom_rates: dict[str, float],
    llm_token_cost: float,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "byol-test-llm",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 4e-06},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "zoom-byol-deployment",
        {"litellm_provider": "zoom_ai", "mode": "realtime", "input_cost_per_second": 0.001, **custom_rates},
    )
    litellm.get_model_info.cache_clear()
    start_time: Final = datetime.datetime(2025, 1, 1)
    logging_obj: Final = _live_logging_object(start_time, start_time + datetime.timedelta(seconds=90))
    logging_obj.model_call_details[ZOOM_AI_BYOL_LLM_KEY] = "openai/byol-test-llm"

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results(
            {"type": "session.created", "session": {"model": "voice-agent-byol"}},
            {"type": "response.done", "response": {"usage": {"input_tokens": 36, "output_tokens": 12}}},
        ),
        combined_usage_object=Usage(prompt_tokens=36, completion_tokens=12, total_tokens=48),
        custom_llm_provider="zoom_ai",
        litellm_model_name="voice-agent-byol",
        litellm_logging_obj=logging_obj,
        custom_pricing_model="zoom-byol-deployment",
    )

    assert cost == pytest.approx(90 * 0.001 + llm_token_cost)


def test_xai_realtime_missing_rates_bills_nothing(_local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "grok-voice-unpriced",
        {"litellm_provider": "xai", "mode": "realtime"},
    )
    litellm.get_model_info.cache_clear()
    start_time: Final = datetime.datetime(2025, 1, 1)
    metered: Final = RealtimeMeteredUsage(
        push_to_talk=True, audio_seconds_sent=2.0, audio_seconds_received=3.0, text_messages=2
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=_live_session_results({"type": "session.created", "session": {"model": "grok-voice-unpriced"}}),
        combined_usage_object=Usage(),
        custom_llm_provider="xai",
        litellm_model_name="grok-voice-unpriced",
        litellm_logging_obj=_live_logging_object(
            start_time, start_time + datetime.timedelta(seconds=30), metered_usage=metered
        ),
    )

    assert cost == 0.0


def test_non_xai_realtime_ignores_metered_usage(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    metered: Final = RealtimeMeteredUsage(
        push_to_talk=True, audio_seconds_sent=2.0, audio_seconds_received=3.0, text_messages=5
    )
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
    )

    cost_with_metered: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(
            start_time, start_time + datetime.timedelta(seconds=20), metered_usage=metered
        ),
    )
    cost_without_metered: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=20)),
    )

    assert cost_with_metered == pytest.approx(cost_without_metered)


def test_live_session_uses_wall_clock_duration_when_greater_than_reported(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=20)),
    )

    assert cost == pytest.approx(20 * rate)


def test_live_session_deduplicates_delegated_responses_and_charges_voice(_local_model_cost_map: None) -> None:
    delegated_response: Final[dict[str, object]] = {
        "type": "response.event",
        "delegation_id": "delegation-1",
        "event": {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "model": "gpt-4o-mini",
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        },
    }
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.closed", "usage": {"seconds": 12}},
        delegated_response,
        delegated_response,
    )
    live_rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])
    backend_model: Final = litellm.model_cost["gpt-4o-mini"]
    expected_backend_cost: Final = 10 * cast(float, backend_model["input_cost_per_token"]) + 5 * cast(
        float, backend_model["output_cost_per_token"]
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )

    assert cost == pytest.approx(12 * live_rate + expected_backend_cost)


def test_live_session_zero_closed_seconds_do_not_use_usage_fallback(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
        {"type": "session.closed", "usage": {"seconds": 0}},
    )

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=20)),
    )

    assert cost == 0.0


def test_live_session_uses_latest_snapshot_when_closed_usage_is_missing(_local_model_cost_map: None) -> None:
    start_time: Final = datetime.datetime(2025, 1, 1)
    results: Final = _live_session_results(
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 15}},
        {"type": "session.closed", "reason": "server_end"},
    )
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])

    cost: Final = handle_realtime_stream_cost_calculation(
        results=results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
        litellm_logging_obj=_live_logging_object(start_time, start_time + datetime.timedelta(seconds=20)),
    )

    assert cost == pytest.approx(15 * rate)


def test_vertex_partner_model_cost_keeps_its_publisher_prefix(_local_model_cost_map: None) -> None:
    entry: Final = litellm.model_cost["vertex_ai/xai/grok-4.20-non-reasoning"]
    usage: Final = Usage(
        prompt_tokens=340,
        completion_tokens=1,
        total_tokens=341,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=320),
    )
    response: Final = ModelResponse(model="xai/grok-4.20-non-reasoning", usage=usage)

    cost: Final = completion_cost(
        completion_response=response, model="xai/grok-4.20-non-reasoning", custom_llm_provider="vertex_ai"
    )

    expected: Final = (
        20 * entry["input_cost_per_token"]
        + 320 * entry["cache_read_input_token_cost"]
        + 1 * entry["output_cost_per_token"]
    )
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("query, expected_queries", [("litellm release notes", 1), (["a", "b", "c"], 3)])
def test_completion_cost_search_uses_search_tool_input_cost_per_query(
    _local_model_cost_map: None, query: str | list[str], expected_queries: int
) -> None:
    map_cost: Final = completion_cost(
        completion_response=None,
        model="agentcore/search",
        custom_llm_provider="agentcore",
        call_type="asearch",
        optional_params={"query": query},
    )
    configured_cost: Final = completion_cost(
        completion_response=None,
        model="agentcore/search",
        custom_llm_provider="agentcore",
        call_type="asearch",
        optional_params={"query": query},
        custom_pricing=True,
        litellm_logging_obj=SimpleNamespace(litellm_params={"input_cost_per_query": 0.05}),
    )

    assert map_cost == pytest.approx(expected_queries * litellm.model_cost["agentcore/search"]["input_cost_per_query"])
    assert configured_cost == pytest.approx(expected_queries * 0.05)


def test_responses_ws_logging_object_carries_the_completed_responses_id_tier_and_usage() -> None:
    events = [
        {"type": "response.created", "response": {"id": "resp_a", "status": "in_progress"}},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_a",
                "service_tier": "priority",
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        },
    ]

    logged = ResponsesWebSocketTokenUsageProcessor.create_logging_object(events)

    assert (logged.id, logged.service_tier) == ("resp_a", "priority")
    assert (logged.usage.prompt_tokens, logged.usage.completion_tokens, logged.usage.total_tokens) == (10, 5, 15)
    assert ResponsesWebSocketTokenUsageProcessor.create_logging_object([{"type": "error", "error": {}}]).id is None


@pytest.mark.parametrize("provider", ("openai", "azure"))
@pytest.mark.parametrize("model", ("gpt-realtime-2.1", "gpt-realtime-2.1-mini"))
def test_realtime_cached_multimodal_token_cost(_local_model_cost_map, provider: str, model: str):
    model_name: Final = f"azure/{model}" if provider == "azure" else model
    rates: Final = litellm.model_cost[model_name]
    events: Final[OpenAIRealtimeStreamList] = [
        {"type": "session.created", "session": {"model": model}},
        {
            "type": "response.done",
            "response": {
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 300,
                    "total_tokens": 1300,
                    "input_token_details": {
                        "text_tokens": 400,
                        "audio_tokens": 400,
                        "image_tokens": 200,
                        "cached_tokens": 300,
                        "cached_tokens_details": {"text_tokens": 100, "audio_tokens": 150, "image_tokens": 50},
                    },
                    "output_token_details": {"text_tokens": 100, "audio_tokens": 100, "reasoning_tokens": 100},
                }
            },
        },
    ]
    combined: Final = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(events)
    actual: Final = handle_realtime_stream_cost_calculation(
        results=events,
        combined_usage_object=combined,
        custom_llm_provider=provider,
        litellm_model_name=model_name,
    )
    expected: Final = (
        300 * rates["input_cost_per_token"]
        + 250 * rates["input_cost_per_audio_token"]
        + 150 * rates["input_cost_per_image_token"]
        + 100 * rates["cache_read_input_token_cost"]
        + 150 * rates["cache_read_input_audio_token_cost"]
        + 50 * rates["cache_read_input_image_token_cost"]
        + 200 * rates["output_cost_per_token"]
        + 100 * rates["output_cost_per_audio_token"]
    )

    assert actual == pytest.approx(expected)


def test_realtime_translation_duration_cost(_local_model_cost_map):
    from litellm.cost.realtime.calculator import handle_realtime_translation_cost_calculation

    model: Final = "gpt-realtime-translate"
    events: Final[OpenAIRealtimeStreamList] = [
        {"type": "session.closed", "usage": {"type": "duration", "input_seconds": 2.0, "output_seconds": 1.5}}
    ]
    actual: Final = handle_realtime_translation_cost_calculation(
        results=events,
        custom_llm_provider="openai",
        litellm_model_name=model,
    )

    assert actual == pytest.approx(2 * litellm.model_cost[model]["input_cost_per_second"])


def test_realtime_translation_bills_session_audio_once_on_openai_and_azure(_local_model_cost_map) -> None:
    from litellm.cost.realtime.calculator import handle_realtime_translation_cost_calculation

    one_minute_session: Final[OpenAIRealtimeStreamList] = [
        {"type": "session.closed", "usage": {"type": "duration", "input_seconds": 60.0, "output_seconds": 60.0}}
    ]
    openai_cost: Final = handle_realtime_translation_cost_calculation(
        results=one_minute_session, custom_llm_provider="openai", litellm_model_name="gpt-realtime-translate"
    )
    azure_cost: Final = handle_realtime_translation_cost_calculation(
        results=one_minute_session, custom_llm_provider="azure", litellm_model_name="gpt-realtime-translate"
    )

    assert openai_cost == pytest.approx(60 * litellm.model_cost["gpt-realtime-translate"]["input_cost_per_second"])
    assert openai_cost == pytest.approx(azure_cost)


@pytest.mark.parametrize("malformed_duration", [-1.0, float("nan"), float("inf"), 10**1000, True])
def test_realtime_translation_duration_cost_ignores_malformed_provider_usage(
    _local_model_cost_map, malformed_duration: float | int | bool
) -> None:
    from litellm.cost.realtime.calculator import handle_realtime_translation_cost_calculation

    model: Final = "translation-deployment-priced-both-directions"
    litellm.register_model(
        model_cost={
            model: {
                "litellm_provider": "openai",
                "mode": "realtime",
                "input_cost_per_second": 0.001,
                "output_cost_per_second": 0.002,
            }
        }
    )
    input_invalid_events: Final[OpenAIRealtimeStreamList] = [
        {
            "type": "session.closed",
            "usage": {"type": "duration", "input_seconds": malformed_duration, "output_seconds": 1.5},
        }
    ]
    output_invalid_events: Final[OpenAIRealtimeStreamList] = [
        {
            "type": "session.closed",
            "usage": {"type": "duration", "input_seconds": 2.0, "output_seconds": malformed_duration},
        }
    ]

    input_invalid_cost: Final = handle_realtime_translation_cost_calculation(
        results=input_invalid_events, custom_llm_provider="openai", litellm_model_name=model
    )
    output_invalid_cost: Final = handle_realtime_translation_cost_calculation(
        results=output_invalid_events, custom_llm_provider="openai", litellm_model_name=model
    )

    assert input_invalid_cost == pytest.approx(1.5 * litellm.model_cost[model]["output_cost_per_second"])
    assert output_invalid_cost == pytest.approx(2.0 * litellm.model_cost[model]["input_cost_per_second"])


def _translation_session_cost(
    deployment_id: str,
    session_model: str | None = "gpt-realtime-translate",
    model: str = "gpt-realtime-translate",
    base_model: str | None = None,
) -> float:
    session_created: Final[OpenAIRealtimeStreamList] = (
        [{"type": "session.created", "session": {"model": session_model}}] if session_model is not None else []
    )
    one_minute_session: Final = LiteLLMRealtimeStreamLoggingObject(
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        results=[
            *session_created,
            {"type": "session.closed", "usage": {"type": "duration", "input_seconds": 60.0, "output_seconds": 60.0}},
        ],
    )
    return completion_cost(
        completion_response=one_minute_session,
        model=model,
        call_type=CallTypes.arealtime.value,
        custom_llm_provider="openai",
        custom_pricing=True,
        router_model_id=deployment_id,
        base_model=base_model,
    )


@pytest.mark.parametrize("session_model", ["gpt-realtime-translate", None])
@pytest.mark.parametrize(
    "deployment_model,base_model",
    [("gpt-realtime-translate", None), ("my-translator", "gpt-realtime-translate")],
)
@pytest.mark.parametrize(
    "deployment_id,deployment_rates,bills_public_input_rate",
    [
        ("translate-output-priced", {"output_cost_per_second": 0.001}, True),
        ("translate-free-input", {"input_cost_per_second": 0.0, "output_cost_per_second": 0.001}, False),
    ],
)
def test_realtime_translation_deployment_per_second_rates_fall_back_to_public_rates_per_key(
    _local_model_cost_map: None,
    deployment_id: str,
    deployment_rates: Mapping[str, float],
    bills_public_input_rate: bool,
    deployment_model: str,
    base_model: str | None,
    session_model: str | None,
) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "translate",
                "litellm_params": {
                    "model": f"openai/{deployment_model}",
                    "api_key": "sk-test",
                    **deployment_rates,
                },
                "model_info": {"id": deployment_id, **({"base_model": base_model} if base_model else {})},
            }
        ]
    )
    public_input_rate: Final = litellm.model_cost["gpt-realtime-translate"]["input_cost_per_second"]

    assert public_input_rate > 0
    assert _translation_session_cost(
        deployment_id, session_model=session_model, model=deployment_model, base_model=base_model
    ) == pytest.approx(60 * 0.001 + (60 * public_input_rate if bills_public_input_rate else 0.0))


def test_realtime_translation_custom_deployment_with_one_rate_bills_the_session_model_for_the_other(
    _local_model_cost_map: None,
) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "translate",
                "litellm_params": {
                    "model": "openai/my-translator",
                    "api_key": "sk-test",
                    "output_cost_per_second": 0.001,
                },
                "model_info": {"id": "custom-translate-output-priced"},
            }
        ]
    )
    public_input_rate: Final = litellm.model_cost["gpt-realtime-translate"]["input_cost_per_second"]

    assert public_input_rate > 0
    assert _translation_session_cost("custom-translate-output-priced", model="my-translator") == pytest.approx(
        60 * 0.001 + 60 * public_input_rate
    )


def test_realtime_translation_rate_ignores_a_session_model_the_deployment_does_not_run(
    _local_model_cost_map: None,
) -> None:
    litellm.register_model(
        model_cost={
            "translation-session-echo": {
                "litellm_provider": "openai",
                "mode": "realtime",
                "input_cost_per_second": 0.5,
            }
        }
    )
    litellm.Router(
        model_list=[
            {
                "model_name": "translate",
                "litellm_params": {
                    "model": "openai/gpt-realtime-translate",
                    "api_key": "sk-test",
                    "output_cost_per_second": 0.001,
                },
                "model_info": {"id": "translate-output-priced"},
            }
        ]
    )

    assert _translation_session_cost(
        "translate-output-priced", session_model="translation-session-echo"
    ) == pytest.approx(_translation_session_cost("translate-output-priced", session_model=None))


def test_realtime_translation_deployment_without_per_second_rates_bills_public_rates(_local_model_cost_map) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "translate",
                "litellm_params": {
                    "model": "openai/gpt-realtime-translate",
                    "api_key": "sk-test",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {"id": "translate-token-priced"},
            }
        ]
    )
    public_entry: Final = litellm.model_cost["gpt-realtime-translate"]
    public_cost: Final = 60 * (public_entry.get("input_cost_per_second") or 0.0) + 60 * (
        public_entry.get("output_cost_per_second") or 0.0
    )

    assert public_cost > 0
    assert _translation_session_cost("translate-token-priced") == pytest.approx(public_cost)


def test_realtime_translation_spend_usage_carries_the_billed_input_seconds(_local_model_cost_map) -> None:
    logging_obj: Final = Logging(
        model="gpt-realtime-translate",
        messages=[],
        stream=False,
        call_type=CallTypes.arealtime.value,
        start_time=datetime.datetime.now(),
        litellm_call_id="translation-spend-usage",
        function_id="translation-spend-usage",
    )
    logging_obj.update_environment_variables(
        model="gpt-realtime-translate", user=None, optional_params={}, litellm_params={}, custom_llm_provider="openai"
    )
    events: Final[OpenAIRealtimeStreamList] = [
        {"type": "session.closed", "usage": {"type": "duration", "input_seconds": 30.0, "output_seconds": 42.5}}
    ]

    logging_obj.success_handler(result=events, start_time=datetime.datetime.now(), end_time=datetime.datetime.now())

    payload: Final = logging_obj.model_call_details["standard_logging_object"]
    assert payload["metadata"]["usage_object"]["seconds"] == pytest.approx(30.0)
    assert payload["response_cost"] == pytest.approx(
        30.0 * litellm.model_cost["gpt-realtime-translate"]["input_cost_per_second"]
    )


@pytest.mark.parametrize("profile_prefix", ("us", "global"))
@pytest.mark.parametrize(
    "model_name",
    ("gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra", "gpt-6-sol", "gpt-6-luna", "gpt-6-astra", "gpt-6.1-sol"),
)
@pytest.mark.parametrize("arn", (False, True))
def test_bedrock_converse_cost_uses_invoked_profile(
    _local_model_cost_map: None, model_name: str, profile_prefix: str, arn: bool
) -> None:
    model: Final = f"openai.{model_name}"
    profile: Final = f"{profile_prefix}.{model}"
    invoked: Final = f"arn:aws:bedrock:us-east-1:123456789012:inference-profile/{profile}" if arn else profile
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    prices: Final = litellm.get_model_info(profile, custom_llm_provider="bedrock")

    cost: Final = completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": invoked},
    )

    assert cost == pytest.approx(10 * prices["input_cost_per_token"] + 5 * prices["output_cost_per_token"])
    assert response.model == model


@pytest.mark.parametrize("custom_pricing", (False, True))
def test_bedrock_converse_profile_preserves_explicit_base_and_custom_pricing(
    _local_model_cost_map: None, custom_pricing: bool
) -> None:
    model: Final = "openai.gpt-6-sol"
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    prices: Final = litellm.get_model_info(model, custom_llm_provider="bedrock")

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
        optional_params={"model_id": f"us.{model}"},
        custom_pricing=custom_pricing,
        base_model=None if custom_pricing else model,
    )

    assert cost == pytest.approx(10 * prices["input_cost_per_token"] + 5 * prices["output_cost_per_token"])


@pytest.mark.parametrize("stream", (False, True))
def test_bedrock_converse_cost_retains_profile_after_dispatch_consumes_optional_params(
    _local_model_cost_map: None, stream: bool
) -> None:
    from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc

    model: Final = "openai.gpt-5.6-sol"
    profile: Final = f"us.{model}"
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="bedrock-profile-cost",
        function_id="bedrock-profile-cost",
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={"model_id": profile}, custom_llm_provider="bedrock"
    )
    logging_obj.optional_params.pop("model_id")
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    prices: Final = litellm.get_model_info(profile, custom_llm_provider="bedrock")

    assert logging_obj.response_cost_calculator(response) == pytest.approx(
        10 * prices["input_cost_per_token"] + 5 * prices["output_cost_per_token"]
    )
    entry: Final = pricing_entry_for_cost_calc(model, response, "bedrock", False, None, None, None, logging_obj)
    assert entry is not None
    assert entry[0] == prices["key"]


@pytest.mark.parametrize(
    "invoked_model_id",
    (None, "", 123, "unmapped-profile", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque"),
)
def test_bedrock_converse_cost_keeps_configured_rates_when_target_has_no_prices(
    _local_model_cost_map: None, invoked_model_id: object
) -> None:
    model: Final = "openai.gpt-6-sol"
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    expected: Final = completion_cost(completion_response=response, model=model, custom_llm_provider="bedrock")

    assert (
        completion_cost(
            completion_response=response,
            model=model,
            custom_llm_provider="bedrock",
            optional_params={"model_id": invoked_model_id},
        )
        == expected
    )


def test_non_bedrock_cost_ignores_bedrock_model_id(_local_model_cost_map: None) -> None:
    response: Final = ModelResponse(
        model="gpt-6-sol", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )
    expected: Final = completion_cost(completion_response=response, custom_llm_provider="openai")

    assert (
        completion_cost(
            completion_response=response,
            custom_llm_provider="openai",
            optional_params={"model_id": "us.openai.gpt-6-sol"},
        )
        == expected
    )


@pytest.mark.parametrize("rate", (0.0, 0.001))
@pytest.mark.parametrize("persist_across_reloads", (True, False))
@pytest.mark.parametrize("routed_response", (True, False))
@pytest.mark.parametrize("metadata_prefix", ("bedrock/", "bedrock/converse/"))
def test_bedrock_converse_profile_preserves_registered_price_override(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    rate: float,
    persist_across_reloads: bool,
    routed_response: bool,
    metadata_prefix: str,
) -> None:
    import litellm.utils as model_utils
    from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc

    catalog: Final = dict(litellm.model_cost)
    model: Final = "openai.gpt-5.6-sol"
    litellm.register_model(
        {f"{metadata_prefix}{model}": {"supports_function_calling": True}},
        persist_across_reloads=persist_across_reloads,
    )
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": rate,
                "output_cost_per_token": rate,
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
            }
        },
        persist_across_reloads=persist_across_reloads,
    )
    litellm.register_model(
        {model: {"supports_function_calling": True, "input_cost_per_token": None}},
        persist_across_reloads=persist_across_reloads,
    )
    response: Final = ModelResponse(
        model=f"bedrock/converse/{model}" if routed_response else model,
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="registered-pricing",
        function_id="registered-pricing",
    )
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": f"us.{model}"},
        litellm_logging_obj=logging_obj,
    ) == pytest.approx(15 * rate)

    assert logging_obj.billed_token_rates is not None
    assert logging_obj.billed_token_rates.input_cost_per_token == rate
    assert logging_obj.billed_token_rates.output_cost_per_token == rate
    entry: Final = pricing_entry_for_cost_calc(model, response, "bedrock", False, None, None, None, None)
    assert entry is not None
    assert entry[0] == model
    assert entry[1]["input_cost_per_token"] == rate
    assert entry[1]["output_cost_per_token"] == rate

    updated_rate: Final = rate + 0.002
    litellm.register_model(
        {model: {"input_cost_per_token": str(updated_rate)}}, persist_across_reloads=persist_across_reloads
    )
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": f"us.{model}"},
    ) == pytest.approx(10 * updated_rate + 5 * rate)

    monkeypatch.setattr(litellm, "model_cost", catalog)
    publish(litellm.model_cost)
    model_utils.reapply_runtime_model_cost_registrations()
    profile_prices: Final = litellm.get_model_info(f"us.{model}", custom_llm_provider="bedrock")
    expected_after_reload: Final = (
        10 * updated_rate + 5 * rate
        if persist_across_reloads
        else 10 * profile_prices["input_cost_per_token"] + 5 * profile_prices["output_cost_per_token"]
    )
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": f"us.{model}"},
    ) == pytest.approx(expected_after_reload)


def test_bedrock_converse_profile_ignores_registered_capabilities_without_prices(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "openai.gpt-6-sol"
    litellm.register_model({model: {"supports_function_calling": True}})
    response: Final = ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    prices: Final = litellm.get_model_info(f"us.{model}", custom_llm_provider="bedrock")

    assert completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
        optional_params={"model_id": f"us.{model}"},
    ) == pytest.approx(10 * prices["input_cost_per_token"] + 5 * prices["output_cost_per_token"])


@pytest.mark.parametrize("rate", (0.0, 0.001))
@pytest.mark.parametrize("cache_field", ("cache_read_input_token_cost", "cache_creation_input_token_cost"))
@pytest.mark.parametrize("has_base_rates", (False, True))
@pytest.mark.parametrize("persist_across_reloads", (False, True))
@pytest.mark.parametrize("profile_prefix", ("us", "global"))
@pytest.mark.parametrize("provider", (None, "bedrock"))
def test_bedrock_converse_profile_preserves_cache_only_registered_prices(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    rate: float,
    cache_field: str,
    has_base_rates: bool,
    persist_across_reloads: bool,
    profile_prefix: str,
    provider: str | None,
) -> None:
    import litellm.utils as model_utils
    from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc

    model: Final = "openai.cache-overlay-test"
    profile: Final = f"{profile_prefix}.{model}"
    catalog: Final = {
        **litellm.model_cost,
        model: {
            "litellm_provider": "bedrock",
            "mode": "chat",
            **({"input_cost_per_token": 0.01, "output_cost_per_token": 0.02} if has_base_rates else {}),
        },
        profile: {
            "litellm_provider": "bedrock",
            "mode": "chat",
            "input_cost_per_token": 0.02,
            "output_cost_per_token": 0.04,
            "cache_read_input_token_cost": 0.005,
            "cache_creation_input_token_cost": 0.025,
        },
    }
    profile_before: Final = dict(catalog[profile])
    monkeypatch.setattr(litellm, "model_cost", dict(catalog))
    publish(litellm.model_cost)
    litellm.register_model({model: {cache_field: rate}}, persist_across_reloads=persist_across_reloads)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=15,
            completion_tokens=3,
            total_tokens=18,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=5 if cache_field == "cache_read_input_token_cost" else 0
            ),
            cache_creation_input_tokens=5 if cache_field == "cache_creation_input_token_cost" else 0,
        ),
    )
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="cache-overlay",
        function_id="cache-overlay",
    )
    logging_obj.model_call_details["model_id"] = profile
    expected: Final = 10 * 0.02 + 3 * 0.04 + 5 * rate
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider=provider,
        optional_params={"model_id": profile},
        litellm_logging_obj=logging_obj,
    ) == pytest.approx(expected)
    breakdown_key: Final = "cache_read_cost" if cache_field == "cache_read_input_token_cost" else "cache_creation_cost"
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown.get(breakdown_key, 0.0) == pytest.approx(5 * rate)
    assert logging_obj.billed_token_rates is not None
    assert (
        logging_obj.billed_token_rates.cache_read_input_token_cost
        if cache_field == "cache_read_input_token_cost"
        else logging_obj.billed_token_rates.cache_creation_input_token_cost
    ) == rate
    entry: Final = pricing_entry_for_cost_calc(
        f"bedrock/converse/{model}", response, provider, False, None, None, None, logging_obj
    )
    assert entry is not None
    assert entry[1]["input_cost_per_token"] == 0.02
    assert entry[1]["output_cost_per_token"] == 0.04
    assert entry[1][cache_field] == rate
    assert litellm.model_cost[profile] == profile_before

    monkeypatch.setattr(litellm, "model_cost", dict(catalog))
    publish(litellm.model_cost)
    model_utils.reapply_runtime_model_cost_registrations()
    expected_after_reload: Final = (
        10 * 0.02 + 3 * 0.04 + 5 * (rate if persist_across_reloads else catalog[profile][cache_field])
    )
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider=provider,
        optional_params={"model_id": profile},
        litellm_logging_obj=logging_obj,
    ) == pytest.approx(expected_after_reload)


@pytest.mark.parametrize("profile", ("us.openai.missing-profile-test", "us.openai.unpriced-profile-test"))
def test_bedrock_cache_registration_with_unpriced_profile_keeps_registered_rates(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    model: Final = "openai.registered-cache-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
            },
            "us.openai.unpriced-profile-test": {"litellm_provider": "bedrock", "mode": "chat"},
        },
    )
    publish(litellm.model_cost)
    litellm.register_model({model: {"cache_read_input_token_cost": 0.001}}, persist_across_reloads=False)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=15,
            completion_tokens=3,
            total_tokens=18,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=5),
        ),
    )
    assert completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": profile},
    ) == pytest.approx(10 * 0.01 + 3 * 0.02 + 5 * 0.001)


@pytest.mark.parametrize("direction", ("input", "output"))
@pytest.mark.parametrize("rate", (0.0, 0.004))
@pytest.mark.parametrize("prompt_tokens", (100, 300_001))
def test_bedrock_partial_registration_overrides_only_its_profile_direction(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    rate: float,
    prompt_tokens: int,
) -> None:
    from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc

    model: Final = "openai.partial-pricing-test"
    profile: Final = f"us.{model}"
    profile_entry: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 0.01,
        "output_cost_per_token": 0.02,
        "input_cost_per_token_above_300k_tokens": 0.03,
        "output_cost_per_token_above_300k_tokens": 0.06,
        "cache_read_input_token_cost": 0.001,
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, profile: dict(profile_entry)})
    litellm.register_model({model: {f"{direction}_cost_per_token": rate}}, persist_across_reloads=False)
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=3,
            total_tokens=prompt_tokens + 3,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=5),
        ),
    )
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="partial-pricing",
        function_id="partial-pricing",
    )
    logging_obj.model_call_details["model_id"] = profile
    input_rate: Final = rate if direction == "input" else (0.03 if prompt_tokens > 300_000 else 0.01)
    output_rate: Final = rate if direction == "output" else (0.06 if prompt_tokens > 300_000 else 0.02)
    assert completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="bedrock",
        litellm_logging_obj=logging_obj,
    ) == pytest.approx((prompt_tokens - 5) * input_rate + 3 * output_rate + 5 * 0.001)
    assert logging_obj.billed_token_rates is not None
    assert logging_obj.billed_token_rates.input_cost_per_token == input_rate
    assert logging_obj.billed_token_rates.output_cost_per_token == output_rate
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown["cache_read_cost"] == pytest.approx(5 * 0.001)
    entry: Final = pricing_entry_for_cost_calc(model, response, "bedrock", False, None, None, None, logging_obj)
    assert entry is not None
    assert entry[1][f"{direction}_cost_per_token"] == rate
    assert litellm.model_cost[profile] == profile_entry


@pytest.mark.parametrize("prompt_tokens", (299_999, 300_000, 300_001))
@pytest.mark.parametrize("cache_field", ("cache_read_input_token_cost", "cache_creation_input_token_cost"))
@pytest.mark.parametrize("tier_override", (None, 0.0, 0.003))
def test_bedrock_registered_cache_prices_preserve_dynamic_threshold_rates(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    prompt_tokens: int,
    cache_field: str,
    tier_override: float | None,
) -> None:
    from litellm.cost.shared.model_resolution import pricing_entry_for_cost_calc

    model: Final = "openai.threshold-overlay-test"
    profile: Final = f"us.{model}"
    tier_field: Final = f"{cache_field}_above_300k_tokens"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            profile: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
                "input_cost_per_token_above_300k_tokens": 0.03,
                "output_cost_per_token_above_300k_tokens": 0.06,
                tier_field: 0.007,
            },
        },
    )
    publish(litellm.model_cost)
    litellm.register_model(
        {
            model: {
                cache_field: 0.001,
                **({tier_field: tier_override} if tier_override is not None else {}),
            }
        },
        persist_across_reloads=False,
    )
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=3,
        total_tokens=prompt_tokens + 3,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=5 if cache_field == "cache_read_input_token_cost" else 0
        ),
        cache_creation_input_tokens=5 if cache_field == "cache_creation_input_token_cost" else 0,
    )
    response: Final = ModelResponse(model=model, usage=usage)
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="threshold-overlay",
        function_id="threshold-overlay",
    )
    logging_obj.model_call_details["model_id"] = profile
    expected_input_rate: Final = 0.03 if prompt_tokens > 300_000 else 0.01
    expected_output_rate: Final = 0.06 if prompt_tokens > 300_000 else 0.02
    expected_cache_rate: Final = (
        (tier_override if tier_override is not None else 0.007) if prompt_tokens > 300_000 else 0.001
    )
    total: Final = completion_cost(
        completion_response=response,
        model=f"bedrock/converse/{model}",
        custom_llm_provider="bedrock",
        optional_params={"model_id": profile},
        litellm_logging_obj=logging_obj,
    )
    assert total == pytest.approx(
        (prompt_tokens - 5) * expected_input_rate + 3 * expected_output_rate + 5 * expected_cache_rate
    )
    breakdown_key: Final = "cache_read_cost" if cache_field == "cache_read_input_token_cost" else "cache_creation_cost"
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown.get(breakdown_key, 0.0) == pytest.approx(5 * expected_cache_rate)
    assert logging_obj.billed_token_rates is not None
    assert logging_obj.billed_token_rates.input_cost_per_token == expected_input_rate
    assert logging_obj.billed_token_rates.output_cost_per_token == expected_output_rate
    entry: Final = pricing_entry_for_cost_calc(model, response, "bedrock", False, None, None, None, logging_obj)
    assert entry is not None
    assert entry[1]["input_cost_per_token_above_300k_tokens"] == 0.03
    assert entry[1][tier_field] == (tier_override if tier_override is not None else 0.007)


_REPORTED_TOTAL: Final = 0.037


def _reported_cost_breakdown(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    call_type: Literal["completion", "decisions"],
    cost_map_row: Mapping[str, object] | None,
) -> Mapping[str, object]:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    if cost_map_row is not None:
        litellm.register_model(model_cost={model: dict(cost_map_row)})
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "reported cost"}],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime.now(),
        litellm_call_id="reported-cost-split",
        function_id="f",
    )
    response: Final = ModelResponse(
        model=model,
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cost=_REPORTED_TOTAL),
    )
    spend: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider="openai",
        call_type=call_type,
        litellm_logging_obj=logging_obj,
    )
    assert spend == _REPORTED_TOTAL
    breakdown: Final = logging_obj.cost_breakdown
    assert breakdown is not None
    return breakdown


def test_reported_total_is_split_between_input_and_output_by_the_cost_map_rate_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breakdown: Final = _reported_cost_breakdown(
        monkeypatch,
        model="cc-reported-cost-both-rates",
        call_type="completion",
        cost_map_row={
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 3e-06,
        },
    )

    input_share: Final = (100 * 1e-06) / (100 * 1e-06 + 20 * 3e-06)
    assert breakdown["input_cost"] == pytest.approx(_REPORTED_TOTAL * input_share)
    assert breakdown["output_cost"] == pytest.approx(_REPORTED_TOTAL * (1 - input_share))
    assert breakdown["input_cost"] + breakdown["output_cost"] == _REPORTED_TOTAL
    assert breakdown["total_cost"] == _REPORTED_TOTAL


def test_reported_total_on_a_decisions_model_priced_per_input_token_lands_on_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breakdown: Final = _reported_cost_breakdown(
        monkeypatch,
        model="cc-reported-cost-decisions",
        call_type="decisions",
        cost_map_row={
            "litellm_provider": "openai",
            "mode": "decisions",
            "input_cost_per_token": 4.2e-08,
            "output_cost_per_token": 0.0,
        },
    )

    assert breakdown["input_cost"] == _REPORTED_TOTAL
    assert breakdown["output_cost"] == 0.0


def test_reported_total_without_a_cost_map_row_falls_back_to_output(monkeypatch: pytest.MonkeyPatch) -> None:
    breakdown: Final = _reported_cost_breakdown(
        monkeypatch, model="cc-reported-cost-unmapped", call_type="completion", cost_map_row=None
    )

    assert breakdown["input_cost"] == 0.0
    assert breakdown["output_cost"] == _REPORTED_TOTAL


def test_upstream_cost_header_total_is_split_by_the_cost_map_rate_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-header-cost-chat": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
    )
    logging_obj: Final = Logging(
        model="cc-header-cost-chat",
        messages=[{"role": "user", "content": "reported cost"}],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id="reported-cost-header-split",
        function_id="f",
    )

    cost: Final = response_cost_calculator(
        response_object=_header_cost_chat_response({"llm_provider-x-litellm-response-cost": "0.25"}),
        model="cc-header-cost-chat",
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
        litellm_logging_obj=logging_obj,
    )

    assert cost == 0.25
    breakdown: Final = logging_obj.cost_breakdown
    assert breakdown is not None
    input_share: Final = (10 * 0.001) / (10 * 0.001 + 20 * 0.002)
    assert breakdown["input_cost"] == pytest.approx(0.25 * input_share)
    assert breakdown["output_cost"] == pytest.approx(0.25 * (1 - input_share))
    assert breakdown["total_cost"] == 0.25


def test_upstream_cost_header_total_on_an_unmapped_alias_is_split_by_the_served_model_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            "cc-header-cost-chat": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
    )
    logging_obj: Final = Logging(
        model="team-alias-for-header-cost",
        messages=[{"role": "user", "content": "reported cost"}],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id="reported-cost-header-alias-split",
        function_id="f",
    )

    cost: Final = response_cost_calculator(
        response_object=_header_cost_chat_response({"llm_provider-x-litellm-response-cost": "0.25"}),
        model="team-alias-for-header-cost",
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
        litellm_logging_obj=logging_obj,
    )

    assert cost == 0.25
    breakdown: Final = logging_obj.cost_breakdown
    assert breakdown is not None
    input_share: Final = (10 * 0.001) / (10 * 0.001 + 20 * 0.002)
    assert breakdown["input_cost"] == pytest.approx(0.25 * input_share)
    assert breakdown["output_cost"] == pytest.approx(0.25 * (1 - input_share))


_PER_CALL_RATES: Final = MappingProxyType({"input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06})


def _per_call_priced_reply(model: str, usage_extras: Mapping[str, str]) -> ModelResponse:
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
    for field, value in usage_extras.items():
        setattr(usage, field, value)
    return ModelResponse(model=model, choices=[Choices(message=Message(content="hi"))], usage=usage)


@pytest.mark.parametrize(
    ("row", "call_kwargs", "usage_extras", "multiplier"),
    [
        pytest.param(
            {"litellm_provider": "openai", "mode": "chat", "regional_processing_uplift_multiplier_eu": 1.25},
            {
                "model": "openai/lit-eu-residency-test",
                "api_key": "fake-key",
                "api_base": "https://eu.api.openai.com/v1",
            },
            {},
            1.25,
            id="openai-data-residency",
        ),
        pytest.param(
            {"litellm_provider": "vertex_ai", "mode": "chat", "regional_endpoint_uplift_multiplier": 1.5},
            {
                "model": "vertex_ai/lit-regional-endpoint-test",
                "vertex_project": "lit-project",
                "vertex_location": "us-east5",
                "vertex_credentials": "{}",
            },
            {},
            1.5,
            id="vertex-regional-endpoint",
        ),
        pytest.param(
            {"litellm_provider": "anthropic", "mode": "chat", "provider_specific_entry": {"fast": 2.0}},
            {"model": "anthropic/lit-fast-mode-test", "api_key": "fake-key"},
            {"speed": "fast"},
            2.0,
            id="anthropic-fast-mode",
        ),
    ],
)
def test_per_call_custom_prices_keep_the_regional_and_speed_multipliers(
    monkeypatch: pytest.MonkeyPatch,
    row: Mapping[str, object],
    call_kwargs: Mapping[str, str],
    usage_extras: Mapping[str, str],
    multiplier: float,
) -> None:
    monkeypatch.setitem(litellm.model_cost, call_kwargs["model"], {**row, **_PER_CALL_RATES})
    publish(litellm.model_cost)

    response: Final = litellm.completion(
        messages=[{"role": "user", "content": "hello"}],
        mock_response=_per_call_priced_reply(call_kwargs["model"].split("/", 1)[1], usage_extras),
        **call_kwargs,
        **_PER_CALL_RATES,
    )

    assert response._hidden_params["response_cost"] == pytest.approx((1000 * 2e-06 + 1000 * 4e-06) * multiplier)


_FOUNDRY_RESPONSES_API_BASE: Final = "https://myproject.services.ai.azure.com"


def _bridged_foundry_response_cost(base_model: str) -> float:
    with respx.mock(assert_all_called=True) as foundry:
        foundry.post(f"{_FOUNDRY_RESPONSES_API_BASE}/openai/v1/responses").respond(
            json={
                "id": "resp_foundry",
                "object": "response",
                "created_at": 1789852145,
                "status": "completed",
                "model": "qa-prod-reasoner",
                "output": [
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "status": "completed",
                        "arguments": '{"city":"Paris"}',
                        "call_id": "call_1",
                        "name": "get_weather",
                    }
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
            }
        )
        response: Final = litellm.completion(
            model="azure_ai/qa-prod-reasoner",
            messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            reasoning_effort="high",
            api_base=_FOUNDRY_RESPONSES_API_BASE,
            api_key="fake-foundry-key",
            model_info={"base_model": base_model},
        )
    response_cost: Final = response._hidden_params["response_cost"]
    assert isinstance(response_cost, float)
    return response_cost


def test_a_nested_base_model_prices_a_bridged_foundry_request_like_the_plain_form(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    nested_cost: Final = _bridged_foundry_response_cost("azure_ai/openai/gpt-5.6-terra")

    assert nested_cost > 0
    assert nested_cost == pytest.approx(_bridged_foundry_response_cost("azure_ai/gpt-5.6-terra"))


def test_a_nested_base_model_with_its_own_cost_map_row_keeps_that_rows_price(monkeypatch: pytest.MonkeyPatch) -> None:
    input_rate: Final = 1e-06
    output_rate: Final = 2e-06
    monkeypatch.setitem(
        litellm.model_cost,
        "azure_ai/openai/lit-nested-row",
        {
            "litellm_provider": "azure_ai",
            "mode": "chat",
            "input_cost_per_token": input_rate,
            "output_cost_per_token": output_rate,
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "lit-nested-row",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 5e-06, "output_cost_per_token": 7e-06},
    )
    publish(litellm.model_cost)

    cost: Final = completion_cost(
        completion_response=ModelResponse(
            model="qa-prod-reasoner", usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
        ),
        model="azure_ai/qa-prod-reasoner",
        custom_llm_provider="azure_ai",
        base_model="azure_ai/openai/lit-nested-row",
    )

    assert cost == pytest.approx(1000 * input_rate + 500 * output_rate)


@pytest.mark.parametrize(
    ("message_logging_off", "query_image", "echoes_response"),
    [
        (True, None, False),
        (False, None, True),
        (False, {"type": "base64", "media_type": "image/jpeg", "data": "cXVlcnk="}, False),
    ],
)
def test_cost_failure_for_an_unpriced_response_echoes_only_a_text_search_response_with_message_logging_on(
    message_logging_off: bool,
    query_image: Mapping[str, str] | None,
    echoes_response: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", message_logging_off)
    image_data: Final = "c2VjcmV0LWltYWdlLWJ5dGVz"
    logging_obj: Final = Logging(
        model="",
        messages=[],
        stream=False,
        call_type="avector_store_search",
        start_time=datetime.datetime.now(),
        litellm_call_id="unpriced-search",
        function_id="f",
    )
    logging_obj.model_call_details["query_image"] = query_image

    with pytest.raises(ValueError, match="Model is None") as exc_info:
        completion_cost(
            completion_response={"data": [{"content": [{"source": {"data": image_data}}]}]},
            litellm_logging_obj=logging_obj,
        )

    assert (image_data in str(exc_info.value)) is echoes_response


@pytest.mark.parametrize("model", ["canopylabs/orpheus-3b-0.1-ft", "Qwen/Qwen3-TTS-12Hz-1.7B"])
def test_together_speech_row_priced_per_character_is_not_billed_as_a_chat_size_bucket(model: str) -> None:
    text: Final = "Hello from the cost tracking check."
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(200, content=b"RIFF....WAVE", headers={"content-type": "audio/wav"})
    )

    cost: Final = completion_cost(
        completion_response=response,
        model=f"together_ai/{model}",
        custom_llm_provider="together_ai",
        call_type="speech",
        prompt=text,
    )

    per_character: Final = litellm.model_cost[f"together_ai/{model}"]["input_cost_per_character"]
    assert cost == pytest.approx(litellm.utils.count_characters(text=text) * per_character)


@pytest.mark.parametrize("call_type", ["speech", "aspeech"])
def test_openai_speech_bills_whitespace_characters(call_type: str) -> None:
    text: Final = "Line one of the speech input.\nLine two follows here.\n\tIndented third line ends it."
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(200, content=b"ID3....", headers={"content-type": "audio/mpeg"})
    )

    cost: Final = completion_cost(
        completion_response=response,
        model="tts-1",
        custom_llm_provider="openai",
        call_type=call_type,
        prompt=text,
    )

    per_character: Final = litellm.model_cost["tts-1"]["input_cost_per_character"]
    assert len(text) > litellm.utils.count_characters(text=text)
    assert cost == pytest.approx(len(text) * per_character)


@pytest.mark.parametrize("call_type", ["speech", "aspeech"])
def test_openai_speech_ignores_a_cost_header_from_its_upstream(call_type: str) -> None:
    text: Final = "Speech sent through a gateway that states its own cost."
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(200, content=b"ID3....", headers={"content-type": "audio/mpeg"})
    )
    response.hidden_params["additional_headers"] = {"llm_provider-x-litellm-response-cost": "1000"}

    cost: Final = completion_cost(
        completion_response=response,
        model="tts-1",
        custom_llm_provider="openai",
        call_type=call_type,
        prompt=text,
    )

    assert cost == pytest.approx(len(text) * litellm.model_cost["tts-1"]["input_cost_per_character"])


@pytest.mark.parametrize("provider", ["opencode", None])
def test_opencode_speech_bills_the_cost_opencode_stated(provider: str | None) -> None:
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(200, content=b"ID3....", headers={"content-type": "audio/mpeg"})
    )
    response.hidden_params["additional_headers"] = {"llm_provider-x-litellm-response-cost": 0.125}

    cost: Final = completion_cost(
        completion_response=response,
        model="opencode/kokoro-82m",
        custom_llm_provider=provider,
        call_type="speech",
        prompt="Speech whose cost OpenCode stated.",
    )

    assert cost == 0.125


_JAMBA_ROW: Final = "jamba-1.5-large"
_JAMBA_MESSAGES: Final = [{"role": "user", "content": "hi"}]
_CUSTOM_JAMBA_RATES: Final = {"input_cost_per_token": 1e-03, "output_cost_per_token": 2e-03}


def _jamba_call(model: str, **kwargs: object) -> ModelResponse:
    return cast(
        ModelResponse,
        litellm.completion(model=model, messages=_JAMBA_MESSAGES, mock_response="hello there", **kwargs),
    )


def _billed_at(response: ModelResponse, input_rate: object, output_rate: object) -> float:
    usage: Final = cast(Usage, response.usage)
    return usage.prompt_tokens * cast(float, input_rate) + usage.completion_tokens * cast(float, output_rate)


@pytest.mark.parametrize("model", ["ai21/jamba-1.5-large", "jamba-1.5-large", "ai21_chat/jamba-1.5-large"])
def test_direct_ai21_jamba_calls_are_billed_at_the_catalog_rates(_local_model_cost_map: None, model: str) -> None:
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = _jamba_call(model)
    expected: Final = _billed_at(response, row["input_cost_per_token"], row["output_cost_per_token"])

    assert expected > 0
    assert response._hidden_params["response_cost"] == pytest.approx(expected)
    assert completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.parametrize(
    "registered_key, provider_fields, model",
    [
        pytest.param(
            "ai21/jamba-1.5-large", {"litellm_provider": "ai21_chat"}, "ai21/jamba-1.5-large", id="ai21-key-ai21-chat"
        ),
        pytest.param("ai21/jamba-1.5-large", {"litellm_provider": None}, "ai21/jamba-1.5-large", id="ai21-key-none"),
        pytest.param("ai21/jamba-1.5-large", {}, "ai21/jamba-1.5-large", id="ai21-key-missing"),
        pytest.param(
            "ai21_chat/jamba-1.5-large",
            {"litellm_provider": "ai21_chat"},
            "ai21/jamba-1.5-large",
            id="ai21-chat-key-prefixed-call",
        ),
        pytest.param(
            "ai21_chat/jamba-1.5-large",
            {"litellm_provider": "ai21_chat"},
            "jamba-1.5-large",
            id="ai21-chat-key-bare-call",
        ),
        pytest.param("jamba-1.5-large", {}, "ai21/jamba-1.5-large", id="bare-key-prefixed-call"),
        pytest.param("jamba-1.5-large", {}, "jamba-1.5-large", id="bare-key-bare-call"),
    ],
)
def test_registered_ai21_jamba_prices_beat_the_catalog_rates(
    _local_model_cost_map: None, registered_key: str, provider_fields: Mapping[str, object], model: str
) -> None:
    litellm.register_model(
        {registered_key: {**_CUSTOM_JAMBA_RATES, **provider_fields}},
        persist_across_reloads=False,
        add_to_provider_model_sets=False,
    )
    response: Final = _jamba_call(model)

    assert response._hidden_params["response_cost"] == pytest.approx(
        _billed_at(response, _CUSTOM_JAMBA_RATES["input_cost_per_token"], _CUSTOM_JAMBA_RATES["output_cost_per_token"])
    )


def test_inline_ai21_jamba_prices_bill_the_call_and_the_bare_response_falls_back_to_catalog_rates(
    _local_model_cost_map: None,
) -> None:
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = _jamba_call("ai21/jamba-1.5-large", **_CUSTOM_JAMBA_RATES)

    assert response._hidden_params["response_cost"] == pytest.approx(
        _billed_at(response, _CUSTOM_JAMBA_RATES["input_cost_per_token"], _CUSTOM_JAMBA_RATES["output_cost_per_token"])
    )
    assert completion_cost(completion_response=response) == pytest.approx(
        _billed_at(response, row["input_cost_per_token"], row["output_cost_per_token"])
    )


def test_another_providers_jamba_call_never_bills_the_ai21_row(_local_model_cost_map: None) -> None:
    response: Final = _jamba_call("openai/jamba-1.5-large", api_key="fake-key")

    assert response._hidden_params["response_cost"] is None
    with pytest.raises(litellm.ModelNotMappedError):
        completion_cost(completion_response=response)


@pytest.mark.parametrize(
    "model, ai21_row",
    [
        pytest.param("ai21_chat/jamba-not-a-real-model", None, id="unknown-model"),
        pytest.param(
            "ai21_chat/jamba-rate-free", {"litellm_provider": "ai21", "mode": "chat"}, id="ai21-row-without-rates"
        ),
        pytest.param(
            "ai21_chat/jamba-string-rates",
            {
                "input_cost_per_token": "2e-06",
                "output_cost_per_token": "8e-06",
                "litellm_provider": "ai21",
                "mode": "chat",
            },
            id="ai21-row-with-non-numeric-rates",
        ),
    ],
)
def test_ai21_chat_calls_without_an_ai21_price_keep_the_original_error(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, model: str, ai21_row: Mapping[str, object] | None
) -> None:
    if ai21_row is not None:
        monkeypatch.setitem(litellm.model_cost, model.split("/", 1)[1], dict(ai21_row))
        publish(litellm.model_cost)
    response: Final = _jamba_call(model)

    assert response._hidden_params["response_cost"] is None
    with pytest.raises(litellm.ModelNotMappedError, match="custom_llm_provider=ai21_chat"):
        completion_cost(completion_response=response)


def test_an_ai21_row_with_zero_rates_bills_zero(_local_model_cost_map: None) -> None:
    litellm.register_model(
        {
            "jamba-zero-rate": {
                "input_cost_per_token": 0,
                "output_cost_per_token": 0,
                "litellm_provider": "ai21",
                "mode": "chat",
            }
        },
        persist_across_reloads=False,
        add_to_provider_model_sets=False,
    )
    response: Final = _jamba_call("ai21_chat/jamba-zero-rate")

    assert response._hidden_params["response_cost"] == 0
    assert completion_cost(completion_response=response) == 0


@pytest.mark.parametrize("model", ["ai21/jamba-1.5-large", "jamba-1.5-large", "ai21_chat/jamba-1.5-large"])
def test_text_only_ai21_jamba_cost_is_billed_at_the_catalog_rates(_local_model_cost_map: None, model: str) -> None:
    row: Final = litellm.model_cost[_JAMBA_ROW]
    catalog_rates: Final = CostPerToken(
        input_cost_per_token=row["input_cost_per_token"], output_cost_per_token=row["output_cost_per_token"]
    )

    cost: Final = completion_cost(model=model, prompt="hi there", completion="hello there")

    assert cost > 0
    assert cost == pytest.approx(
        completion_cost(model=model, prompt="hi there", completion="hello there", custom_cost_per_token=catalog_rates)
    )


@pytest.mark.parametrize(
    "discount_config, discount",
    [
        pytest.param({}, 0.0, id="no-discount"),
        pytest.param({"ai21_chat": 0.1}, 0.1, id="provider-discount"),
        pytest.param({"ai21_chat/jamba*": 0.1}, 0.1, id="model-pattern-discount"),
        pytest.param({"ai21/jamba*": 0.1}, 0.0, id="ai21-pattern-never-applies"),
    ],
)
@pytest.mark.parametrize("model", ["ai21/jamba-1.5-large", "jamba-1.5-large", "ai21_chat/jamba-1.5-large"])
def test_text_only_ai21_jamba_cost_applies_the_ai21_chat_discount(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    discount_config: Mapping[str, float],
    discount: float,
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", {})
    undiscounted: Final = completion_cost(model=model, prompt="hi there", completion="hello there")
    monkeypatch.setattr(litellm, "cost_discount_config", dict(discount_config))

    cost: Final = completion_cost(model=model, prompt="hi there", completion="hello there")

    assert undiscounted > 0
    assert cost == pytest.approx(undiscounted * (1 - discount))


@pytest.mark.parametrize("model", ["ai21/jamba-1.5-large", "jamba-1.5-large"])
def test_dict_ai21_jamba_response_without_a_provider_is_billed_at_the_catalog_rates(
    _local_model_cost_map: None, model: str
) -> None:
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = {
        "id": "jamba-dict",
        "model": model,
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }

    assert completion_cost(completion_response=response) == pytest.approx(
        10 * row["input_cost_per_token"] + 20 * row["output_cost_per_token"]
    )


def test_an_explicit_ai21_provider_on_an_ai21_chat_response_is_billed_at_the_catalog_rates(
    _local_model_cost_map: None,
) -> None:
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = _jamba_call("ai21/jamba-1.5-large")

    assert completion_cost(completion_response=response, custom_llm_provider="ai21") == pytest.approx(
        _billed_at(response, row["input_cost_per_token"], row["output_cost_per_token"])
    )


@pytest.mark.parametrize(
    "discount_config, margin_config, discount, margin_percent, margin_fixed",
    [
        pytest.param({}, {}, 0.0, 0.0, 0.0, id="no-adjustment"),
        pytest.param({"ai21_chat": 0.1}, {}, 0.1, 0.0, 0.0, id="provider-discount"),
        pytest.param({"ai21_chat/jamba*": 0.1}, {}, 0.1, 0.0, 0.0, id="model-pattern-discount"),
        pytest.param({}, {"ai21_chat": 0.2}, 0.0, 0.2, 0.0, id="margin-percent"),
        pytest.param({}, {"ai21_chat": {"fixed_amount": 0.001}}, 0.0, 0.0, 0.001, id="margin-fixed"),
        pytest.param(
            {},
            {"ai21_chat": {"percentage": 0.2, "fixed_amount": 0.001}},
            0.0,
            0.2,
            0.001,
            id="margin-percent-and-fixed",
        ),
        pytest.param({"ai21_chat": 0.1}, {"ai21_chat": 0.2}, 0.1, 0.2, 0.0, id="discount-and-margin"),
        pytest.param({}, {"ai21_chat": 0.2, "global": 0.5}, 0.0, 0.2, 0.0, id="provider-margin-beats-global"),
        pytest.param({}, {"global": 0.5}, 0.0, 0.5, 0.0, id="global-margin"),
        pytest.param({"ai21": 0.1}, {"ai21": 0.2}, 0.0, 0.0, 0.0, id="ai21-keyed-config-never-applies"),
    ],
)
def test_catalog_priced_ai21_jamba_calls_apply_the_ai21_chat_adjustments(
    _local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    discount_config: Mapping[str, float],
    margin_config: Mapping[str, object],
    discount: float,
    margin_percent: float,
    margin_fixed: float,
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", dict(discount_config))
    monkeypatch.setattr(litellm, "cost_margin_config", dict(margin_config))
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = _jamba_call("ai21/jamba-1.5-large")
    base: Final = _billed_at(response, row["input_cost_per_token"], row["output_cost_per_token"])
    expected: Final = base * (1 - discount) * (1 + margin_percent) + margin_fixed

    assert response._hidden_params["response_cost"] == pytest.approx(expected)
    assert completion_cost(completion_response=response) == pytest.approx(expected)


def test_catalog_priced_ai21_jamba_cost_breakdown_records_the_ai21_chat_adjustments(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", {"ai21_chat": 0.1})
    monkeypatch.setattr(litellm, "cost_margin_config", {"ai21_chat": 0.2})
    row: Final = litellm.model_cost[_JAMBA_ROW]
    response: Final = _jamba_call("ai21/jamba-1.5-large")
    base: Final = _billed_at(response, row["input_cost_per_token"], row["output_cost_per_token"])
    logging_obj: Final = Logging(
        model="ai21/jamba-1.5-large",
        messages=_JAMBA_MESSAGES,
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="ai21-adjustments",
        function_id="f",
    )

    cost: Final = completion_cost(completion_response=response, litellm_logging_obj=logging_obj)

    breakdown: Final = logging_obj.cost_breakdown
    assert cost == pytest.approx(base * 0.9 * 1.2)
    assert breakdown is not None
    assert breakdown["total_cost"] == pytest.approx(cost)
    assert breakdown["original_cost"] == pytest.approx(base)
    assert breakdown["discount_percent"] == pytest.approx(0.1)
    assert breakdown["discount_amount"] == pytest.approx(base * 0.1)
    assert breakdown["margin_percent"] == pytest.approx(0.2)
    assert breakdown["margin_total_amount"] == pytest.approx(base * 0.9 * 0.2)


_JAMBA_DEPLOYMENT_RATES: Final = {"cheap": (1e-03, 2e-03), "pricey": (3e-03, 4e-03)}


@pytest.mark.parametrize("deployment", list(_JAMBA_DEPLOYMENT_RATES))
def test_router_jamba_deployments_keep_their_own_prices(_local_model_cost_map: None, deployment: str) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "ai21/jamba-1.5-large",
                    "api_key": "fake-key",
                    "input_cost_per_token": input_rate,
                    "output_cost_per_token": output_rate,
                },
            }
            for name, (input_rate, output_rate) in _JAMBA_DEPLOYMENT_RATES.items()
        ]
    )
    response: Final = cast(
        ModelResponse,
        router.completion(model=deployment, messages=_JAMBA_MESSAGES, mock_response="hello there"),
    )

    assert response._hidden_params["response_cost"] == pytest.approx(
        _billed_at(response, *_JAMBA_DEPLOYMENT_RATES[deployment])
    )


_TOKENS_PARITY: Final = Path(__file__).parents[3] / "litellm/rust/crates/cost/fixtures/tokens_parity.json"


def _parity_case(name: str) -> Mapping[str, object]:
    cases: Final = json.loads(_TOKENS_PARITY.read_text())["cases"]
    return next(case for case in cases if case["name"] == name)


def _cost_map_row(case: Mapping[str, object]) -> dict[str, object]:
    """The fixture's row as the cost map writes it: the web search prices sit under ``search_context_cost_per_query``."""
    row: Final = cast(Mapping[str, object], case["row"])
    return {
        **{key: value for key, value in row.items() if not key.startswith("search_context_size_")},
        "litellm_provider": case["provider"],
        "mode": "chat",
        "search_context_cost_per_query": {
            key: value for key, value in row.items() if key.startswith("search_context_size_")
        },
    }


def _billed_usage(case: Mapping[str, object]) -> Usage:
    """A Usage whose billed quantities are the fixture's."""
    billed: Final = cast(Mapping[str, object], case["usage"])
    writes: Final = cast(Mapping[str, int], billed["cache_write"])
    reads: Final = cast(Mapping[str, int], billed["cache_read"])["text"]
    output: Final = cast(Mapping[str, int], billed["output"])["text"]
    prompt_tokens: Final = cast(int, billed["prompt_tokens"])
    web_search: Final = cast(Mapping[str, int] | None, billed.get("web_search"))
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=output,
        total_tokens=prompt_tokens + output,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=reads,
            cache_creation_tokens=writes["default"] + writes["one_hour"],
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=writes["default"], ephemeral_1h_input_tokens=writes["one_hour"]
            ),
        ),
        server_tool_use=None if web_search is None else {"web_search_requests": web_search["requests"]},
        speed=billed.get("speed"),
        inference_geo=billed.get("inference_geo"),
    )


@pytest.mark.parametrize(
    "name",
    [
        "anthropic_cache_mixed",
        "anthropic_speed_fast_geo_us",
        "anthropic_discount_and_fixed_margin",
        "bedrock_claude_platform_geo_us",
        "vertex_regional",
        "azure_ai_plain",
    ],
)
def test_completion_cost_prices_claude_token_calls_in_rust_at_mains_values(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Claude token call on the /v1/messages providers returns the total and stored breakdown main computed for
    the same call."""
    case: Final = _parity_case(name)
    expected: Final = cast(Mapping[str, Mapping[str, float]], case["expected"])
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, cast(str, case["row_key"]): _cost_map_row(case)})
    monkeypatch.setattr(litellm, "cost_discount_config", dict(cast(Mapping[str, float], case["discount"])))
    monkeypatch.setattr(litellm, "cost_margin_config", dict(cast(Mapping[str, object], case["margin"])))
    logging_obj: Final = Logging(
        model=cast(str, case["model"]),
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime.now(),
        litellm_call_id=f"rust-priced-{name}",
        function_id="rust-priced",
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(model=cast(str, case["model"]), usage=_billed_usage(case)),
        model=cast(str, case["model"]),
        custom_llm_provider=cast(str, case["provider"]),
        vertex_location=cast(str | None, case["vertex_location"]),
        litellm_logging_obj=logging_obj,
    )

    stored: Final = expected["breakdown"]
    breakdown: Final = logging_obj.cost_breakdown
    assert cost == expected["total"]
    assert breakdown is not None
    assert (
        breakdown["input_cost"],
        breakdown["output_cost"],
        breakdown["total_cost"],
        breakdown.get("discount_amount", 0.0),
        breakdown.get("margin_total_amount", 0.0),
    ) == (
        stored["input_cost"],
        stored["output_cost"],
        stored["total_cost"],
        stored["discount_amount"],
        stored["margin_total_amount"],
    )


def test_completion_cost_falls_back_to_python_for_a_provider_rust_does_not_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call the Rust core leaves to Python, here an OpenAI model, still prices at its row's rates."""
    row: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "openai-probe-model": row})

    cost: Final = completion_cost(
        completion_response=ModelResponse(
            model="openai-probe-model", usage=Usage(prompt_tokens=10, completion_tokens=5)
        ),
        model="openai-probe-model",
        custom_llm_provider="openai",
    )

    assert cost == pytest.approx(10 * 1e-6 + 5 * 2e-6)


def _claude_response(
    hidden_params: Mapping[str, object] | None = None,
    annotations: Sequence[Mapping[str, object]] | None = None,
    prompt_details: PromptTokensDetailsWrapper | None = None,
) -> ModelResponse:
    response: Final = ModelResponse(
        model="claude-opus-5-5",
        choices=[{"message": {"role": "assistant", "content": "hi", "annotations": annotations}}],
        usage=Usage(prompt_tokens=1000, completion_tokens=200, prompt_tokens_details=prompt_details),
    )
    response.hidden_params = {**response.hidden_params, **(hidden_params or {})}
    return response


def _rust_priced(
    response: ModelResponse,
    tools_params: StandardBuiltInToolsParams | None = None,
    reported_cost_applies: bool = False,
) -> float | None:
    from litellm.cost.shared.rust_pricing import rust_priced_cost

    return rust_priced_cost(
        completion_response=response,
        model="claude-opus-5-5",
        call_type="completion",
        custom_llm_provider="anthropic",
        usage=response.usage,
        region_name=None,
        base_model=None,
        custom_pricing=None,
        router_model_id=None,
        invoked_model_id=None,
        service_tier=None,
        data_residency=None,
        vertex_location=None,
        standard_built_in_tools_params=tools_params,
        litellm_logging_obj=None,
        reported_cost_applies=reported_cost_applies,
    )


def test_rust_prices_the_plain_claude_call_the_deferral_cases_vary(local_model_cost_map: None) -> None:
    priced: Final = _rust_priced(_claude_response())

    assert priced is not None and priced > 0


def test_rust_bills_a_price_edited_in_place_on_the_next_call(local_model_cost_map: None) -> None:
    row: Final = cast(dict[str, object], published()["claude-opus-5-5"])
    input_rate: Final = row["input_cost_per_token"]
    assert isinstance(input_rate, float)
    before: Final = _rust_priced(_claude_response())

    row["input_cost_per_token"] = 2 * input_rate
    try:
        after: Final = _rust_priced(_claude_response())
    finally:
        row["input_cost_per_token"] = input_rate

    assert before is not None and after is not None
    assert math.isclose(after - before, 1000 * input_rate, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("response", "tools_params", "reported_cost_applies"),
    [
        pytest.param(
            _claude_response(hidden_params={"custom_llm_provider": "bedrock"}), None, False, id="hidden-provider"
        ),
        pytest.param(
            _claude_response(annotations=[{"type": "url_citation", "url_citation": {"url": "https://example.com"}}]),
            None,
            False,
            id="url-citation",
        ),
        pytest.param(
            _claude_response(prompt_details=PromptTokensDetailsWrapper(web_search_requests=1)),
            None,
            False,
            id="prompt-details-web-search",
        ),
        pytest.param(_claude_response(), {"file_search": {"type": "file_search"}}, False, id="file-search-tool"),
        pytest.param(_claude_response(hidden_params={"model": "azure-model-router"}), None, False, id="model-router"),
        pytest.param(_claude_response(hidden_params={"upstream_usage_cost": 0.5}), None, True, id="provider-billed"),
    ],
)
def test_completion_cost_leaves_to_python_a_claude_call_main_prices_another_way(
    local_model_cost_map: None,
    response: ModelResponse,
    tools_params: StandardBuiltInToolsParams | None,
    reported_cost_applies: bool,
) -> None:
    assert _rust_priced(response, tools_params, reported_cost_applies) is None


_ROW_INPUT_RATE: Final = 1e-06
_ROW_WRITE_RATE: Final = 1.25e-06
_ROW_OUTPUT_RATE: Final = 5e-06


@pytest.mark.parametrize("custom_llm_provider", ["anthropic", "bedrock"])
@pytest.mark.parametrize(
    ("input_rate", "listed_one_hour_rate", "billed_one_hour_rate"),
    [
        pytest.param(_ROW_INPUT_RATE, None, 2 * _ROW_INPUT_RATE, id="unlisted-bills-twice-the-input"),
        pytest.param(_ROW_INPUT_RATE, 3e-06, 3e-06, id="listed-keeps-its-own-price"),
        pytest.param(0.0, None, 1.6 * _ROW_WRITE_RATE, id="free-input-bills-the-one-hour-premium-over-the-write-rate"),
    ],
)
def test_completion_cost_bills_a_one_hour_write_the_row_has_no_price_for_at_the_published_premium(
    custom_llm_provider: str, input_rate: float, listed_one_hour_rate: float | None, billed_one_hour_rate: float
) -> None:
    model: Final = "litellm-test-claude-one-hour-write"
    row: Final = ModelInfo(
        key=model,
        litellm_provider=custom_llm_provider,
        mode="chat",
        input_cost_per_token=input_rate,
        output_cost_per_token=_ROW_OUTPUT_RATE,
        cache_creation_input_token_cost=_ROW_WRITE_RATE,
        cache_creation_input_token_cost_above_1hr=listed_one_hour_rate,
    )
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=0,
            cache_creation_tokens=600,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=200, ephemeral_1h_input_tokens=400
            ),
        ),
    )

    cost: Final = completion_cost(
        completion_response=ModelResponse(model=model, usage=usage),
        model=model,
        custom_llm_provider=custom_llm_provider,
        custom_pricing=True,
        requested_model_info_override=row,
    )

    assert cost == pytest.approx(
        400 * input_rate + 200 * _ROW_WRITE_RATE + 400 * billed_one_hour_rate + 100 * _ROW_OUTPUT_RATE
    )


def _anthropic_refusal_usage(output_tokens: int, usage_cost: float | None = None) -> Usage:
    return Usage(
        prompt_tokens=6192,
        completion_tokens=output_tokens,
        total_tokens=6192 + output_tokens,
        cost=usage_cost,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=0,
            cache_creation_tokens=6179,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=6179
            ),
        ),
    )


def _refusal_stop_fields(category: str | None) -> dict[str, object]:
    return {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": category, "explanation": None}}


def _refused_chat_completion(
    stop_fields: Mapping[str, object], output_tokens: int, usage_cost: float | None = None
) -> ModelResponse:
    return ModelResponse(
        model="claude-fable-5-1",
        choices=[
            Choices(
                finish_reason="content_filter",
                message=Message(role="assistant", content=None, provider_specific_fields=dict(stop_fields)),
            )
        ],
        usage=_anthropic_refusal_usage(output_tokens, usage_cost),
    )


def _refused_chat_completion_dict(stop_fields: Mapping[str, object], output_tokens: int) -> dict[str, object]:
    return _refused_chat_completion(stop_fields, output_tokens).model_dump()


def _refused_messages_body(stop_fields: Mapping[str, object], output_tokens: int) -> dict[str, object]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5-1",
        "content": [],
        **stop_fields,
        "usage": {
            "input_tokens": 13,
            "cache_creation_input_tokens": 6179,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6179},
            "output_tokens": output_tokens,
        },
    }


@pytest.mark.parametrize(
    ("routed_provider", "billed"),
    [
        pytest.param("azure_ai", True, id="another-platform-priced-as-anthropic"),
        pytest.param("anthropic", False, id="anthropic-priced-as-anthropic"),
    ],
)
def test_completion_cost_reads_a_refusal_by_the_routed_provider_not_the_pricing_provider(
    local_model_cost_map: None, routed_provider: str, billed: bool
) -> None:
    cost: Final = completion_cost(
        completion_response=_refused_messages_body(_refusal_stop_fields("cyber"), 0),
        model="claude-fable-5-1",
        custom_llm_provider=routed_provider,
        pricing_provider="anthropic",
        call_type="anthropic_messages",
    )

    assert (cost > 0) == billed


def test_completion_cost_charges_a_refusal_that_followed_another_attempt(local_model_cost_map: None) -> None:
    attempt: Final = {"input_tokens": 13, "cache_creation_input_tokens": 6179, "output_tokens": 0}
    body: Final = _refused_messages_body(_refusal_stop_fields("cyber"), 0)
    usage: Final = body["usage"]
    assert isinstance(usage, dict)

    cost: Final = completion_cost(
        completion_response={
            **body,
            "usage": {
                **usage,
                "iterations": [{"type": "message", **attempt}, {"type": "fallback_message", **attempt}],
            },
        },
        model="claude-fable-5-1",
        custom_llm_provider="anthropic",
        call_type="anthropic_messages",
    )

    assert cost > 0


# Billed categories per https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#how-refusals-are-billed
# as read on 2026-11-26: a refusal before any output is billed only for bio, frontier_llm and reasoning_extraction.
@pytest.mark.parametrize(
    ("stop_fields", "output_tokens", "provider", "billed"),
    [
        pytest.param(_refusal_stop_fields("cyber"), 0, "anthropic", False, id="cyber"),
        pytest.param(_refusal_stop_fields("general_harms"), 0, "anthropic", False, id="general-harms"),
        pytest.param(_refusal_stop_fields(None), 0, "anthropic", False, id="no-named-category"),
        pytest.param({"stop_reason": "refusal"}, 0, "anthropic", False, id="no-stop-details"),
        pytest.param(_refusal_stop_fields("bio"), 0, "anthropic", True, id="bio"),
        pytest.param(_refusal_stop_fields("frontier_llm"), 0, "anthropic", True, id="frontier-llm"),
        pytest.param(_refusal_stop_fields("reasoning_extraction"), 0, "anthropic", True, id="reasoning-extraction"),
        pytest.param(_refusal_stop_fields("cyber"), 7, "anthropic", True, id="after-partial-output"),
        pytest.param({}, 0, "anthropic", True, id="not-a-refusal"),
        pytest.param(_refusal_stop_fields("cyber"), 0, "bedrock", True, id="another-platform"),
        pytest.param(_refusal_stop_fields("cyber"), 0, None, False, id="provider-read-from-the-model"),
        pytest.param(_refusal_stop_fields("bio"), 0, None, True, id="bio-with-provider-read-from-the-model"),
    ],
)
@pytest.mark.parametrize(
    ("build_response", "call_type"),
    [
        pytest.param(_refused_chat_completion, "acompletion", id="chat-completion"),
        pytest.param(_refused_chat_completion_dict, "acompletion", id="chat-completion-as-a-dict"),
        pytest.param(_refused_messages_body, "anthropic_messages", id="messages-body"),
    ],
)
def test_completion_cost_charges_an_anthropic_refusal_only_where_anthropic_bills_it(
    local_model_cost_map: None,
    build_response: Callable[[Mapping[str, object], int], object],
    call_type: Literal["acompletion", "anthropic_messages"],
    stop_fields: Mapping[str, object],
    output_tokens: int,
    provider: str | None,
    billed: bool,
) -> None:
    cost: Final = completion_cost(
        completion_response=build_response(stop_fields, output_tokens),
        model="anthropic.claude-fable-5-1" if provider == "bedrock" else "claude-fable-5-1",
        custom_llm_provider=provider,
        call_type=call_type,
    )

    assert (cost > 0) == billed


_REFUSAL_MARGIN: Final = 0.001


@pytest.mark.parametrize(
    ("usage_cost", "opted_in_cost"),
    [
        pytest.param(_REPORTED_COST, _REPORTED_COST + _REFUSAL_MARGIN, id="positive"),
        pytest.param(0.0, 0.0, id="zero"),
        pytest.param(None, 0.0, id="absent"),
        pytest.param(-_REPORTED_COST, 0.0, id="negative"),
    ],
)
@pytest.mark.parametrize("bill_provider_reported_cost", (True, False), ids=("opted-in", "not-opted-in"))
def test_an_unbilled_anthropic_refusal_bills_only_a_positive_cost_reported_to_an_opted_in_deployment(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    usage_cost: float | None,
    opted_in_cost: float,
    bill_provider_reported_cost: bool,
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": _REFUSAL_MARGIN}})

    cost: Final = completion_cost(
        completion_response=_refused_chat_completion(_refusal_stop_fields("cyber"), 0, usage_cost),
        model="claude-fable-5-1",
        custom_llm_provider="anthropic",
        call_type="acompletion",
        litellm_logging_obj=_deployment_logging_obj(bill_provider_reported_cost),
    )

    assert cost == pytest.approx(opted_in_cost if bill_provider_reported_cost else 0.0)


@pytest.mark.parametrize(
    "reported_cost",
    [pytest.param(str(_REPORTED_COST), id="numeric-text"), pytest.param(10**400, id="oversized-integer")],
)
def test_an_unbilled_anthropic_refusal_ignores_a_malformed_cost_reported_to_an_opted_in_deployment(
    local_model_cost_map: None, reported_cost: str | int
) -> None:
    body: Final = _refused_chat_completion_dict(_refusal_stop_fields("cyber"), 0)
    usage: Final = TypeAdapter(dict[str, object]).validate_python(body["usage"])

    cost: Final = completion_cost(
        completion_response={**body, "usage": {**usage, "cost": reported_cost}},
        model="claude-fable-5-1",
        custom_llm_provider="anthropic",
        call_type="acompletion",
        litellm_logging_obj=_deployment_logging_obj(True),
    )

    assert cost == 0.0


def _refused_anthropic_stream(usage_cost: float) -> bytes:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_refused_stream",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5-1",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 13, "cache_creation_input_tokens": 6179, "output_tokens": 0},
            },
        },
        {
            "type": "message_delta",
            "delta": {**_refusal_stop_fields("cyber"), "stop_sequence": None},
            "usage": {"output_tokens": 0, "cost": usage_cost},
        },
        {"type": "message_stop"},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


@pytest.mark.asyncio
async def test_a_streamed_anthropic_refusal_bills_the_cost_reported_to_an_opted_in_deployment(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        upstream.post("http://gateway.test/v1/messages").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_refused_anthropic_stream(_REPORTED_COST)
            )
        )
        stream: Final = await litellm.acompletion(
            model="anthropic/claude-fable-5-1",
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://gateway.test",
            api_key="test-key",
            stream=True,
            stream_options={"include_usage": True},
            bill_provider_reported_cost=True,
        )
        usage_chunks: Final = [chunk.usage async for chunk in stream if getattr(chunk, "usage", None) is not None]

    assert stream._hidden_params["response_cost"] == pytest.approx(_REPORTED_COST)
    assert usage_chunks[-1].cost == pytest.approx(_REPORTED_COST), usage_chunks[-1]


@pytest.mark.parametrize("provider", ["azure_ai", "openai", "openrouter"])
@pytest.mark.parametrize("service_tier,multiplier", [(None, 1), ("priority", 2)])
def test_chat_calculator_prices_cached_tokens_at_the_served_tier(
    monkeypatch: pytest.MonkeyPatch, provider: str, service_tier: str | None, multiplier: int
) -> None:
    model: Final = f"{provider}/test-chat"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            model: {
                "litellm_provider": provider,
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.004,
                "cache_read_input_token_cost": 0.0001,
                "input_cost_per_token_priority": 0.002,
                "output_cost_per_token_priority": 0.008,
                "cache_read_input_token_cost_priority": 0.0002,
            }
        },
    )
    cost: Final = cost_per_token(
        model=model,
        custom_llm_provider=provider,
        usage_object=Usage(prompt_tokens=200, completion_tokens=30, prompt_tokens_details={"cached_tokens": 50}),
        service_tier=service_tier,
    )

    assert cost == pytest.approx(((150 * 0.001 + 50 * 0.0001) * multiplier, 30 * 0.004 * multiplier))


def test_legacy_cost_calculator_import_path_prices_like_the_top_level_functions() -> None:
    from litellm.cost_calculator import completion_cost, cost_per_token, response_cost_calculator

    model = "gpt-4o"
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response = ModelResponse(model=model, usage=usage)

    prompt_cost, completion_cost_usd = cost_per_token(model=model, prompt_tokens=1000, completion_tokens=500)
    assert (prompt_cost, completion_cost_usd) == litellm.cost_per_token(
        model=model, prompt_tokens=1000, completion_tokens=500
    )
    assert prompt_cost > 0
    assert completion_cost_usd > 0

    total = completion_cost(completion_response=response, model=model)
    assert total == litellm.completion_cost(completion_response=response, model=model)
    assert total == prompt_cost + completion_cost_usd
    assert (
        response_cost_calculator(
            response_object=response,
            model=model,
            custom_llm_provider="openai",
            call_type="completion",
            optional_params={},
        )
        == total
    )


def _agent_or_tool_logging(call_type: str, **model_call_details: object) -> Logging:
    logging_obj: Final = Logging(
        model="",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="cost-route-test",
        function_id="cost-route-test",
    )
    logging_obj.model_call_details.update(model_call_details)
    return logging_obj


def _a2a_refusal_shaped_response() -> LiteLLMSendMessageResponse:
    return LiteLLMSendMessageResponse(
        id="1",
        result={"kind": "message"},
        usage={"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100, "cost": 9.0},
        stop_reason="refusal",
    )


_A2A_USAGE: Final = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)


@pytest.mark.parametrize("call_type", ["send_message", "asend_message", None])
@pytest.mark.parametrize(
    ("model_call_details", "expected"),
    [
        ({"response_cost": 0.42, "litellm_params": {"cost_per_query": 0.07}}, 0.42),
        ({"litellm_params": {"cost_per_query": 0.07, "input_cost_per_token": 0.001}, "usage": _A2A_USAGE}, 0.07),
        (
            {"litellm_params": {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, "usage": _A2A_USAGE},
            100 * 0.001 + 50 * 0.002,
        ),
        ({"litellm_params": {}}, 0.0),
    ],
)
@pytest.mark.parametrize("provider", [None, "a2a_agent", "anthropic"])
def test_a2a_call_is_priced_from_the_agent_rates_without_a_model(
    call_type: str | None, model_call_details: dict[str, object], expected: float, provider: str | None
) -> None:
    cost: Final = completion_cost(
        completion_response=_a2a_refusal_shaped_response(),
        model=None,
        call_type=call_type,
        custom_llm_provider=provider,
        litellm_logging_obj=_agent_or_tool_logging("asend_message", **model_call_details),
    )

    assert cost == pytest.approx(expected)


_MCP_COST_INFO: Final = {"default_cost_per_query": 0.01, "tool_name_to_cost_per_query": {"search_web": 0.05}}


@pytest.mark.parametrize(
    ("model_call_details", "expected"),
    [
        ({"response_cost": 0.33, "mcp_tool_call_metadata": {"name": "search_web"}}, 0.33),
        ({"mcp_tool_call_metadata": {"name": "search_web", "mcp_server_cost_info": _MCP_COST_INFO}}, 0.05),
        ({"mcp_tool_call_metadata": {"name": "other_tool", "mcp_server_cost_info": _MCP_COST_INFO}}, 0.01),
        ({"mcp_tool_call_metadata": {"name": "search_web"}}, 0.0),
    ],
)
@pytest.mark.parametrize(
    "tool_result",
    [
        None,
        {"content": [{"type": "text", "text": "hi"}], "isError": False},
        {"usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12, "cost": 9.0}},
    ],
)
@pytest.mark.parametrize("provider", [None, "anthropic"])
def test_mcp_tool_call_is_priced_from_the_server_rates(
    model_call_details: dict[str, object], expected: float, tool_result: object, provider: str | None
) -> None:
    cost: Final = completion_cost(
        completion_response=tool_result,
        model="MCP: search_web",
        call_type="call_mcp_tool",
        custom_llm_provider=provider,
        litellm_logging_obj=_agent_or_tool_logging("call_mcp_tool", **model_call_details),
    )

    assert cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("call_type", "response"),
    [
        ("send_message", None),
        ("asend_message", "agent reply"),
        ("call_mcp_tool", None),
        ("call_mcp_tool", {"content": [], "isError": False}),
    ],
)
def test_a2a_and_mcp_calls_with_no_model_to_resolve_still_raise(call_type: str, response: object) -> None:
    logging_obj: Final = _agent_or_tool_logging(call_type, response_cost=0.42)

    with pytest.raises(ValueError, match="Model is None"):
        completion_cost(completion_response=response, model=None, call_type=call_type, litellm_logging_obj=logging_obj)


@pytest.mark.parametrize("call_type", ["asend_message", "call_mcp_tool"])
@pytest.mark.parametrize("completion", [("ok", "then"), b"ok", {"a": 1}, 5])
def test_a2a_and_mcp_calls_count_the_completion_as_given_and_raise_on_an_unsupported_type(
    call_type: str, completion: object
) -> None:
    with pytest.raises(UnboundLocalError, match="text_to_count"):
        completion_cost(model="gpt-4o", call_type=call_type, completion=completion)  # pyright: ignore[reportArgumentType]  # an unsupported type is the case


@pytest.mark.parametrize("call_type", ["send_message", "call_mcp_tool"])
def test_anthropic_refusal_with_no_output_stays_unbilled_on_a2a_and_mcp_calls(call_type: str) -> None:
    refusal: Final = {
        "stop_reason": "refusal",
        "usage": {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9},
    }

    cost: Final = completion_cost(
        completion_response=refusal,
        model="claude-sonnet-4-5",
        call_type=call_type,
        custom_llm_provider="anthropic",
        litellm_logging_obj=_agent_or_tool_logging(call_type, response_cost=0.42),
    )

    assert cost == 0.0


@pytest.mark.parametrize("call_type", ["send_message", "call_mcp_tool"])
def test_cache_hit_and_header_stated_cost_come_before_the_a2a_and_mcp_routes(call_type: str) -> None:
    response: Final = _a2a_refusal_shaped_response()
    response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": "0.9"}}
    logging_obj: Final = _agent_or_tool_logging(call_type, response_cost=0.42)

    assert completion_cost(completion_response=response, call_type=call_type, litellm_logging_obj=logging_obj) == 0.9
    assert (
        completion_cost(
            completion_response=response, call_type=call_type, litellm_logging_obj=logging_obj, cache_hit=True
        )
        == 0.0
    )


def test_call_type_without_a_route_is_still_priced_by_tokens() -> None:
    response: Final = ModelResponse(
        model="gpt-4o", usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    )
    logging_obj: Final = _agent_or_tool_logging("completion", response_cost=0.42)

    cost: Final = completion_cost(
        completion_response=response,
        model="gpt-4o",
        call_type=cast("Literal['completion']", "a_call_type_added_later"),
        litellm_logging_obj=logging_obj,
    )

    assert cost == completion_cost(completion_response=response, model="gpt-4o", call_type="completion")
    assert cost > 0


def _search_response(**hidden_params: object) -> SearchResponse:
    response: Final = SearchResponse(results=[SearchResult(title="t", url="https://example.com", snippet="s")])
    response._hidden_params = dict(hidden_params)
    return response


@pytest.mark.parametrize("call_type", ["search", "asearch"])
@pytest.mark.parametrize(
    ("model", "provider", "response", "priced_as"),
    [
        ("perplexity/search", "perplexity", None, "perplexity/search"),
        ("perplexity-search", "perplexity", None, "perplexity/search"),
        ("perplexity/search", None, None, "perplexity/search"),
        ("perplexity/search", None, _search_response(), "perplexity/search"),
        ("search", "serper", _search_response(custom_llm_provider="perplexity"), "perplexity/search"),
        ("search", None, _search_response(custom_llm_provider="serper"), "serper/search"),
    ],
)
def test_search_call_is_priced_per_query_from_the_provider_search_entry(
    _local_model_cost_map: None,
    call_type: Literal["search", "asearch"],
    model: str,
    provider: str | None,
    response: SearchResponse | None,
    priced_as: str,
) -> None:
    logging_obj: Final = _agent_or_tool_logging(call_type)
    per_query: Final = litellm.model_cost[priced_as]["input_cost_per_query"]

    cost: Final = completion_cost(
        completion_response=response,
        model=model,
        custom_llm_provider=provider,
        call_type=call_type,
        optional_params={"query": ["a", "b", "c"]},
        litellm_logging_obj=logging_obj,
    )

    assert per_query > 0
    assert cost == pytest.approx(3 * per_query)
    assert logging_obj.cost_breakdown["input_cost"] == pytest.approx(3 * per_query)
    assert logging_obj.cost_breakdown["output_cost"] == 0.0
    assert logging_obj.cost_breakdown["total_cost"] == pytest.approx(3 * per_query)


def test_search_call_applies_the_provider_discount_to_the_query_price(
    _local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cost_discount_config", {"perplexity": 0.25})
    per_query: Final = litellm.model_cost["perplexity/search"]["input_cost_per_query"]

    cost: Final = completion_cost(
        completion_response=_search_response(custom_llm_provider="perplexity"),
        model="perplexity/search",
        call_type="asearch",
        optional_params={"query": "a"},
    )

    assert cost == pytest.approx(per_query * 0.75)


@pytest.mark.parametrize("model", [None, "search-tool-with-no-price"])
def test_search_call_with_no_priced_model_raises(_local_model_cost_map: None, model: str | None) -> None:
    with pytest.raises(Exception, match=r"Model is None|isn't mapped"):
        completion_cost(completion_response=None, model=model, call_type="asearch", optional_params={"query": "a"})


def test_cache_hit_and_header_stated_cost_come_before_the_search_route(_local_model_cost_map: None) -> None:
    response: Final = _search_response(additional_headers={"llm_provider-x-litellm-response-cost": "0.9"})

    def cost(*, cache_hit: bool) -> float:
        return completion_cost(
            completion_response=response,
            model="perplexity/search",
            custom_llm_provider="perplexity",
            call_type="asearch",
            cache_hit=cache_hit,
        )

    assert cost(cache_hit=False) == 0.9
    assert cost(cache_hit=True) == 0.0


@pytest.mark.parametrize(
    ("call_type", "model", "model_call_details"),
    [
        ("asend_message", "a2a_agent/helper", {"litellm_params": {"cost_per_query": 0.07}}),
        (
            "call_mcp_tool",
            "MCP: search_web",
            {"mcp_tool_call_metadata": {"name": "search_web", "mcp_server_cost_info": _MCP_COST_INFO}},
        ),
    ],
)
@pytest.mark.parametrize(
    "unreadable_usage",
    [
        {"prompt_tokens": 1, "prompt_tokens_details": "cached"},
        {"input_tokens": "many", "output_tokens": "few"},
        "1 token",
        [1, 2],
    ],
)
def test_agent_or_tool_call_with_unreadable_usage_is_not_priced(
    call_type: str, model: str, model_call_details: dict[str, object], unreadable_usage: object
) -> None:
    with pytest.raises((TypeError, AttributeError, ValidationError)):
        completion_cost(
            completion_response={"usage": unreadable_usage},
            model=model,
            call_type=call_type,
            litellm_logging_obj=_agent_or_tool_logging(call_type, **model_call_details),
        )


class _ProviderUsageWithUnreadableDetails(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 1
    completion_tokens: int = 2
    total_tokens: int = 3
    prompt_tokens_details: str = "cached"


class _ResponseWithProviderUsage(BaseModel):
    usage: object


@pytest.mark.parametrize(
    ("call_type", "model", "model_call_details", "expected"),
    [
        ("asend_message", "a2a_agent/helper", {"litellm_params": {"cost_per_query": 0.07}}, 0.07),
        (
            "call_mcp_tool",
            "MCP: search_web",
            {"mcp_tool_call_metadata": {"name": "search_web", "mcp_server_cost_info": _MCP_COST_INFO}},
            0.05,
        ),
    ],
)
def test_agent_or_tool_call_is_priced_once_a_second_read_normalizes_the_provider_usage(
    call_type: str, model: str, model_call_details: dict[str, object], expected: float
) -> None:
    cost: Final = completion_cost(
        completion_response=_ResponseWithProviderUsage(usage=_ProviderUsageWithUnreadableDetails()),
        model=model,
        call_type=call_type,
        litellm_logging_obj=_agent_or_tool_logging(call_type, **model_call_details),
    )

    assert cost == pytest.approx(expected)


_AGENT_OR_TOOL_CALLS: Final = (
    ("asend_message", {"litellm_params": {"cost_per_query": 0.07}}, 0.07),
    (
        "call_mcp_tool",
        {"mcp_tool_call_metadata": {"name": "search_web", "mcp_server_cost_info": _MCP_COST_INFO}},
        0.05,
    ),
)


@pytest.mark.parametrize(("call_type", "model_call_details", "_fee"), _AGENT_OR_TOOL_CALLS)
def test_agent_or_tool_call_without_a_response_is_not_priced_when_its_messages_cannot_be_counted(
    call_type: str, model_call_details: dict[str, object], _fee: float
) -> None:
    with pytest.raises(TypeError, match="Invalid message type"):
        completion_cost(
            model="gpt-4o-mini",
            call_type=call_type,
            messages=[1, 2],
            litellm_logging_obj=_agent_or_tool_logging(call_type, **model_call_details),
        )


def test_tool_call_is_not_priced_when_its_usage_only_reads_on_a_candidate_without_a_model() -> None:
    with pytest.raises(ValueError, match="Model is None"):
        completion_cost(
            completion_response=_ResponseWithProviderUsage(usage=_ProviderUsageWithUnreadableDetails()),
            base_model="gpt-4o",
            call_type="call_mcp_tool",
            litellm_logging_obj=_agent_or_tool_logging("call_mcp_tool", **_AGENT_OR_TOOL_CALLS[1][1]),
        )


class _UsageReadOnlyThroughGet:
    def get(self, key: str, default: object = None) -> object:
        return {"prompt_tokens": 10, "completion_tokens": 5}.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in ("prompt_tokens", "completion_tokens")


@pytest.mark.parametrize(("call_type", "model_call_details", "fee"), _AGENT_OR_TOOL_CALLS)
def test_agent_or_tool_call_is_priced_when_its_usage_is_read_only_through_get(
    call_type: str, model_call_details: dict[str, object], fee: float
) -> None:
    cost: Final = completion_cost(
        completion_response={"model": "gpt-4o-mini", "usage": _UsageReadOnlyThroughGet()},
        model="gpt-4o-mini",
        call_type=call_type,
        litellm_logging_obj=_agent_or_tool_logging(call_type, **model_call_details),
    )

    assert cost == pytest.approx(fee)


def test_chat_call_is_priced_from_a_usage_read_only_through_get(local_model_cost_map: None) -> None:
    rates: Final = litellm.model_cost["gpt-4o-mini"]

    cost: Final = completion_cost(
        completion_response={"model": "gpt-4o-mini", "usage": _UsageReadOnlyThroughGet()},
        model="gpt-4o-mini",
        call_type="completion",
    )

    assert cost == pytest.approx(10 * rates["input_cost_per_token"] + 5 * rates["output_cost_per_token"])


async def test_router_huggingface_rerank_bills_the_deployment_query_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    per_query_price: Final = 0.001
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "rerank",
                "litellm_params": {
                    "model": "huggingface/tei-reranker",
                    "api_base": "http://tei.test",
                    "input_cost_per_query": per_query_price,
                },
            }
        ]
    )

    with respx.mock() as tei:
        tei.post(host="tei.test").mock(return_value=httpx.Response(200, json=[{"index": 0, "score": 0.9}]))
        response: Final = await router.arerank(model="rerank", query="capital of France", documents=["Paris"])

    assert response._hidden_params["response_cost"] == pytest.approx(per_query_price)


def test_huggingface_row_with_only_unset_prices_keeps_the_free_chat_default(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "huggingface/tei-shared"
    monkeypatch.setitem(
        litellm.model_cost, model, {"litellm_provider": "huggingface", "input_cost_per_query": None, "mode": None}
    )

    with respx.mock() as http:
        http.get(host="huggingface.co").mock(return_value=httpx.Response(404))
        info: Final = litellm.get_model_info(model)

    assert (info["mode"], info["input_cost_per_token"]) == ("chat", 0)


async def test_router_huggingface_embedding_bills_the_deployment_token_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    per_token_price: Final = 0.00001

    with respx.mock(assert_all_called=False) as http:
        http.get(host="huggingface.co").mock(return_value=httpx.Response(404))
        http.post(host="tei.test").mock(return_value=httpx.Response(200, json=[[0.1, 0.2]]))
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "embed",
                    "litellm_params": {
                        "model": "huggingface/tei-embedder",
                        "api_base": "http://tei.test",
                        "input_type": "feature-extraction",
                        "input_cost_per_token": per_token_price,
                    },
                }
            ]
        )
        response: Final = await router.aembedding(model="embed", input=["Paris is the capital of France"])
        string_response: Final = await router.aembedding(model="embed", input="Paris is the capital of France")

    assert response.usage.prompt_tokens > 0
    assert string_response.usage.prompt_tokens == response.usage.prompt_tokens
    assert response._hidden_params["response_cost"] == pytest.approx(response.usage.prompt_tokens * per_token_price)


def test_claude_subscription_does_not_charge_anthropic_api_token_prices() -> None:
    assert cost_per_token(
        model="claude-sonnet-5-5",
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        prompt_tokens=1000,
        completion_tokens=100,
    ) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("signals", "api_rates", "billable"),
    (
        ({}, False, False),
        ({"status": "allowed"}, False, False),
        ({"status": "allowed", "overage-status": "allowed"}, False, False),
        ({"overage-in-use": "true"}, False, True),
        ({"status": "rejected", "overage-status": "allowed_warning"}, False, True),
        ({"status": "allowed"}, True, True),
    ),
)
def test_claude_subscription_reports_overage_and_respects_api_rate_reporting(
    signals: Mapping[str, str], api_rates: bool, billable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "price_subscriptions_at_api_rates", api_rates)
    model: Final = "claude-sonnet-5-5"
    api_cost: Final = cost_per_token(
        model=model, custom_llm_provider="anthropic", prompt_tokens=1000, completion_tokens=100
    )
    assert sum(api_cost) > 0
    expected: Final = api_cost if billable else (0.0, 0.0)
    headers: Final = {f"anthropic-ratelimit-unified-{key}": value for key, value in signals.items()}
    response: Final = litellm.ModelResponse(model=model)
    response._hidden_params["additional_headers"] = {f"llm_provider-{key}": value for key, value in headers.items()}
    assert cost_per_token(
        model=f"anthropic/{model}",
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        prompt_tokens=1000,
        completion_tokens=100,
        response=response,
    ) == pytest.approx(expected)

    logger: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="subscription",
        function_id="subscription",
    )
    logger.update_environment_variables(
        model=model,
        optional_params={},
        custom_llm_provider="anthropic",
        litellm_params={"anthropic_auth_type": "claude_subscription"},
    )
    logger.model_call_details["response_headers"] = headers
    body: Final = {
        "id": "msg_subscription",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    }
    assert logger.response_cost_calculator(result=body) == pytest.approx(sum(expected))


def test_claude_subscription_preserves_explicit_prices() -> None:
    model: Final = "claude-sonnet-5-5"
    response: Final = ModelResponse(
        model=model, usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
    )
    response._hidden_params.update({"custom_llm_provider": "anthropic", "anthropic_auth_type": "claude_subscription"})
    row: Final = ModelInfo(
        key=model, litellm_provider="anthropic", mode="chat", input_cost_per_token=0.001, output_cost_per_token=0.002
    )
    assert completion_cost(completion_response=response) == 0
    assert completion_cost(
        completion_response=response,
        custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
    ) == pytest.approx(1.2)
    assert completion_cost(completion_response=response, requested_model_info_override=row) == pytest.approx(1.2)
    assert cost_per_token(
        model=model,
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        prompt_tokens=1000,
        completion_tokens=100,
        custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
    ) == pytest.approx((1.0, 0.2))
    assert cost_per_token(
        model=model,
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        prompt_tokens=1000,
        completion_tokens=100,
        requested_model_info_override=row,
    ) == pytest.approx((1.0, 0.2))
    assert cost_per_token(
        model=model,
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        response_time_ms=2000,
        custom_cost_per_second=0.25,
    ) == pytest.approx((0.0, 0.5))


def test_claude_subscription_logger_uses_per_call_prices() -> None:
    model: Final = "claude-sonnet-5-5"
    logger: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="subscription-priced",
        function_id="subscription",
    )
    logger.update_environment_variables(
        model=model,
        optional_params={},
        custom_llm_provider="anthropic",
        litellm_params={
            "anthropic_auth_type": "claude_subscription",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
        },
    )
    logger.custom_cost_per_token = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    response: Final = ModelResponse(
        model=model, usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
    )
    assert logger.response_cost_calculator(response) == pytest.approx(1.2)
    assert logger.response_cost_calculator(response, cache_hit=True) == 0


def test_claude_subscription_prices_cached_input_once() -> None:
    # LiteLLM has already folded Anthropic's cache reads and writes into the SDK prompt total.
    model: Final = "claude-sonnet-5-5"
    usage: Final = Usage(
        prompt_tokens=1517,
        completion_tokens=11,
        total_tokens=1528,
        cache_read_input_tokens=1500,
        cache_creation_input_tokens=8,
    )
    response: Final = ModelResponse(model=model, usage=usage)
    response._hidden_params.update({"custom_llm_provider": "anthropic", "anthropic_auth_type": "claude_subscription"})
    assert completion_cost(
        completion_response=response,
        custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.001},
    ) == pytest.approx(1.528)
    assert completion_cost(
        completion_response=response,
        custom_cost_per_token={
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.0001,
            "cache_creation_input_token_cost": 0.00125,
        },
    ) == pytest.approx(9 * 0.001 + 1500 * 0.0001 + 8 * 0.00125 + 11 * 0.002)
    # A direct caller passing separate counters still supplies uncached prompt tokens.
    assert cost_per_token(
        model=model,
        custom_llm_provider="anthropic",
        anthropic_auth_type="claude_subscription",
        prompt_tokens=9,
        completion_tokens=11,
        cache_read_input_tokens=1500,
        cache_creation_input_tokens=8,
        custom_cost_per_token={"input_cost_per_token": 0.001, "output_cost_per_token": 0.001},
    ) == pytest.approx((1.517, 0.011))


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_anthropic_google_cloud_claude_5_6_is_priced_at_the_anthropic_rate(
    _local_model_cost_map: None, model: str
) -> None:
    from litellm.types.utils import Usage

    usage: Final = Usage(prompt_tokens=10_000, completion_tokens=500, total_tokens=10_500)

    google_cloud_cost: Final = litellm.cost_per_token(
        model=model, custom_llm_provider="anthropic_google_cloud", usage_object=usage
    )

    assert sum(google_cloud_cost) > 0
    assert google_cloud_cost == pytest.approx(
        litellm.cost_per_token(model=model, custom_llm_provider="anthropic", usage_object=usage)
    )


def test_anthropic_google_cloud_claude_opus_5_6_fast_mode_is_priced_like_opus_5_5_fast_mode(
    _local_model_cost_map: None,
) -> None:
    from litellm.types.utils import Usage

    standard_usage: Final = Usage(prompt_tokens=10_000, completion_tokens=500, total_tokens=10_500)
    fast_usage: Final = Usage(prompt_tokens=10_000, completion_tokens=500, total_tokens=10_500)
    fast_usage.speed = "fast"

    def _cost(model: str, usage: Usage) -> float:
        return sum(
            litellm.cost_per_token(model=model, custom_llm_provider="anthropic_google_cloud", usage_object=usage)
        )

    fast_premium: Final = _cost("claude-opus-5-6", fast_usage) / _cost("claude-opus-5-6", standard_usage)

    assert fast_premium > 1
    assert fast_premium == pytest.approx(
        _cost("claude-opus-5-5", fast_usage) / _cost("claude-opus-5-5", standard_usage)
    )
