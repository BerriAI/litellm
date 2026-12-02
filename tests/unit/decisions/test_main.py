from __future__ import annotations

import asyncio
import base64
import copy
import json
import re
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import wait
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from respx.models import Call

import litellm
from litellm.constants import AWS_SIGNING_MAX_THREADS
from litellm.cost_calculator import get_response_cost_from_hidden_params
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.azure_ai.common_utils import get_azure_ai_auth_headers
from litellm.llms.bedrock.base_aws_llm import AWS_SIGNING_EXECUTOR
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.decisions import (
    ChoiceAnswer,
    DecisionsResponse,
    DecisionsUsage,
    NoulAnswer,
    OpenAIChoiceAnswer,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    OpenAIDecisionPromptCacheBreakpoint,
    OpenAIDecisionPromptCacheOptions,
    OpenAIDecisionResponse,
    ScoreAnswer,
)
from litellm.types.router import ModelInfo
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager
from tests.unit.conftest import AsyncOnlyImageFetch

_QUESTIONS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "is_defect": {"type": "noul", "instructions": "Is this a defect?", "provider_field": "kept"},
        "sentiment": {"type": "choice", "criteria": {"positive": None, "negative": "unhappy"}},
        "severity": {"type": "score", "criteria": ["none", "low", "high"]},
    }
)
_INPUT_TOKENS: Final[int] = 367
_OUTPUT_TOKENS: Final[int] = 3
_CACHED_TOKENS: Final[int] = 256
_CACHE_WRITE_TOKENS: Final[int] = 64
_RESPONSE: Final[Mapping[str, object]] = {
    "model": "jev-1.13",
    "answers": {
        "is_defect": {"type": "noul", "noul": 0.9},
        "sentiment": {
            "type": "choice",
            "choice": "positive",
            "confidence": 0.8,
            "probabilities": {"positive": 0.8, "negative": 0.2},
        },
        "severity": {
            "type": "score",
            "score": 1,
            "confidence": 0.7,
            "legend": {"0": "none", "1": "low", "2": "high"},
            "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
        },
    },
    "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
}
_STRANDS_RESPONSE: Final[Mapping[str, object]] = {
    "model": "strands-decider-2B-hobson-v19",
    "answers": {
        "severity": {
            "type": "score",
            "score": 1,
            "confidence": 0.7,
            "legend": {"0": "none", "1": "low", "2": "high"},
            "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
        }
    },
    "usage": {"input_tokens": 216, "output_tokens": 3},
    "latency_ms": 3722.17,
}
_DATABRICKS_ENDPOINT: Final = "databricks-openjev-qwen35-4b"
_DATABRICKS_ENDPOINT_RESPONSE: Final[Mapping[str, object]] = {
    "model": "/mosaicml/local_model",
    "answers": {
        "is_defect": {"type": "noul", "noul": 0.9},
        "sentiment": {
            "type": "choice",
            "choice": "positive",
            "confidence": 0.8,
            "probabilities": {"positive": 0.8, "negative": 0.2},
        },
    },
    "usage": {"input_tokens": 214, "output_tokens": 0},
}
_DATABRICKS_ROUTE: Final = "https://workspace.example/api/2.0/ai-functions/ai-decide"
_DATABRICKS_RESPONSE: Final[Mapping[str, object]] = {
    "response": {
        "answers": {
            "is_defect": {"type": "noul", "probability": 0.9},
            "sentiment": {
                "type": "choice",
                "choice": "positive",
                "confidence": 0.8,
                "probabilities": {"positive": 0.8, "negative": 0.2},
            },
        }
    },
    "metadata": {"version": "1.0"},
}
_PROVIDERS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "perplexity",
        "perplexity/pplx-decider-v1-27b",
        "https://api.perplexity.ai/v1/decisions",
        "pplx-decider-v1-27b",
    ),
    ("typesafe", "typesafe/jev-1.13", "https://api.typesafe.ai/v1/systemone", "jev-1.13"),
    (
        "openrouter",
        "openrouter/typesafe/jev-1.13",
        "https://openrouter.ai/api/alpha/decisions",
        "typesafe/jev-1.13",
    ),
)

_OPENAI_RESPONSE: Final[Mapping[str, object]] = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "is_defect", "probability": 0.9},
        {"type": "refusal", "name": "sentiment"},
    ],
    "usage": {
        "input_tokens": _INPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": _CACHED_TOKENS, "cache_write_tokens": _CACHE_WRITE_TOKENS},
        "output_tokens": _OUTPUT_TOKENS,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
    },
}
_OPENAI_PREDICATE_RESPONSE: Final[Mapping[str, object]] = {
    **_OPENAI_RESPONSE,
    "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
}

_OPENAI_PREDICATE_RESPONSE: Final[Mapping[str, object]] = {
    **_OPENAI_RESPONSE,
    "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
}


class _RecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.standard_logging_object: Mapping[str, object] | None = None

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        if isinstance(standard_logging_object, dict):
            self.standard_logging_object = standard_logging_object


async def _drain_logging_worker() -> None:
    await asyncio.sleep(0)
    GLOBAL_LOGGING_WORKER.start()
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


_GPT_6_LUNA_DECISIONS_INPUT_RATE: Final = 1e-07
_MICROSOFT_DECISION_1_DECISIONS_INPUT_RATE: Final = 7e-08
_DECISIONS_PRICING_FIELDS: Final[dict[str, dict[str, object]]] = {
    "gpt-6-luna": {
        "input_cost_per_token_decisions": _GPT_6_LUNA_DECISIONS_INPUT_RATE,
        "cache_read_input_token_cost_decisions": _GPT_6_LUNA_DECISIONS_INPUT_RATE,
        "cache_creation_input_token_cost_decisions": _GPT_6_LUNA_DECISIONS_INPUT_RATE,
        "output_cost_per_token_decisions": 0.0,
    },
    "azure_ai/Microsoft-Decision-1": {"input_cost_per_token_decisions": _MICROSOFT_DECISION_1_DECISIONS_INPUT_RATE},
}


@pytest.fixture
def decisions_pricing_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, fields in _DECISIONS_PRICING_FIELDS.items():
        monkeypatch.setitem(litellm.model_cost, key, {**litellm.model_cost[key], **fields})


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model", "url", "upstream_model"), _PROVIDERS)
async def test_adecisions_sends_the_provider_wire_contract(
    provider: str,
    model: str,
    url: str,
    upstream_model: str,
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(
        model=model,
        state={"source": "unit-test"},
        questions=_QUESTIONS,
        api_key="caller-key",
        extra_headers={
            "x-request-tag": "decisions-test",
            "AUTHORIZATION": "attacker-key",
            "Content-Type": "text/plain",
        },
        internal_kwarg="must-not-leak",
    )

    assert route.called
    assert len(respx_mock.calls) == 1
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer caller-key"
    assert request.headers["content-type"] == "application/json"
    assert request.headers["x-request-tag"] == "decisions-test"
    assert json.loads(request.content) == {
        "model": upstream_model,
        "state": {"source": "unit-test"},
        "questions": {
            "is_defect": {
                "type": "noul",
                "instructions": "Is this a defect?",
                "provider_field": "kept",
            },
            "sentiment": {"type": "choice", "criteria": {"positive": None, "negative": "unhappy"}},
            "severity": {"type": "score", "criteria": ["none", "low", "high"]},
        },
    }
    assert isinstance(response.answers["is_defect"], NoulAnswer)
    assert isinstance(response.answers["sentiment"], ChoiceAnswer)
    assert isinstance(response.answers["severity"], ScoreAnswer)
    assert response._hidden_params["custom_llm_provider"] == provider


@pytest.mark.asyncio
async def test_router_dispatches_typesafe_decisions_without_api_base(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_BASE", raising=False)
    provider_resolution: Final = litellm.get_llm_provider("typesafe/jev-latest")

    assert provider_resolution[:2] == ("jev-latest", "typesafe")

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "jev",
                "litellm_params": {
                    "model": "typesafe/jev-latest",
                    "api_key": "k",
                },
            }
        ]
    )
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    response: Final = await router.asystemone(
        model="jev",
        state="router-test",
        questions={
            "sentiment": {
                "type": "choice",
                "criteria": {"positive": None, "negative": "unhappy"},
            }
        },
    )

    assert upstream.called
    assert len(respx_mock.calls) == 1
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "jev-latest",
        "state": "router-test",
        "questions": {
            "sentiment": {
                "type": "choice",
                "criteria": {"positive": None, "negative": "unhappy"},
            }
        },
    }
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer k"
    assert isinstance(response.answers["sentiment"], ChoiceAnswer)
    assert response.answers["sentiment"].choice == "positive"


def test_decisions_uses_the_same_wire_contract_for_sync_calls(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = litellm.systemone(
        model="perplexity/pplx-decider-v1-27b",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_key="caller-key",
    )

    assert route.called
    assert response.model == "jev-1.13"


def test_openrouter_response_keeps_provider_fields(respx_mock: respx.MockRouter) -> None:
    payload: Final = {
        **_RESPONSE,
        "id": "decision-1",
        "provider": "typesafe",
        "usage": {**_RESPONSE["usage"], "cost": 0.25},
    }
    respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=payload)

    response: Final = litellm.systemone(
        model="openrouter/typesafe/jev-1.13",
        state="review",
        questions=_QUESTIONS,
        api_key="caller-key",
    )

    assert response.model_extra["id"] == "decision-1"
    assert response.model_extra["provider"] == "typesafe"
    assert response.usage is not None
    assert response.usage.model_extra["cost"] == 0.25


def test_decisions_cost_uses_litellm_token_pricing() -> None:
    response: Final = DecisionsResponse(
        model="pplx-decider-v1-27b",
        answers={},
        usage=DecisionsUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS),
    )
    response.set_hidden_params({"model": "perplexity/pplx-decider-v1-27b", "custom_llm_provider": "perplexity"})

    cost: Final = litellm.completion_cost(completion_response=response)
    perplexity_cost: Final = litellm.model_cost["perplexity/pplx-decider-v1-27b"]
    expected_cost: Final = _INPUT_TOKENS * float(perplexity_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        perplexity_cost["output_cost_per_token"]
    )

    assert expected_cost > 0
    assert cost == pytest.approx(expected_cost)


@pytest.mark.asyncio
async def test_openai_decisions_uses_evaluation_pricing_and_explicit_base_model(
    respx_mock: respx.MockRouter,
    decisions_pricing_fields: None,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="caller-key",
        api_base="https://api.openai.com/v1",
    )
    chat_cost: Mapping[str, object] = litellm.model_cost["gpt-6-luna"]
    expected_chat_cost: Final = (
        (_INPUT_TOKENS - _CACHED_TOKENS - _CACHE_WRITE_TOKENS) * float(chat_cost["input_cost_per_token"])
        + _CACHED_TOKENS * float(chat_cost["cache_read_input_token_cost"])
        + _CACHE_WRITE_TOKENS * float(chat_cost["cache_creation_input_token_cost"])
        + _OUTPUT_TOKENS * float(chat_cost["output_cost_per_token"])
    )

    assert route.called
    assert response._hidden_params["model"] == "openai/gpt-6-luna"
    assert response._hidden_params["provider_response_model"] == "openai/gpt-6-luna"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _INPUT_TOKENS * _GPT_6_LUNA_DECISIONS_INPUT_RATE
    )
    assert litellm.completion_cost(completion_response=response, call_type="acompletion") == pytest.approx(
        expected_chat_cost
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("use_litellm_proxy", "model"),
    [(True, "openai/gpt-6-luna"), (False, "litellm_proxy/openai/gpt-6-luna")],
)
async def test_litellm_proxy_decisions_go_to_the_proxy_with_its_own_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    use_litellm_proxy: bool,
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "use_litellm_proxy", use_litellm_proxy)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await litellm.adecisions(
        model=model,
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer proxy-key"
    assert json.loads(route.calls[0].request.content)["model"] == "openai/gpt-6-luna"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("use_litellm_proxy", "model"),
    [(True, "openai/gpt-6-luna"), (False, "litellm_proxy/openai/gpt-6-luna")],
)
async def test_litellm_proxy_decisions_without_a_proxy_base_never_go_to_openai(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    use_litellm_proxy: bool,
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "use_litellm_proxy", use_litellm_proxy)
    monkeypatch.delenv("LITELLM_PROXY_API_BASE", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-base.example/v1")
    openai_routes: Final = tuple(
        respx_mock.post(url).respond(json=_OPENAI_PREDICATE_RESPONSE)
        for url in ("https://api.openai.com/v1/decisions", "https://openai-base.example/v1/decisions")
    )

    with pytest.raises(litellm.BadRequestError, match="LITELLM_PROXY_API_BASE"):
        await litellm.adecisions(
            model=model,
            input="The package arrived broken.",
            questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        )

    assert not any(route.called for route in openai_routes)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("use_litellm_proxy", "model"),
    [(True, "openai/gpt-6-luna"), (False, "litellm_proxy/openai/gpt-6-luna")],
)
async def test_litellm_proxy_decisions_never_send_the_openai_key_to_the_proxy(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    use_litellm_proxy: bool,
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "use_litellm_proxy", use_litellm_proxy)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.delenv("LITELLM_PROXY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    proxy_route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await litellm.adecisions(
        model=model,
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    )

    assert [call.request.headers.get("authorization") for call in proxy_route.calls] == [None]


_PROXY_COST_REQUEST: Final[Mapping[str, object]] = MappingProxyType(
    {
        "input": "The package arrived broken.",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("cost_header", "billed"), [("0.00042", 0.00042), ("0", 0.0)])
async def test_litellm_proxy_decisions_bill_the_cost_the_proxy_reports(
    respx_mock: respx.MockRouter,
    cost_header: str,
    billed: float,
) -> None:
    respx_mock.post("https://proxy.example/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE, headers={"x-litellm-response-cost": cost_header}
    )

    response: Final = await litellm.adecisions(
        model="litellm_proxy/openai/gpt-6-luna",
        **_PROXY_COST_REQUEST,
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )

    assert response._hidden_params["response_cost"] == billed


@pytest.mark.asyncio
@pytest.mark.parametrize("cost_header", [None, "not-a-cost", "-1", "nan", "inf"])
async def test_litellm_proxy_decisions_bill_the_model_price_without_a_usable_cost_header(
    respx_mock: respx.MockRouter,
    cost_header: str | None,
) -> None:
    respx_mock.post("https://proxy.example/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE,
        headers={} if cost_header is None else {"x-litellm-response-cost": cost_header},
    )
    respx_mock.post("https://openai.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    proxied: Final = await litellm.adecisions(
        model="litellm_proxy/openai/gpt-6-luna",
        **_PROXY_COST_REQUEST,
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )
    direct: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        **_PROXY_COST_REQUEST,
        api_base="https://openai.example/v1",
        api_key="caller-key",
    )

    assert direct._hidden_params["response_cost"] > 0
    assert proxied._hidden_params["response_cost"] == direct._hidden_params["response_cost"]


@pytest.mark.asyncio
async def test_litellm_proxy_systemone_goes_to_the_proxy_systemone_endpoint_unchanged(
    respx_mock: respx.MockRouter,
) -> None:
    decisions_route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE
    )
    systemone_route: Final = respx_mock.post("https://proxy.example/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(
        model="litellm_proxy/gemini/gemini-decision-1",
        state="review photo-1",
        questions=_QUESTIONS,
        assets={"photo-1": {"format": "png", "data_base64": "AA=="}},
        images=[_PNG_DATA_URL],
        safety_identifier="end-user-1",
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )

    assert not decisions_route.called
    sent: Final = json.loads(systemone_route.calls.last.request.content)
    assert sent["model"] == "gemini/gemini-decision-1"
    assert sent["questions"] == _QUESTIONS
    assert sent["assets"] == {"photo-1": {"format": "png", "data_base64": "AA=="}}
    assert sent["images"] == [_PNG_DATA_URL]
    assert sent["safety_identifier"] == "end-user-1"
    assert systemone_route.calls.last.request.headers["authorization"] == "Bearer proxy-key"
    assert response.answers["sentiment"].confidence == 0.8


@pytest.mark.asyncio
async def test_litellm_proxy_calls_pass_on_answers_the_proxy_returns_without_confidence(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://proxy.example/v1/decisions").respond(
        json={
            **_OPENAI_RESPONSE,
            "answers": [
                {
                    "type": "choice",
                    "name": "sentiment",
                    "choice": "positive",
                    "probabilities": [
                        {"value": "positive", "probability": 0.8},
                        {"value": "negative", "probability": 0.2},
                    ],
                }
            ],
        }
    )
    respx_mock.post("https://proxy.example/v1/systemone").respond(
        json={
            **_RESPONSE,
            "answers": {
                "sentiment": {
                    "type": "choice",
                    "choice": "positive",
                    "probabilities": {"positive": 0.8, "negative": 0.2},
                }
            },
        }
    )

    decision: Final = await litellm.adecisions(
        model="litellm_proxy/parallel_ai/decider",
        input="The package arrived broken.",
        questions=[
            {
                "type": "choice",
                "name": "sentiment",
                "instructions": "What is the tone?",
                "choices": [{"value": "positive"}, {"value": "negative"}],
            }
        ],
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )
    systemone: Final = await litellm.asystemone(
        model="litellm_proxy/parallel_ai/decider",
        state="The package arrived broken.",
        questions={"sentiment": {"type": "choice", "criteria": {"positive": None, "negative": None}}},
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )

    answer: Final = decision.answers[0]
    assert isinstance(answer, OpenAIChoiceAnswer)
    assert answer.choice == "positive"
    assert answer.confidence is None
    assert systemone.answers["sentiment"].confidence is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            {
                "type": "choice",
                "name": "sentiment",
                "instructions": "What is the tone?",
                "choices": [{"value": "positive"}, {"value": "negative"}],
            },
            {
                "type": "choice",
                "name": "sentiment",
                "choice": "positive",
                "probabilities": [{"value": "positive", "probability": 0.8}, {"value": "negative", "probability": 0.2}],
            },
        ),
        (
            {
                "type": "score",
                "name": "severity",
                "instructions": "How severe is the damage?",
                "levels": [{"label": "minor"}, {"label": "major"}],
            },
            {
                "type": "score",
                "name": "severity",
                "score": 1,
                "probabilities": [
                    {"value": 0, "label": "minor", "probability": 0.3},
                    {"value": 1, "label": "major", "probability": 0.7},
                ],
            },
        ),
    ],
    ids=("choice", "score"),
)
async def test_a_provider_answer_without_confidence_is_still_a_server_error(
    question: Mapping[str, object],
    answer: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://api.openai.com/v1/decisions").respond(json={**_OPENAI_RESPONSE, "answers": [answer]})

    with pytest.raises(litellm.InternalServerError, match="returned an unexpected response") as raised:
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            input="The package arrived broken.",
            questions=[question],
            api_key="caller-key",
            api_base="https://api.openai.com/v1",
        )

    assert raised.value.status_code == 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api", "request_kwargs", "proxy_response"),
    [
        (
            "decisions",
            {
                "input": "review",
                "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
            },
            _OPENAI_PREDICATE_RESPONSE,
        ),
        ("systemone", {"state": "review", "questions": _QUESTIONS}, _RESPONSE),
    ],
    ids=("decisions", "systemone"),
)
@pytest.mark.parametrize("scope", ("call", "global", "off"))
async def test_litellm_proxy_calls_pass_on_only_the_callers_own_drop_params(
    api: str,
    request_kwargs: dict[str, object],
    proxy_response: dict[str, object],
    scope: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", scope == "global")
    route: Final = respx_mock.post(f"https://proxy.example/v1/{api}").respond(json=proxy_response)

    await getattr(litellm, f"a{api}")(
        model="litellm_proxy/gemini/gemini-decision-1",
        safety_identifier="end-user-1",
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
        **request_kwargs,
        **({"drop_params": True} if scope == "call" else {}),
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["safety_identifier"] == "end-user-1"
    assert sent.get("drop_params") is (True if scope == "call" else None)


@pytest.mark.asyncio
async def test_a_deployment_flagged_use_litellm_proxy_sends_decisions_to_the_proxy(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "use_litellm_proxy", False)
    monkeypatch.delenv("USE_LITELLM_PROXY", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {"model": "openai/gpt-6-luna", "use_litellm_proxy": True},
            }
        ]
    )
    proxy_route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await router.adecisions(
        model="decider",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    )

    assert proxy_route.called
    assert proxy_route.calls[0].request.headers["authorization"] == "Bearer proxy-key"


_PROXY_AUDIO: Final = ("data:audio/wav;base64,YQ==", MappingProxyType({"content_type": "audio/wav", "base64": "YQ=="}))
_PROXY_VIDEOS: Final = (MappingProxyType({"content_type": "video/mp4", "base64": "YQ=="}),)


@pytest.mark.asyncio
async def test_litellm_proxy_decisions_leave_audio_video_and_box_questions_to_the_proxy(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    proxy_route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(
        json={**_OPENAI_RESPONSE, "answers": [dict(_CRACK_BOX_ANSWER)]}
    )

    response: Final = await litellm.adecisions(
        model="litellm_proxy/gemini/gemini-decision-1",
        input="Is the screen cracked?",
        audio=list(_PROXY_AUDIO),
        videos=list(_PROXY_VIDEOS),
        questions=[_CRACK_BOX_QUESTION],
    )

    sent: Final = json.loads(proxy_route.calls.last.request.content)
    assert sent["audio"] == [_PROXY_AUDIO[0], dict(_PROXY_AUDIO[1])]
    assert sent["videos"] == [dict(_PROXY_VIDEOS[0])]
    assert sent["questions"] == [dict(_CRACK_BOX_QUESTION)]
    assert [answer.model_dump(mode="json") for answer in response.answers] == [dict(_CRACK_BOX_ANSWER)]


@pytest.mark.asyncio
async def test_a_litellm_proxy_deployment_that_turns_box_questions_off_is_refused_before_the_proxy(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    proxy_route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['box questions']")):
        await litellm.adecisions(
            model="litellm_proxy/gemini/gemini-decision-1",
            input="Is the screen cracked?",
            questions=[_CRACK_BOX_QUESTION],
            model_info={"supports_box_questions": False},
        )

    assert not proxy_route.called


@pytest.mark.asyncio
async def test_systemone_uses_evaluation_pricing(respx_mock: respx.MockRouter, decisions_pricing_fields: None) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    response: Final = await litellm.asystemone(
        model="openai/gpt-6-luna",
        state="The package arrived broken.",
        questions=_QUESTIONS,
        api_key="caller-key",
        api_base="https://api.openai.com/v1",
    )

    assert route.called
    assert response._hidden_params["model"] == "openai/gpt-6-luna"
    assert response._hidden_params["provider_response_model"] == "openai/gpt-6-luna"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _INPUT_TOKENS * _GPT_6_LUNA_DECISIONS_INPUT_RATE
    )


@pytest.mark.asyncio
async def test_systemone_falls_back_to_plain_pricing_without_decisions_row(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://decisions.example/v1/decisions").respond(json=_RESPONSE)
    response: Final = await litellm.asystemone(
        model="perplexity/sonar",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_key="caller-key",
        api_base="https://decisions.example/v1",
    )
    plain_cost: Mapping[str, object] = litellm.model_cost["perplexity/sonar"]

    assert route.called
    assert response._hidden_params["provider_response_model"] == "perplexity/sonar"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _INPUT_TOKENS * float(plain_cost["input_cost_per_token"])
        + _OUTPUT_TOKENS * float(plain_cost["output_cost_per_token"])
    )


@pytest.mark.parametrize(
    "response",
    (
        DecisionsResponse(
            model="jev-latest",
            answers={},
            usage=DecisionsUsage(
                input_tokens=_INPUT_TOKENS,
                output_tokens=_OUTPUT_TOKENS,
                cached_tokens=_CACHED_TOKENS,
                cache_write_tokens=_CACHE_WRITE_TOKENS,
            ),
        ),
        OpenAIDecisionResponse.model_validate(_OPENAI_RESPONSE),
    ),
    ids=("systemone", "openai"),
)
def test_custom_token_pricing_bills_cached_decisions_input_tokens_once(
    response: DecisionsResponse | OpenAIDecisionResponse,
) -> None:
    cost: Final = litellm.completion_cost(
        completion_response=response,
        model="gpt-6-luna",
        custom_llm_provider="openai",
        custom_cost_per_token={
            "input_cost_per_token": 1.0,
            "output_cost_per_token": 2.0,
            "cache_read_input_token_cost": 0.1,
            "cache_creation_input_token_cost": 1.25,
        },
    )

    assert cost == pytest.approx(
        (_INPUT_TOKENS - _CACHED_TOKENS - _CACHE_WRITE_TOKENS) * 1.0
        + _CACHED_TOKENS * 0.1
        + _CACHE_WRITE_TOKENS * 1.25
        + _OUTPUT_TOKENS * 2.0
    )


def test_decisions_cache_writes_split_by_ttl_bill_at_the_cache_write_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    twelve_hour_writes: Final = _CACHE_WRITE_TOKENS // 4
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-6-luna",
        {
            "input_cost_per_token": 1.0,
            "output_cost_per_token": 2.0,
            "cache_read_input_token_cost": 0.1,
            "cache_creation_input_token_cost": 1.25,
            "cache_creation_input_token_cost_above_12hr": 2.5,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    response: Final = OpenAIDecisionResponse.model_validate(
        {
            **_OPENAI_RESPONSE,
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "input_tokens_details": {
                    "cached_tokens": _CACHED_TOKENS,
                    "cache_write_tokens": _CACHE_WRITE_TOKENS,
                    "cache_write_tokens_details": {
                        "ttl_30m_tokens": _CACHE_WRITE_TOKENS - twelve_hour_writes,
                        "ttl_12h_tokens": twelve_hour_writes,
                    },
                },
                "output_tokens": _OUTPUT_TOKENS,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            },
        }
    )

    cost: Final = litellm.completion_cost(
        completion_response=response, model="gpt-6-luna", custom_llm_provider="openai"
    )

    assert cost == pytest.approx(
        (_INPUT_TOKENS - _CACHED_TOKENS - _CACHE_WRITE_TOKENS) * 1.0
        + _CACHED_TOKENS * 0.1
        + _CACHE_WRITE_TOKENS * 1.25
        + _OUTPUT_TOKENS * 2.0
    )


def test_decisions_response_hidden_params_getter_preserves_mutable_identity() -> None:
    response: Final = DecisionsResponse(model="decider", answers={}, usage=None)

    assert response.hidden_params is response._hidden_params

    response.hidden_params["mutation"] = "visible"
    assert response._hidden_params["mutation"] == "visible"


@pytest.mark.asyncio
async def test_decisions_cost_is_in_standard_logging_object(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    recording_logger: Final = _RecordingLogger()
    original_callbacks: Final = litellm.callbacks
    litellm.callbacks = [recording_logger]

    try:
        await litellm.asystemone(
            model="perplexity/pplx-decider-v1-27b",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )
        await _drain_logging_worker()
    finally:
        litellm.callbacks = original_callbacks

    assert recording_logger.standard_logging_object is not None
    perplexity_cost: Final = litellm.model_cost["perplexity/pplx-decider-v1-27b"]
    expected_cost: Final = _INPUT_TOKENS * float(perplexity_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        perplexity_cost["output_cost_per_token"]
    )

    assert expected_cost > 0
    assert recording_logger.standard_logging_object["response_cost"] == pytest.approx(expected_cost)
    assert recording_logger.standard_logging_object["prompt_tokens"] == _INPUT_TOKENS
    assert recording_logger.standard_logging_object["completion_tokens"] == _OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_unknown_provider_is_rejected_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.BadRequestError, match="LLM Provider NOT provided"):
        await litellm.asystemone(
            model="unknown/jev-1.13",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_provider_without_decisions_support_is_rejected_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.BadRequestError, match=r"Unknown Decisions provider 'anthropic'\. Supported providers"):
        await litellm.asystemone(
            model="anthropic/claude-sonnet-4-5",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_empty_custom_provider_falls_back_to_the_model_prefix(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(
        model="perplexity/pplx-decider-v1-27b",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_key="caller-key",
        custom_llm_provider="",
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content)["model"] == "pplx-decider-v1-27b"
    assert response._hidden_params["custom_llm_provider"] == "perplexity"


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model"), (("laya", "english"), ("bespoke", "nimble-latest")))
async def test_oss_classifier_env_key_goes_only_to_its_env_api_base(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    provider: str,
    model: str,
) -> None:
    monkeypatch.setenv(f"{provider.upper()}_API_BASE", "https://operator-configured.example")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "operator-env-key")
    env_upstream: Final = respx_mock.post("https://operator-configured.example/v1/systemone").respond(
        json=_STRANDS_RESPONSE
    )
    other_upstream: Final = respx_mock.post("https://deployment-chosen.example/v1/systemone").respond(
        json=_STRANDS_RESPONSE
    )
    questions: Final = {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}

    await litellm.asystemone(model=f"{provider}/{model}", state="review", questions=questions)
    await litellm.asystemone(
        model=f"{provider}/{model}",
        state="review",
        questions=questions,
        api_base="https://deployment-chosen.example",
        api_key="",
    )
    await litellm.asystemone(
        model=f"{provider}/{model}",
        state="review",
        questions=questions,
        api_base="https://operator-configured.example/",
    )

    assert [call.request.headers["authorization"] for call in env_upstream.calls] == [
        "Bearer operator-env-key",
        "Bearer operator-env-key",
    ]
    assert "authorization" not in other_upstream.calls[0].request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "api_base", "error"),
    (
        ("laya/any-checkpoint", "https://laya.example", "laya model must be one of"),
        ("bespoke/any-checkpoint", "https://bespoke.example", "bespoke model must be one of"),
        ("laya/english", "https://laya.example?token=x", "must not contain credentials, a query"),
        ("bespoke/nimble", "http://user:secret@bespoke.example", "must not contain credentials, a query"),
        ("laya/english", "ftp://laya.example", "must be an HTTP or HTTPS server URL"),
    ),
)
async def test_oss_classifier_rejects_unknown_models_and_ambiguous_bases_before_http(
    respx_mock: respx.MockRouter,
    model: str,
    api_base: str,
    error: str,
) -> None:
    with pytest.raises(litellm.BadRequestError, match=re.escape(error)):
        await litellm.asystemone(
            model=model,
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_base=api_base,
        )

    assert len(respx_mock.calls) == 0


_PPLX_USAGE: Final = {"model": "pplx-decider-v1-27b", "usage": {"input_tokens": 10, "output_tokens": 0}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "detail"),
    (
        pytest.param(_PPLX_USAGE, "DecisionsResponse answers: Field required", id="usage"),
        pytest.param(
            {"error": "Rate limit reached"}, "DecisionsResponse answers: Field required", id="rate_limit_text"
        ),
        pytest.param({"error": "Request timed out"}, "DecisionsResponse answers: Field required", id="timeout_text"),
        pytest.param(
            {**_PPLX_USAGE, "answers": {"rate_limit": None}},
            "DecisionsResponse answers.rate_limit: Input should be a valid dictionary",
            id="null_answer_named_rate_limit",
        ),
        pytest.param(
            {**_PPLX_USAGE, "answers": {"is_defect": {"type": "Request timed out"}}},
            "DecisionsResponse answers.is_defect",
            id="answer_type_timeout_text",
        ),
        pytest.param(
            ["Rate limit reached"], "DecisionsResponse Input should be a valid dictionary", id="not_an_object"
        ),
    ),
)
async def test_a_malformed_upstream_reply_is_a_server_error_whatever_its_text(
    reply: object, detail: str, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=reply)

    with pytest.raises(litellm.InternalServerError, match=re.escape(f"unexpected response: {detail}")):
        await litellm.asystemone(
            model="perplexity/pplx-decider-v1-27b",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )


@pytest.mark.asyncio
async def test_router_sends_the_openrouter_deployment_key_when_the_provider_is_already_resolved(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "jev",
                "litellm_params": {
                    "model": "openrouter/typesafe/jev-1.13",
                    "api_key": "deployment-key",
                    "api_base": "https://egress.example/openrouter",
                },
            }
        ]
    )
    upstream: Final = respx_mock.post("https://egress.example/openrouter/alpha/decisions").respond(json=_RESPONSE)

    await router.asystemone(
        model="jev",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert upstream.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer deployment-key"
    assert json.loads(respx_mock.calls[0].request.content)["model"] == "typesafe/jev-1.13"


@pytest.mark.asyncio
async def test_invalid_question_is_rejected_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request"):
        await litellm.asystemone(
            model="perplexity/pplx-decider-v1-27b",
            state="review",
            questions={"sentiment": {"type": "choice"}},
            api_key="caller-key",
        )

    assert len(respx_mock.calls) == 0


def test_upstream_bad_request_maps_to_litellm_error(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        status_code=400,
        json={"error": {"message": "invalid decision"}},
    )

    with pytest.raises(litellm.BadRequestError):
        litellm.systemone(
            model="perplexity/pplx-decider-v1-27b",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )


def test_unreachable_upstream_maps_to_a_connection_error(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.perplexity.ai/v1/decisions").mock(
        side_effect=httpx.ConnectError("Cannot connect to host api.perplexity.ai:443")
    )

    with pytest.raises(litellm.APIConnectionError, match="PerplexityException - Cannot connect to host"):
        litellm.systemone(
            model="perplexity/pplx-decider-v1-27b",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )


def test_server_key_is_sent_to_an_explicit_api_base(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "server-key")
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    route: Final = respx_mock.post("https://egress.example/perplexity/v1/decisions").respond(json=_RESPONSE)

    litellm.systemone(
        model="perplexity/pplx-decider-v1-27b",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base="https://egress.example/perplexity",
    )

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == "Bearer server-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("cloudflare/clef", "cloudflare/@cf/cloudflare/clef"))
@pytest.mark.parametrize("wrapped", (False, True))
async def test_cloudflare_clef_resolves_model_and_response_envelope(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    model: str,
    wrapped: bool,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    response_body: Final[Mapping[str, object]] = (
        {"result": _RESPONSE, "success": True, "errors": [], "messages": []} if wrapped else _RESPONSE
    )
    route: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
    ).respond(json=response_body)

    response: Final = await litellm.asystemone(
        model=model,
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer cloudflare-key"
    assert json.loads(request.content) == {
        "model": "clef",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers == {"is_defect": NoulAnswer(type="noul", noul=0.9)}
    assert response._hidden_params["model"] == "cloudflare/@cf/cloudflare/clef"


@pytest.mark.asyncio
async def test_cloudflare_clef_flash_uses_flash_endpoint_and_request_model(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    route: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-flash"
    ).respond(json=_RESPONSE)

    await litellm.asystemone(
        model="cloudflare/clef-flash",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content)["model"] == "clef-flash"


@pytest.mark.asyncio
async def test_cloudflare_api_base_from_env_uses_workers_ai_run_path(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_API_BASE", "https://api.cloudflare.com/client/v4/accounts/acct/ai/v1")
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    route: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
    ).respond(json=_RESPONSE)

    await litellm.asystemone(
        model="cloudflare/clef",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called


@pytest.mark.asyncio
async def test_cloudflare_requires_account_id_or_api_base_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")

    with pytest.raises(litellm.BadRequestError, match="Missing CLOUDFLARE_ACCOUNT_ID - set CLOUDFLARE_ACCOUNT_ID"):
        await litellm.asystemone(
            model="cloudflare/clef",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_cloudflare_clef_cost_uses_the_model_cost_map(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    respx_mock.post("https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef").respond(
        json=_RESPONSE
    )

    response: Final = await litellm.asystemone(
        model="cloudflare/clef",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    cost: Final = litellm.completion_cost(completion_response=response)
    clef_cost: Final = litellm.model_cost["cloudflare/@cf/cloudflare/clef"]
    expected_cost: Final = _INPUT_TOKENS * float(clef_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        clef_cost["output_cost_per_token"]
    )

    assert expected_cost > 0
    assert cost == pytest.approx(expected_cost)


@pytest.mark.asyncio
async def test_strands_decider_requires_api_base_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_BASE", raising=False)
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)

    with pytest.raises(litellm.BadRequestError, match="api_base is required"):
        await litellm.asystemone(
            model="strands_decider/strands-decider-2B-hobson-v19",
            state="review",
            questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_strands_decider_without_key_preserves_response_extras(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_BASE", raising=False)
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    route: Final = respx_mock.post("https://strands.example/v1/systemone").respond(json=_STRANDS_RESPONSE)

    response: Final = await litellm.asystemone(
        model="strands_decider/strands-decider-2B-hobson-v19",
        state="review",
        questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
        api_base="https://strands.example",
    )

    assert route.called
    assert "authorization" not in respx_mock.calls[0].request.headers
    assert response.model_extra["latency_ms"] == _STRANDS_RESPONSE["latency_ms"]
    severity: Final = response.answers["severity"]
    assert isinstance(severity, ScoreAnswer)
    assert severity.legend == {"0": "none", "1": "low", "2": "high"}


@pytest.mark.asyncio
async def test_strands_decider_plain_api_base_answers_while_every_aws_signing_thread_is_busy(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    respx_mock.post("https://strands.example/v1/systemone").respond(json=_STRANDS_RESPONSE)
    release: Final = threading.Event()
    busy: Final = tuple(AWS_SIGNING_EXECUTOR.submit(release.wait) for _ in range(AWS_SIGNING_MAX_THREADS))

    try:
        response: Final = await asyncio.wait_for(
            litellm.asystemone(
                model="strands_decider/strands-decider-2B-hobson-v19",
                state="review",
                questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
                api_base="https://strands.example",
            ),
            timeout=5,
        )
    finally:
        release.set()
        wait(busy)

    assert isinstance(response.answers["severity"], ScoreAnswer)


@pytest.mark.asyncio
async def test_strands_decider_uses_key_from_matching_environment_base(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("STRANDS_DECIDER_API_BASE", "https://strands.example")
    monkeypatch.setenv("STRANDS_DECIDER_API_KEY", "strands-key")
    route: Final = respx_mock.post("https://strands.example/v1/systemone").respond(json=_STRANDS_RESPONSE)

    await litellm.asystemone(
        model="strands_decider/strands-decider-2B-hobson-v19",
        state="review",
        questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
        api_base="https://strands.example",
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer strands-key"


@pytest.mark.asyncio
async def test_strands_decider_provider_resolution_and_router_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_BASE", raising=False)
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    provider_resolution: Final = litellm.get_llm_provider("strands_decider/strands-decider-2B-hobson-v19")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "strands",
                "litellm_params": {
                    "model": "strands_decider/strands-decider-2B-hobson-v19",
                    "api_base": "https://strands.example",
                },
            }
        ]
    )
    route: Final = respx_mock.post("https://strands.example/v1/systemone").respond(json=_STRANDS_RESPONSE)

    response: Final = await router.asystemone(
        model="strands",
        state="review",
        questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
    )

    assert provider_resolution[:2] == ("strands-decider-2B-hobson-v19", "strands_decider")
    assert route.called
    assert response.model == _STRANDS_RESPONSE["model"]


_RUNTIME_ARN: Final = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/qa_decider-AbC123xyz0"
_RUNTIME_URL: Final = (
    "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
    "arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A123456789012%3Aruntime%2Fqa_decider-AbC123xyz0/invocations"
)
_RUNTIME_CREDENTIALS: Final = Credentials(access_key="AKIDEXAMPLE", secret_key="example-secret")
_SESSION_HEADER: Final = "x-amzn-bedrock-agentcore-runtime-session-id"


def _sigv4_verifies(request: httpx.Request) -> bool:
    authorization: Final = request.headers["authorization"]
    signed_names: Final = authorization.split("SignedHeaders=")[1].split(",")[0].split(";")
    replayed: Final = AWSRequest(
        method=request.method,
        url=str(request.url),
        data=request.content,
        headers={name: request.headers[name] for name in signed_names},
    )
    replayed.context["timestamp"] = request.headers["x-amz-date"]
    auth: Final = SigV4Auth(_RUNTIME_CREDENTIALS, "bedrock-agentcore", "us-east-1")
    string_to_sign: Final = auth.string_to_sign(replayed, auth.canonical_request(replayed))
    return authorization.endswith(f"Signature={auth.signature(string_to_sign, replayed)}")


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.asyncio
async def test_strands_decider_runtime_arn_sends_a_sigv4_signed_invoke_agent_runtime_call(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    use_async: bool,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    route: Final = respx_mock.post(_RUNTIME_URL).respond(json=_STRANDS_RESPONSE)
    call_args: Final[Mapping[str, object]] = {
        "model": "strands_decider/strands-decider-2B-hobson-v19",
        "state": "review",
        "questions": {"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
        "api_base": _RUNTIME_ARN,
        "aws_access_key_id": _RUNTIME_CREDENTIALS.access_key,
        "aws_secret_access_key": _RUNTIME_CREDENTIALS.secret_key,
    }

    response: Final = await litellm.asystemone(**call_args) if use_async else litellm.systemone(**call_args)

    assert route.call_count == 1
    sent: Final = route.calls[0].request
    assert _sigv4_verifies(sent)
    assert json.loads(sent.content)["model"] == "strands-decider-2B-hobson-v19"
    assert sent.headers[_SESSION_HEADER].startswith("litellm-decider-")
    assert response.model == _STRANDS_RESPONSE["model"]


@pytest.mark.asyncio
async def test_strands_decider_runtime_arn_router_deployment_answers_openai_format_calls(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "strands",
                "litellm_params": {
                    "model": "strands_decider/strands-decider-2B-hobson-v19",
                    "api_base": _RUNTIME_ARN,
                    "aws_access_key_id": _RUNTIME_CREDENTIALS.access_key,
                    "aws_secret_access_key": _RUNTIME_CREDENTIALS.secret_key,
                    "aws_region_name": "eu-west-1",
                    "agentcore_runtime_session_id": "pooled-session-0123456789abcdef0123456",
                },
            }
        ]
    )
    route: Final = respx_mock.post(_RUNTIME_URL).respond(json=_STRANDS_RESPONSE)

    response: Final = await router.adecisions(
        model="strands",
        input="review",
        extra_headers={_SESSION_HEADER: "caller-session-0123456789abcdef01234567"},
        questions=[
            {
                "type": "score",
                "name": "severity",
                "instructions": "How bad?",
                "levels": [{"label": "none"}, {"label": "low"}, {"label": "high"}],
            }
        ],
    )

    sent: Final = route.calls[0].request
    assert _sigv4_verifies(sent)
    assert sent.headers[_SESSION_HEADER] == "pooled-session-0123456789abcdef0123456"
    assert isinstance(response, OpenAIDecisionResponse)


@pytest.mark.asyncio
async def test_strands_decider_runtime_arn_with_api_key_sends_the_bearer_token_unsigned(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    route: Final = respx_mock.post(_RUNTIME_URL).respond(json=_STRANDS_RESPONSE)

    await litellm.asystemone(
        model="strands_decider/strands-decider-2B-hobson-v19",
        state="review",
        questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
        api_base=_RUNTIME_ARN,
        api_key="runtime-jwt",
    )

    sent: Final = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer runtime-jwt"
    assert "x-amz-date" not in sent.headers
    assert _SESSION_HEADER in sent.headers


@pytest.mark.parametrize(
    ("code", "error_class"),
    [
        ("bad_request", litellm.BadRequestError),
        ("loading", litellm.ServiceUnavailableError),
        ("inference_error", litellm.InternalServerError),
    ],
)
@pytest.mark.asyncio
async def test_strands_decider_runtime_error_envelope_raises_instead_of_answering(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    code: str,
    error_class: type[Exception],
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    respx_mock.post(_RUNTIME_URL).respond(json={"error": {"code": code, "message": "at most 16 questions"}})

    with pytest.raises(error_class, match="at most 16 questions"):
        await litellm.asystemone(
            model="strands_decider/strands-decider-2B-hobson-v19",
            state="review",
            questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
            api_base=_RUNTIME_ARN,
            aws_access_key_id=_RUNTIME_CREDENTIALS.access_key,
            aws_secret_access_key=_RUNTIME_CREDENTIALS.secret_key,
        )


@pytest.mark.asyncio
async def test_strands_decider_plain_api_base_error_envelope_stays_an_unexpected_response(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    respx_mock.post("https://strands.example/v1/systemone").respond(
        json={"error": {"code": "bad_request", "message": "at most 16 questions"}}
    )

    with pytest.raises(litellm.InternalServerError, match="returned an unexpected response"):
        await litellm.asystemone(
            model="strands_decider/strands-decider-2B-hobson-v19",
            state="review",
            questions={"severity": {"type": "score", "criteria": ["none", "low", "high"]}},
            api_base="https://strands.example",
        )


_VLLM_RESPONSE: Final[Mapping[str, object]] = {
    "id": "systemone-4af3d2c1",
    "object": "structured_decision",
    "created": 1760012345,
    "model": "Qwen/Qwen3-0.6B",
    "answers": {
        "is_defect": {
            "type": "choice",
            "choice": "yes",
            "confidence": 0.91,
            "probabilities": {"yes": 0.91, "no": 0.09},
        }
    },
    "usage": {"input_tokens": 154, "output_tokens": 2},
    "diagnostics": {"engine": "vllm", "logprobs_mode": "raw_logprobs"},
}


@pytest.mark.asyncio
async def test_hosted_vllm_requires_api_base_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)

    with pytest.raises(litellm.BadRequestError, match="api_base is required"):
        await litellm.asystemone(
            model="hosted_vllm/Qwen/Qwen3-0.6B",
            state="review",
            questions={"is_defect": {"type": "choice", "criteria": {"yes": None, "no": None}}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_hosted_vllm_without_key_sends_no_authorization_and_preserves_response_extras(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_VLLM_RESPONSE)

    response: Final = await litellm.asystemone(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        state="The package arrived broken.",
        questions={"is_defect": {"type": "choice", "criteria": {"yes": None, "no": None}}},
        api_base="http://vllm.local:8000",
    )

    assert route.called
    assert "authorization" not in respx_mock.calls[0].request.headers
    assert response.model_extra["id"] == _VLLM_RESPONSE["id"]
    assert response.model_extra["object"] == _VLLM_RESPONSE["object"]
    assert response.model_extra["diagnostics"] == _VLLM_RESPONSE["diagnostics"]


@pytest.mark.asyncio
async def test_hosted_vllm_uses_key_and_base_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://vllm.local:8000/v1")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "vllm-key")
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_VLLM_RESPONSE)

    await litellm.asystemone(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        state="The package arrived broken.",
        questions={"is_defect": {"type": "choice", "criteria": {"yes": None, "no": None}}},
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer vllm-key"


@pytest.mark.asyncio
async def test_hosted_vllm_api_base_with_v1_suffix_posts_to_v1_systemone(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_VLLM_RESPONSE)

    await litellm.asystemone(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        state="The package arrived broken.",
        questions={"is_defect": {"type": "choice", "criteria": {"yes": None, "no": None}}},
        api_base="http://vllm.local:8000/v1",
    )

    assert route.called


@pytest.mark.asyncio
async def test_hosted_vllm_choice_question_goes_out_as_a_jev_choice_with_the_served_model_name(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_VLLM_RESPONSE)

    await litellm.asystemone(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        state="The package arrived broken.",
        questions={
            "is_defect": {
                "type": "choice",
                "instructions": "Is this a defect?",
                "criteria": {"yes": "defective", "no": "intact"},
            }
        },
        api_base="http://vllm.local:8000",
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "Qwen/Qwen3-0.6B",
        "state": "The package arrived broken.",
        "questions": {
            "is_defect": {
                "type": "choice",
                "instructions": "Is this a defect?",
                "criteria": {"yes": "defective", "no": "intact"},
            }
        },
    }


@pytest.mark.asyncio
async def test_databricks_requires_api_base_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("DATABRICKS_API_BASE", raising=False)
    monkeypatch.setenv("DATABRICKS_API_KEY", "dapi-key")

    with pytest.raises(litellm.BadRequestError, match="DATABRICKS_API_BASE"):
        await litellm.asystemone(
            model="databricks/ai_decide",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_name", ["serving-endpoints/openjev", "openjev?x=1", "openjev#frag", "..", "open jev"]
)
async def test_databricks_rejects_a_serving_endpoint_name_that_would_rewrite_the_url(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint_name: str,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", "https://workspace.example/serving-endpoints")
    monkeypatch.setenv("DATABRICKS_API_KEY", "dapi-key")

    with pytest.raises(litellm.BadRequestError, match="bare serving endpoint name"):
        await litellm.asystemone(
            model=f"databricks/{endpoint_name}",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_databricks_requires_a_key_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", "https://workspace.example")
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)

    with pytest.raises(litellm.AuthenticationError, match="Missing API key for Decisions provider 'databricks'"):
        await litellm.asystemone(
            model="databricks/ai_decide",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base", ["https://workspace.example/serving-endpoints", "https://workspace.example/serving-endpoints/"]
)
async def test_databricks_posts_the_jev_body_to_the_serving_endpoint_invocations_route(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    api_base: str,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", api_base)
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-token")
    route: Final = respx_mock.post(
        f"https://workspace.example/serving-endpoints/{_DATABRICKS_ENDPOINT}/invocations"
    ).respond(json=_DATABRICKS_ENDPOINT_RESPONSE)
    questions: Final = {
        "is_defect": {"type": "noul", "instructions": "Is this a defect?"},
        "sentiment": {"type": "choice", "criteria": {"positive": None, "negative": "unhappy"}},
    }

    response: Final = await litellm.asystemone(
        model=f"databricks/{_DATABRICKS_ENDPOINT}",
        state={"ticket": "export hangs"},
        questions=questions,
    )

    assert route.called
    sent: Final = respx_mock.calls[0].request
    assert sent.headers["authorization"] == "Bearer dapi-token"
    assert json.loads(sent.content) == {
        "model": _DATABRICKS_ENDPOINT,
        "state": {"ticket": "export hangs"},
        "questions": questions,
    }
    assert response.model == "/mosaicml/local_model"
    assert isinstance(response.answers["is_defect"], NoulAnswer)
    assert isinstance(response.answers["sentiment"], ChoiceAnswer)
    assert response.hidden_params["custom_llm_provider"] == "databricks"
    assert response.hidden_params["model"] == f"databricks/{_DATABRICKS_ENDPOINT}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base",
    [
        "https://workspace.example",
        "https://workspace.example/",
        "https://workspace.example/serving-endpoints",
        "https://workspace.example/serving-endpoints/",
    ],
)
async def test_databricks_posts_the_systemone_body_without_model_to_the_ai_decide_route(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    api_base: str,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", api_base)
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-token")
    route: Final = respx_mock.post(_DATABRICKS_ROUTE).respond(json=_DATABRICKS_RESPONSE)
    questions: Final = {
        "is_defect": {"type": "noul", "instructions": "Is this a defect?"},
        "sentiment": {"type": "choice", "criteria": {"positive": None, "negative": "unhappy"}},
    }

    response: Final = await litellm.adecisions(
        model="databricks/ai_decide",
        state={"ticket": "export hangs"},
        questions=questions,
    )

    assert route.called
    sent: Final = respx_mock.calls[0].request
    assert sent.headers["authorization"] == "Bearer dapi-token"
    assert json.loads(sent.content) == {"state": {"ticket": "export hangs"}, "questions": questions}
    assert response.model is None
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)
    assert isinstance(response.answers["sentiment"], ChoiceAnswer)
    assert response.model_extra == {"metadata": {"version": "1.0"}}
    assert response.hidden_params["custom_llm_provider"] == "databricks"
    assert response.hidden_params["model"] == "databricks/ai_decide"


@pytest.mark.asyncio
async def test_databricks_router_deployment_sends_its_own_key_to_its_own_base(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", "https://other-workspace.example")
    monkeypatch.setenv("DATABRICKS_API_KEY", "env-key-stays-home")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "databricks/ai_decide",
                    "api_base": "https://workspace.example",
                    "api_key": "deployment-key",
                },
            }
        ]
    )
    route: Final = respx_mock.post(_DATABRICKS_ROUTE).respond(json=_DATABRICKS_RESPONSE)

    response: Final = await router.asystemone(
        model="decider",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer deployment-key"
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)


_PROVIDERS_WHOSE_CHAT_MODELS_ALSO_DECIDE: Final = frozenset(
    {
        LlmProviders.OPENAI.value,
        LlmProviders.AZURE.value,
        LlmProviders.OPENROUTER.value,
        LlmProviders.HOSTED_VLLM.value,
        LlmProviders.LITELLM_PROXY.value,
    }
)
_DEDICATED_DECIDER_PROVIDERS: Final[tuple[str, ...]] = tuple(
    sorted(
        provider.value
        for provider in LlmProviders
        if provider.value not in _PROVIDERS_WHOSE_CHAT_MODELS_ALSO_DECIDE
        and ProviderConfigManager.get_provider_decisions_config(model="", provider=provider) is not None
    )
)


@pytest.mark.parametrize("provider", _DEDICATED_DECIDER_PROVIDERS)
def test_every_dedicated_decider_provider_ships_a_decisions_mode_cost_map_entry(provider: str) -> None:
    evaluation_entries: Final = tuple(
        name
        for name, info in litellm.model_cost.items()
        if isinstance(info, Mapping)
        and info.get("litellm_provider") == provider
        and info.get("mode") in ("evaluation", "decisions")
    )

    assert evaluation_entries, f"a {provider} decider would be health-checked as chat without a Decisions mode entry"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "url"),
    (
        (None, "https://api.openai.com/v1/decisions"),
        ("https://gateway.example/v1", "https://gateway.example/v1/decisions"),
    ),
)
async def test_openai_decisions_translate_systemone_to_the_openai_wire_contract_and_back(
    api_base: str | None,
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    decisions_pricing_fields: None,
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post(url).respond(json=_OPENAI_RESPONSE)

    response: Final = await litellm.asystemone(
        model="openai/gpt-6-luna",
        state="The package arrived broken.",
        questions={
            "is_defect": {"type": "noul", "instructions": "Is this a defect?"},
            "sentiment": {
                "type": "choice",
                "instructions": "How does the customer feel?",
                "criteria": {"positive": None, "negative": "unhappy"},
            },
        },
        api_key="caller-key",
        api_base=api_base,
    )

    assert route.called
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer caller-key"
    assert json.loads(request.content) == {
        "model": "gpt-6-luna",
        "input": "The package arrived broken.",
        "questions": [
            {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"},
            {
                "type": "choice",
                "name": "sentiment",
                "instructions": "How does the customer feel?",
                "choices": [{"value": "positive"}, {"value": "negative", "description": "unhappy"}],
            },
        ],
    }
    assert response.answers == {"is_defect": NoulAnswer(type="noul", noul=0.9)}
    assert response.hidden_params["custom_llm_provider"] == "openai"
    expected_cost: Final = _INPUT_TOKENS * _GPT_6_LUNA_DECISIONS_INPUT_RATE
    assert expected_cost > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    ("settings", "env", "url", "authorization"),
    (
        ({"openai_key": "sdk-key"}, {}, "https://api.openai.com/v1/decisions", "Bearer sdk-key"),
        (
            {"api_key": "global-key", "openai_key": "sdk-key"},
            {"OPENAI_API_KEY": "env-key"},
            "https://api.openai.com/v1/decisions",
            "Bearer global-key",
        ),
        (
            {},
            {"OPENAI_API_KEY": "env-key", "OPENAI_API_BASE": "https://legacy.example/v1"},
            "https://legacy.example/v1/decisions",
            "Bearer env-key",
        ),
        (
            {"api_base": "https://sdk.example"},
            {"OPENAI_API_KEY": "env-key", "OPENAI_BASE_URL": "https://env.example"},
            "https://sdk.example/v1/decisions",
            "Bearer env-key",
        ),
    ),
    ids=("openai_key", "api_key_before_env", "openai_api_base_env", "api_base_before_env"),
)
def test_openai_decisions_use_the_same_settings_as_other_openai_calls(
    settings: Mapping[str, str],
    env: Mapping[str, str],
    url: str,
    authorization: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    for name in ("api_key", "openai_key", "api_base"):
        monkeypatch.setattr(litellm, name, settings.get(name))
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    route: Final = respx_mock.post(url).respond(json=_OPENAI_RESPONSE)

    litellm.systemone(
        model="openai/gpt-6-luna",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == authorization


@pytest.mark.asyncio
async def test_openai_format_calls_to_a_systemone_provider_get_openai_format_answers(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(
        model="typesafe/jev-1.13",
        input="review",
        questions=[
            {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"},
            {
                "type": "choice",
                "name": "sentiment",
                "instructions": "Tone?",
                "choices": [{"value": "positive"}, {"value": "negative"}],
            },
        ],
        api_key="caller-key",
    )

    assert route.called
    assert tuple(json.loads(respx_mock.calls[0].request.content)["questions"]) == ("is_defect", "sentiment")
    assert isinstance(response, OpenAIDecisionResponse)
    assert [answer.model_dump(mode="json") for answer in response.answers] == [
        {"type": "predicate", "name": "is_defect", "probability": 0.9},
        {
            "type": "choice",
            "name": "sentiment",
            "choice": "positive",
            "probabilities": [{"value": "positive", "probability": 0.8}, {"value": "negative", "probability": 0.2}],
            "confidence": 0.8,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "request_kwargs", "message"),
    (
        (
            "openai/gpt-6-luna",
            {
                "input": "review",
                "images": ["data:image/png;base64,AA=="],
                "questions": [{"type": "predicate", "instructions": "Is this a defect?"}],
            },
            "send images as input_image content parts",
        ),
    ),
    ids=("images_and_input",),
)
async def test_requests_a_provider_cannot_serve_are_rejected_before_http(
    respx_mock: respx.MockRouter,
    model: str,
    request_kwargs: Mapping[str, object],
    message: str,
) -> None:
    with pytest.raises(litellm.BadRequestError, match=message):
        await litellm.adecisions(model=model, api_key="caller-key", **request_kwargs)

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_openrouter_decisions_uses_provider_reported_cost_without_cost_map(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(litellm.model_cost, "openrouter/typesafe/jev-1.13", raising=False)
    cost: Final = 1.1802e-5
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(
        json={
            "model": "typesafe/jev-1.13",
            "answers": _RESPONSE["answers"],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": _OUTPUT_TOKENS,
                "cost": cost,
            },
        }
    )

    response: Final = await litellm.asystemone(
        model="openrouter/typesafe/jev-1.13",
        state={"source": "unit-test"},
        questions=_QUESTIONS,
        api_key="caller-key",
    )

    assert route.called
    assert get_response_cost_from_hidden_params(response.hidden_params) == cost


_SAFETY_IDENTIFIER: Final = "end-user-7"
_PREDICATE_QUESTIONS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"},
)
_PREDICATE_REQUESTS: Final[tuple[tuple[str, Mapping[str, object]], ...]] = (
    ("decisions", MappingProxyType({"input": "review", "questions": _PREDICATE_QUESTIONS})),
    (
        "systemone",
        MappingProxyType(
            {"state": "review", "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}}
        ),
    ),
)
_PREDICATE_REQUEST_IDS: Final = ("decisions", "systemone")


@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
def test_safety_identifier_is_refused_before_http_when_the_provider_cannot_take_it(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"safety_identifier.*drop_params") as caught:
        getattr(litellm, api)(
            model="perplexity/pplx-decider-v1-27b",
            safety_identifier=_SAFETY_IDENTIFIER,
            api_key="caller-key",
            **request_kwargs,
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("call", "global"))
async def test_safety_identifier_is_dropped_from_the_wire_under_drop_params(
    scope: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", scope == "global")
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(
        model="perplexity/pplx-decider-v1-27b",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        safety_identifier=_SAFETY_IDENTIFIER,
        api_key="caller-key",
        **({"drop_params": True} if scope == "call" else {}),
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert isinstance(response, OpenAIDecisionResponse)
    assert [answer.model_dump(mode="json") for answer in response.answers] == [
        {"type": "predicate", "name": "is_defect", "probability": 0.9}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
async def test_safety_identifier_reaches_openai_whether_or_not_params_are_dropped(
    drop_params: bool,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna",
        safety_identifier=_SAFETY_IDENTIFIER,
        api_key="caller-key",
        **request_kwargs,
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "safety_identifier": _SAFETY_IDENTIFIER,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_non_string_safety_identifier_is_rejected_before_http(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    invalid_safety_identifier: Final[Mapping[str, object]] = MappingProxyType({"safety_identifier": 7})

    with pytest.raises(litellm.BadRequestError, match=r"(?s)Invalid Decisions request.*safety_identifier"):
        await getattr(litellm, f"a{api}")(
            model="openai/gpt-6-luna", api_key="caller-key", **request_kwargs, **invalid_safety_identifier
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_non_string_safety_identifier_is_dropped_from_the_wire_under_drop_params(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    dropped_safety_identifier: Final[Mapping[str, object]] = MappingProxyType(
        {"safety_identifier": 7, "drop_params": True}
    )

    await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna", api_key="caller-key", **request_kwargs, **dropped_safety_identifier
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }


_CLOUDFLARE_RUN_URL: Final = "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare"
_PERPLEXITY_DECISIONS_URL: Final = "https://api.perplexity.ai/v1/decisions"
_PNG_DATA_URL: Final = "data:image/png;base64,AA=="
_REMOTE_IMAGE_URL: Final = "https://images.example/screen.png"
_SCREEN_TEXT: Final = "Is the screen cracked?"
_SYSTEMONE_PREDICATE: Final[Mapping[str, object]] = MappingProxyType(
    {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}
)


def _screen_messages(image_url: str) -> tuple[Mapping[str, object], ...]:
    return (
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": _SCREEN_TEXT},
                {"type": "input_image", "image_url": image_url, "detail": "high"},
            ],
        },
    )


def _image_requests(image_url: str) -> tuple[tuple[str, Mapping[str, object]], ...]:
    return (
        ("decisions", MappingProxyType({"input": _screen_messages(image_url), "questions": _PREDICATE_QUESTIONS})),
        (
            "systemone",
            MappingProxyType({"state": _SCREEN_TEXT, "questions": _SYSTEMONE_PREDICATE, "images": [image_url]}),
        ),
    )


@pytest.fixture
def cloudflare_account(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cloudflare-key")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("model", ("clef", "clef-flash"))
async def test_input_images_reach_cloudflare_clef_as_its_images_field(model: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/{model}").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(
        model=f"cloudflare/{model}",
        input=(
            *_screen_messages(_PNG_DATA_URL),
            {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/webp;base64,BB=="}]},
            {"role": "user", "content": "Order 1234."},
        ),
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": model,
        "state": f"{_SCREEN_TEXT}\n\nOrder 1234.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL, "data:image/webp;base64,BB=="],
    }
    assert isinstance(response, OpenAIDecisionResponse)


@pytest.mark.usefixtures("cloudflare_account")
def test_systemone_images_reach_cloudflare_clef_in_the_callers_form(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    response: Final = litellm.systemone(
        model="cloudflare/clef",
        state={"ticket": 1234},
        questions=_SYSTEMONE_PREDICATE,
        images=[_PNG_DATA_URL, {"content_type": "image/webp", "base64": "BB=="}],
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "clef",
        "state": {"ticket": 1234},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL, {"content_type": "image/webp", "base64": "BB=="}],
    }
    assert isinstance(response, DecisionsResponse)


@pytest.mark.asyncio
class _InputRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[object] = []

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.inputs.append(kwargs.get("input"))


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_REMOTE_IMAGE_URL), ids=_PREDICATE_REQUEST_IDS)
async def test_logging_callbacks_get_the_image_url_the_caller_sent_while_cloudflare_gets_its_bytes(
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    async_only_image_fetch,
) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)
    recording_logger: Final = _InputRecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recording_logger])

    await getattr(litellm, f"a{api}")(model="cloudflare/clef", **request_kwargs)
    await _drain_logging_worker()

    wire_body: Final = json.loads(route.calls[0].request.content)
    assert wire_body["images"] == [async_only_image_fetch.data_url]
    assert recording_logger.inputs == [{**wire_body, "images": [_REMOTE_IMAGE_URL]}]


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_REMOTE_IMAGE_URL), ids=_PREDICATE_REQUEST_IDS)
async def test_remote_images_are_fetched_off_the_event_loop_and_inlined_for_cloudflare(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, async_only_image_fetch
) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    await getattr(litellm, f"a{api}")(model="cloudflare/clef", **request_kwargs)

    assert async_only_image_fetch.fetched == [_REMOTE_IMAGE_URL]
    assert json.loads(route.calls[0].request.content)["images"] == [async_only_image_fetch.data_url]


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_REMOTE_IMAGE_URL), ids=_PREDICATE_REQUEST_IDS)
def test_sync_decisions_fetch_and_inline_remote_images_for_cloudflare(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    png: Final = b"\x89PNG\r\n\x1a\n"
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(content=png, headers={"content-type": "image/png"})
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    getattr(litellm, api)(model="cloudflare/clef", **request_kwargs)

    assert image_route.call_count == 1
    assert json.loads(route.calls[0].request.content)["images"] == [
        f"data:image/png;base64,{base64.b64encode(png).decode()}"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("sync", (False, True), ids=("async", "sync"))
async def test_remote_image_downloads_use_the_callers_timeout(
    sync: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()))
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(
        content=b"\x89PNG\r\n\x1a\n", headers={"content-type": "image/png"}
    )
    respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)
    request_kwargs: Final = {**_image_requests(_REMOTE_IMAGE_URL)[1][1], "model": "cloudflare/clef", "timeout": 7.0}

    if sync:
        litellm.systemone(**request_kwargs)
    else:
        await litellm.asystemone(**request_kwargs)

    sent_timeout: Final = image_route.calls.last.request.extensions["timeout"]
    assert sent_timeout.keys() == httpx.Timeout(7.0).as_dict().keys()
    assert all(6.0 < seconds <= 7.0 for seconds in sent_timeout.values()), sent_timeout


@pytest.mark.asyncio
async def test_remote_input_images_reach_openai_unfetched(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, async_only_image_fetch
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        input=_screen_messages(_REMOTE_IMAGE_URL),
        questions=_PREDICATE_QUESTIONS,
        api_key="caller-key",
    )

    assert json.loads(route.calls[0].request.content)["input"][0]["content"][1]["image_url"] == _REMOTE_IMAGE_URL
    assert async_only_image_fetch.fetched == []


_IMAGE_REFUSALS: Final[tuple[tuple[str, Mapping[str, object], str], ...]] = (
    ("decisions", _image_requests(_PNG_DATA_URL)[0][1], "input_image"),
    ("systemone", _image_requests(_PNG_DATA_URL)[1][1], "images"),
)


@pytest.mark.parametrize(("api", "request_kwargs", "param"), _IMAGE_REFUSALS, ids=_PREDICATE_REQUEST_IDS)
def test_images_are_refused_before_http_when_the_provider_cannot_take_them(
    api: str,
    request_kwargs: Mapping[str, object],
    param: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"\['{param}'\].*drop_params") as caught:
        getattr(litellm, api)(model="perplexity/pplx-decider-v1-27b", api_key="caller-key", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_PNG_DATA_URL), ids=_PREDICATE_REQUEST_IDS)
async def test_images_are_dropped_from_the_wire_under_drop_params(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    await getattr(litellm, f"a{api}")(
        model="perplexity/pplx-decider-v1-27b", api_key="caller-key", drop_params=True, **request_kwargs
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_REVIEW_POLICY: Final = "A defect is damage that makes the item unusable."
_CACHED_POLICY_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "role": "developer",
    "content": [
        {"type": "input_text", "text": _REVIEW_POLICY, "prompt_cache_breakpoint": {"mode": "explicit"}},
    ],
}
_CACHED_POLICY_USER_MESSAGE: Final[Mapping[str, object]] = {**_CACHED_POLICY_MESSAGE, "role": "user"}
_REVIEW_MESSAGE: Final[Mapping[str, object]] = {"type": "message", "role": "user", "content": _SCREEN_TEXT}
_PROMPT_CACHE_KWARGS: Final[Mapping[str, object]] = MappingProxyType(
    {"prompt_cache_key": "defect-review", "prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
async def test_prompt_cache_controls_reach_openai_on_the_wire(
    drop_params: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[_CACHED_POLICY_MESSAGE, _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
        **_PROMPT_CACHE_KWARGS,
    )

    assert route.called
    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": [_CACHED_POLICY_MESSAGE, _REVIEW_MESSAGE],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "prompt_cache_key": "defect-review",
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
    }


@pytest.mark.asyncio
async def test_litellm_proxy_hop_keeps_breakpoints_but_not_cache_key_or_options(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="litellm_proxy/gemini/gemini-decision-1",
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
        input=[_CACHED_POLICY_MESSAGE, _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
        **_PROMPT_CACHE_KWARGS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gemini/gemini-decision-1",
        "input": [_CACHED_POLICY_MESSAGE, _REVIEW_MESSAGE],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }


def _policy_message_with_breakpoint(marker: object) -> Mapping[str, object]:
    return {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": _REVIEW_POLICY, "prompt_cache_breakpoint": marker}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
async def test_typed_prompt_cache_values_reach_openai_on_the_wire(
    drop_params: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[
            _policy_message_with_breakpoint(OpenAIDecisionPromptCacheBreakpoint(mode="explicit", ttl="12h")),
            _REVIEW_MESSAGE,
        ],
        questions=_PREDICATE_QUESTIONS,
        prompt_cache_key="defect-review",
        prompt_cache_options=OpenAIDecisionPromptCacheOptions(mode="explicit", ttl="12h"),
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": [_policy_message_with_breakpoint({"mode": "explicit", "ttl": "12h"}), _REVIEW_MESSAGE],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "prompt_cache_key": "defect-review",
        "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
    }


@pytest.mark.asyncio
async def test_drop_params_trims_a_breakpoint_in_a_typed_message_before_openai(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    typed_policy: Final = OpenAIDecisionInputMessage(
        role="developer",
        content=[
            OpenAIDecisionInputText(
                type="input_text",
                text=_REVIEW_POLICY,
                prompt_cache_breakpoint=OpenAIDecisionPromptCacheBreakpoint(mode="explicit", ttl="7d", scope="org"),
            )
        ],
    )

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[typed_policy, _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content)["input"] == [
        _policy_message_with_breakpoint({"mode": "explicit"}),
        _REVIEW_MESSAGE,
    ]


_SUPPORT_TEAM_NOTE: Final = "Answer for the support team."


_SCREEN_MESSAGE_WITH_BREAKPOINT: Final[Mapping[str, object]] = {
    "role": "user",
    "content": [{"type": "input_text", "text": _SCREEN_TEXT, "prompt_cache_breakpoint": {"mode": "explicit"}}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
async def test_prompt_cache_controls_are_dropped_for_a_provider_without_prompt_cache(
    drop_params: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    await litellm.adecisions(
        model="perplexity/pplx-decider-v1-27b",
        api_key="caller-key",
        input=[_CACHED_POLICY_USER_MESSAGE, _SCREEN_MESSAGE_WITH_BREAKPOINT],
        questions=_PREDICATE_QUESTIONS,
        drop_params=drop_params,
        **_PROMPT_CACHE_KWARGS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": f"{_REVIEW_POLICY}\n\n{_SCREEN_TEXT}",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.parametrize("role", ("developer", "system"))
def test_developer_and_system_messages_are_refused_by_a_provider_without_them(
    role: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match="developer and system messages"):
        litellm.decisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[{"role": role, "content": _SUPPORT_TEAM_NOTE}, _REVIEW_MESSAGE],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


def test_drop_params_drops_developer_and_system_messages_for_a_provider_without_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    litellm.decisions(
        model="perplexity/pplx-decider-v1-27b",
        api_key="caller-key",
        input=[_CACHED_POLICY_MESSAGE, {"role": "system", "content": _SUPPORT_TEAM_NOTE}, _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def test_drop_params_refuses_input_with_only_developer_and_system_messages_for_a_provider_without_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="leaves no input to decide on"):
        litellm.decisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[_CACHED_POLICY_MESSAGE, {"role": "system", "content": _SUPPORT_TEAM_NOTE}],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


_UNSENT_PROMPT_CACHE_VALUES: Final[tuple[Mapping[str, object], ...]] = (
    MappingProxyType({"prompt_cache_key": 7}),
    MappingProxyType({"prompt_cache_options": {"mode": "explicit", "ttl": "1h"}}),
)


@pytest.mark.parametrize("prompt_cache_kwargs", _UNSENT_PROMPT_CACHE_VALUES, ids=("non_string_key", "unknown_ttl"))
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
def test_prompt_cache_values_are_dropped_for_a_provider_without_prompt_cache(
    drop_params: bool,
    prompt_cache_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    litellm.decisions(
        model="perplexity/pplx-decider-v1-27b",
        api_key="caller-key",
        input=_SCREEN_TEXT,
        questions=_PREDICATE_QUESTIONS,
        **prompt_cache_kwargs,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_MALFORMED_BREAKPOINT_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "role": "user",
    "content": [
        {
            "type": "input_text",
            "text": _REVIEW_POLICY,
            "prompt_cache_breakpoint": {"mode": "always"},
        },
    ],
}


def test_malformed_prompt_cache_breakpoints_are_ignored_by_a_provider_without_prompt_cache(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    litellm.decisions(
        model="perplexity/pplx-decider-v1-27b",
        api_key="caller-key",
        input=[_MALFORMED_BREAKPOINT_MESSAGE, _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": f"{_REVIEW_POLICY}\n\n{_SCREEN_TEXT}",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def test_malformed_prompt_cache_breakpoints_are_refused_for_openai(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="prompt_cache_breakpoint"):
        litellm.decisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[_MALFORMED_BREAKPOINT_MESSAGE, _REVIEW_MESSAGE],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


def test_prompt_cache_controls_next_to_state_are_ignored(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.warns(UserWarning, match="deprecated"):
        litellm.decisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            state=_SCREEN_TEXT,
            questions=_SYSTEMONE_PREDICATE,
            **_PROMPT_CACHE_KWARGS,
        )

    assert json.loads(route.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_MALFORMED_IMAGE_ENTRIES: Final[tuple[Mapping[str, object] | str, ...]] = (
    {"url": _PNG_DATA_URL},
    {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
    {"content_type": "image/png", "base64": "AA==", "detail": "high"},
    {"content_type": "text/plain", "base64": "AA=="},
    {"content_type": "image/png", "base64": ""},
    "a" * 5000,
    "data:text/plain;base64,AA==",
)
_MALFORMED_IMAGE_ENTRY_IDS: Final = (
    "url_object",
    "chat_image_url",
    "extra_key",
    "non_image_type",
    "empty_base64",
    "not_a_url",
    "non_image_data_url",
)
_MALFORMED_IMAGES: Final[tuple[object, ...]] = (_PNG_DATA_URL, *([entry] for entry in _MALFORMED_IMAGE_ENTRIES))
_MALFORMED_IMAGE_IDS: Final = ("bare_string", *_MALFORMED_IMAGE_ENTRY_IDS)


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("images", _MALFORMED_IMAGES, ids=_MALFORMED_IMAGE_IDS)
def test_malformed_images_are_rejected_before_http(
    images: object, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"(?s)Invalid Decisions request.*images"):
        litellm.systemone(model="cloudflare/clef", state=_SCREEN_TEXT, questions=_SYSTEMONE_PREDICATE, images=images)

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("images", _MALFORMED_IMAGES, ids=_MALFORMED_IMAGE_IDS)
async def test_malformed_images_are_dropped_from_the_wire_under_drop_params(
    images: object, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    await litellm.asystemone(
        model="cloudflare/clef", state=_SCREEN_TEXT, questions=_SYSTEMONE_PREDICATE, images=images, drop_params=True
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "clef",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("entry", _MALFORMED_IMAGE_ENTRIES, ids=_MALFORMED_IMAGE_ENTRY_IDS)
async def test_a_malformed_image_under_drop_params_keeps_the_well_formed_ones(
    entry: Mapping[str, object] | str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    await litellm.asystemone(
        model="cloudflare/clef",
        state=_SCREEN_TEXT,
        questions=_SYSTEMONE_PREDICATE,
        images=[entry, _PNG_DATA_URL, {"content_type": "image/png", "base64": "AA=="}],
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content)["images"] == [
        _PNG_DATA_URL,
        {"content_type": "image/png", "base64": "AA=="},
    ]


@pytest.mark.asyncio
async def test_empty_images_next_to_input_are_ignored(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        images=[],
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }


@pytest.mark.asyncio
async def test_images_next_to_input_are_dropped_under_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        images=[_PNG_DATA_URL],
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }


def _cloudflare_image_requests(count: int) -> tuple[tuple[str, Mapping[str, object]], ...]:
    return (
        (
            "decisions",
            MappingProxyType(
                {
                    "input": (
                        {
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": _PNG_DATA_URL} for _ in range(count)],
                        },
                    ),
                    "questions": _PREDICATE_QUESTIONS,
                }
            ),
        ),
        (
            "systemone",
            MappingProxyType(
                {"state": _SCREEN_TEXT, "questions": _SYSTEMONE_PREDICATE, "images": [_PNG_DATA_URL] * count}
            ),
        ),
    )


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _cloudflare_image_requests(5), ids=_PREDICATE_REQUEST_IDS)
def test_more_images_than_cloudflare_takes_are_refused_before_any_download_or_http(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="at most 4 images per request, got 5") as caught:
        getattr(litellm, api)(model="cloudflare/clef", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _cloudflare_image_requests(4), ids=_PREDICATE_REQUEST_IDS)
def test_the_four_images_cloudflare_takes_reach_it(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    getattr(litellm, api)(model="cloudflare/clef", **request_kwargs)

    assert json.loads(route.calls[0].request.content)["images"] == [_PNG_DATA_URL] * 4


@pytest.mark.asyncio
async def test_dropping_the_only_input_images_is_rejected_before_http(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"\['input_image'\].*leaves no input") as caught:
        await litellm.adecisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[{"role": "user", "content": [{"type": "input_image", "image_url": _PNG_DATA_URL}]}],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert caught.value.status_code == 400
    assert not route.called


_MALFORMED_IMAGE_URLS: Final = ("not-an-image", "data:application/pdf;base64,AA==", "ftp://images.example/a.png")
_MALFORMED_IMAGE_URL_IDS: Final = ("not_a_url", "pdf_data_url", "ftp_url")
_OPENAI_DECISIONS_URL: Final = "https://api.openai.com/v1/decisions"


@pytest.fixture
def openai_default_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


@pytest.mark.usefixtures("cloudflare_account", "openai_default_base")
@pytest.mark.parametrize(
    ("model", "upstream"),
    (("cloudflare/clef", f"{_CLOUDFLARE_RUN_URL}/clef"), ("openai/gpt-6-luna", _OPENAI_DECISIONS_URL)),
    ids=("clef", "luna"),
)
@pytest.mark.parametrize("image_url", _MALFORMED_IMAGE_URLS, ids=_MALFORMED_IMAGE_URL_IDS)
def test_malformed_input_image_urls_are_rejected_before_http(
    model: str, upstream: str, image_url: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(upstream).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"Invalid Decisions request: 1 input_image") as caught:
        litellm.decisions(
            model=model, api_key="caller-key", input=_screen_messages(image_url), questions=_PREDICATE_QUESTIONS
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("image_url", _MALFORMED_IMAGE_URLS, ids=_MALFORMED_IMAGE_URL_IDS)
async def test_a_malformed_input_image_under_drop_params_keeps_the_text_and_well_formed_images(
    image_url: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    await litellm.adecisions(
        model="cloudflare/clef",
        input=(
            *_screen_messages(image_url),
            {"role": "user", "content": [{"type": "input_image", "image_url": image_url}]},
            {"role": "user", "content": [{"type": "input_image", "image_url": _PNG_DATA_URL}]},
        ),
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "clef",
        "state": _SCREEN_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL],
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
async def test_dropping_the_only_malformed_input_images_is_rejected_before_http(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"Invalid Decisions request: 2 input_image") as caught:
        await litellm.adecisions(
            model="cloudflare/clef",
            input=[
                {"role": "user", "content": [{"type": "input_image", "image_url": url}]}
                for url in _MALFORMED_IMAGE_URLS[:2]
            ],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert caught.value.status_code == 400
    assert not route.called


_ORDER_EVIDENCE: Final[Mapping[str, object]] = MappingProxyType(
    {"ticket": {"body": "Please refund the duplicate charge.", "attachment": None}, "order": {"charges": [49, 49]}}
)
_EVIDENCE_INSTRUCTION: Final[Mapping[str, object]] = MappingProxyType(
    {"type": "input_text", "text": "Evaluate the ticket using the order evidence."}
)


def _evidence_message(data: object) -> Mapping[str, object]:
    return {
        "type": "message",
        "role": "user",
        "content": [dict(_EVIDENCE_INSTRUCTION), {"type": "input_json", "data": data}],
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    "data",
    (dict(_ORDER_EVIDENCE), [dict(_ORDER_EVIDENCE), {"refund": None}]),
    ids=("object", "array_of_objects"),
)
async def test_openai_receives_input_json_parts_as_sent(data: object, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[_evidence_message(data)],
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content)["input"] == [_evidence_message(data)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("data", ("ticket 7", [1, 2]), ids=("string_data", "scalar_array_data"))
async def test_input_json_shapes_openai_refuses_are_refused_before_http(
    data: object, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request"):
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[_evidence_message(data)],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert not route.called


@pytest.mark.asyncio
async def test_input_json_is_refused_by_a_provider_without_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['input_json'\].*drop_params"):
        await litellm.adecisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[_evidence_message(dict(_ORDER_EVIDENCE))],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url", "upstream_model"),
    (
        ("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL, "pplx-decider-v1-27b"),
        ("typesafe/jev-1.13", "https://api.typesafe.ai/v1/systemone", "jev-1.13"),
    ),
    ids=("perplexity", "typesafe"),
)
async def test_drop_params_drops_input_json_for_a_provider_without_it(
    model: str, url: str, upstream_model: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    await litellm.adecisions(
        model=model,
        api_key="caller-key",
        input=[_evidence_message(dict(_ORDER_EVIDENCE)), {"role": "user", "content": _SCREEN_TEXT}],
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": upstream_model,
        "state": f"{_EVIDENCE_INSTRUCTION['text']}\n\n{_SCREEN_TEXT}",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.asyncio
async def test_drop_params_refuses_input_with_only_input_json_for_a_provider_without_it(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="leaves no input to decide on"):
        await litellm.adecisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[{"role": "user", "content": [{"type": "input_json", "data": dict(_ORDER_EVIDENCE)}]}],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert not route.called


_MIB: Final = 1024 * 1024


def _png_data_url(decoded_bytes: int) -> str:
    return f"data:image/png;base64,{base64.b64encode(bytes(decoded_bytes)).decode()}"


def _png_object(decoded_bytes: int) -> Mapping[str, object]:
    return {"content_type": "image/png", "base64": base64.b64encode(bytes(decoded_bytes)).decode()}


_OVERSIZED_IMAGES: Final[tuple[tuple[Sequence[object], str], ...]] = (
    ((_png_data_url(4 * _MIB + 1),), "images of at most 4,194,304 bytes (4 MiB) each, got one of 4,194,305 bytes"),
    ((_png_object(4 * _MIB + 1),), "images of at most 4,194,304 bytes (4 MiB) each, got one of 4,194,305 bytes"),
    (
        (_png_data_url(4 * _MIB), _png_object(4 * _MIB), _png_data_url(1)),
        "at most 8,388,608 bytes (8 MiB) of images per request, got 8,388,609 bytes",
    ),
)


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    ("images", "refusal"), _OVERSIZED_IMAGES, ids=("data_url_over_4mib", "object_over_4mib", "total_over_8mib")
)
def test_images_over_cloudflares_size_limits_are_refused_before_http(
    images: Sequence[object], refusal: str, drop_params: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=re.escape(f"cloudflare takes {refusal}")) as caught:
        litellm.systemone(
            model="cloudflare/clef",
            state=_SCREEN_TEXT,
            questions=_SYSTEMONE_PREDICATE,
            images=images,
            drop_params=drop_params,
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
async def test_images_at_cloudflares_size_limits_reach_it(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)
    at_limits: Final = (_png_data_url(4 * _MIB), _png_object(4 * _MIB))

    await litellm.adecisions(
        model="cloudflare/clef",
        input=[{"role": "user", "content": [{"type": "input_image", "image_url": _png_data_url(4 * _MIB)}]}],
        questions=_PREDICATE_QUESTIONS,
    )
    await litellm.asystemone(
        model="cloudflare/clef", state=_SCREEN_TEXT, questions=_SYSTEMONE_PREDICATE, images=at_limits
    )

    assert json.loads(route.calls[0].request.content)["images"] == [_png_data_url(4 * _MIB)]
    assert json.loads(route.calls[1].request.content)["images"] == list(at_limits)


@pytest.mark.usefixtures("cloudflare_account")
def test_a_downloaded_image_over_cloudflares_limit_is_refused_before_the_cloudflare_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(
        content=bytes(4 * _MIB + 1), headers={"content-type": "image/png"}
    )
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="got one of 4,194,305 bytes") as caught:
        litellm.systemone(
            model="cloudflare/clef", state=_SCREEN_TEXT, questions=_SYSTEMONE_PREDICATE, images=[_REMOTE_IMAGE_URL]
        )

    assert caught.value.status_code == 400
    assert image_route.call_count == 1
    assert not route.called


@pytest.mark.usefixtures("cloudflare_account")
def test_remote_image_urls_with_an_uppercase_scheme_are_inlined_for_cloudflare(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    png: Final = b"\x89PNG\r\n\x1a\n"
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(content=png, headers={"content-type": "image/png"})
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    litellm.systemone(
        model="cloudflare/clef",
        state=_SCREEN_TEXT,
        questions=_SYSTEMONE_PREDICATE,
        images=[_REMOTE_IMAGE_URL.replace("https://", "HTTPS://")],
    )

    assert image_route.call_count == 1
    assert json.loads(route.calls[0].request.content)["images"] == [
        f"data:image/png;base64,{base64.b64encode(png).decode()}"
    ]


_PNG_DATA_URL_WITH_NAME: Final = "data:image/png;name=screen.png;base64,AA=="
_GIF_DATA_URL: Final = "data:image/gif;base64,R0lGODlh"
_CLOUDFLARE_TYPE_REFUSAL: Final = "cloudflare takes only image/jpeg, image/jpg, image/png, image/webp images, got "


@pytest.mark.usefixtures("openai_default_base")
def test_a_data_url_with_media_type_parameters_reaches_openai_unchanged(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_RESPONSE)

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=_screen_messages(_PNG_DATA_URL_WITH_NAME),
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content)["input"][0]["content"][1]["image_url"] == _PNG_DATA_URL_WITH_NAME


@pytest.mark.usefixtures("cloudflare_account")
def test_cloudflare_gets_images_without_media_type_parameters(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    litellm.systemone(
        model="cloudflare/clef",
        state=_SCREEN_TEXT,
        questions=_SYSTEMONE_PREDICATE,
        images=[
            _PNG_DATA_URL_WITH_NAME.replace("image/png", "IMAGE/PNG"),
            {"content_type": "image/webp;name=screen.webp", "base64": "BB=="},
        ],
    )

    assert json.loads(route.calls[0].request.content)["images"] == [
        _PNG_DATA_URL,
        {"content_type": "image/webp", "base64": "BB=="},
    ]


_REFUSED_TYPE_REQUESTS: Final[tuple[tuple[str, Mapping[str, object]], ...]] = (
    ("decisions", {"input": _screen_messages(_GIF_DATA_URL), "questions": _PREDICATE_QUESTIONS}),
    (
        "systemone",
        {
            "state": _SCREEN_TEXT,
            "questions": _SYSTEMONE_PREDICATE,
            "images": [{"content_type": "image/gif", "base64": "R0lGODlh"}],
        },
    ),
)


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _REFUSED_TYPE_REQUESTS, ids=("input_image", "images_object"))
def test_an_image_type_cloudflare_refuses_is_rejected_before_http(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=re.escape(f"{_CLOUDFLARE_TYPE_REFUSAL}image/gif")) as caught:
        getattr(litellm, api)(model="cloudflare/clef", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
async def test_an_image_type_cloudflare_refuses_is_dropped_under_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    await litellm.adecisions(
        model="cloudflare/clef",
        input=(
            *_screen_messages(_GIF_DATA_URL),
            {"role": "user", "content": [{"type": "input_image", "image_url": _PNG_DATA_URL}]},
        ),
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )
    with pytest.raises(litellm.BadRequestError, match=re.escape(f"{_CLOUDFLARE_TYPE_REFUSAL}image/gif")):
        await litellm.adecisions(
            model="cloudflare/clef",
            input=[{"role": "user", "content": [{"type": "input_image", "image_url": _GIF_DATA_URL}]}],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["images"] == [_PNG_DATA_URL]


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloudflare_account")
async def test_an_image_dropped_under_drop_params_does_not_count_toward_the_cloudflare_limit(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)
    gif_then_four_pngs: Final = (
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": _SCREEN_TEXT},
                *({"type": "input_image", "image_url": url} for url in (_GIF_DATA_URL, *(_PNG_DATA_URL,) * 4)),
            ],
        },
    )

    litellm.decisions(
        model="cloudflare/clef", input=gif_then_four_pngs, questions=_PREDICATE_QUESTIONS, drop_params=True
    )
    await litellm.adecisions(
        model="cloudflare/clef", input=gif_then_four_pngs, questions=_PREDICATE_QUESTIONS, drop_params=True
    )

    assert [json.loads(call.request.content)["images"] for call in route.calls] == [[_PNG_DATA_URL] * 4] * 2


@pytest.mark.usefixtures("cloudflare_account")
def test_a_downloaded_page_that_is_not_an_image_is_refused_before_the_cloudflare_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(
        content=b"<html></html>", headers={"content-type": "text/html; charset=utf-8"}
    )
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=re.escape(f"{_CLOUDFLARE_TYPE_REFUSAL}text/html")) as caught:
        litellm.systemone(
            model="cloudflare/clef", state=_SCREEN_TEXT, questions=_SYSTEMONE_PREDICATE, images=[_REMOTE_IMAGE_URL]
        )

    assert caught.value.status_code == 400
    assert image_route.call_count == 1
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base",
    (
        "https://res.services.ai.azure.com",
        "https://res.services.ai.azure.com/",
        "https://res.services.ai.azure.com/models",
        "https://res.services.ai.azure.com/openai/v1",
        "https://res.services.ai.azure.com/api/projects/proj",
        "https://res.services.ai.azure.com/api/projects/proj/openai/v1",
        "https://res.services.ai.azure.com/api/projects/proj/models",
        "https://res.services.ai.azure.com/models?api-version=2024-05-01-preview",
    ),
)
async def test_azure_ai_decision_posts_deployment_to_foundry_systemone_route(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    api_base: str,
) -> None:
    monkeypatch.delenv("AZURE_AI_API_BASE", raising=False)
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    response: Final = await litellm.asystemone(
        model="azure_ai/decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base=api_base,
        api_key="foundry-key",
    )

    assert route.called
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer foundry-key"
    assert "api-key" not in request.headers
    assert json.loads(request.content) == {
        "model": "decision-1",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers == {"is_defect": NoulAnswer(type="noul", noul=0.9)}
    assert response._hidden_params["model"] == "azure_ai/decision-1"


@pytest.mark.asyncio
async def test_azure_ai_decision_model_gets_no_proxy_user_profile_id_since_it_is_not_claude(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    monkeypatch.delenv("AZURE_AI_API_BASE", raising=False)
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    proxy_request_data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=proxy_request_data, headers={}, user_profile_id="uprof_pinned")
    respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    await litellm.asystemone(
        model="azure_ai/decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base="https://res.services.ai.azure.com",
        api_key="foundry-key",
        extra_headers={"Anthropic-User-Profile-Id": "uprof_other"},
        **proxy_request_data,
    )

    assert respx_mock.calls[0].request.headers.get_list("anthropic-user-profile-id") == ["uprof_other"]


@pytest.mark.asyncio
async def test_azure_ai_systemone_uses_its_decisions_pricing_fields(
    respx_mock: respx.MockRouter, decisions_pricing_fields: None
) -> None:
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )
    response: Final = await litellm.asystemone(
        model="azure_ai/Microsoft-Decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base="https://res.services.ai.azure.com",
        api_key="foundry-key",
    )

    assert route.called
    assert response._hidden_params["provider_response_model"] == "azure_ai/Microsoft-Decision-1"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _INPUT_TOKENS * _MICROSOFT_DECISION_1_DECISIONS_INPUT_RATE
    )


@pytest.mark.asyncio
async def test_azure_ai_decision_reads_foundry_env_and_keeps_gateway_path_prefix(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://gateway.example.com/foundry/models")
    monkeypatch.setenv("AZURE_AI_API_KEY", "env-foundry-key")
    route: Final = respx_mock.post("https://gateway.example.com/foundry/providers/microsoft/v1/systemone").respond(
        json=_RESPONSE
    )

    await litellm.asystemone(
        model="azure_ai/decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer env-foundry-key"


@pytest.mark.asyncio
async def test_azure_ai_decision_requires_api_base_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("AZURE_AI_API_BASE", raising=False)
    monkeypatch.setenv("AZURE_AI_API_KEY", "foundry-key")

    with pytest.raises(litellm.BadRequestError, match="Missing AZURE_AI_API_BASE"):
        await litellm.asystemone(
            model="azure_ai/decision-1",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )

    assert len(respx_mock.calls) == 0


def _clear_azure_ai_auth_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_AD_TOKEN", raising=False)
    monkeypatch.delenv("AZURE_TENANT_ID", raising=False)
    monkeypatch.delenv("AZURE_CLIENT_ID", raising=False)
    monkeypatch.delenv("AZURE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("AZURE_USERNAME", raising=False)
    monkeypatch.delenv("AZURE_PASSWORD", raising=False)
    monkeypatch.delenv("AZURE_AI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)


def test_azure_ai_systemone_uses_entra_token_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.systemone(
        model="azure_ai/decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base="https://res.services.ai.azure.com",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer entra-access-token"


@pytest.mark.asyncio
async def test_azure_ai_decisions_use_entra_token_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    await litellm.adecisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer entra-access-token"


def test_azure_ai_systemone_environment_api_key_wins_over_deployment_entra(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    monkeypatch.setenv("AZURE_AI_API_KEY", "env-key")
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.systemone(
        model="azure_ai/decision-1",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_base="https://res.services.ai.azure.com",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer env-key"


@pytest.mark.asyncio
async def test_azure_ai_decisions_environment_api_key_wins_over_deployment_entra(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    monkeypatch.setenv("AZURE_AI_API_KEY", "env-key")
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    await litellm.adecisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer env-key"


def test_azure_ai_decisions_uses_environment_api_key_without_entra_credentials(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    monkeypatch.setenv("AZURE_AI_API_KEY", "env-key")
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.decisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer env-key"


def test_azure_ai_decisions_explicit_api_key_precedes_entra_and_environment(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    monkeypatch.setenv("AZURE_AI_API_KEY", "env-key")
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.decisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
        api_key="call-key",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer call-key"


def test_azure_ai_decisions_does_not_validate_noncredential_params_as_auth(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.decisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
        azure_ad_token="entra-access-token",
        max_retries="three",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer entra-access-token"


def test_azure_ai_decisions_malformed_credential_is_a_sanitized_bad_request(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.decisions(
            model="azure_ai/decision-1",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            api_base="https://res.services.ai.azure.com",
            tenant_id="tenant-id",
            client_id="client-id",
            client_secret=123,
        )

    assert caught.value.status_code == 400
    assert "`client_secret`" in str(caught.value)
    assert "123" not in str(caught.value)
    assert not route.called


def test_azure_ai_decisions_prefer_api_key_when_both_are_set(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    litellm.decisions(
        model="azure_ai/decision-1",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_base="https://res.services.ai.azure.com",
        api_key="foundry-key",
        azure_ad_token="entra-access-token",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer foundry-key"


def test_azure_ai_decisions_without_credentials_raise_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    with pytest.raises(ValueError, match="Missing Azure AI credentials") as helper_error:
        get_azure_ai_auth_headers(None, {})
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    with pytest.raises(litellm.AuthenticationError) as caught:
        litellm.decisions(
            model="azure_ai/decision-1",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            api_base="https://res.services.ai.azure.com",
        )

    assert caught.value.status_code == 401
    assert str(helper_error.value) in str(caught.value)
    assert not route.called


@pytest.mark.asyncio
async def test_azure_ai_systemone_without_credentials_raises_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    _clear_azure_ai_auth_environment(monkeypatch)
    with pytest.raises(ValueError, match="Missing Azure AI credentials") as helper_error:
        get_azure_ai_auth_headers(None, {})
    route: Final = respx_mock.post("https://res.services.ai.azure.com/providers/microsoft/v1/systemone").respond(
        json={**_RESPONSE, "model": "microsoft-decision-1"}
    )

    with pytest.raises(litellm.AuthenticationError) as caught:
        await litellm.asystemone(
            model="azure_ai/decision-1",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_base="https://res.services.ai.azure.com",
        )

    assert caught.value.status_code == 401
    assert str(helper_error.value) in str(caught.value)
    assert not route.called


_CLEF_OMNI_UPSTREAM: Final = "https://example.com/ai/run/@cf/cloudflare/clef-omni"
_CLEF_OMNI_RESPONSE: Final[Mapping[str, object]] = {
    "success": True,
    "result": {
        "model": "clef-omni",
        "answers": {"heard": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 100, "output_tokens": 0},
    },
}
_MEDIA_REQUESTS: Final[tuple[tuple[str, Mapping[str, object]], ...]] = (
    (
        "decisions",
        MappingProxyType(
            {
                "input": "Evaluate the clips",
                "questions": [{"type": "predicate", "name": "heard", "instructions": "Is there speech?"}],
            }
        ),
    ),
    (
        "systemone",
        MappingProxyType(
            {
                "state": "Evaluate the clips",
                "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
            }
        ),
    ),
)


@pytest.mark.parametrize("async_mode", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(("api", "request_kwargs"), _MEDIA_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize("model", ("cloudflare/clef-omni", "cloudflare/@cf/cloudflare/clef-omni"))
@pytest.mark.asyncio
async def test_clef_omni_media_reaches_upstream_in_both_formats(
    respx_mock: respx.MockRouter, async_mode: bool, api: str, request_kwargs: Mapping[str, object], model: str
) -> None:
    audio: Final = [
        "data:audio/wav;base64,YQ==",
        {"content_type": "audio/mpeg", "base64": "Yg=="},
        {"content_type": "audio/webm;codecs=opus", "base64": "ZQ=="},
    ]
    videos: Final = ["data:video/mp4;base64,Yw==", {"content_type": "video/webm;codecs=vp9", "base64": "ZA=="}]
    route: Final = respx_mock.post(_CLEF_OMNI_UPSTREAM).respond(200, json=dict(_CLEF_OMNI_RESPONSE))
    call: Final = getattr(litellm, f"a{api}" if async_mode else api)

    response: Final = (
        await call(
            model=model, api_base="https://example.com", api_key="test", audio=audio, videos=videos, **request_kwargs
        )
        if async_mode
        else call(
            model=model, api_base="https://example.com", api_key="test", audio=audio, videos=videos, **request_kwargs
        )
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "clef-omni",
        "state": "Evaluate the clips",
        "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
        "audio": audio,
        "videos": videos,
    }
    assert response.usage is not None
    assert response.usage.input_tokens == 100
    assert len(route.calls) == 1


@pytest.mark.parametrize(
    "model",
    (
        "cloudflare/clef",
        "cloudflare/clef-flash",
        "typesafe/jev-latest",
        "openai/decision",
        "fireworks_ai/accounts/fireworks/routers/rune",
    ),
)
@pytest.mark.parametrize(
    "media",
    (
        {"audio": ["data:audio/wav;base64,YQ=="]},
        {"videos": ["data:video/mp4;base64,YQ=="]},
        {"audio": ["data:audio/wav;base64,YQ=="], "videos": ["data:video/mp4;base64,YQ=="]},
    ),
    ids=("audio", "videos", "both"),
)
@pytest.mark.asyncio
async def test_clips_for_a_model_without_media_support_are_refused_before_http(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model: str, media: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    named_params: Final = str(list(media))

    with pytest.raises(
        litellm.UnsupportedParamsError, match=rf"does not support parameters: {re.escape(named_params)}, .*drop_params"
    ):
        await litellm.asystemone(
            model=model,
            state="test",
            questions=_QUESTIONS,
            api_base="https://example.com",
            api_key="test",
            **media,
        )
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    "clips",
    (
        {"audio": ["data:audio/wav;base64,YQ=="], "videos": ["data:video/mp4;base64,YQ=="]},
        {"audio": ["https://example.com/clip.wav"], "videos": [{"content_type": "video/mp4"}]},
    ),
    ids=("well_formed", "malformed"),
)
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.asyncio
async def test_clips_are_dropped_from_the_wire_for_a_model_without_media_support_under_drop_params(
    api: str,
    request_kwargs: Mapping[str, object],
    clips: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    call: Final = getattr(litellm, f"a{api}")

    await call(model="perplexity/pplx-decider-v1-27b", api_key="caller-key", **request_kwargs)
    await call(
        model="perplexity/pplx-decider-v1-27b", api_key="caller-key", drop_params=True, **request_kwargs, **clips
    )

    assert len(route.calls) == 2
    text_only_body: Final = json.loads(route.calls[0].request.content)
    assert "audio" not in text_only_body and "videos" not in text_only_body
    assert json.loads(route.calls[1].request.content) == text_only_body


@pytest.mark.parametrize(
    "media",
    (
        {"audio": ["https://example.com/clip.wav"]},
        {"videos": ["https://example.com/clip.mp4"]},
        {"audio": [{"content_type": "audio/wav"}]},
        {"videos": [{"content_type": "video/mp4"}]},
        {"audio": [{"content_type": "video/mp4", "base64": "YQ=="}]},
        {"videos": ["data:audio/wav;base64,YQ=="]},
        {"audio": ["data:audio/webm;codecs=opus;base64,YQ=="]},
        {"videos": ["data:video/webm;codecs=vp9;base64,YQ=="]},
        {"audio": ["data:audio/wav;base64,YQ=="] * 5},
        {"videos": ["data:video/mp4;base64,YQ=="] * 3},
    ),
)
@pytest.mark.asyncio
async def test_systemone_validates_media_before_http(respx_mock: respx.MockRouter, media: Mapping[str, object]) -> None:
    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request"):
        await litellm.asystemone(
            model="cloudflare/clef-omni",
            state="test",
            questions=_QUESTIONS,
            api_base="https://example.com",
            api_key="test",
            **media,
        )
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    "media", ({"audio": [], "videos": []}, {"audio": None, "videos": None}, {"audio": None, "videos": []}), ids=repr
)
@pytest.mark.asyncio
async def test_empty_or_null_media_keeps_text_only_request_unchanged(
    respx_mock: respx.MockRouter, media: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post("https://example.com/v1/systemone").respond(200, json=dict(_RESPONSE))
    await litellm.asystemone(
        model="typesafe/jev-latest",
        state="test",
        questions=_QUESTIONS,
        api_base="https://example.com",
        api_key="test",
        **media,
    )
    assert json.loads(route.calls[0].request.content) == {
        "model": "jev-latest",
        "state": "test",
        "questions": _QUESTIONS,
    }


@pytest.mark.asyncio
async def test_a_malformed_clip_for_a_model_that_takes_media_is_refused_even_under_drop_params(
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request"):
        await litellm.asystemone(
            model="cloudflare/clef-omni",
            state="test",
            questions=_QUESTIONS,
            api_base="https://example.com",
            api_key="test",
            audio=["https://example.com/clip.wav"],
            drop_params=True,
        )
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("evaluation", "decisions"))
async def test_media_support_is_read_per_kind_from_the_cost_map(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, mode: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(
        litellm.model_cost,
        "typesafe/jev-hears",
        {"litellm_provider": "typesafe", "mode": mode, "supports_audio_input": True},
    )
    route: Final = respx_mock.post("https://example.com/v1/systemone").respond(200, json=dict(_RESPONSE))
    audio: Final = ["data:audio/wav;base64,YQ=="]

    await litellm.asystemone(
        model="typesafe/jev-hears",
        state="test",
        questions=_QUESTIONS,
        api_base="https://example.com",
        api_key="test",
        audio=audio,
    )
    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("does not support parameters: ['videos']")):
        await litellm.asystemone(
            model="typesafe/jev-hears",
            state="test",
            questions=_QUESTIONS,
            api_base="https://example.com",
            api_key="test",
            audio=audio,
            videos=["data:video/mp4;base64,YQ=="],
        )

    assert len(route.calls) == 1
    assert json.loads(route.calls[0].request.content) == {
        "model": "jev-hears",
        "state": "test",
        "questions": _QUESTIONS,
        "audio": audio,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url", "cost_map_entry"),
    (
        (
            "typesafe/jev-chatty",
            "https://example.com/v1/systemone",
            {
                "litellm_provider": "typesafe",
                "mode": "chat",
                "supports_audio_input": True,
                "supports_video_input": True,
            },
        ),
        ("openai/gpt-audio", "https://example.com/v1/decisions", None),
    ),
)
async def test_a_chat_models_media_flags_do_not_count_for_decisions(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
    model: str,
    url: str,
    cost_map_entry: Mapping[str, object] | None,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    if cost_map_entry is not None:
        monkeypatch.setitem(litellm.model_cost, model, cost_map_entry)
    assert litellm.supports_audio_input(model) is True
    route: Final = respx_mock.post(url).respond(200, json=dict(_RESPONSE if "systemone" in url else _OPENAI_RESPONSE))
    questions: Final = {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}
    audio: Final = ["data:audio/wav;base64,YQ=="]
    videos: Final = ["data:video/mp4;base64,YQ=="]

    with pytest.raises(
        litellm.UnsupportedParamsError, match=re.escape("does not support parameters: ['audio', 'videos']")
    ):
        await litellm.asystemone(
            model=model,
            state="test",
            questions=questions,
            api_base="https://example.com",
            api_key="test",
            audio=audio,
            videos=videos,
        )
    assert not route.calls

    await litellm.asystemone(
        model=model,
        state="test",
        questions=questions,
        api_base="https://example.com",
        api_key="test",
        audio=audio,
        videos=videos,
        drop_params=True,
    )
    sent: Final = json.loads(route.calls[0].request.content)
    assert "audio" not in sent
    assert "videos" not in sent
    assert sent["model"] == model.split("/", 1)[1]


def test_positional_arguments_keep_the_order_the_sdk_had_before_media(respx_mock: respx.MockRouter) -> None:
    decisions_route: Final = respx_mock.post("https://example.com/v1/decisions").respond(json=_OPENAI_RESPONSE)
    systemone_route: Final = respx_mock.post("https://example.com/v1/systemone").respond(json=_RESPONSE)
    openai_questions: Final = [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}]
    systemone_questions: Final = {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}

    litellm.decisions("openai/gpt-6-luna", "review", openai_questions, None, "positional-key", "https://example.com")
    litellm.systemone("typesafe/jev-1.13", "review", systemone_questions, "positional-key", "https://example.com")

    assert decisions_route.calls[0].request.headers["authorization"] == "Bearer positional-key"
    assert systemone_route.calls[0].request.headers["authorization"] == "Bearer positional-key"
    for sent in (decisions_route.calls[0].request.content, systemone_route.calls[0].request.content):
        assert "audio" not in json.loads(sent)


_FIREWORKS_URL: Final = "https://api.fireworks.ai/inference/v1/systemone"
_FIREWORKS_MODEL: Final = "fireworks_ai/accounts/fireworks/routers/rune"
_FIREWORKS_RESPONSE: Final[Mapping[str, object]] = {
    "model": "accounts/fireworks/routers/rune",
    "answers": {"is_defect": {"type": "noul", "noul": 0.9902915235185259}},
    "usage": {"input_tokens": 300, "cached_input_tokens": 200, "output_tokens": 0},
}


@pytest.mark.asyncio
async def test_fireworks_ai_posts_the_jev_body_to_systemone_with_the_account_model_name(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("FIREWORKS_API_BASE", raising=False)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-key")
    route: Final = respx_mock.post(_FIREWORKS_URL).respond(json=_FIREWORKS_RESPONSE)

    response: Final = await litellm.asystemone(
        model=_FIREWORKS_MODEL,
        state="The package arrived broken.",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer fireworks-key"
    assert json.loads(respx_mock.calls[0].request.content) == {
        "model": "accounts/fireworks/routers/rune",
        "state": "The package arrived broken.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.model == _FIREWORKS_RESPONSE["model"]
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9902915235185259)


@pytest.mark.asyncio
async def test_fireworks_ai_bills_cached_input_tokens_at_the_cache_read_rate(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("FIREWORKS_API_BASE", raising=False)
    respx_mock.post(_FIREWORKS_URL).respond(json=_FIREWORKS_RESPONSE)
    prices: Final = litellm.model_cost[_FIREWORKS_MODEL]
    uncached: Final = 100 * float(prices["input_cost_per_token"])
    cached: Final = 200 * float(prices["cache_read_input_token_cost"])
    recording_logger: Final = _RecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recording_logger])

    response: Final = await litellm.adecisions(
        model=_FIREWORKS_MODEL,
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="caller-key",
    )
    await _drain_logging_worker()

    assert cached > 0
    assert response.usage.input_tokens_details.cached_tokens == 200
    assert recording_logger.standard_logging_object is not None
    assert recording_logger.standard_logging_object["response_cost"] == pytest.approx(uncached + cached)
    assert recording_logger.standard_logging_object["response_cost"] < 300 * float(prices["input_cost_per_token"])


_BOX_QUESTION_REQUESTS: Final[tuple[tuple[str, Mapping[str, object]], ...]] = (
    (
        "decisions",
        MappingProxyType(
            {
                "input": "review",
                "questions": (
                    *_PREDICATE_QUESTIONS,
                    {"type": "box", "name": "crack", "instructions": "the crack on the screen"},
                ),
            }
        ),
    ),
    (
        "systemone",
        MappingProxyType(
            {
                "state": "review",
                "questions": {
                    "is_defect": {"type": "noul", "instructions": "Is this a defect?"},
                    "crack": {"type": "box", "instructions": "the crack on the screen"},
                },
            }
        ),
    ),
)
_UNSUPPORTED_JEV_PARAMS: Final[tuple[tuple[str, Mapping[str, object], str], ...]] = (
    *((api, request_kwargs, "box questions") for api, request_kwargs in _BOX_QUESTION_REQUESTS),
    (
        "systemone",
        MappingProxyType(
            {
                "state": "review photo-1",
                "questions": _SYSTEMONE_PREDICATE,
                "assets": {"photo-1": {"format": "png", "data_base64": "AA=="}},
            }
        ),
        "assets",
    ),
)


@pytest.mark.parametrize(
    ("api", "request_kwargs", "param"),
    _UNSUPPORTED_JEV_PARAMS,
    ids=("decisions_box", "systemone_box", "systemone_assets"),
)
def test_assets_and_box_questions_are_refused_before_http_when_the_provider_cannot_take_them(
    api: str,
    request_kwargs: Mapping[str, object],
    param: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"\['{param}'\].*drop_params") as caught:
        getattr(litellm, api)(model="perplexity/pplx-decider-v1-27b", api_key="caller-key", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
async def test_assets_are_dropped_from_the_wire_under_drop_params(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    await litellm.asystemone(
        model="perplexity/pplx-decider-v1-27b",
        state="review photo-1",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        assets={"photo-1": {"format": "png", "data_base64": "AA=="}},
        api_key="caller-key",
        drop_params=True,
    )

    sent: Final[Call] = route.calls.last
    assert json.loads(sent.request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": "review photo-1",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_DROPPED_BOX_ANSWERS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "decisions": [
            {"type": "predicate", "name": "is_defect", "probability": 0.9},
            {"type": "refusal", "name": "crack"},
        ],
        "systemone": {"is_defect": {"type": "noul", "noul": 0.9}},
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _BOX_QUESTION_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_box_questions_are_dropped_under_drop_params_and_answered_as_refusals(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    response: Final = await getattr(litellm, f"a{api}")(
        model="perplexity/pplx-decider-v1-27b", api_key="caller-key", drop_params=True, **request_kwargs
    )

    sent: Final[Call] = route.calls.last
    assert json.loads(sent.request.content)["questions"] == {
        "is_defect": {"type": "noul", "instructions": "Is this a defect?"}
    }
    assert response.model_dump(mode="json")["answers"] == _DROPPED_BOX_ANSWERS[api]


_CRACK_BOX_QUESTION: Final[Mapping[str, object]] = MappingProxyType(
    {"type": "box", "name": "crack", "instructions": "the crack on the screen"}
)
_CRACK_BOX_ANSWER: Final[Mapping[str, object]] = MappingProxyType(
    {"type": "box", "name": "crack", "box": {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.6}, "confidence": 0.7}
)


@pytest.mark.asyncio
async def test_a_deployment_that_advertises_box_questions_gets_box_answers_from_an_openai_format_provider(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(
        json={**_OPENAI_RESPONSE, "answers": [dict(_CRACK_BOX_ANSWER)]}
    )

    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="review",
        questions=[_CRACK_BOX_QUESTION],
        api_key="deployment-key",
        model_info={"supports_box_questions": True},
    )

    assert json.loads(route.calls.last.request.content)["questions"] == [dict(_CRACK_BOX_QUESTION)]
    assert [answer.model_dump(mode="json") for answer in response.answers] == [dict(_CRACK_BOX_ANSWER)]


@pytest.mark.asyncio
async def test_a_deployment_that_turns_box_questions_off_is_refused_even_when_the_cost_map_allows_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['box questions'\]"):
        await litellm.adecisions(
            model="typesafe/jev-1.14.0",
            input="review",
            questions=[_CRACK_BOX_QUESTION],
            api_key="deployment-key",
            extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
            model_info={"supports_box_questions": False},
        )

    assert not route.called


@pytest.mark.asyncio
async def test_a_typesafe_deployment_that_advertises_box_questions_still_needs_the_images_header(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['box questions'\]"):
        await litellm.adecisions(
            model="typesafe/jev-1.14.0",
            input="review",
            questions=[_CRACK_BOX_QUESTION],
            api_key="deployment-key",
            model_info={"supports_box_questions": True},
        )

    assert not route.called


@pytest.mark.asyncio
async def test_a_deployment_flag_that_is_not_a_boolean_leaves_the_cost_map_in_charge(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['box questions'\]"):
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            input="review",
            questions=[_CRACK_BOX_QUESTION],
            api_key="deployment-key",
            model_info={"supports_box_questions": "true"},
        )

    assert not route.called


@pytest.mark.asyncio
async def test_an_unflagged_deployment_keeps_box_questions_a_same_model_deployment_advertises(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    backend: Final = "perplexity/pplx-decider-v1-27b"
    monkeypatch.setitem(litellm.model_cost, backend, copy.deepcopy(litellm.model_cost[backend]))
    for deployment_id in ("box-flagged", "box-sibling"):
        monkeypatch.setitem(litellm.model_cost, deployment_id, {})
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(
        json={
            "model": "pplx-decider-v1-27b",
            "answers": {"crack": {k: v for k, v in _CRACK_BOX_ANSWER.items() if k != "name"}},
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
        }
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "flagged",
                "litellm_params": {"model": backend, "api_key": "k"},
                "model_info": {"id": "box-flagged", "supports_box_questions": True},
            },
            {
                "model_name": "sibling",
                "litellm_params": {"model": backend, "api_key": "k"},
                "model_info": {"id": "box-sibling"},
            },
        ]
    )

    response: Final = await router.adecisions(model="sibling", input="review", questions=[_CRACK_BOX_QUESTION])

    assert "crack" in json.loads(route.calls.last.request.content)["questions"]
    assert [answer.model_dump(mode="json") for answer in response.answers] == [dict(_CRACK_BOX_ANSWER)]


@pytest.mark.asyncio
async def test_a_model_info_object_instead_of_a_dict_still_reaches_the_provider(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="review",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="deployment-key",
        model_info=ModelInfo(id="deployment-1"),
    )

    assert route.called
    assert response.answers[0].model_dump(mode="json")["name"] == "is_defect"


def test_dropping_every_question_answers_400_before_http(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="leaves no questions to answer") as caught:
        litellm.decisions(
            model="perplexity/pplx-decider-v1-27b",
            input="review",
            questions=[{"type": "box", "name": "crack", "instructions": "the crack on the screen"}],
            api_key="caller-key",
            drop_params=True,
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "usage", [None, {"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 12, "output_tokens": 1}]
)
async def test_native_decisions_distinguishes_missing_usage_from_reported_zero(
    is_async: bool, usage: dict[str, int] | None, respx_mock: respx.MockRouter
) -> None:
    body: Final = {
        **{key: value for key, value in _RESPONSE.items() if key != "usage"},
        "model": "jev-1.13.0",
        **({"usage": usage} if usage is not None else {}),
    }
    respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=body)
    params: Final = {
        "model": "typesafe/jev-1.13.0",
        "state": "review",
        "questions": _QUESTIONS,
        "api_key": "synthetic-key",
    }
    response: Final = await litellm.adecisions(**params) if is_async else litellm.decisions(**params)

    assert isinstance(response, DecisionsResponse)
    if usage is None:
        assert response.usage is None
        assert response._hidden_params.get("response_cost") is None
        with pytest.raises(ValueError, match="provider did not report usage"):
            litellm.completion_cost(completion_response=response)
    else:
        assert response.usage is not None
        assert response.usage.input_tokens == usage["input_tokens"]
        assert response.usage.output_tokens == usage["output_tokens"]
        expected: Final = litellm.completion_cost(completion_response=response)
        assert response._hidden_params["response_cost"] == pytest.approx(expected)
        assert (expected == 0) == (usage["input_tokens"] == usage["output_tokens"] == 0)


@pytest.mark.asyncio
async def test_vercel_ai_gateway_decisions_send_the_gateway_key_to_the_gateway_and_price_the_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example")
    route: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json={
            "model": "openai/gpt-6-luna-decisions",
            "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": 0, "total_tokens": _INPUT_TOKENS},
        }
    )

    response: Final = await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer gateway-key"
    assert json.loads(route.calls.last.request.content) == {
        "model": "openai/gpt-6-luna-decisions",
        "input": "The package arrived broken.",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }
    assert response.answers[0].probability == 0.9
    input_rate: Final = litellm.model_cost["vercel_ai_gateway/openai/gpt-6-luna-decisions"]["input_cost_per_token"]
    assert input_rate > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(_INPUT_TOKENS * input_rate)


@pytest.mark.asyncio
async def test_vercel_ai_gateway_decisions_never_fall_back_to_the_openai_key(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL_OIDC_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")

    with pytest.raises(litellm.AuthenticationError):
        await litellm.adecisions(
            model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
            input="review",
            questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        )

    assert len(respx_mock.calls) == 0


_VERCEL_DECISIONS_URL: Final = "https://ai-gateway.vercel.sh/v1/decisions"


def _gateway_routing(*attempts: tuple[str, bool]) -> Mapping[str, object]:
    return {
        "modelAttempts": [
            {
                "providerAttempts": [
                    {"provider": "openai", "credentialType": credential_type, "success": success}
                    for credential_type, success in attempts
                ]
            }
        ]
    }


def _vercel_response(model: str, provider_metadata: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "model": model,
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
        "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": 0, "total_tokens": _INPUT_TOKENS},
        "provider_metadata": provider_metadata,
    }


@pytest.fixture
def vercel_gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_refuse_input_json_without_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {})
    )

    with pytest.raises(litellm.UnsupportedParamsError, match="input_json"):
        await litellm.adecisions(
            model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
            input=[_evidence_message(dict(_ORDER_EVIDENCE))],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
@pytest.mark.parametrize(
    ("model", "gateway", "billed"),
    (
        ("example/unpriced-decider", {"cost": "0.000001386"}, 1.386e-06),
        ("openai/gpt-6-luna-decisions", {"cost": "0.00005722"}, 5.722e-05),
        (
            "openai/gpt-6-luna-decisions",
            {"cost": "0", "marketCost": "0.0000164", "routing": _gateway_routing(("byok", True))},
            1.64e-05,
        ),
        (
            "openai/gpt-6-luna-decisions",
            {
                "cost": "0.0000164",
                "marketCost": "0.0000164",
                "routing": _gateway_routing(("byok", False), ("system", True)),
            },
            1.64e-05,
        ),
    ),
    ids=("unpriced_model", "cache_hit_on_priced_model", "own_provider_key", "own_key_failed_over_to_gateway_credits"),
)
async def test_vercel_ai_gateway_decisions_bill_the_charge_the_gateway_reports(
    model: str, gateway: Mapping[str, object], billed: float, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(_VERCEL_DECISIONS_URL).respond(json=_vercel_response(model, {"gateway": gateway}))

    response: Final = await litellm.adecisions(
        model=f"vercel_ai_gateway/{model}",
        input="The package arrived broken.",
        questions=_PREDICATE_QUESTIONS,
    )

    assert response.answers[0].probability == 0.9
    assert get_response_cost_from_hidden_params(response.hidden_params) == pytest.approx(billed)


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_price_an_unreadable_charge_from_the_cost_map(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {"gateway": {"cost": "not-a-number"}})
    )

    response: Final = await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input="The package arrived broken.",
        questions=_PREDICATE_QUESTIONS,
    )

    luna: Final = litellm.model_cost["vercel_ai_gateway/openai/gpt-6-luna-decisions"]
    assert get_response_cost_from_hidden_params(response.hidden_params) is None
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _INPUT_TOKENS * float(luna["input_cost_per_token"])
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
@pytest.mark.parametrize("model", ("typesafe-ai/jev", "typesafe-ai/jev-1.13.0", "typesafe-ai/jev-1.14.0"))
async def test_vercel_ai_gateway_jev_decisions_send_images(model: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(json=_vercel_response(model, {}))

    await litellm.adecisions(
        model=f"vercel_ai_gateway/{model}", input=_screen_messages(_PNG_DATA_URL), questions=_PREDICATE_QUESTIONS
    )

    assert json.loads(route.calls.last.request.content)["input"][0]["content"] == [
        {"type": "input_text", "text": _SCREEN_TEXT},
        {"type": "input_image", "image_url": _PNG_DATA_URL, "detail": "high"},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_inline_remote_images(
    respx_mock: respx.MockRouter, async_only_image_fetch: AsyncOnlyImageFetch
) -> None:
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {})
    )

    await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input=_screen_messages(_REMOTE_IMAGE_URL),
        questions=_PREDICATE_QUESTIONS,
    )

    assert async_only_image_fetch.fetched == [_REMOTE_IMAGE_URL]
    sent_image: Final = json.loads(route.calls.last.request.content)["input"][0]["content"][1]
    assert sent_image["image_url"] == async_only_image_fetch.data_url


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_send_only_user_messages_without_prompt_cache_fields(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {})
    )

    await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input=[
            _CACHED_POLICY_MESSAGE,
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": _SCREEN_TEXT, "prompt_cache_breakpoint": {"mode": "explicit"}}
                ],
            },
        ],
        questions=_PREDICATE_QUESTIONS,
        **_PROMPT_CACHE_KWARGS,
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "openai/gpt-6-luna-decisions",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": _SCREEN_TEXT}]}],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_refuse_developer_messages_without_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {})
    )

    with pytest.raises(litellm.UnsupportedParamsError, match="developer and system messages"):
        await litellm.adecisions(
            model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
            input=[_CACHED_POLICY_MESSAGE, _REVIEW_MESSAGE],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
async def test_vercel_ai_gateway_decisions_never_send_caller_provider_options(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json=_vercel_response("openai/gpt-6-luna-decisions", {})
    )

    await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input="The package arrived broken.",
        questions=_PREDICATE_QUESTIONS,
        providerOptions={
            "gateway": {"models": ["openai/gpt-6"], "byok": {"openai": [{"apiKey": "caller-openai-key"}]}}
        },
    )

    assert "providerOptions" not in json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("typesafe-ai/jev", "typesafe-ai/jev-1.14.0"))
async def test_vercel_ai_gateway_jev_sends_box_questions(
    model: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")
    box_question: Final = {"type": "box", "name": "crack", "instructions": "the crack on the screen"}
    route: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json={
            "model": model,
            "answers": [
                {
                    "type": "box",
                    "name": "crack",
                    "box": {"top": 0.1, "bottom": 0.9, "left": 0.1, "right": 0.9},
                    "confidence": 0.8,
                }
            ],
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": 0, "total_tokens": _INPUT_TOKENS},
        }
    )

    response: Final = await litellm.adecisions(
        model=f"vercel_ai_gateway/{model}", input="The screen arrived cracked.", questions=[box_question]
    )

    assert json.loads(route.calls.last.request.content)["questions"] == [box_question]
    assert response.answers[0].confidence == 0.8


_UPSTREAM_SPLIT: Final[Mapping[str, int]] = {"cached_tokens": _INPUT_TOKENS - 20, "cache_write_tokens": 20}
_TOP_LEVEL_SPLIT: Final[Mapping[str, int]] = {"cached_tokens": 300, "cache_write_tokens": 7}


def _upstream_usage(input_tokens: int, details: Mapping[str, int] | None) -> Mapping[str, object]:
    return {
        "usage": {
            "input_tokens": input_tokens,
            **({} if details is None else {"input_tokens_details": details}),
            "output_tokens": 0,
            "total_tokens": input_tokens,
        }
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("vercel_gateway_key")
@pytest.mark.parametrize(
    ("top_level_split", "served_by", "upstream", "expected_split"),
    (
        (None, "openai", _upstream_usage(_INPUT_TOKENS, _UPSTREAM_SPLIT), _UPSTREAM_SPLIT),
        (
            None,
            "openai",
            _upstream_usage(_INPUT_TOKENS + 1, _UPSTREAM_SPLIT),
            {"cached_tokens": 0, "cache_write_tokens": 0},
        ),
        (_TOP_LEVEL_SPLIT, "openai", _upstream_usage(_INPUT_TOKENS, None), _TOP_LEVEL_SPLIT),
        (
            None,
            "anthropic",
            _upstream_usage(_INPUT_TOKENS, _UPSTREAM_SPLIT),
            {"cached_tokens": 0, "cache_write_tokens": 0},
        ),
    ),
    ids=(
        "serving_provider_reports_this_call",
        "upstream_count_disagrees",
        "upstream_omits_the_split",
        "report_from_a_provider_that_did_not_serve",
    ),
)
async def test_vercel_ai_gateway_decisions_report_the_upstream_cache_split(
    top_level_split: Mapping[str, int] | None,
    served_by: str,
    upstream: Mapping[str, object],
    expected_split: Mapping[str, int],
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_VERCEL_DECISIONS_URL).respond(
        json={
            "model": "openai/gpt-6-luna-decisions",
            "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                **({} if top_level_split is None else {"input_tokens_details": top_level_split}),
                "output_tokens": 0,
                "total_tokens": _INPUT_TOKENS,
            },
            "provider_metadata": {
                "openai": upstream,
                "gateway": {
                    "cost": "0.00005722",
                    "routing": {
                        "modelAttempts": [
                            {"providerAttempts": [{"provider": served_by, "credentialType": "system", "success": True}]}
                        ]
                    },
                },
            },
        }
    )

    response: Final = await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input="The package arrived broken.",
        questions=_PREDICATE_QUESTIONS,
    )

    assert response.usage.input_tokens_details.cached_tokens == expected_split["cached_tokens"]
    assert response.usage.input_tokens_details.cache_write_tokens == expected_split["cache_write_tokens"]
    assert get_response_cost_from_hidden_params(response.hidden_params) == pytest.approx(5.722e-05)
