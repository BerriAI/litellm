from __future__ import annotations

import asyncio
import base64
import copy
import json
import re
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import wait
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
import pytest
import respx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from pydantic import TypeAdapter
from respx.models import Call

import litellm
from litellm._version import version as litellm_version
from litellm.constants import AWS_SIGNING_MAX_THREADS
from litellm.cost.entry import get_response_cost_from_hidden_params
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_model_cost_map import ModelCostMapReloaded, install_model_cost_map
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
    OpenAIDecisionAssistantMessage,
    OpenAIDecisionInput,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    OpenAIDecisionOutputText,
    OpenAIDecisionPromptCacheBreakpoint,
    OpenAIDecisionPromptCacheOptions,
    OpenAIDecisionResponse,
    OpenAIPredicateQuestion,
    ScoreAnswer,
)
from litellm.types.router import ModelInfo
from litellm.types.utils import CredentialItem, LlmProviders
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
    ("nace", "nace/drex-v2.0", "https://console.nace.ai/v1/systemone", "drex-v2.0"),
    ("eu_jev", "eu_jev/eu-jeff-latest", "https://eu-jev.com/v1/systemone", "eu-jeff-latest"),
    (
        "openrouter",
        "openrouter/typesafe/jev-1.13",
        "https://openrouter.ai/api/alpha/decisions",
        "typesafe/jev-1.13",
    ),
    ("empiriolabs", "empiriolabs/aplomb-1", "https://api.empiriolabs.ai/v1/decisions", "aplomb-1"),
)

_OPENAI_RESPONSE_ANSWERS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "probability": 0.9},
    {"type": "refusal", "name": "sentiment"},
)
_OPENAI_RESPONSE: Final[Mapping[str, object]] = {
    "model": "gpt-6-luna",
    "answers": list(_OPENAI_RESPONSE_ANSWERS),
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


@pytest.mark.asyncio
async def test_least_busy_frees_a_decisions_deployment_once_a_proxy_logged_call_finishes(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "jev",
                "litellm_params": {"model": "typesafe/jev-latest", "api_key": "k"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("jev-a", "jev-b")
        ],
        routing_strategy="least-busy",
    )

    async def call_through_proxy_logging() -> object:
        logging_obj, _ = litellm.utils.function_setup(
            original_function="adecisions",
            rules_obj=litellm.utils.Rules(),
            start_time=datetime(2026, 1, 1),
            model="jev",
            litellm_call_id=str(uuid.uuid4()),
        )
        response: Final = await router.adecisions(
            model="jev",
            input="Is this a defect?",
            questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
            litellm_logging_obj=logging_obj,
        )
        await _drain_logging_worker()
        return response._hidden_params["model_id"]

    assert (await call_through_proxy_logging(), await call_through_proxy_logging()) == ("jev-a", "jev-a")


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
async def test_openai_decisions_uses_decisions_pricing_and_explicit_base_model(
    respx_mock: respx.MockRouter,
    decisions_pricing_fields: None,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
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
async def test_systemone_uses_decisions_pricing(respx_mock: respx.MockRouter, decisions_pricing_fields: None) -> None:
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
@pytest.mark.parametrize(
    ("base_url", "expected_api_base"),
    [
        ("https://onprem.example/v1", "https://onprem.example/v1"),
        ("", "https://fallback.example/v1"),
        (None, "https://fallback.example/v1"),
        (123, "https://fallback.example/v1"),
    ],
)
async def test_openai_decisions_honors_base_url_alias(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    base_url: str | int | None,
    expected_api_base: str,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fallback.example/v1")
    route: Final = respx_mock.post(f"{expected_api_base}/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="backend-secret-key",
        base_url=base_url,
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer backend-secret-key"
    assert response._hidden_params["model"] == "openai/gpt-6-luna"


@pytest.mark.asyncio
async def test_openai_systemone_honors_base_url_alias(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://onprem.example/v1/decisions").respond(json=_OPENAI_RESPONSE)
    response: Final = await litellm.asystemone(
        model="openai/gpt-6-luna",
        state="The package arrived broken.",
        questions=_QUESTIONS,
        api_key="backend-secret-key",
        base_url="https://onprem.example/v1",
    )

    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer backend-secret-key"
    assert response._hidden_params["model"] == "openai/gpt-6-luna"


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


@pytest.mark.asyncio
async def test_litellm_proxy_decisions_forward_box_questions_audio_and_videos_for_the_proxy_to_judge(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(
        json={
            **_OPENAI_RESPONSE,
            "answers": [
                {
                    "type": "box",
                    "name": "crack",
                    "box": {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.6},
                    "confidence": 0.7,
                }
            ],
        }
    )

    await litellm.adecisions(
        model="litellm_proxy/an-alias-only-the-proxy-knows",
        input="The package arrived broken.",
        questions=[{"type": "box", "name": "crack", "instructions": "the crack on the screen"}],
        audio=["data:audio/wav;base64,YQ==", {"content_type": "audio/mpeg", "base64": "Yg=="}],
        videos=["data:video/mp4;base64,Yw=="],
    )

    sent: Final[bytes] = route.calls[0].request.content
    assert json.loads(sent) == {
        "model": "an-alias-only-the-proxy-knows",
        "input": "The package arrived broken.",
        "questions": [{"type": "box", "name": "crack", "instructions": "the crack on the screen"}],
        "audio": ["data:audio/wav;base64,YQ==", {"content_type": "audio/mpeg", "base64": "Yg=="}],
        "videos": ["data:video/mp4;base64,Yw=="],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "refused"),
    [
        ({"supports_box_questions": False}, "box questions"),
        ({"supports_audio_input": False}, "audio"),
        ({"supports_video_input": False}, "videos"),
    ],
)
async def test_litellm_proxy_decisions_refuse_what_the_deployment_turns_off(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_info: Mapping[str, bool],
    refused: str,
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=refused):
        await litellm.adecisions(
            model="litellm_proxy/an-alias-only-the-proxy-knows",
            input="The package arrived broken.",
            questions=[{"type": "box", "name": "crack", "instructions": "the crack on the screen"}],
            audio=["data:audio/wav;base64,YQ=="],
            videos=["data:video/mp4;base64,Yw=="],
            model_info=model_info,
        )

    assert not route.called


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
@pytest.mark.parametrize("prices", [{}, {"input_cost_per_token": 0.5}, {"input_cost_per_token": 0.001}])
async def test_router_decisions_bill_the_cost_the_proxy_reports_whatever_prices_the_request_sends(
    respx_mock: respx.MockRouter,
    prices: Mapping[str, float],
) -> None:
    respx_mock.post("https://proxy.example/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE, headers={"x-litellm-response-cost": "0.00042"}
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-decisions",
                "litellm_params": {
                    "model": "litellm_proxy/openai/gpt-6-luna",
                    "api_base": "https://proxy.example/v1",
                    "api_key": "proxy-key",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
            }
        ]
    )

    response: Final = await router.adecisions(model="priced-decisions", **_PROXY_COST_REQUEST, **prices)

    assert response._hidden_params["response_cost"] == pytest.approx(0.00042)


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
async def test_litellm_proxy_systemone_leaves_a_null_where_drop_params_dropped_an_image(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://proxy.example/v1/systemone").respond(json=_RESPONSE)

    await litellm.asystemone(
        model="litellm_proxy/gemini/gemini-decision-1",
        state="review",
        questions=_QUESTIONS,
        images=[None, _PNG_DATA_URL, "not-an-image-url", _GIF_DATA_URL, {}],
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
        drop_params=True,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["images"] == [None, _PNG_DATA_URL, None, _GIF_DATA_URL, None]
    assert sent["drop_params"] is True


@pytest.mark.asyncio
async def test_litellm_proxy_decisions_leave_an_empty_image_where_drop_params_dropped_one(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await litellm.adecisions(
        model="litellm_proxy/gemini/gemini-decision-1",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "not-an-image-url"},
                    {"type": "input_text", "text": "compare"},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                ],
            },
            {"role": "user", "content": [{"type": "input_image", "image_url": "not-an-image-url"}]},
        ],
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
        drop_params=True,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert [message["content"] for message in sent["input"]] == [
        [
            {"type": "input_text", "text": "compare"},
            {"type": "input_image", "image_url": ""},
            {"type": "input_image", "image_url": _PNG_DATA_URL},
            {"type": "input_image", "image_url": ""},
        ]
    ]
    assert sent["drop_params"] is True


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
async def test_litellm_proxy_calls_pass_on_bivia_request_options(
    api: str,
    request_kwargs: dict[str, object],
    proxy_response: dict[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    options: Final = {
        "mode": "deep",
        "documents": [{"b64": "SGVsbG8=", "filename": "note.txt", "mime": "text/plain"}],
        "signals": [{"name": "heart_rate", "data": [72, 75], "fs": 1}],
    }
    route: Final = respx_mock.post(f"https://proxy.example/v1/{api}").respond(json=proxy_response)

    await getattr(litellm, f"a{api}")(
        model="litellm_proxy/bivia/dec-1",
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
        **request_kwargs,
        **options,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert {name: sent.get(name) for name in options} == options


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
async def test_litellm_proxy_decisions_keep_the_evidence_fields_the_proxy_returns(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://proxy.example/v1/decisions").respond(
        json={**_OPENAI_PREDICATE_RESPONSE, "decision_id": "dec_123", "mode": "fast"}
    )

    response: Final = await litellm.adecisions(
        model="litellm_proxy/parallel_ai/decider",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_base="https://proxy.example/v1",
        api_key="proxy-key",
    )

    assert response.model_dump()["decision_id"] == "dec_123"
    assert response.model_dump()["mode"] == "fast"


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


@pytest.mark.asyncio
async def test_openai_decisions_api_base_wins_over_base_url_alias(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="The package arrived broken.",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="test-key",
        api_base="https://api.openai.com/v1",
        base_url="https://onprem.example/v1",
    )

    assert route.called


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


_OPENROUTER_DECISIONS_URL: Final = "https://openrouter.ai/api/alpha/decisions"
_PERPLEXITY_DECISIONS_URL: Final = "https://api.perplexity.ai/v1/decisions"
_DECISIONS_MODELS_PRICED_FROM_THE_VENDOR_CATALOGS: Final[tuple[tuple[str, str], ...]] = (
    ("openrouter/cloudflare/clef", _OPENROUTER_DECISIONS_URL),
    ("openrouter/cloudflare/clef-flash", _OPENROUTER_DECISIONS_URL),
    ("openrouter/inception/mercury-decide", _OPENROUTER_DECISIONS_URL),
    ("openrouter/inception/mercury-decide:free", _OPENROUTER_DECISIONS_URL),
    ("openrouter/jaredpalmer/kev-4b", _OPENROUTER_DECISIONS_URL),
    ("openrouter/liquid/d1", _OPENROUTER_DECISIONS_URL),
    ("openrouter/openai/gpt-6-luna-decisions", _OPENROUTER_DECISIONS_URL),
    ("openrouter/perplexity/pplx-decider-v1.1-27b", _OPENROUTER_DECISIONS_URL),
    ("openrouter/respan/span-01", _OPENROUTER_DECISIONS_URL),
    ("openrouter/respan/span-01-lite", _OPENROUTER_DECISIONS_URL),
    ("openrouter/respan/span-01-lite:free", _OPENROUTER_DECISIONS_URL),
    ("openrouter/togethercomputer/tev1-4b-experimental", _OPENROUTER_DECISIONS_URL),
    ("openrouter/upstage/solar-decide", _OPENROUTER_DECISIONS_URL),
    ("openrouter/upstage/solar-decide-flash", _OPENROUTER_DECISIONS_URL),
    ("openrouter/~typesafe/jev-latest", _OPENROUTER_DECISIONS_URL),
    ("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL),
    ("perplexity/pplx-decider-v1.1-27b", _PERPLEXITY_DECISIONS_URL),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "vendor_url"), _DECISIONS_MODELS_PRICED_FROM_THE_VENDOR_CATALOGS)
async def test_openrouter_and_perplexity_decisions_models_bill_their_cost_map_row(
    model: str,
    vendor_url: str,
    respx_mock: respx.MockRouter,
) -> None:
    vendor_model_echo: Final = f"{model.split('/', 1)[1]}-20261006"
    respx_mock.post(vendor_url).respond(json={**_RESPONSE, "model": vendor_model_echo})

    response: Final = await litellm.adecisions(
        model=model,
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        api_key="caller-key",
    )

    cost: Final = litellm.completion_cost(completion_response=response)
    row: Final = litellm.model_cost[model]
    expected_cost: Final = _INPUT_TOKENS * float(row["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        row["output_cost_per_token"]
    )

    assert response.model == vendor_model_echo
    assert cost == pytest.approx(expected_cost)
    assert (cost > 0) == (float(row["input_cost_per_token"]) > 0)


def test_12h_decisions_cache_writes_bill_at_the_12h_cache_write_rate(monkeypatch: pytest.MonkeyPatch) -> None:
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
        + (_CACHE_WRITE_TOKENS - twelve_hour_writes) * 1.25
        + twelve_hour_writes * 2.5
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
async def test_provider_without_decisions_support_is_rejected_before_http(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    with pytest.raises(
        litellm.BadRequestError, match=r"Unknown Decisions provider 'anthropic'\. Supported providers"
    ) as error:
        await litellm.asystemone(
            model="anthropic/claude-sonnet-4-5",
            state="review",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_key="caller-key",
        )

    supported: Final = str(error.value).split("Supported providers: ", 1)[1].split(", ")
    assert {"ollama", "ollama_chat", "vertex_ai"} <= set(supported)
    assert len(respx_mock.calls) == 0


_VERTEX_GLOBAL_DECISIONS: Final = "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"
_VERTEX_ANSWER: Final[Mapping[str, object]] = {
    "answers": {"is_defect": {"type": "noul", "noul": 0.9, "confidence": 0.9}},
    "usage": {"total_input_tokens": 10, "total_output_tokens": 0, "total_tokens": 10},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["example-chat", "example-chat-newer-than-the-catalog"])
async def test_a_vertex_model_that_is_not_a_decisions_model_is_refused_before_http(
    model: str, respx_mock: respx.MockRouter, load_catalog_with: CatalogLoader
) -> None:
    await load_catalog_with({"vertex_ai/example-chat": {"litellm_provider": "vertex_ai", "mode": "chat"}})
    route: Final = respx_mock.post(_VERTEX_GLOBAL_DECISIONS).respond(json=_VERTEX_ANSWER)

    with pytest.raises(litellm.BadRequestError, match=f"'{model}' is not a Decisions model on 'vertex_ai'"):
        await litellm.adecisions(
            model=f"vertex_ai/{model}",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            api_key="caller-token",
            vertex_project="my-project",
        )

    assert not route.called


@pytest.mark.asyncio
async def test_a_vertex_decision_model_newer_than_the_catalog_reaches_vertex(
    respx_mock: respx.MockRouter, load_catalog_with: CatalogLoader
) -> None:
    await load_catalog_with({"vertex_ai/example-chat": {"litellm_provider": "vertex_ai", "mode": "chat"}})
    route: Final = respx_mock.post(_VERTEX_GLOBAL_DECISIONS).respond(json=_VERTEX_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-next",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        api_key="caller-token",
        vertex_project="my-project",
    )

    assert json.loads(route.calls.last.request.content)["model"] == "gemini-decision-next"


@pytest.mark.asyncio
async def test_a_group_mixing_vertex_chat_and_decisions_models_sends_decisions_only_to_decisions_models(
    respx_mock: respx.MockRouter, load_catalog_with: CatalogLoader
) -> None:
    await load_catalog_with(
        {f"vertex_ai/example-{mode}": {"litellm_provider": "vertex_ai", "mode": mode} for mode in ("chat", "decisions")}
    )
    route: Final = respx_mock.post(_VERTEX_GLOBAL_DECISIONS).respond(json=_VERTEX_ANSWER)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "reviewer",
                "litellm_params": {
                    "model": f"vertex_ai/example-{name}",
                    "api_key": "caller-token",
                    "vertex_project": "my-project",
                },
            }
            for name in ("chat", "decisions", "chat-newer-than-the-catalog")
        ]
    )

    for _ in range(12):
        await router.adecisions(model="reviewer", input="review", questions=_PREDICATE_QUESTIONS)

    sent_models: Final = frozenset(json.loads(call.request.content)["model"] for call in route.calls)
    assert len(route.calls) == 12
    assert sent_models == {"example-decisions"}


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
        LlmProviders.LM_STUDIO.value,
        LlmProviders.OLLAMA.value,
        LlmProviders.OLLAMA_CHAT.value,
        LlmProviders.EMPIRIOLABS.value,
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
    decisions_entries: Final = tuple(
        name
        for name, info in litellm.model_cost.items()
        if isinstance(info, Mapping) and info.get("litellm_provider") == provider and info.get("mode") == "decisions"
    )

    assert decisions_entries, f"a {provider} decider would be health-checked as chat without a Decisions mode entry"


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
    route: Final = respx_mock.post(url).respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.systemone(
        model="openai/gpt-6-luna",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == authorization


@pytest.mark.asyncio
async def test_input_images_reach_typesafe_as_assets_and_a_repeated_image_is_sent_once(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    await litellm.adecisions(
        model="typesafe/jev-1.13",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                    {"type": "input_text", "text": "and again"},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                ],
            }
        ],
        questions=[
            {"type": "predicate", "name": "is_defect", "instructions": "Is litellm_image_1 a defect?"},
            {
                "type": "choice",
                "name": "sentiment",
                "instructions": "Tone?",
                "choices": [{"value": "positive"}, {"value": "negative"}],
            },
        ],
        extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
        api_key="caller-key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    png: Final = {"type": "image", "format": "png", "data_base64": "AA=="}
    assert sent["assets"] == {"litellm_image_1": png}
    assert sent["state"] == "litellm_image_1\n\nand again\n\nlitellm_image_1"


@pytest.mark.asyncio
async def test_an_input_image_is_named_once_in_the_state_when_the_caller_text_holds_a_position_name(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)
    text: Final = "The export was saved as litellm_image_1"

    await litellm.adecisions(
        model="typesafe/jev-1.13",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": text},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                ],
            }
        ],
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
        api_key="caller-key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    (image_name,) = sent["assets"]
    assert sent["assets"][image_name] == {"type": "image", "format": "png", "data_base64": "AA=="}
    assert sent["state"] == f"{text}\n\nlitellm_image_1: {image_name}"
    assert sent["state"].count(image_name) == 1, sent["state"]


@pytest.mark.asyncio
async def test_a_question_still_reaches_the_image_it_asks_about_when_the_caller_text_holds_a_position_name(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)
    text: Final = "The export was saved as litellm_image_1"

    await litellm.adecisions(
        model="typesafe/jev-1.13",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": text},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                    {"type": "input_image", "image_url": "data:image/png;base64,AQ=="},
                ],
            }
        ],
        questions=[
            {"type": "predicate", "name": "is_defect", "instructions": "Is litellm_image_2 worse than litellm_image_1?"}
        ],
        extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
        api_key="caller-key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    name_of: Final = {asset["data_base64"]: name for name, asset in sent["assets"].items()}
    first, second = name_of["AA=="], name_of["AQ=="]
    assert not {first, second} & {"litellm_image_1", "litellm_image_2"}
    assert sent["state"] == f"{text}\n\nlitellm_image_1: {first}\n\nlitellm_image_2: {second}"
    assert sent["questions"]["is_defect"]["instructions"] == f"Is {second} worse than {first}?"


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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS[1:], ids=_PREDICATE_REQUEST_IDS[1:])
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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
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


# OpenAI's /v1/decisions answers 400 string_above_max_length past this length (checked 2026-12-23)
_OPENAI_SAFETY_IDENTIFIER_LIMIT: Final = 128


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize(
    ("length", "drop_params", "sent"),
    (
        (_OPENAI_SAFETY_IDENTIFIER_LIMIT, True, True),
        (_OPENAI_SAFETY_IDENTIFIER_LIMIT + 1, True, False),
        (_OPENAI_SAFETY_IDENTIFIER_LIMIT + 1, False, True),
    ),
    ids=("at_the_limit", "past_the_limit_under_drop_params", "past_the_limit_strict"),
)
async def test_a_safety_identifier_longer_than_openai_takes_is_dropped_only_under_drop_params(
    length: int,
    drop_params: bool,
    sent: bool,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    safety_identifier: Final = "u" * length

    await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna",
        safety_identifier=safety_identifier,
        drop_params=drop_params,
        api_key="caller-key",
        **request_kwargs,
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content).get("safety_identifier") == (
        safety_identifier if sent else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "drop_params", "sent"),
    ((0, True, True), (1, True, False), (1, False, True)),
    ids=("at_the_limit", "past_the_limit_under_drop_params", "past_the_limit_strict"),
)
async def test_a_litellm_proxy_hop_drops_a_safety_identifier_past_openais_limit_only_under_drop_params(
    extra: int, drop_params: bool, sent: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    route: Final = respx_mock.post("https://proxy.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    safety_identifier: Final = "u" * (_OPENAI_SAFETY_IDENTIFIER_LIMIT + extra)

    await litellm.adecisions(
        model="litellm_proxy/luna-only",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        safety_identifier=safety_identifier,
        drop_params=drop_params,
    )

    assert route.called
    assert json.loads(respx_mock.calls[0].request.content).get("safety_identifier") == (
        safety_identifier if sent else None
    )


@pytest.mark.asyncio
async def test_a_vercel_ai_gateway_deployment_gets_a_safety_identifier_of_any_length_under_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")
    route: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE
    )
    # Vercel AI Gateway's /v1/decisions answers 200 for a 172-character safety_identifier (checked 2026-12-23)
    safety_identifier: Final = "u" * 172

    await litellm.adecisions(
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        safety_identifier=safety_identifier,
        drop_params=True,
    )

    assert json.loads(route.calls.last.request.content)["safety_identifier"] == safety_identifier


_MALFORMED_EXTRA_HEADERS: Final[tuple[object, ...]] = ("X-Foo: bar", 7, ["X-Foo: bar"], [["X-Foo", "bar"]])
_MALFORMED_EXTRA_HEADERS_IDS: Final = ("string", "int", "list", "list_of_pairs")


def _openai_decisions_route(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> respx.Route:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    return respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize(
    "extra_headers",
    (
        *_MALFORMED_EXTRA_HEADERS,
        {"X-Foo": 1},
        {"X-Foo": "caf\u00e9"},
        {"X-Foo": "a\r\nX-Injected: 1"},
        {"X Foo": "bar"},
        {"Authorization ": "Bearer caller"},
        {"Authorization: Bearer caller": "x"},
        {"": "x"},
    ),
    ids=(
        *_MALFORMED_EXTRA_HEADERS_IDS,
        "non_string_value",
        "non_ascii_value",
        "crlf_value",
        "space_in_name",
        "reserved_name_with_trailing_space",
        "colon_in_name",
        "empty_name",
    ),
)
async def test_malformed_extra_headers_is_rejected_before_http(
    extra_headers: object,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)

    with pytest.raises(litellm.BadRequestError, match=r"(?s)Invalid Decisions request.*extra_headers") as caught:
        await getattr(litellm, f"a{api}")(
            model="openai/gpt-6-luna", api_key="caller-key", extra_headers=extra_headers, **request_kwargs
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize(
    "extra_headers",
    (
        "Authorization: Bearer tsk_live_9f8e7d",
        ["Bearer tsk_live_9f8e7d"],
        {"Authorization: Bearer tsk_live_9f8e7d\r\n": "x"},
        {"Authorization: Bearer tsk_live_9f8e7d": 1},
    ),
    ids=("string", "list", "crlf_header_line_as_name", "header_line_as_name_with_bad_value"),
)
async def test_rejected_extra_headers_secret_is_not_echoed_in_the_error(
    extra_headers: object,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _openai_decisions_route(respx_mock, monkeypatch)

    with pytest.raises(litellm.BadRequestError, match="extra_headers") as caught:
        await getattr(litellm, f"a{api}")(
            model="openai/gpt-6-luna", api_key="caller-key", extra_headers=extra_headers, **request_kwargs
        )

    assert "tsk_live_9f8e7d" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize("extra_headers", ("", [], 0, False), ids=("empty_string", "empty_list", "zero", "false"))
async def test_empty_extra_headers_is_sent_as_no_headers(
    extra_headers: object,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)

    response: Final = await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna", api_key="caller-key", extra_headers=extra_headers, **request_kwargs
    )

    assert route.called
    assert response.answers


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize("extra_headers", _MALFORMED_EXTRA_HEADERS, ids=_MALFORMED_EXTRA_HEADERS_IDS)
async def test_malformed_extra_headers_is_dropped_under_drop_params(
    extra_headers: object,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)

    response: Final = await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        extra_headers=extra_headers,
        drop_params=True,
        **request_kwargs,
    )

    assert route.called
    assert "x-foo" not in route.calls.last.request.headers
    assert response.answers


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize(
    ("extra_headers", "dropped_header"),
    (
        ({"X-Kept": "yes", "X-Bad": 1}, "x-bad"),
        ({"X-Kept": "yes", 1: "x-bad"}, "1"),
        ({"X-Kept": "yes", "X-Bad": "a\r\nX-Injected: 1"}, "x-bad"),
        ({"X-Kept": "yes", "X-Bad": "caf\u00e9"}, "x-bad"),
        ({"X-Kept": "yes", "Authorization ": "Bearer caller"}, "authorization "),
    ),
    ids=("non_string_value", "non_string_name", "crlf_value", "non_ascii_value", "reserved_name_with_trailing_space"),
)
async def test_drop_params_keeps_the_well_formed_extra_headers(
    extra_headers: Mapping[object, object],
    dropped_header: str,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)

    await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        extra_headers=extra_headers,
        **request_kwargs,
    )

    sent: Final = route.calls.last.request.headers
    assert sent["x-kept"] == "yes"
    assert dropped_header not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize(
    ("extra_headers", "sent_name", "sent_value"),
    (
        ({"X-Foo": b"plain"}, "x-foo", "plain"),
        ({"X-Foo": " plain\t"}, "x-foo", "plain"),
        ({"X-Foo_1.v2~": "bar"}, "x-foo_1.v2~", "bar"),
    ),
    ids=("ascii_bytes", "surrounding_whitespace", "token_punctuation_in_name"),
)
async def test_extra_headers_entry_is_sent_as_its_http_field(
    extra_headers: Mapping[str, object],
    sent_name: str,
    sent_value: str,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)

    await getattr(litellm, f"a{api}")(
        model="openai/gpt-6-luna", api_key="caller-key", extra_headers=extra_headers, **request_kwargs
    )

    assert route.calls.last.request.headers[sent_name] == sent_value


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_router_deployment_number_header_is_rejected_naming_it(
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_key": "deployment-key",
                    "extra_headers": {"X-Kept": "yes", "X-Tenant": 123},
                },
            }
        ],
        num_retries=0,
    )

    with pytest.raises(litellm.BadRequestError, match=r"(?s)extra_headers.*X-Tenant") as caught:
        await getattr(router, f"a{api}")(model="decider", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_router_deployment_number_header_is_dropped_under_its_drop_params(
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _openai_decisions_route(respx_mock, monkeypatch)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_key": "deployment-key",
                    "drop_params": True,
                    "extra_headers": {"X-Kept": "yes", "X-Tenant": 123},
                },
            }
        ],
        num_retries=0,
    )

    await getattr(router, f"a{api}")(model="decider", **request_kwargs)

    sent: Final = route.calls.last.request.headers
    assert sent["x-kept"] == "yes"
    assert "x-tenant" not in sent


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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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


@pytest.mark.parametrize(
    ("model", "url"),
    (
        ("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL),
        ("nace/drex-v2.0", "https://console.nace.ai/v1/systemone"),
    ),
)
@pytest.mark.parametrize(("api", "request_kwargs", "param"), _IMAGE_REFUSALS, ids=_PREDICATE_REQUEST_IDS)
def test_images_are_refused_before_http_when_the_provider_cannot_take_them(
    model: str,
    url: str,
    api: str,
    request_kwargs: Mapping[str, object],
    param: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"\['{param}'\].*drop_params") as caught:
        getattr(litellm, api)(model=model, api_key="caller-key", **request_kwargs)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.parametrize(
    ("model", "url"),
    (
        ("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL),
        ("nace/drex-v2.0", "https://console.nace.ai/v1/systemone"),
    ),
)
@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_PNG_DATA_URL), ids=_PREDICATE_REQUEST_IDS)
async def test_images_are_dropped_from_the_wire_under_drop_params(
    model: str,
    url: str,
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    await getattr(litellm, f"a{api}")(model=model, api_key="caller-key", drop_params=True, **request_kwargs)

    assert json.loads(route.calls[0].request.content) == {
        "model": model.split("/", 1)[1],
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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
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
async def test_prompt_cache_fields_are_refused_by_a_provider_without_prompt_cache(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['prompt_cache_key', 'prompt_cache_options'\]"):
        await litellm.adecisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[_CACHED_POLICY_USER_MESSAGE, _SCREEN_MESSAGE_WITH_BREAKPOINT],
            questions=_PREDICATE_QUESTIONS,
            **_PROMPT_CACHE_KWARGS,
        )

    assert not route.called


@pytest.mark.asyncio
async def test_drop_params_drops_prompt_cache_controls_for_a_provider_without_prompt_cache(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    await litellm.adecisions(
        model="perplexity/pplx-decider-v1-27b",
        api_key="caller-key",
        input=[_CACHED_POLICY_USER_MESSAGE, _SCREEN_MESSAGE_WITH_BREAKPOINT],
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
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


@pytest.fixture
def default_openai_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_openai_base")
@pytest.mark.parametrize(
    "data",
    (dict(_ORDER_EVIDENCE), [dict(_ORDER_EVIDENCE), {"refund": None}]),
    ids=("object", "array_of_objects"),
)
async def test_openai_receives_input_json_parts_as_sent(data: object, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[_evidence_message(data)],
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content)["input"] == [_evidence_message(data)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_openai_base")
async def test_input_json_with_a_prompt_cache_breakpoint_is_refused_before_openai(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    marked: Final = {
        "type": "input_json",
        "data": dict(_ORDER_EVIDENCE),
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }

    with pytest.raises(litellm.BadRequestError, match=r"(?s)Invalid Decisions request.*prompt_cache_breakpoint"):
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[{"role": "user", "content": [marked]}],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_openai_base")
async def test_drop_params_drops_a_prompt_cache_breakpoint_on_input_json_before_openai(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)
    marked: Final = {
        "type": "input_json",
        "data": dict(_ORDER_EVIDENCE),
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[{"role": "user", "content": [dict(_EVIDENCE_INSTRUCTION), marked]}],
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content)["input"] == [
        {"role": "user", "content": [dict(_EVIDENCE_INSTRUCTION), {"type": "input_json", "data": dict(_ORDER_EVIDENCE)}]}
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_openai_base")
@pytest.mark.parametrize(
    "message",
    (
        _evidence_message("ticket 7"),
        _evidence_message([1, 2]),
        {"role": "developer", "content": [{"type": "input_json", "data": dict(_ORDER_EVIDENCE)}]},
    ),
    ids=("string_data", "scalar_array_data", "developer_message"),
)
async def test_input_json_shapes_openai_refuses_are_refused_before_http(
    message: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request"):
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[message],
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

    with pytest.raises(litellm.UnsupportedParamsError, match="input_json"):
        await litellm.adecisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=[_evidence_message(dict(_ORDER_EVIDENCE))],
            questions=_PREDICATE_QUESTIONS,
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL),
        ("typesafe/jev-1.13", "https://api.typesafe.ai/v1/systemone"),
    ],
)
async def test_drop_params_drops_input_json_for_a_provider_without_it(
    respx_mock: respx.MockRouter, model: str, url: str
) -> None:
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    await litellm.adecisions(
        model=model,
        api_key="caller-key",
        input=[_evidence_message(dict(_ORDER_EVIDENCE)), _REVIEW_MESSAGE],
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content)["state"] == f"{_EVIDENCE_INSTRUCTION['text']}\n\n{_SCREEN_TEXT}"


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


_UNSENT_PROMPT_CACHE_VALUES: Final[tuple[Mapping[str, object], ...]] = (
    MappingProxyType({"prompt_cache_key": 7}),
    MappingProxyType({"prompt_cache_options": {"mode": "explicit", "ttl": "1h"}}),
)


@pytest.mark.parametrize("prompt_cache_kwargs", _UNSENT_PROMPT_CACHE_VALUES, ids=("non_string_key", "unknown_ttl"))
def test_prompt_cache_values_are_refused_by_a_provider_without_prompt_cache(
    prompt_cache_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_PERPLEXITY_DECISIONS_URL).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=next(iter(prompt_cache_kwargs))):
        litellm.decisions(
            model="perplexity/pplx-decider-v1-27b",
            api_key="caller-key",
            input=_SCREEN_TEXT,
            questions=_PREDICATE_QUESTIONS,
            **prompt_cache_kwargs,
        )

    assert not route.called


@pytest.mark.parametrize("prompt_cache_kwargs", _UNSENT_PROMPT_CACHE_VALUES, ids=("non_string_key", "unknown_ttl"))
def test_drop_params_drops_prompt_cache_values_for_a_provider_without_prompt_cache(
    prompt_cache_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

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


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("image_url", _MALFORMED_IMAGE_URLS, ids=_MALFORMED_IMAGE_URL_IDS)
async def test_openai_gets_input_without_its_malformed_images_under_drop_params(
    image_url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    text_part: Final = {"type": "input_text", "text": _SCREEN_TEXT}
    good_part: Final = {"type": "input_image", "image_url": _PNG_DATA_URL}
    bad_part: Final = {"type": "input_image", "image_url": image_url}

    await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[
            {"role": "system", "content": "Judge the screen."},
            {"content": [text_part, bad_part, good_part], "role": "user"},
            {"role": "user", "content": [bad_part]},
        ],
        questions=_PREDICATE_QUESTIONS,
        drop_params=True,
    )

    assert json.loads(route.calls[0].request.content)["input"] == [
        {"role": "system", "content": "Judge the screen."},
        {"content": [text_part, good_part], "role": "user"},
    ]


@pytest.mark.usefixtures("openai_default_base")
def test_openai_is_not_called_when_dropping_malformed_images_leaves_no_input(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"Invalid Decisions request: 2 input_image"):
        litellm.decisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[
                {"role": "user", "content": [{"type": "input_image", "image_url": url}]}
                for url in _MALFORMED_IMAGE_URLS[:2]
            ],
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert not route.called


_INPUT_ITEMS_OUTSIDE_THE_SCHEMA: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "litellm_qa_item", "content": "review"},
    {"role": "user", "content": "review", "litellm_qa_item_field": "x"},
    {"role": "assistant", "id": "msg_1", "content": "Sorry.", "litellm_qa_item_field": "x"},
    {"role": "assistant", "content": [{"type": "output_text", "text": "Sorry.", "litellm_qa_part_field": "x"}]},
    {"role": "user", "content": [{"type": "input_text", "text": "review", "annotations": []}]},
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("entry_point", ("decisions", "adecisions", "router.decisions", "router.adecisions"))
@pytest.mark.parametrize(
    "item",
    _INPUT_ITEMS_OUTSIDE_THE_SCHEMA,
    ids=("item_type", "item_field", "assistant_field", "output_text_field", "input_text_annotations"),
)
async def test_an_input_item_outside_the_schema_is_refused_before_openai(
    item: Mapping[str, object], entry_point: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target: Final = (
        litellm.Router(
            model_list=[
                {"model_name": "decider", "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "caller-key"}}
            ],
            num_retries=0,
        )
        if entry_point.startswith("router.")
        else litellm
    )
    method: Final = entry_point.removeprefix("router.")
    request: Final = {
        "model": "decider" if entry_point.startswith("router.") else "openai/gpt-6-luna",
        **({} if entry_point.startswith("router.") else {"api_key": "caller-key"}),
        "input": [item],
        "questions": _PREDICATE_QUESTIONS,
    }

    send: Final = getattr(target, method)

    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request") as caught:
        await send(**request) if method.startswith("a") else send(**request)

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("model", "other-model"),
        ("input", "other input"),
        ("questions", [{"type": "predicate", "instructions": "Another question?"}]),
    ),
)
def test_extra_body_never_replaces_a_protected_field(
    field: str, value: object, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        extra_body={field: value},
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }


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
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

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
@pytest.mark.parametrize("mode", ("decisions", "evaluation"), ids=("decisions", "legacy-evaluation"))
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
    route: Final = respx_mock.post(url).respond(
        200, json=dict(_RESPONSE if "systemone" in url else _OPENAI_PREDICATE_RESPONSE)
    )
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
    decisions_route: Final = respx_mock.post("https://example.com/v1/decisions").respond(
        json=_OPENAI_PREDICATE_RESPONSE
    )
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


_EMPIRIOLABS_MODEL: Final = "empiriolabs/aplomb-1"
_EMPIRIOLABS_DEFAULT_URL: Final = "https://api.empiriolabs.ai/v1/decisions"
_EMPIRIOLABS_STATE: Final = "I was charged twice for order 4411 and want a refund today."
_EMPIRIOLABS_QUESTIONS: Final[Mapping[str, object]] = MappingProxyType(
    {"is_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
)
_EMPIRIOLABS_RESPONSE: Final[Mapping[str, object]] = {
    "model": "aplomb-1",
    "answers": {"is_refund": {"type": "noul", "noul": 0.97, "confidence": 0.94}},
    "usage": {"input_tokens": 24, "output_tokens": 0},
}


@pytest.mark.parametrize(
    ("api_base", "environment_api_base", "url"),
    (
        (None, None, _EMPIRIOLABS_DEFAULT_URL),
        (None, "https://environment-gateway.example/v1", "https://environment-gateway.example/v1/decisions"),
        (
            "https://gateway.example/v1/",
            "https://environment-gateway.example/v1",
            "https://gateway.example/v1/decisions",
        ),
        ("https://gateway.example", None, "https://gateway.example/v1/decisions"),
    ),
    ids=("default_base", "environment_base", "explicit_base_over_environment", "explicit_base_without_v1"),
)
def test_empiriolabs_posts_the_systemone_body_to_v1_decisions_on_the_resolved_base(
    api_base: str | None,
    environment_api_base: str | None,
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("EMPIRIOLABS_API_BASE", raising=False)
    if environment_api_base is not None:
        monkeypatch.setenv("EMPIRIOLABS_API_BASE", environment_api_base)
    route: Final = respx_mock.post(url).respond(json=_EMPIRIOLABS_RESPONSE)

    response: Final = litellm.systemone(
        model=_EMPIRIOLABS_MODEL,
        state=_EMPIRIOLABS_STATE,
        questions=_EMPIRIOLABS_QUESTIONS,
        api_base=api_base,
        api_key="caller-key",
    )

    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content) == {
        "model": "aplomb-1",
        "state": _EMPIRIOLABS_STATE,
        "questions": {"is_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}},
    }
    assert response.answers["is_refund"] == NoulAnswer(type="noul", noul=0.97, confidence=0.94)
    assert response._hidden_params["custom_llm_provider"] == "empiriolabs"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "authorization"),
    ((None, "Bearer environment-key"), ("caller-key", "Bearer caller-key")),
    ids=("environment_key", "caller_key_over_environment"),
)
async def test_empiriolabs_sends_the_caller_key_or_else_the_environment_key(
    api_key: str | None,
    authorization: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("EMPIRIOLABS_API_BASE", raising=False)
    monkeypatch.setenv("EMPIRIOLABS_API_KEY", "environment-key")
    route: Final = respx_mock.post(_EMPIRIOLABS_DEFAULT_URL).respond(json=_EMPIRIOLABS_RESPONSE)

    response: Final = await litellm.adecisions(
        model=_EMPIRIOLABS_MODEL,
        input=_EMPIRIOLABS_STATE,
        questions=[{"type": "predicate", "name": "is_refund", "instructions": "Is the customer asking for a refund?"}],
        api_key=api_key,
    )

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == authorization
    assert isinstance(response, OpenAIDecisionResponse)
    assert [answer.model_dump(mode="json") for answer in response.answers] == [
        {"type": "predicate", "name": "is_refund", "probability": 0.97}
    ]


def test_empiriolabs_without_a_key_is_refused_before_http(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("EMPIRIOLABS_API_KEY", raising=False)
    monkeypatch.delenv("EMPIRIOLABS_API_BASE", raising=False)

    with pytest.raises(litellm.AuthenticationError, match="Missing API key for Decisions provider 'empiriolabs'"):
        litellm.systemone(model=_EMPIRIOLABS_MODEL, state=_EMPIRIOLABS_STATE, questions=_EMPIRIOLABS_QUESTIONS)

    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    ("status", "error_type", "code", "exception"),
    (
        (401, "authentication_error", "invalid_api_key", litellm.AuthenticationError),
        (402, "insufficient_credits", "insufficient_credits", litellm.PaymentRequiredError),
        (404, "not_found_error", "model_not_found", litellm.NotFoundError),
        (422, "invalid_request_error", "invalid_request", litellm.BadRequestError),
        (429, "rate_limit_error", "rate_limit_exceeded", litellm.RateLimitError),
        (503, "service_unavailable", "model_unavailable", litellm.ServiceUnavailableError),
    ),
)
def test_empiriolabs_upstream_errors_keep_their_status_and_message(
    status: int,
    error_type: str,
    code: str,
    exception: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("EMPIRIOLABS_API_BASE", raising=False)
    message: Final = f"upstream refused the decision with {code}"
    route: Final = respx_mock.post(_EMPIRIOLABS_DEFAULT_URL).respond(
        status,
        json={"error": {"message": message, "type": error_type, "code": code}},
        headers={"retry-after": "1"},
    )

    with pytest.raises(exception, match=message) as caught:
        litellm.systemone(
            model=_EMPIRIOLABS_MODEL,
            state=_EMPIRIOLABS_STATE,
            questions=_EMPIRIOLABS_QUESTIONS,
            api_key="caller-key",
            num_retries=0,
        )

    assert getattr(caught.value, "status_code") == status
    assert route.call_count == 1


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
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        input="review",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_key="deployment-key",
        model_info=ModelInfo(id="deployment-1"),
    )

    assert route.called
    assert response.answers[0].model_dump(mode="json")["name"] == "is_defect"


_AUDIO_CLIPS: Final = ("data:audio/wav;base64,YQ==",)
_VIDEO_CLIPS: Final = ("data:video/mp4;base64,YQ==",)


@pytest.mark.asyncio
async def test_a_deployment_that_advertises_media_sends_it_for_a_model_the_cost_map_does_not_list(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    backend: Final = "openrouter/example/omni-preview"
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "hears",
                "litellm_params": {"model": backend, "api_key": "k"},
                "model_info": {"id": "media-hears", "supports_audio_input": True},
            },
            {
                "model_name": "hears-and-sees",
                "litellm_params": {"model": backend, "api_key": "k"},
                "model_info": {"id": "media-both", "supports_audio_input": True, "supports_video_input": True},
            },
        ]
    )
    send: Final = partial(
        router.adecisions, input="review", questions=_PREDICATE_QUESTIONS, audio=_AUDIO_CLIPS, videos=_VIDEO_CLIPS
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['videos']")):
        await send(model="hears")
    assert not route.called

    await send(model="hears-and-sees")

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["audio"], sent["videos"]) == (list(_AUDIO_CLIPS), list(_VIDEO_CLIPS))


@pytest.mark.asyncio
async def test_media_flags_on_a_deployment_whose_own_mode_is_not_decisions_never_send_clips(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    advertised: Final = {"supports_audio_input": True, "supports_video_input": True}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": mode,
                "litellm_params": {"model": f"openrouter/example/omni-{mode}-preview", "api_key": "k"},
                "model_info": {"id": f"media-{mode}", "mode": mode, **advertised},
            }
            for mode in ("chat", "decisions")
        ]
    )
    send: Final = partial(
        router.adecisions, input="review", questions=_PREDICATE_QUESTIONS, audio=_AUDIO_CLIPS, videos=_VIDEO_CLIPS
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['audio', 'videos']")):
        await send(model="chat")
    assert not route.called

    await send(model="decisions")

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["audio"], sent["videos"]) == (list(_AUDIO_CLIPS), list(_VIDEO_CLIPS))


CatalogLoader: TypeAlias = Callable[[Mapping[str, Mapping[str, object]]], Awaitable[None]]


@pytest.fixture
def load_catalog_with(monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> Iterator[CatalogLoader]:
    async def load(rows: Mapping[str, Mapping[str, object]]) -> None:
        catalog: Final = {**litellm.get_model_cost_map(url=""), **rows}
        monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
        assert isinstance(install_model_cost_map(json.dumps(catalog).encode()), ModelCostMapReloaded)
        litellm.get_model_info.cache_clear()

    yield load
    litellm.get_model_cost_map(url="")


@pytest.mark.asyncio
async def test_media_flags_on_a_deployment_without_its_own_mode_follow_the_mode_the_catalog_lists(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, load_catalog_with: CatalogLoader
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    await load_catalog_with(
        {
            f"openrouter/example/omni-{mode}": {"litellm_provider": "openrouter", "mode": mode}
            for mode in ("chat", "decisions")
        }
    )
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": mode,
                "litellm_params": {"model": f"openrouter/example/omni-{mode}", "api_key": "k"},
                "model_info": {"id": f"listed-{mode}", "supports_audio_input": True, "supports_video_input": True},
            }
            for mode in ("chat", "decisions")
        ]
    )
    send: Final = partial(
        router.adecisions, input="review", questions=_PREDICATE_QUESTIONS, audio=_AUDIO_CLIPS, videos=_VIDEO_CLIPS
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['audio', 'videos']")):
        await send(model="chat")
    assert not route.called

    monkeypatch.setattr(litellm, "drop_params", True)
    await send(model="chat")
    dropped: Final = json.loads(route.calls.last.request.content)
    assert ("audio" in dropped, "videos" in dropped) == (False, False)

    await send(model="decisions")
    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["audio"], sent["videos"]) == (list(_AUDIO_CLIPS), list(_VIDEO_CLIPS))


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling_mode", ("responses", "embedding"))
async def test_another_deployments_mode_never_switches_off_a_deployments_own_media_flags(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, sibling_mode: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    shared_params: Final = {"model": "openrouter/example/omni-shared", "api_key": "k"}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "sibling", "litellm_params": shared_params, "model_info": {"id": "s", "mode": sibling_mode}},
            {
                "model_name": "flagged",
                "litellm_params": shared_params,
                "model_info": {"id": "f", "supports_audio_input": True, "supports_video_input": True},
            },
        ]
    )

    await router.adecisions(
        model="flagged", input="review", questions=_PREDICATE_QUESTIONS, audio=_AUDIO_CLIPS, videos=_VIDEO_CLIPS
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["audio"], sent["videos"]) == (list(_AUDIO_CLIPS), list(_VIDEO_CLIPS))


_MEDIA_SURFACES: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "adecisions": {"input": "review", "questions": _PREDICATE_QUESTIONS},
        "asystemone": {"state": "review", "questions": _QUESTIONS},
        "systemone": {"state": "review", "questions": _QUESTIONS},
    }
)


def _group_member(
    group: str, model: str, key: str, weight: int, model_info: Mapping[str, object], **params: object
) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": model, "api_key": key, "weight": weight, **params},
        "model_info": {"id": f"{group}-{key}", **model_info},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", tuple(_MEDIA_SURFACES))
async def test_a_group_sends_clips_to_a_deployment_that_takes_them_and_refuses_only_when_none_does(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, surface: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    monkeypatch.setitem(
        litellm.model_cost,
        "cloudflare/@cf/cloudflare/clef-omni",
        {"litellm_provider": "cloudflare", "mode": "decisions", "supports_audio_input": True},
    )
    respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    respx_mock.post("https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-omni").respond(
        json=_RESPONSE
    )
    unlisted: Final = "openrouter/example/omni-preview"
    listed: Final = "cloudflare/clef-omni"
    router: Final = litellm.Router(
        model_list=[
            _group_member("unlisted", unlisted, "refuses", 1, {}),
            _group_member("unlisted", unlisted, "takes", 0, {"supports_audio_input": True}),
            _group_member("listed", listed, "refuses", 1, {"supports_audio_input": False}),
            _group_member("listed", listed, "takes", 0, {}),
            _group_member("none", unlisted, "refuses", 1, {}),
            _group_member("none", listed, "refuses", 1, {"supports_audio_input": False}),
            _group_member("drops", unlisted, "drops", 1, {}, drop_params=True),
            _group_member("drops", listed, "takes", 0, {}),
            _group_member("unresolvable", "databricks/not a serving endpoint", "unresolvable", 0, {}),
            _group_member("unresolvable", listed, "takes", 1, {}),
        ]
    )
    call: Final = getattr(router, surface)

    async def send(group: str, **media: object) -> object:
        response: Final = call(model=group, **_MEDIA_SURFACES[surface], **media)
        return await response if asyncio.iscoroutine(response) else response

    for group in ("unlisted", "listed", "unresolvable"):
        await send(group, audio=_AUDIO_CLIPS)
        assert respx_mock.calls.last.request.headers["authorization"] == "Bearer takes"
        assert json.loads(respx_mock.calls.last.request.content)["audio"] == list(_AUDIO_CLIPS)

    await send("drops", audio=_AUDIO_CLIPS)
    assert respx_mock.calls.last.request.headers["authorization"] == "Bearer drops"
    assert "audio" not in json.loads(respx_mock.calls.last.request.content)

    await send("unlisted")
    assert respx_mock.calls.last.request.headers["authorization"] == "Bearer refuses"

    sent_before_refusal: Final = len(respx_mock.calls)
    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['audio']")):
        await send("none", audio=_AUDIO_CLIPS)
    assert len(respx_mock.calls) == sent_before_refusal


def _answer_unless_key_is(rejected_key: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == f"Bearer {rejected_key}":
            return httpx.Response(401, json={"error": {"message": "invalid key"}})
        return httpx.Response(200, json=_RESPONSE)

    return answer


@pytest.mark.asyncio
async def test_clips_to_a_group_whose_only_taker_is_cooling_down_are_refused_rather_than_rate_limited(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").mock(
        side_effect=_answer_unless_key_is("takes")
    )
    unlisted: Final = "openrouter/example/omni-preview"
    router: Final = litellm.Router(
        model_list=[
            _group_member("g", unlisted, "refuses", 1, {}),
            _group_member("g", unlisted, "takes", 1, {"supports_audio_input": True}),
        ],
        num_retries=0,
        cooldown_time=120,
    )
    with pytest.raises(litellm.AuthenticationError):
        await router.adecisions(model="g-takes", input="review", questions=_PREDICATE_QUESTIONS)
    sent_before_clips: Final = len(route.calls)

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['audio']")):
        await router.adecisions(model="g", input="review", questions=_PREDICATE_QUESTIONS, audio=_AUDIO_CLIPS)

    assert len(route.calls) == sent_before_clips


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", tuple(_MEDIA_SURFACES))
@pytest.mark.parametrize("flag", ("drop_params", "best_effort"))
async def test_a_router_default_drop_params_overrides_a_deployment_when_choosing_who_takes_clips(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, surface: str, flag: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)
    unlisted: Final = "openrouter/example/omni-preview"
    router: Final = litellm.Router(
        model_list=[
            _group_member("g", unlisted, "drops", 1, {}, drop_params=True),
            _group_member("g", unlisted, "takes", 0, {"supports_audio_input": True}),
        ],
        default_litellm_params={flag: False},
    )
    call: Final = getattr(router, surface)

    async def send(**params: object) -> object:
        response: Final = call(model="g", **_MEDIA_SURFACES[surface], audio=_AUDIO_CLIPS, **params)
        return await response if asyncio.iscoroutine(response) else response

    await send()
    assert respx_mock.calls.last.request.headers["authorization"] == "Bearer takes"
    assert json.loads(respx_mock.calls.last.request.content)["audio"] == list(_AUDIO_CLIPS)

    await send(**{flag: True})
    assert respx_mock.calls.last.request.headers["authorization"] == "Bearer drops"
    assert "audio" not in json.loads(respx_mock.calls.last.request.content)


@pytest.mark.asyncio
async def test_a_deployment_that_turns_audio_off_is_refused_or_dropped_even_when_the_cost_map_allows_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(
        litellm.model_cost,
        "typesafe/jev-omni",
        {
            "litellm_provider": "typesafe",
            "mode": "decisions",
            "supports_audio_input": True,
            "supports_video_input": True,
        },
    )
    route: Final = respx_mock.post("https://example.com/v1/systemone").respond(json=_RESPONSE)
    send: Final = partial(
        litellm.asystemone,
        model="typesafe/jev-omni",
        state="test",
        questions=_QUESTIONS,
        api_base="https://example.com",
        api_key="test",
        audio=_AUDIO_CLIPS,
        videos=_VIDEO_CLIPS,
        model_info={"supports_audio_input": False},
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("does not support parameters: ['audio']")):
        await send()
    assert not route.called

    await send(drop_params=True)

    sent: Final = json.loads(route.calls.last.request.content)
    assert "audio" not in sent
    assert sent["videos"] == list(_VIDEO_CLIPS)


@pytest.mark.asyncio
async def test_a_media_flag_that_is_not_a_boolean_leaves_the_cost_map_in_charge_of_that_kind_only(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://example.com/v1/systemone").respond(json=_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("does not support parameters: ['audio']")):
        await litellm.asystemone(
            model="typesafe/jev-unlisted",
            state="test",
            questions=_QUESTIONS,
            api_base="https://example.com",
            api_key="test",
            audio=_AUDIO_CLIPS,
            videos=_VIDEO_CLIPS,
            model_info={"supports_audio_input": "true", "supports_video_input": True},
        )

    assert not route.called


@pytest.mark.asyncio
async def test_an_openai_format_deployment_that_advertises_media_is_still_refused_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape("['audio', 'videos']")):
        await litellm.adecisions(
            model="openai/gpt-6-luna",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            api_key="deployment-key",
            audio=_AUDIO_CLIPS,
            videos=_VIDEO_CLIPS,
            model_info={"supports_audio_input": True, "supports_video_input": True},
        )

    assert not route.called


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    ("model", "upstream"),
    (("perplexity/pplx-decider-v1-27b", _PERPLEXITY_DECISIONS_URL), ("openai/gpt-6-luna", _OPENAI_DECISIONS_URL)),
    ids=("translated", "openai_native"),
)
def test_dropping_every_question_answers_400_before_http(
    model: str, upstream: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(upstream).respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="leaves no questions to answer") as caught:
        litellm.decisions(
            model=model,
            input="review",
            questions=[{"type": "box", "name": "crack", "instructions": "the crack on the screen"}],
            api_key="caller-key",
            drop_params=True,
            model_info={"supports_box_questions": False},
        )

    assert caught.value.status_code == 400
    assert not route.called


_NATIVE_OPENAI_INPUT: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "message", "role": "developer", "content": "Judge for the refunds team."},
    {"role": "user", "content": [{"type": "input_json", "data": {"order": 1234, "status": "damaged"}}]},
)
_NATIVE_OPENAI_QUESTIONS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?", "rubric": "visible damage only"},
    {"type": "ranking", "name": "remedy", "instructions": "Rank the remedies", "options": ["refund", "replace"]},
)
_NATIVE_OPENAI_FIELDS: Final[Mapping[str, object]] = MappingProxyType(
    {"prompt_cache_key": "refunds-v2", "prompt_cache_options": {"mode": "explicit", "ttl": "12h"}}
)
_NATIVE_OPENAI_RESPONSE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "id": "decision_123",
        "model": "gpt-6-luna",
        "answers": [
            {"type": "predicate", "name": "is_defect", "probability": 0.9, "rationale": "The screen is cracked."},
            {"type": "ranking", "name": "remedy", "ranking": ["refund", "replace"]},
        ],
        "usage": {
            "input_tokens": _INPUT_TOKENS,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": _OUTPUT_TOKENS,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            "cost_details": {"total_usd": 0.0001},
        },
    }
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
async def test_an_openai_deployment_behind_a_router_gets_the_caller_body_as_sent(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=dict(_NATIVE_OPENAI_RESPONSE))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_key": "deployment-key",
                    "organization": "org-deployment",
                    "drop_params": True,
                    "timeout": 30,
                    "max_retries": 0,
                    "extra_body": {"service_tier": "flex"},
                },
                "model_info": {"id": "luna-deployment"},
            }
        ]
    )

    response: Final = await router.adecisions(
        model="decider",
        input=_NATIVE_OPENAI_INPUT,
        questions=_NATIVE_OPENAI_QUESTIONS,
        metadata={"trace": "caller"},
        **_NATIVE_OPENAI_FIELDS,
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "gpt-6-luna",
        "input": list(_NATIVE_OPENAI_INPUT),
        "questions": list(_NATIVE_OPENAI_QUESTIONS),
        **_NATIVE_OPENAI_FIELDS,
        "service_tier": "flex",
    }
    assert response.model_dump(mode="json") == _NATIVE_OPENAI_RESPONSE
    assert response._hidden_params["custom_llm_provider"] == "openai"
    assert response._hidden_params["provider_response_model"] == "openai/gpt-6-luna"


@pytest.mark.parametrize(
    "unsendable",
    ({"prompt_cache_key": object()}, {"prompt_cache_options": {"tag": b"\xff\xfe"}}, {"extra_body": "flex"}),
    ids=("not_json", "not_utf8", "extra_body_not_an_object"),
)
@pytest.mark.usefixtures("openai_default_base")
def test_a_caller_value_that_cannot_be_sent_as_json_is_a_client_error_before_http(
    unsendable: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=dict(_NATIVE_OPENAI_RESPONSE))

    with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request") as caught:
        litellm.decisions(
            model="openai/gpt-6-luna", api_key="caller-key", input="review", questions=_PREDICATE_QUESTIONS, **unsendable
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    "upstream_body",
    (json.dumps({**_NATIVE_OPENAI_RESPONSE, "answers": "not a list"}).encode(), b"<html>busy</html>", b"[]"),
    ids=("malformed_answers", "not_json", "not_an_object"),
)
@pytest.mark.usefixtures("openai_default_base")
async def test_an_openai_response_litellm_cannot_parse_is_a_provider_error(
    is_async: bool, upstream_body: bytes, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(_OPENAI_DECISIONS_URL).respond(content=upstream_body, headers={"content-type": "application/json"})
    request: Final = {
        "model": "openai/gpt-6-luna",
        "api_key": "caller-key",
        "input": "review",
        "questions": _PREDICATE_QUESTIONS,
    }

    with pytest.raises(litellm.InternalServerError, match="returned an unexpected response"):
        await litellm.adecisions(**request) if is_async else litellm.decisions(**request)


_NATIVE_UNSUPPORTED_REQUESTS: Final[tuple[tuple[str, Mapping[str, object], Sequence[Mapping[str, object]]], ...]] = (
    (
        "box questions",
        MappingProxyType({"questions": (dict(_CRACK_BOX_QUESTION), *_PREDICATE_QUESTIONS)}),
        ({"type": "refusal", "name": "crack"}, *_OPENAI_RESPONSE_ANSWERS),
    ),
    (
        "audio",
        MappingProxyType({"questions": _PREDICATE_QUESTIONS, "audio": _AUDIO_CLIPS}),
        _OPENAI_RESPONSE_ANSWERS,
    ),
)
_NATIVE_UNSUPPORTED_IDS: Final = ("box", "audio")


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    ("param", "request_kwargs", "answers"), _NATIVE_UNSUPPORTED_REQUESTS, ids=_NATIVE_UNSUPPORTED_IDS
)
def test_an_openai_deployment_refuses_what_it_cannot_take_unless_it_drops_params(
    param: str,
    request_kwargs: Mapping[str, object],
    answers: Sequence[Mapping[str, object]],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_RESPONSE)
    send: Final = partial(
        litellm.decisions,
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input="review",
        model_info={"supports_box_questions": False},
        **request_kwargs,
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"\['{param}'\].*drop_params") as caught:
        send()
    assert caught.value.status_code == 400
    assert not route.called

    response: Final = send(drop_params=True)

    assert json.loads(route.calls.last.request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }
    assert response.model_dump(mode="json")["answers"] == list(answers)


@pytest.mark.asyncio
@pytest.mark.parametrize("openai_format", (False, True))
@pytest.mark.parametrize(
    ("provider", "model", "url", "key_env"),
    (
        ("nace", "drex-test-alias", "https://console.nace.ai/v1/systemone", "NACE_API_KEY"),
        ("openrouter", "nace/drex-test-alias", "https://openrouter.ai/api/alpha/decisions", "OPENROUTER_API_KEY"),
        (
            "fireworks_ai",
            "accounts/test/models/drex-test-alias",
            "https://api.fireworks.ai/inference/v1/systemone",
            "FIREWORKS_API_KEY",
        ),
    ),
)
async def test_decision_hosts_preserve_drex_model_routing_credentials_and_returned_model_pricing(
    provider: str,
    model: str,
    url: str,
    key_env: str,
    openai_format: bool,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv(key_env, "host-test-key")
    monkeypatch.delenv("NACE_API_BASE", raising=False)
    monkeypatch.delenv("NACE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("FIREWORKS_API_BASE", raising=False)
    monkeypatch.setitem(
        litellm.model_cost,
        f"{provider}/{model}",
        {
            "litellm_provider": provider,
            "mode": "decisions",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0,
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"{provider}/drex-test-resolved",
        {
            "litellm_provider": provider,
            "mode": "decisions",
            "input_cost_per_token": 0.002,
            "output_cost_per_token": 0,
        },
    )
    payload: Final = {**_RESPONSE, "model": "drex-test-resolved", "request_id": "request-test"}
    upstream: Final = respx_mock.post(url).respond(json=payload)
    if openai_format:
        response: Final = await litellm.adecisions(
            model=f"{provider}/{model}",
            input="damaged order",
            questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        )
        assert isinstance(response, OpenAIDecisionResponse)
        assert response.answers[0].model_dump() == {"type": "predicate", "name": "is_defect", "probability": 0.9}
    else:
        systemone_response: Final = await litellm.asystemone(
            model=f"{provider}/{model}",
            state="damaged order",
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        )
        assert systemone_response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)
        assert litellm.completion_cost(completion_response=systemone_response, call_type="asystemone") == pytest.approx(
            _INPUT_TOKENS * 0.002
        )
    assert upstream.call_count == 1
    assert upstream.calls[0].request.headers["authorization"] == "Bearer host-test-key"
    assert json.loads(upstream.calls[0].request.content) == {
        "model": model,
        "state": "damaged order",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.parametrize(
    "unpriced_row",
    (
        pytest.param({}, id="empty"),
        pytest.param(
            {"litellm_provider": "typesafe", "mode": "decisions", "input_cost_per_token": None},
            id="metadata_and_null_rate",
        ),
    ),
)
async def test_a_returned_model_registered_without_prices_is_billed_at_the_requested_model(
    unpriced_row: dict[str, object], monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "typesafe-test-key")
    monkeypatch.setitem(
        litellm.model_cost,
        "typesafe/jev-test-alias",
        {
            "litellm_provider": "typesafe",
            "mode": "decisions",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0,
        },
    )
    monkeypatch.setitem(litellm.model_cost, "typesafe/jev-test-unpriced", unpriced_row)
    respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json={**_RESPONSE, "model": "jev-test-unpriced"})

    response: Final = await litellm.asystemone(
        model="typesafe/jev-test-alias",
        state="damaged order",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert litellm.completion_cost(completion_response=response, call_type="asystemone") == pytest.approx(
        _INPUT_TOKENS * 0.001
    )


@pytest.mark.parametrize("base_env", ("NACE_API_BASE", "NACE_BASE_URL"))
def test_nace_sync_call_uses_environment_base_and_explicit_credentials(
    base_env: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv(base_env, "https://nace.example/v1/")
    monkeypatch.setenv("NACE_API_KEY", "environment-key")
    upstream: Final = respx_mock.post("https://nace.example/v1/systemone").respond(json=_RESPONSE)
    response: Final = litellm.systemone(
        model="nace/drex-v2.0",
        state={"message": "damaged order"},
        api_key="explicit-key",
        questions={"is_defect": {"type": "noul", "criteria": {"true": "damaged", "false": "intact"}}},
    )
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)
    assert upstream.calls[0].request.headers["authorization"] == "Bearer explicit-key"
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "drex-v2.0",
        "state": {"message": "damaged order"},
        "questions": {"is_defect": {"type": "noul", "criteria": {"true": "damaged", "false": "intact"}}},
    }


@pytest.mark.parametrize(
    ("status", "exception"),
    (
        (401, litellm.AuthenticationError),
        (402, litellm.PaymentRequiredError),
        (422, litellm.BadRequestError),
        (429, litellm.RateLimitError),
        (529, litellm.APIError),
    ),
)
def test_nace_upstream_failures_preserve_status_and_message(
    status: int,
    exception: type[Exception],
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://console.nace.ai/v1/systemone").respond(
        status,
        json={"error": {"message": "decision rejected"}, "request_id": "request-test"},
        headers={"retry-after": "1"},
    )
    with pytest.raises(exception, match="decision rejected") as error:
        litellm.systemone(
            model="nace/drex-v2.0",
            state="text",
            api_key="test-key",
            questions={"a": {"type": "noul", "instructions": "Is it urgent?"}},
            num_retries=0,
        )
    assert getattr(error.value, "status_code") == status
    assert upstream.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "usage", [None, {"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 12, "output_tokens": 1}]
)
async def test_native_decisions_distinguishes_missing_usage_from_reported_zero(
    is_async: bool, usage: dict[str, int] | None, respx_mock: respx.MockRouter
) -> None:
    body = {
        **{key: value for key, value in _RESPONSE.items() if key != "usage"},
        "model": "jev-1.13.0",
        **({"usage": usage} if usage is not None else {}),
    }
    respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=body)
    params = {"model": "typesafe/jev-1.13.0", "state": "review", "questions": _QUESTIONS, "api_key": "synthetic-key"}
    response = await litellm.adecisions(**params) if is_async else litellm.decisions(**params)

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
        expected = litellm.completion_cost(completion_response=response)
        assert response._hidden_params["response_cost"] == pytest.approx(expected)
        assert (expected == 0) == (usage["input_tokens"] == usage["output_tokens"] == 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
@pytest.mark.parametrize("api_base", ("http://ollama.local:11434", "http://ollama.local:11434/v1"))
@pytest.mark.parametrize("api_key", (None, "fake-api-key"))
async def test_ollama_systemone_preserves_questions_without_unrelated_or_placeholder_auth(
    provider: str,
    use_async: bool,
    api_base: str,
    api_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setattr(litellm, "api_key", "unrelated-global-key")
    monkeypatch.setattr(litellm, "openai_key", "unrelated-global-openai-key")
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)
    kwargs: Final = {
        "model": f"{provider}/d3:4b",
        "state": "review",
        "questions": _QUESTIONS,
        "api_base": api_base,
        "api_key": api_key,
    }

    response: Final = await litellm.asystemone(**kwargs) if use_async else litellm.systemone(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "d3:4b",
        "state": "review",
        "questions": dict(_QUESTIONS),
    }
    assert "authorization" not in route.calls.last.request.headers
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)
    assert response.answers["sentiment"].choice == "positive"
    assert response.answers["severity"].score == 1
    assert response.usage == DecisionsUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("use_async", (True, False), ids=("adecisions", "decisions"))
async def test_ollama_decisions_translates_openai_questions_and_answers(
    provider: str, use_async: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)
    kwargs: Final = {
        "model": f"{provider}/d3:4b",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "api_base": "http://ollama.local:11434/v1",
    }

    response: Final = await litellm.adecisions(**kwargs) if use_async else litellm.decisions(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "d3:4b",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert "authorization" not in route.calls.last.request.headers
    assert response.answers[0].type == "predicate"
    assert response.answers[0].name == "is_defect"
    assert response.answers[0].probability == 0.9
    assert response.usage is not None
    assert response.usage.input_tokens == _INPUT_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("environment_base", (None, "http://ollama.local:11434/v1"))
async def test_ollama_decisions_resolves_environment_base_or_localhost_default(
    provider: str, environment_base: str | None, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    if environment_base is not None:
        monkeypatch.setenv("OLLAMA_API_BASE", environment_base)
    url: Final = f"{environment_base or 'http://localhost:11434/v1'}/systemone"
    route: Final = respx_mock.post(url).respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(model=f"{provider}/d3:4b", state="review", questions=_QUESTIONS)

    assert route.call_count == 1
    assert "authorization" not in route.calls.last.request.headers
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("explicit_key", (None, "deployment-key"))
async def test_ollama_decisions_resolves_environment_key_and_explicit_connection_overrides(
    provider: str, explicit_key: str | None, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ignored.local:11434")
    monkeypatch.setenv("OLLAMA_API_KEY", "environment-key")
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(
        model=f"{provider}/d3:4b",
        state="review",
        questions=_QUESTIONS,
        api_base="http://ollama.local:11434",
        api_key=explicit_key,
    )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {explicit_key or 'environment-key'}"
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize(
    ("api_base", "api_key", "authorization"),
    (
        (None, None, "Bearer environment-key"),
        ("http://ollama.local:11434/v1", "call-key", "Bearer call-key"),
        ("http://ollama.local:11434/v1", "fake-api-key", None),
    ),
    ids=("environment", "explicit", "placeholder"),
)
async def test_ollama_decisions_model_info_lookups_go_to_the_call_server_with_the_call_key(
    provider: str,
    api_base: str | None,
    api_key: str | None,
    authorization: str | None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.utils import cached_get_model_info_helper

    monkeypatch.setenv("OLLAMA_API_BASE", "http://ignored.local:11434" if api_base else "http://ollama.local:11434")
    monkeypatch.setenv("OLLAMA_API_KEY", "environment-key")
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)
    lookup: Final = respx_mock.post("http://ollama.local:11434/api/show").respond(json={"model_info": {}})
    stray: Final = respx_mock.route().respond(404)
    litellm.get_model_info.cache_clear()
    cached_get_model_info_helper.cache_clear()
    try:
        await litellm.asystemone(
            model=f"{provider}/d3:4b", state="review", questions=_QUESTIONS, api_base=api_base, api_key=api_key
        )
    finally:
        litellm.get_model_info.cache_clear()
        cached_get_model_info_helper.cache_clear()

    assert route.calls.last.request.headers.get("authorization") == authorization
    assert lookup.call_count > 0
    assert {call.request.headers.get("authorization") for call in lookup.calls} == {authorization}
    assert [str(call.request.url) for call in stray.calls] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
async def test_ollama_decisions_maps_upstream_bad_requests(
    provider: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(
        400, json={"error": "decision rejected"}
    )

    with pytest.raises(litellm.BadRequestError, match="decision rejected") as error:
        await litellm.asystemone(
            model=f"{provider}/d3:4b",
            state="review",
            questions=_QUESTIONS,
            api_base="http://ollama.local:11434",
            num_retries=0,
        )

    assert error.value.status_code == 400
    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("drop_params", (False, True))
@pytest.mark.parametrize("image", ("data:image/png;base64,AA==", "https://images.example/input.png"))
async def test_ollama_decisions_rejects_input_images_before_http_or_drops_them(
    provider: str, drop_params: bool, image: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "drop_params", False)
    kwargs: Final = {
        "model": f"{provider}/d3:4b",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "review"}, {"type": "input_image", "image_url": image}],
            }
        ],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "api_base": "http://ollama.local:11434",
        "drop_params": drop_params,
    }
    if not drop_params:
        with pytest.raises(litellm.UnsupportedParamsError, match=r"\['input_image'\].*drop_params"):
            await litellm.adecisions(**kwargs)
        assert len(respx_mock.calls) == 0
        return
    route: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "d3:4b",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers[0].probability == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
@pytest.mark.parametrize("api_base", ("http://lmstudio.local:1234", "http://lmstudio.local:1234/v1"))
async def test_lm_studio_systemone_preserves_questions_and_omits_placeholder_auth(
    use_async: bool, api_base: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    route: Final = respx_mock.post("http://lmstudio.local:1234/v1/systemone").respond(json=_RESPONSE)
    kwargs: Final = {
        "model": "lm_studio/local-decision",
        "state": "review",
        "questions": _QUESTIONS,
        "api_base": api_base,
    }

    response: Final = await litellm.asystemone(**kwargs) if use_async else litellm.systemone(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "local-decision",
        "state": "review",
        "questions": dict(_QUESTIONS),
    }
    assert "authorization" not in route.calls.last.request.headers
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)
    assert response.answers["sentiment"].choice == "positive"
    assert response.answers["severity"].score == 1
    assert response.usage == DecisionsUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (True, False), ids=("adecisions", "decisions"))
async def test_lm_studio_decisions_translates_openai_questions_and_answers(
    use_async: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    route: Final = respx_mock.post("http://lmstudio.local:1234/v1/systemone").respond(json=_RESPONSE)
    kwargs: Final = {
        "model": "lm_studio/local-decision",
        "input": "review",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        "api_base": "http://lmstudio.local:1234/v1",
    }

    response: Final = await litellm.adecisions(**kwargs) if use_async else litellm.decisions(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "local-decision",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers[0].type == "predicate"
    assert response.answers[0].name == "is_defect"
    assert response.answers[0].probability == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_key", (None, "deployment-key"))
async def test_lm_studio_decisions_resolves_environment_connection_and_explicit_key_override(
    explicit_key: str | None, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("LM_STUDIO_API_BASE", "http://lmstudio.local:1234/v1")
    monkeypatch.setenv("LM_STUDIO_API_KEY", "environment-key")
    route: Final = respx_mock.post("http://lmstudio.local:1234/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.asystemone(
        model="lm_studio/local-decision", state="review", questions=_QUESTIONS, api_key=explicit_key
    )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {explicit_key or 'environment-key'}"
    assert response.answers["is_defect"] == NoulAnswer(type="noul", noul=0.9)


@pytest.mark.asyncio
async def test_lm_studio_decisions_requires_a_server_before_http(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_BASE", raising=False)
    with pytest.raises(litellm.BadRequestError, match="api_base is required"):
        await litellm.asystemone(model="lm_studio/local-decision", state="review", questions=_QUESTIONS)
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("remote_image", (False, True), ids=("inline", "remote"))
async def test_lm_studio_decisions_sends_inline_images_to_systemone(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    remote_image: bool,
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    image: Final = "https://images.example/input.png" if remote_image else "data:image/png;base64,AA=="
    expected_image: Final = async_only_image_fetch.data_url if remote_image else image
    route: Final = respx_mock.post("http://lmstudio.local:1234/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(
        model="lm_studio/local-decision",
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "review"}, {"type": "input_image", "image_url": image}],
            }
        ],
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_base="http://lmstudio.local:1234/v1",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "local-decision",
        "state": "review",
        "images": [expected_image],
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers[0].probability == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("remote_image", (False, True), ids=("inline", "remote"))
async def test_hosted_vllm_decisions_sends_input_images_to_systemone(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    remote_image: bool,
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    image: Final[str] = "https://images.example/input.png" if remote_image else "data:image/png;base64,AA=="
    expected_image: Final[str] = async_only_image_fetch.data_url if remote_image else image
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_RESPONSE)

    response: Final = await litellm.adecisions(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "review"}, {"type": "input_image", "image_url": image}],
            }
        ],
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_base="http://vllm.local:8000/v1",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "Qwen/Qwen3-0.6B",
        "state": "review",
        "images": [expected_image],
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert response.answers[0].probability == 0.9
    assert async_only_image_fetch.fetched == (["https://images.example/input.png"] if remote_image else [])


def test_hosted_vllm_systemone_forwards_images(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    image: Final[str] = "data:image/png;base64,AA=="
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_RESPONSE)

    litellm.systemone(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        state="review",
        images=[image],
        questions={
            "is_defect": {
                "type": "choice",
                "instructions": "Is this a defect?",
                "criteria": {"yes": "defective", "no": "intact"},
            }
        },
        api_base="http://vllm.local:8000",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "Qwen/Qwen3-0.6B",
        "state": "review",
        "images": [image],
        "questions": {
            "is_defect": {
                "type": "choice",
                "instructions": "Is this a defect?",
                "criteria": {"yes": "defective", "no": "intact"},
            }
        },
    }


@pytest.mark.asyncio
async def test_hosted_vllm_decisions_sends_image_only_input_to_systemone(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    image: Final[str] = "data:image/png;base64,AA=="
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(json=_RESPONSE)

    await litellm.adecisions(
        model="hosted_vllm/Qwen/Qwen3-0.6B",
        input=[{"role": "user", "content": [{"type": "input_image", "image_url": image}]}],
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        api_base="http://vllm.local:8000",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "Qwen/Qwen3-0.6B",
        "state": "",
        "images": [image],
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def test_hosted_vllm_systemone_maps_image_rejection_to_bad_request(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    message: Final[str] = "this model does not take image inputs"
    route: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(
        status_code=400,
        json={"error": {"message": message, "type": "BadRequestError", "code": 400}},
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(message)) as caught:
        litellm.systemone(
            model="hosted_vllm/Qwen/Qwen3-0.6B",
            state="review",
            images=["data:image/png;base64,AA=="],
            questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
            api_base="http://vllm.local:8000",
            num_retries=0,
        )

    assert caught.value.status_code == 400
    assert route.call_count == 1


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


_NACE_SYSTEMONE_URL: Final = "https://console.nace.ai/v1/systemone"
_DREX_MAX_RESPONSE: Final[Mapping[str, object]] = {**_RESPONSE, "model": "drex-max"}


@pytest.fixture
def nace_account(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NACE_API_KEY", "nace-key")
    monkeypatch.delenv("NACE_API_BASE", raising=False)
    monkeypatch.delenv("NACE_BASE_URL", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("nace_account")
async def test_input_images_reach_nace_drex_max_as_a_top_level_images_array(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_NACE_SYSTEMONE_URL).respond(json=_DREX_MAX_RESPONSE)

    response: Final = await litellm.adecisions(
        model="nace/drex-max",
        input=(
            *_screen_messages(_PNG_DATA_URL),
            {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/webp;base64,BB=="}]},
            {"role": "user", "content": "Order 1234."},
        ),
        questions=_PREDICATE_QUESTIONS,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "drex-max",
        "state": f"{_SCREEN_TEXT}\n\nOrder 1234.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL, "data:image/webp;base64,BB=="],
    }
    assert isinstance(response, OpenAIDecisionResponse)


@pytest.mark.usefixtures("nace_account")
@pytest.mark.parametrize(
    "nace_model", ["drex-max", "drex-max-v1.1", "drex-v1.0", "drex-v1.5", "drex-latest", "drex-unlisted"]
)
def test_systemone_images_reach_nace_as_data_urls(nace_model: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_NACE_SYSTEMONE_URL).respond(json={**_DREX_MAX_RESPONSE, "model": nace_model})

    response: Final = litellm.systemone(
        model=f"nace/{nace_model}",
        state="Inspect Image 1 and Image 2.",
        questions=_SYSTEMONE_PREDICATE,
        images=[_PNG_DATA_URL, {"content_type": "image/webp", "base64": "BB=="}],
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": nace_model,
        "state": "Inspect Image 1 and Image 2.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL, "data:image/webp;base64,BB=="],
    }
    assert isinstance(response, DecisionsResponse)


@pytest.mark.asyncio
@pytest.mark.usefixtures("nace_account")
@pytest.mark.parametrize(("api", "request_kwargs"), _image_requests(_REMOTE_IMAGE_URL), ids=_PREDICATE_REQUEST_IDS)
@pytest.mark.parametrize("use_async", (False, True), ids=("sync", "async"))
async def test_nace_remote_images_are_rejected_without_fetching_or_provider_calls(
    api: str,
    request_kwargs: Mapping[str, object],
    use_async: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    image_route: Final = respx_mock.get(_REMOTE_IMAGE_URL).respond(content=b"image")
    route: Final = respx_mock.post(_NACE_SYSTEMONE_URL).respond(json=_DREX_MAX_RESPONSE)

    if use_async:
        with pytest.raises(litellm.BadRequestError, match="inline base64 images or data URLs"):
            await getattr(litellm, f"a{api}")(model="nace/drex-max", **request_kwargs)
    else:
        with pytest.raises(litellm.BadRequestError, match="inline base64 images or data URLs"):
            getattr(litellm, api)(model="nace/drex-max", **request_kwargs)

    assert not image_route.called
    assert not route.called


@pytest.mark.usefixtures("nace_account")
def test_nace_refuses_a_ninth_image_before_http(respx_mock: respx.MockRouter) -> None:
    """Drex Max takes up to 8 images per request (console.nace.ai/docs/drex/guides/drex-max, read 2026-10-26)."""
    route: Final = respx_mock.post(_NACE_SYSTEMONE_URL).respond(json=_DREX_MAX_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="at most 8 images per request, got 9") as caught:
        litellm.systemone(
            model="nace/drex-max",
            state="Inspect the images.",
            questions=_SYSTEMONE_PREDICATE,
            images=[_PNG_DATA_URL] * 9,
        )

    assert caught.value.status_code == 400
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("nace_account")
async def test_nace_requests_identify_the_litellm_version(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_NACE_SYSTEMONE_URL).respond(json=_DREX_MAX_RESPONSE)

    await litellm.adecisions(
        model="nace/drex-max",
        input="Order 1234.",
        questions=_PREDICATE_QUESTIONS,
        extra_headers={"X-Nace-Client": "caller/9", "X-Other": "kept"},
    )

    sent: Final = route.calls[0].request.headers
    assert sent["x-nace-client"] == f"litellm/{litellm_version}"
    assert re.fullmatch(r"litellm/[A-Za-z0-9 ._@+-]+", sent["x-nace-client"])
    assert len(sent["x-nace-client"]) <= 64
    assert sent["x-other"] == "kept"


@pytest.mark.asyncio
async def test_other_decisions_providers_do_not_get_the_nace_client_header(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    route: Final = respx_mock.post("https://openrouter.ai/api/alpha/decisions").respond(json=_RESPONSE)

    await litellm.adecisions(
        model="openrouter/nace/drex-test-alias", input="Order 1234.", questions=_PREDICATE_QUESTIONS
    )

    assert "x-nace-client" not in route.calls[0].request.headers


_UNKNOWN_FIELD: Final[Mapping[str, object]] = MappingProxyType(
    {"litellm_qa_unknown_field": {"depth": 2, "note": None, "levels": [None, False, 0, ""]}}
)


async def _decide(target: object, method: str, **request: object) -> OpenAIDecisionResponse:
    send: Final = getattr(target, method)
    return await send(**request) if method.startswith("a") else send(**request)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(
    ("model", "connection", "url", "sent_model"),
    (
        ("openai/gpt-6-luna", {}, _OPENAI_DECISIONS_URL, "gpt-6-luna"),
        (
            "openai/gpt-6-luna",
            {"api_base": "https://openai-compatible.example/v1"},
            "https://openai-compatible.example/v1/decisions",
            "gpt-6-luna",
        ),
        (
            "azure/luna-deployment",
            {"api_base": "https://decisions.openai.azure.com"},
            "https://decisions.openai.azure.com/openai/v1/decisions",
            "luna-deployment",
        ),
    ),
    ids=("openai", "openai_compatible", "azure"),
)
async def test_a_field_litellm_does_not_know_reaches_the_provider_as_sent(
    method: str,
    model: str,
    connection: Mapping[str, object],
    url: str,
    sent_model: str,
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__startswith=url).respond(json=_OPENAI_PREDICATE_RESPONSE)
    questions: Final = [{**_PREDICATE_QUESTIONS[0], "rubric": {"weight": None}}]
    decision_input: Final = [{"role": "user", "content": [{"type": "input_json", "data": {"refund": None}}]}]

    await _decide(
        litellm,
        method,
        model=model,
        api_key="caller-key",
        input=decision_input,
        questions=questions,
        **connection,
        **_UNKNOWN_FIELD,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": sent_model,
        "input": decision_input,
        "questions": questions,
        **_UNKNOWN_FIELD,
    }


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    "questions",
    ({"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}, "not questions", [], None),
    ids=("map", "string", "empty", "omitted"),
)
def test_openai_decides_on_questions_of_any_shape(questions: object, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.decisions(model="openai/gpt-6-luna", api_key="caller-key", input="review", questions=questions)

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        **({} if questions is None else {"questions": questions}),
    }


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("drop_params", [False, True])
def test_pydantic_questions_reach_openai_without_their_unset_fields(
    drop_params: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    question: Final = OpenAIPredicateQuestion(type="predicate", instructions="Is this a defect?")
    message: Final = OpenAIDecisionInputMessage.model_validate(
        {"content": [{"type": "input_json", "data": {"refund": None}}]}
    )

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=(message,),
        questions=(question,),
        drop_params=drop_params,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_json", "data": {"refund": None}}]}
        ],
        "questions": [{"type": "predicate", "instructions": "Is this a defect?"}],
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
async def test_a_named_credential_never_adds_body_fields(
    method: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="decisions-credential",
                credential_info={},
                credential_values={"api_key": "credential-key", "credential_only_field": "credential value"},
            )
        ],
    )
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    await _decide(
        litellm,
        method,
        model="openai/gpt-6-luna",
        litellm_credential_name="decisions-credential",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        **_UNKNOWN_FIELD,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        **_UNKNOWN_FIELD,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "first_fails"),
    (("decisions", False), ("adecisions", False), ("adecisions", True)),
    ids=("sync", "async", "async_fallback"),
)
async def test_a_router_sends_the_callers_fields_and_none_of_the_deployments(
    method: str, first_fails: bool, respx_mock: respx.MockRouter
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_key": "deployment-key",
                    "api_base": f"https://{name}.example/v1",
                    "temperature": 0.3,
                    "deployment_only_field": "deployment value",
                    "max_retries": 0,
                },
            }
            for name in ("decider", "backup")
        ],
        fallbacks=[{"decider": ["backup"]}],
        num_retries=0,
    )
    decider: Final = respx_mock.post("https://decider.example/v1/decisions").respond(
        status_code=500 if first_fails else 200, json=_OPENAI_PREDICATE_RESPONSE
    )
    backup: Final = respx_mock.post("https://backup.example/v1/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    await _decide(
        router,
        method,
        model="decider",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        **{"_litellm_caller_fields": ("deployment_only_field",)},
        **_UNKNOWN_FIELD,
    )

    served: Final = backup if first_fails else decider
    assert json.loads(served.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        **_UNKNOWN_FIELD,
    }


_LOOKUP_TOOLS: Final[tuple[Mapping[str, str], ...]] = (MappingProxyType({"type": "function", "name": "lookup"}),)


def _native_caller(through_router: bool, **router_options: object) -> tuple[object, Mapping[str, object]]:
    if not through_router:
        return litellm, MappingProxyType({"model": "openai/gpt-6-luna", "api_key": "caller-key"})
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "decider", "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "deployment-key"}}
        ],
        num_retries=0,
        **router_options,
    )
    return router, MappingProxyType({"model": "decider"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize("in_extra_body", (False, True), ids=("top_level", "extra_body"))
@pytest.mark.parametrize(
    ("field", "value"),
    (("stream", True), ("stream", False), ("tools", [dict(_LOOKUP_TOOLS[0])]), ("tools", [])),
    ids=("stream_true", "stream_false", "tools", "empty_tools"),
)
async def test_openai_refuses_any_stream_or_tools_value_unless_the_call_drops_params(
    through_router: bool,
    method: str,
    in_extra_body: bool,
    field: str,
    value: object,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target, connection = _native_caller(through_router)
    sent: Final = {"extra_body": {field: value}} if in_extra_body else {field: value}
    request: Final = {**connection, "input": "review", "questions": _PREDICATE_QUESTIONS, **sent}

    with pytest.raises(litellm.UnsupportedParamsError, match=rf"\['{field}'\].*drop_params") as caught:
        await _decide(target, method, **request)
    assert caught.value.status_code == 400
    assert not route.called

    await _decide(target, method, **request, drop_params=True)

    assert json.loads(route.calls.last.request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
async def test_openai_gets_chat_params_as_sent_and_drop_params_leaves_out_all_but_extra_body(
    through_router: bool, method: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target, connection = _native_caller(through_router)
    chat_params: Final = {"temperature": 0, "top_p": 0.5, "max_tokens": 16, "service_tier": "flex"}
    decisions_fields: Final = {
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        "safety_identifier": _SAFETY_IDENTIFIER,
        "prompt_cache_key": "reviews",
    }
    extra_body: Final = {"verbosity": "low"}
    request: Final = {**connection, **decisions_fields, **chat_params, **_UNKNOWN_FIELD, "extra_body": extra_body}

    await _decide(target, method, **request)
    as_sent: Final = json.loads(route.calls.last.request.content)
    await _decide(target, method, **request, drop_params=True)
    with_drop_params: Final = json.loads(route.calls.last.request.content)

    assert as_sent == {"model": "gpt-6-luna", **decisions_fields, **chat_params, **_UNKNOWN_FIELD, **extra_body}
    assert with_drop_params == {"model": "gpt-6-luna", **decisions_fields, **_UNKNOWN_FIELD, **extra_body}


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize("in_extra_body", (False, True), ids=("top_level", "extra_body"))
async def test_extra_query_is_never_sent_in_an_openai_body(
    through_router: bool, method: str, in_extra_body: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target, connection = _native_caller(through_router)
    extra_query: Final = {"extra_query": {"probe": "1"}}
    option: Final = {"extra_body": extra_query} if in_extra_body else extra_query

    await _decide(target, method, **connection, input="review", questions=_PREDICATE_QUESTIONS, **option)

    assert str(route.calls[0].request.url) == _OPENAI_DECISIONS_URL
    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
async def test_router_default_params_never_reach_an_openai_body(method: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    router, connection = _native_caller(
        True, default_litellm_params={"temperature": 0.4, "router_default_field": "default value"}
    )

    await _decide(router, method, **connection, input="review", questions=_PREDICATE_QUESTIONS, **_UNKNOWN_FIELD)

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        **_UNKNOWN_FIELD,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
async def test_dynamic_prompt_management_params_never_reach_an_openai_body(
    through_router: bool, method: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target, connection = _native_caller(through_router)
    prompt_management_params: Final = {
        "vector_store_ids": ["vs_refund_policies"],
        "knowledge_bases": ["kb_refunds"],
        "cache_control_injection_points": [{"location": "message", "role": "system"}],
    }

    await _decide(
        target,
        method,
        **connection,
        input="review",
        questions=_PREDICATE_QUESTIONS,
        **prompt_management_params,
        **_UNKNOWN_FIELD,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        **_UNKNOWN_FIELD,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(
    "defaults",
    (
        {"stream": False, "tools": []},
        {"stream": True, "tools": [dict(_LOOKUP_TOOLS[0])]},
        {"extra_body": {"stream": False, "tools": [dict(_LOOKUP_TOOLS[0])]}},
        {"extra_body": {"stream": True, "tools": []}},
    ),
    ids=("empty", "filled", "extra_body", "extra_body_streaming"),
)
async def test_router_default_stream_or_tools_is_neither_refused_nor_sent(
    method: str, defaults: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    router, connection = _native_caller(True, default_litellm_params=dict(defaults))

    await _decide(router, method, **connection, input="review", questions=_PREDICATE_QUESTIONS)

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }


_TRANSLATED_OPENAI_FORMAT: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "vercel_ai_gateway/openai/gpt-6-luna-decisions",
        "https://ai-gateway.vercel.sh/v1",
        "openai/gpt-6-luna-decisions",
    ),
    ("litellm_proxy/luna", "https://gateway.example/v1", "luna"),
)


@pytest.mark.parametrize(
    ("model", "api_base", "sent_model"), _TRANSLATED_OPENAI_FORMAT, ids=("vercel_ai_gateway", "litellm_proxy")
)
def test_gateway_providers_keep_the_translated_request(
    model: str, api_base: str, sent_model: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(f"{api_base}/decisions").respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.decisions(
        model=model,
        api_base=api_base,
        api_key="gateway-key",
        input="review",
        questions=_PREDICATE_QUESTIONS,
        **_UNKNOWN_FIELD,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": sent_model,
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
    }


_QUESTIONS_WITH_UNKNOWN_FIELDS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?", "rubric": "visible damage"},
    {
        "type": "choice",
        "name": "remedy",
        "instructions": "Pick the remedy",
        "choices": [{"value": "refund", "cost": 12}, {"value": "replace"}],
    },
)
_QUESTIONS_WITHOUT_UNKNOWN_FIELDS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"},
    {
        "type": "choice",
        "name": "remedy",
        "instructions": "Pick the remedy",
        "choices": [{"value": "refund"}, {"value": "replace"}],
    },
)


@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
def test_question_fields_a_translated_provider_cannot_hold_are_refused_unless_it_drops_params(
    drop_params: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json={
            **_OPENAI_RESPONSE,
            "answers": [
                {"type": "predicate", "name": "is_defect", "probability": 0.9},
                {"type": "refusal", "name": "remedy"},
            ],
        }
    )
    send: Final = partial(
        litellm.decisions,
        model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
        api_base="https://ai-gateway.vercel.sh/v1",
        api_key="gateway-key",
        input="review",
        questions=_QUESTIONS_WITH_UNKNOWN_FIELDS,
        drop_params=drop_params,
    )

    if not drop_params:
        with pytest.raises(litellm.BadRequestError, match="rubric"):
            send()
        assert not route.called
        return
    send()
    assert json.loads(route.calls[0].request.content)["questions"] == list(_QUESTIONS_WITHOUT_UNKNOWN_FIELDS)


@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    "questions",
    (
        ({**_QUESTIONS_WITH_UNKNOWN_FIELDS[0]}, "Is this a defect?"),
        ({**_QUESTIONS_WITH_UNKNOWN_FIELDS[1], "choices": [{"value": "refund", "cost": 12}, "replace"]},),
        ({"type": "predicate", "instructions": [{"type": "input_text", "text": 7}]},),
        ({"type": "predicate", "instructions": b"Is this a defect?"},),
    ),
    ids=("question_not_an_object", "choice_not_an_object", "instruction_text_not_a_string", "not_json"),
)
def test_questions_dropping_fields_cannot_fix_are_a_client_error_before_http(
    questions: Sequence[object], drop_params: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(json=_OPENAI_RESPONSE)

    with pytest.raises(litellm.BadRequestError):
        litellm.decisions(
            model="vercel_ai_gateway/openai/gpt-6-luna-decisions",
            api_base="https://ai-gateway.vercel.sh/v1",
            api_key="gateway-key",
            input="review",
            questions=questions,
            drop_params=drop_params,
        )

    assert not route.called


@pytest.mark.usefixtures("openai_default_base")
def test_additional_drop_params_never_remove_input(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    decision_input: Final = [{"role": "user", "content": "review"}]

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=decision_input,
        questions=[{**_PREDICATE_QUESTIONS[0], "rubric": "strict"}],
        additional_drop_params=["input", "input[*].content", "questions[*].rubric"],
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": decision_input,
        "questions": list(_PREDICATE_QUESTIONS),
    }


_TIERED_DECISIONS_MODEL: Final = "gpt-decisions-tier-rates"
_TIERED_DECISIONS_RATES: Final[Mapping[str, object]] = MappingProxyType(
    {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 8.0,
        "output_cost_per_token": 16.0,
        "input_cost_per_token_flex": 4.0,
        "output_cost_per_token_flex": 8.0,
        "input_cost_per_token_decisions": 1.0,
        "output_cost_per_token_decisions": 2.0,
    }
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(
    ("request_fields", "response_fields"),
    (({}, {}), ({"service_tier": "flex"}, {}), ({}, {"service_tier": "flex"})),
    ids=("no_tier", "requested_tier", "returned_tier"),
)
async def test_a_service_tier_leaves_decisions_at_decisions_rates(
    through_router: bool,
    method: str,
    request_fields: Mapping[str, object],
    response_fields: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, _TIERED_DECISIONS_MODEL, dict(_TIERED_DECISIONS_RATES))
    recording_logger: Final = _RecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recording_logger])
    respx_mock.post(_OPENAI_DECISIONS_URL).respond(
        json={
            "model": _TIERED_DECISIONS_MODEL,
            "answers": _OPENAI_PREDICATE_RESPONSE["answers"],
            "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110, "cost": 5000},
            **response_fields,
        }
    )
    target: Final = (
        litellm.Router(
            model_list=[
                {
                    "model_name": "decider",
                    "litellm_params": {"model": f"openai/{_TIERED_DECISIONS_MODEL}", "api_key": "deployment-key"},
                }
            ]
        )
        if through_router
        else litellm
    )
    model: Final = "decider" if through_router else f"openai/{_TIERED_DECISIONS_MODEL}"
    credentials: Final = {} if through_router else {"api_key": "caller-key"}
    expected_cost: Final = 100 * 1.0 + 10 * 2.0

    response: Final = await _decide(
        target, method, model=model, input="review", questions=_PREDICATE_QUESTIONS, **credentials, **request_fields
    )

    assert litellm.completion_cost(completion_response=response, call_type=method) == pytest.approx(expected_cost)
    if method.startswith("a"):
        await _drain_logging_worker()
        assert recording_logger.standard_logging_object is not None
        assert recording_logger.standard_logging_object["response_cost"] == pytest.approx(expected_cost)
    returned: Final = response.model_dump(mode="json")
    assert {name: returned[name] for name in response_fields} == response_fields


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
async def test_cache_write_lifetimes_from_openai_reach_usage_and_cost(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "gpt-decisions-cache-write-rates"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1.0,
            "output_cost_per_token": 2.0,
            "cache_creation_input_token_cost": 1.25,
            "cache_creation_input_token_cost_above_12hr": 2.5,
        },
    )
    usage: Final = {
        "input_tokens": 100,
        "input_tokens_details": {
            "cached_tokens": 0,
            "cache_write_tokens": 40,
            "cache_write_tokens_details": {"ttl_30m_tokens": 30, "ttl_12h_tokens": 10},
        },
        "output_tokens": 10,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 110,
    }
    respx_mock.post(_OPENAI_DECISIONS_URL).respond(
        json={"model": model, "answers": _OPENAI_PREDICATE_RESPONSE["answers"], "usage": usage}
    )

    response: Final = await litellm.adecisions(
        model=f"openai/{model}", api_key="caller-key", input="review", questions=_PREDICATE_QUESTIONS
    )

    assert response.usage.model_dump(mode="json") == usage
    assert litellm.completion_cost(completion_response=response, call_type="adecisions") == pytest.approx(
        60 * 1.0 + 30 * 1.25 + 10 * 2.5 + 10 * 2.0
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    ("model", "url", "response_body"),
    (
        ("openai/gpt-6-luna", _OPENAI_DECISIONS_URL, _OPENAI_PREDICATE_RESPONSE),
        ("perplexity/pplx-decider-v1-27b", "https://api.perplexity.ai/v1/decisions", _RESPONSE),
    ),
    ids=("openai", "translated"),
)
@pytest.mark.parametrize(("api", "request_kwargs"), _PREDICATE_REQUESTS, ids=_PREDICATE_REQUEST_IDS)
async def test_a_dropped_stream_still_logs_a_billed_success(
    model: str,
    url: str,
    response_body: Mapping[str, object],
    api: str,
    request_kwargs: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_logger: Final = _RecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recording_logger])
    respx_mock.post(url).respond(json=response_body)

    await getattr(litellm, f"a{api}")(
        model=model,
        api_key="caller-key",
        **request_kwargs,
        stream=True,
        drop_params=True,
    )
    await _drain_logging_worker()

    assert recording_logger.standard_logging_object is not None
    assert recording_logger.standard_logging_object["response_cost"] > 0


_ORDER_QUESTION: Final[Mapping[str, object]] = {"role": "user", "content": "Where is order 4411?"}
_ASSISTANT_TURN: Final[tuple[Mapping[str, object], ...]] = (
    _ORDER_QUESTION,
    {"role": "assistant", "content": [{"type": "output_text", "text": "It shipped yesterday."}]},
)
_FUNCTION_TURN: Final[tuple[Mapping[str, object], ...]] = (
    _ORDER_QUESTION,
    {"type": "function_call", "call_id": "call_1", "name": "orders.get", "arguments": '{"order": 4411}'},
    {"type": "function_call_output", "call_id": "call_1", "output": "shipped"},
)
_CUSTOM_TOOL_TURN: Final[tuple[Mapping[str, object], ...]] = (
    _ORDER_QUESTION,
    {"type": "custom_tool_call", "call_id": "call_2", "name": "lookup", "input": "order 4411"},
    {"type": "custom_tool_call_output", "call_id": "call_2", "output": "shipped"},
)
_EVERY_DOCUMENTED_ITEM_FIELD: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "message", "role": "assistant", "phase": "commentary", "content": "Checking the order."},
    {"role": "assistant", "phase": "final_answer", "content": [{"type": "refusal", "refusal": "I cannot help."}]},
    {"role": "assistant", "phase": None, "content": "One more check."},
    {
        "type": "function_call",
        "id": "fc_1",
        "namespace": "orders",
        "status": "completed",
        "call_id": "call_1",
        "name": "get",
        "arguments": "{}",
    },
    {
        "type": "function_call_output",
        "id": None,
        "status": "incomplete",
        "call_id": "call_1",
        "output": [
            {"type": "input_text", "text": "shipped", "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "input_image", "image_url": _PNG_DATA_URL, "detail": "low"},
        ],
    },
    {
        "type": "custom_tool_call",
        "id": None,
        "namespace": None,
        "status": "in_progress",
        "call_id": "call_2",
        "name": "lookup",
        "input": "order 4411",
    },
    {
        "type": "custom_tool_call_output",
        "id": "cto_1",
        "status": None,
        "call_id": "call_2",
        "output": [{"type": "input_text", "text": "shipped"}],
    },
)


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    "items",
    (_ASSISTANT_TURN, _FUNCTION_TURN, _CUSTOM_TOOL_TURN, _EVERY_DOCUMENTED_ITEM_FIELD),
    ids=("assistant_message", "function_call", "custom_tool_call", "every_documented_field"),
)
def test_openai_gets_assistant_and_tool_items_as_sent(
    items: tuple[Mapping[str, object], ...], drop_params: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=list(items),
        questions=list(_PREDICATE_QUESTIONS),
        drop_params=drop_params,
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": list(items),
        "questions": list(_PREDICATE_QUESTIONS),
    }


_URL_CITATION: Final[Mapping[str, object]] = {
    "type": "url_citation",
    "start_index": 0,
    "end_index": 5,
    "url": "https://help.example.com/refunds",
    "title": "Refund policy",
}
_TOKEN_LOGPROB: Final[Mapping[str, object]] = {"token": "Sorry", "logprob": -0.01, "bytes": [83], "top_logprobs": []}
_ITEMS_WITH_FIELDS_A_RESPONSES_OUTPUT_CARRIES: Final[Mapping[str, Mapping[str, object]]] = {
    "assistant_id": {"role": "assistant", "id": "msg_1", "content": "Sorry."},
    "assistant_status": {"role": "assistant", "status": "completed", "content": "Sorry."},
    "assistant_id_and_status_null": {"role": "assistant", "id": None, "status": None, "content": "Sorry."},
    "output_text_annotations": {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Sorry.", "annotations": [dict(_URL_CITATION)]}],
    },
    "output_text_logprobs": {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Sorry.", "logprobs": [dict(_TOKEN_LOGPROB)]}],
    },
    "user_id_and_status": {"role": "user", "id": "msg_2", "status": "completed", "content": "Refund me."},
    "developer_id_and_status": {"role": "developer", "id": "msg_3", "status": "incomplete", "content": "Be fair."},
    "system_id_and_status": {"role": "system", "id": "msg_4", "status": "in_progress", "content": "Be fair."},
    "responses_output_message": {
        "id": "msg_0123456789abcdef",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": "Sorry.",
                "annotations": [dict(_URL_CITATION)],
                "logprobs": [dict(_TOKEN_LOGPROB)],
            }
        ],
    },
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(
    "item",
    tuple(_ITEMS_WITH_FIELDS_A_RESPONSES_OUTPUT_CARRIES.values()),
    ids=tuple(_ITEMS_WITH_FIELDS_A_RESPONSES_OUTPUT_CARRIES),
)
async def test_openai_gets_the_item_fields_a_responses_output_carries_as_sent(
    item: Mapping[str, object], through_router: bool, method: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    target, connection = _native_caller(through_router)
    decision_input: Final = [dict(_ORDER_QUESTION), dict(item)]

    await _decide(target, method, **connection, input=decision_input, questions=list(_PREDICATE_QUESTIONS))

    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": decision_input,
        "questions": list(_PREDICATE_QUESTIONS),
    }


@pytest.mark.usefixtures("openai_default_base")
def test_pydantic_items_send_the_responses_output_fields_they_set(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    litellm.decisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[
            OpenAIDecisionInputMessage(id="msg_2", status="completed", content="Refund me."),
            OpenAIDecisionAssistantMessage(
                role="assistant",
                id="msg_1",
                content=[OpenAIDecisionOutputText(type="output_text", text="Sorry.", annotations=[_URL_CITATION])],
            ),
        ],
        questions=list(_PREDICATE_QUESTIONS),
    )

    assert json.loads(route.calls[0].request.content)["input"] == [
        {"role": "user", "type": "message", "content": "Refund me.", "id": "msg_2", "status": "completed"},
        {
            "role": "assistant",
            "type": "message",
            "id": "msg_1",
            "content": [{"type": "output_text", "text": "Sorry.", "annotations": [dict(_URL_CITATION)]}],
        },
    ]


def test_a_translating_provider_takes_a_message_with_an_id_and_status_like_one_without(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    send: Final = partial(
        litellm.decisions, model="perplexity/pplx-decider-v1-27b", api_key="caller-key", questions=_PREDICATE_QUESTIONS
    )

    send(input=[{"role": "user", "content": "Refund me."}])
    send(input=[{"role": "user", "id": "msg_2", "status": "completed", "content": "Refund me."}])

    assert json.loads(route.calls[1].request.content) == json.loads(route.calls[0].request.content)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
async def test_pydantic_assistant_and_tool_items_reach_openai_without_their_unset_fields(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    items: Final = TypeAdapter(OpenAIDecisionInput).validate_python([_ASSISTANT_TURN[1], *_CUSTOM_TOOL_TURN[1:]])

    await litellm.adecisions(
        model="openai/gpt-6-luna", api_key="caller-key", input=items, questions=list(_PREDICATE_QUESTIONS)
    )

    assert json.loads(route.calls[0].request.content)["input"] == [
        {"type": "message", **_ASSISTANT_TURN[1]},
        *_CUSTOM_TOOL_TURN[1:],
    ]


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("item_type", ("function_call_output", "custom_tool_call_output"))
@pytest.mark.parametrize(
    "well_formed_parts",
    ((), ({"type": "input_text", "text": "shipped"}, {"type": "input_image", "image_url": _PNG_DATA_URL})),
    ids=("only_a_malformed_image", "beside_other_parts"),
)
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
def test_a_malformed_image_in_a_tool_output_is_refused_unless_dropped_from_that_output(
    drop_params: bool,
    well_formed_parts: tuple[Mapping[str, object], ...],
    item_type: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    malformed: Final = {"type": "input_image", "image_url": "not-an-image"}
    item: Final = {"type": item_type, "call_id": "call_1", "output": [*well_formed_parts, malformed]}
    send: Final = partial(
        litellm.decisions,
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input=[item],
        questions=list(_PREDICATE_QUESTIONS),
        drop_params=drop_params,
    )

    if not drop_params:
        with pytest.raises(litellm.BadRequestError, match="Invalid Decisions request: 1 input_image"):
            send()
        assert not route.called
        return
    send()
    assert json.loads(route.calls[0].request.content)["input"] == [{**item, "output": list(well_formed_parts)}]


_TRANSLATING_DEPLOYMENTS: Final[tuple[tuple[str, str, Mapping[str, object], Mapping[str, object]], ...]] = (
    (
        "vercel_ai_gateway/openai/gpt-6-luna-decisions",
        "https://ai-gateway.vercel.sh/v1/decisions",
        _OPENAI_PREDICATE_RESPONSE,
        {"input": [{"type": "message", **_ORDER_QUESTION}]},
    ),
    ("cloudflare/clef", f"{_CLOUDFLARE_RUN_URL}/clef", _RESPONSE, {"state": _ORDER_QUESTION["content"]}),
)


@pytest.mark.usefixtures("cloudflare_account")
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    ("model", "upstream", "provider_response", "sent_without_the_items"),
    _TRANSLATING_DEPLOYMENTS,
    ids=("gateway", "clef"),
)
@pytest.mark.parametrize(
    ("items", "named"),
    (
        (_ASSISTANT_TURN, ["assistant messages"]),
        (_FUNCTION_TURN, ["function_call", "function_call_output"]),
        (_CUSTOM_TOOL_TURN, ["custom_tool_call", "custom_tool_call_output"]),
    ),
    ids=("assistant_message", "function_call", "custom_tool_call"),
)
def test_translating_providers_refuse_assistant_and_tool_items_unless_they_drop_params(
    items: tuple[Mapping[str, object], ...],
    named: list[str],
    model: str,
    upstream: str,
    provider_response: Mapping[str, object],
    sent_without_the_items: Mapping[str, object],
    drop_params: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    route: Final = respx_mock.post(upstream).respond(json=provider_response)
    send: Final = partial(
        litellm.decisions,
        model=model,
        api_key="caller-key",
        input=list(items),
        questions=list(_PREDICATE_QUESTIONS),
        drop_params=drop_params,
    )

    if not drop_params:
        with pytest.raises(litellm.UnsupportedParamsError, match=re.escape(str(named))):
            send()
        assert not route.called
        return
    send()
    sent: Final = json.loads(route.calls[0].request.content)
    assert {name: sent.get(name) for name in sent_without_the_items} == sent_without_the_items


@pytest.mark.usefixtures("cloudflare_account")
def test_dropping_the_only_tool_items_is_rejected_before_http(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(f"{_CLOUDFLARE_RUN_URL}/clef").respond(json=_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"\['function_call', 'function_call_output'\].*leaves no input"):
        litellm.decisions(
            model="cloudflare/clef",
            input=list(_FUNCTION_TURN[1:]),
            questions=list(_PREDICATE_QUESTIONS),
            drop_params=True,
        )

    assert not route.called


_PDF_DATA_URL: Final = "data:application/pdf;base64,JVBERi0="
_PDF_REQUESTS: Final[tuple[tuple[str, Mapping[str, object], Mapping[str, object]], ...]] = (
    ("documents", {"input": "review", "documents": [_PDF_DATA_URL]}, {"input": "review"}),
    (
        "input_file",
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "review"},
                        {"type": "input_file", "file_data": _PDF_DATA_URL},
                    ],
                }
            ]
        },
        {"input": [{"role": "user", "content": [{"type": "input_text", "text": "review"}]}]},
    ),
)


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(("refused", "pdf_request", "dropped_to"), _PDF_REQUESTS, ids=("documents", "input_file"))
def test_openai_refuses_pdf_input_and_drops_it_under_drop_params(
    refused: str,
    pdf_request: Mapping[str, object],
    dropped_to: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)
    send: Final = partial(
        litellm.decisions,
        model="openai/gpt-6-luna",
        api_key="caller-key",
        questions=list(_PREDICATE_QUESTIONS),
        **pdf_request,
    )

    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape(f"does not support parameters: ['{refused}']")):
        send()
    assert not route.called

    send(drop_params=True)
    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        **dropped_to,
        "questions": list(_PREDICATE_QUESTIONS),
    }


@pytest.mark.usefixtures("openai_default_base")
def test_openai_rejects_a_request_whose_only_input_is_a_dropped_pdf(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(json=_OPENAI_PREDICATE_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=r"\['input_file'\].*leaves no input to decide on"):
        litellm.decisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input=[{"role": "user", "content": [{"type": "input_file", "file_data": _PDF_DATA_URL}]}],
            questions=list(_PREDICATE_QUESTIONS),
            drop_params=True,
        )

    assert not route.called


_DROP_PARAMS_HINT: Final = (
    "To drop it, set `drop_params: true` in the request, in the deployment's litellm_params, or under litellm_settings."
)


def _unknown_parameter_error(param: str) -> Mapping[str, object]:
    # The 400 body OpenAI's and Azure's /v1/decisions send for a field they do not know, read live 2026-12-29
    return {
        "error": {
            "message": f"Unknown parameter: '{param}'.",
            "type": "invalid_request_error",
            "param": param,
            "code": "unknown_parameter",
        }
    }


def _sent_at(body: object, path: tuple[str | int, ...]) -> bool:
    match path:
        case ():
            return True
        case (str() as key, *rest) if isinstance(body, dict) and key in body:
            return _sent_at(body[key], tuple(rest))
        case (int() as index, *rest) if isinstance(body, list) and index < len(body):
            return _sent_at(body[index], tuple(rest))
        case _:
            return False


def _refusing(*refused: tuple[str, tuple[str | int, ...]]) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        param: Final = next((param for param, path in refused if _sent_at(body, path)), None)
        if param is None:
            return httpx.Response(200, json=_OPENAI_PREDICATE_RESPONSE)
        return httpx.Response(400, json=_unknown_parameter_error(param))

    return answer


_RUBRIC_QUESTIONS: Final[tuple[Mapping[str, object], ...]] = ({**_PREDICATE_QUESTIONS[0], "rubric": "strict"},)
_FIELDS_OPENAI_REFUSES: Final[tuple[tuple[str, tuple[str | int, ...]], ...]] = (
    ("instructions", ("instructions",)),
    ("prompt_cache_kee", ("prompt_cache_kee",)),
    ("questions[0].rubric", ("questions", 0, "rubric")),
)
_NATIVE_DEPLOYMENTS: Final[tuple[tuple[str, str, Mapping[str, object]], ...]] = (
    ("openai/gpt-6-luna", _OPENAI_DECISIONS_URL, MappingProxyType({})),
    (
        "azure/luna-deployment",
        "https://decisions.openai.azure.com/openai/v1/decisions",
        MappingProxyType({"api_base": "https://decisions.openai.azure.com"}),
    ),
)


def _native_deployment_caller(
    through_router: bool, model: str, connection: Mapping[str, object], **litellm_params: object
) -> tuple[object, Mapping[str, object]]:
    if not through_router:
        return litellm, MappingProxyType({"model": model, "api_key": "caller-key", **connection, **litellm_params})
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {"model": model, "api_key": "deployment-key", **connection, **litellm_params},
            }
        ],
        num_retries=0,
    )
    return router, MappingProxyType({"model": "decider"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(("model", "url", "connection"), _NATIVE_DEPLOYMENTS, ids=("openai", "azure"))
async def test_drop_params_resends_without_every_unmodeled_field_then_without_the_next_field_named(
    through_router: bool,
    method: str,
    model: str,
    url: str,
    connection: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).mock(side_effect=_refusing(*_FIELDS_OPENAI_REFUSES))
    target, request = _native_deployment_caller(through_router, model, connection, drop_params=True)

    response: Final = await _decide(
        target,
        method,
        **request,
        input="review",
        questions=list(_RUBRIC_QUESTIONS),
        safety_identifier=_SAFETY_IDENTIFIER,
        instructions="Answer strictly.",
        prompt_cache_kee="reviews",
    )

    known: Final = {"model": model.split("/")[1], "input": "review", "safety_identifier": _SAFETY_IDENTIFIER}
    with_rubric: Final = {**known, "questions": list(_RUBRIC_QUESTIONS)}
    assert [json.loads(call.request.content) for call in route.calls] == [
        {**with_rubric, "instructions": "Answer strictly.", "prompt_cache_kee": "reviews"},
        with_rubric,
        {**known, "questions": list(_PREDICATE_QUESTIONS)},
    ]
    assert response.answers == OpenAIDecisionResponse.model_validate(_OPENAI_PREDICATE_RESPONSE).answers


_MANY_UNKNOWN_FIELDS: Final[Mapping[str, object]] = MappingProxyType(
    {f"litellm_qa_unknown_field_{index}": index for index in range(600)}
)
_UNKNOWN_QUESTION_FIELDS: Final[Mapping[str, object]] = MappingProxyType(
    {f"litellm_qa_question_field_{index}": index for index in range(3)}
)
_MANY_REFUSED_FIELDS: Final[tuple[tuple[str, tuple[str | int, ...]], ...]] = (
    *((name, (name,)) for name in _MANY_UNKNOWN_FIELDS),
    *((f"questions[0].{name}", ("questions", 0, name)) for name in _UNKNOWN_QUESTION_FIELDS),
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(("model", "url", "connection"), _NATIVE_DEPLOYMENTS, ids=("openai", "azure"))
async def test_drop_params_makes_at_most_three_upstream_calls_however_many_fields_the_provider_refuses(
    through_router: bool,
    method: str,
    model: str,
    url: str,
    connection: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).mock(side_effect=_refusing(*_MANY_REFUSED_FIELDS))
    target, request = _native_deployment_caller(through_router, model, connection, drop_params=True)
    questions: Final = [{**_PREDICATE_QUESTIONS[0], **_UNKNOWN_QUESTION_FIELDS}]

    with pytest.raises(litellm.BadRequestError) as caught:
        await _decide(target, method, **request, input="review", questions=questions, **_MANY_UNKNOWN_FIELDS)

    assert route.call_count == 3
    assert json.loads(route.calls[0].request.content) == {
        "model": model.split("/")[1],
        "input": "review",
        "questions": questions,
        **_MANY_UNKNOWN_FIELDS,
    }
    assert caught.value.status_code == 400
    assert "Unknown parameter: 'questions[0].litellm_qa_question_field_1'." in caught.value.message
    assert "drop_params" not in caught.value.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
@pytest.mark.parametrize(("model", "url", "connection"), _NATIVE_DEPLOYMENTS, ids=("openai", "azure"))
async def test_without_drop_params_the_providers_unknown_parameter_400_comes_back_with_a_drop_params_hint(
    through_router: bool,
    method: str,
    model: str,
    url: str,
    connection: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(url).mock(side_effect=_refusing(("instructions", ("instructions",))))
    target, request = _native_deployment_caller(through_router, model, connection)

    with pytest.raises(litellm.BadRequestError) as caught:
        await _decide(
            target, method, **request, input="review", questions=_PREDICATE_QUESTIONS, instructions="Be terse."
        )

    assert route.call_count == 1
    assert f"Unknown parameter: 'instructions'. {_DROP_PARAMS_HINT}" in caught.value.message
    assert caught.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize("through_router", (False, True), ids=("sdk", "router"))
@pytest.mark.parametrize("method", ("decisions", "adecisions"))
async def test_drop_params_still_forwards_a_field_the_provider_takes(
    through_router: bool, method: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).mock(
        side_effect=_refusing(("instructions", ("instructions",)))
    )
    target, request = _native_deployment_caller(through_router, "openai/gpt-6-luna", {}, drop_params=True)

    await _decide(target, method, **request, input="review", questions=_PREDICATE_QUESTIONS, **_UNKNOWN_FIELD)

    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "review",
        "questions": list(_PREDICATE_QUESTIONS),
        **_UNKNOWN_FIELD,
    }


@pytest.mark.usefixtures("openai_default_base")
@pytest.mark.parametrize(
    ("param", "path", "calls"),
    (
        ("input", ("input",), 1),
        ("questions", ("questions",), 1),
        ("model", ("model",), 1),
        ("questions[0].never_sent", ("questions",), 1),
        ("instructions", ("questions",), 1),
    ),
    ids=("input", "questions", "model", "nested_field_not_sent", "top_level_field_not_sent"),
)
def test_drop_params_sends_no_more_once_the_named_field_cannot_be_dropped(
    param: str, path: tuple[str | int, ...], calls: int, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).mock(side_effect=_refusing((param, path)))

    with pytest.raises(litellm.BadRequestError, match=re.escape(f"Unknown parameter: '{param}'.")):
        litellm.decisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            drop_params=True,
        )

    assert route.call_count == calls


@pytest.mark.usefixtures("openai_default_base")
def test_drop_params_sends_once_more_when_the_provider_names_a_field_it_was_already_sent_without(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).respond(400, json=_unknown_parameter_error("instructions"))

    with pytest.raises(litellm.BadRequestError, match=re.escape("Unknown parameter: 'instructions'.")):
        litellm.decisions(
            model="openai/gpt-6-luna",
            api_key="caller-key",
            input="review",
            questions=_PREDICATE_QUESTIONS,
            instructions="Be terse.",
            drop_params=True,
        )

    assert [json.loads(call.request.content).get("instructions") for call in route.calls] == ["Be terse.", None]


class _OutcomeRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: list[Mapping[str, object]] = []
        self.failures: list[Mapping[str, object]] = []

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.successes.append(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures.append(kwargs)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_default_base", "decisions_pricing_fields")
@pytest.mark.parametrize(
    ("questions", "refused", "calls"),
    (
        (_PREDICATE_QUESTIONS, (("instructions", ("instructions",)),), 2),
        (_RUBRIC_QUESTIONS, _FIELDS_OPENAI_REFUSES, 3),
    ),
    ids=("one_resend", "two_resends"),
)
async def test_a_drop_params_resend_logs_and_bills_only_the_call_that_succeeded(
    questions: Sequence[Mapping[str, object]],
    refused: tuple[tuple[str, tuple[str | int, ...]], ...],
    calls: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_logger: Final = _OutcomeRecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recording_logger])
    route: Final = respx_mock.post(_OPENAI_DECISIONS_URL).mock(side_effect=_refusing(*refused))

    response: Final = await litellm.adecisions(
        model="openai/gpt-6-luna",
        api_key="caller-key",
        input="review",
        questions=questions,
        instructions="Be terse.",
        drop_params=True,
    )
    await _drain_logging_worker()

    succeeded_body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == calls
    assert succeeded_body == {"model": "gpt-6-luna", "input": "review", "questions": list(_PREDICATE_QUESTIONS)}
    assert recording_logger.failures == []
    assert len(recording_logger.successes) == 1
    logged: Final = recording_logger.successes[0]
    assert logged["additional_args"]["complete_input_dict"] == succeeded_body
    assert logged["standard_logging_object"]["response_cost"] == pytest.approx(
        _INPUT_TOKENS * _GPT_6_LUNA_DECISIONS_INPUT_RATE
    )
    assert response.usage is not None and response.usage.input_tokens == _INPUT_TOKENS


_SYSTEMONE_SERVER_DEPLOYMENTS: Final[tuple[tuple[str, str], ...]] = (
    ("ollama/llama-decider", "http://ollama.local:11434"),
    ("lm_studio/local-decision", "http://lmstudio.local:1234"),
    ("hosted_vllm/Qwen/Qwen3-0.6B", "http://vllm.local:8000"),
    ("laya/english", "https://laya.example"),
    ("bespoke/nimble", "https://bespoke.example"),
    ("strands_decider/strands-decider-2B-hobson-v19", "https://strands.example"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "api_base"), _SYSTEMONE_SERVER_DEPLOYMENTS, ids=tuple(m.split("/")[0] for m, _ in _SYSTEMONE_SERVER_DEPLOYMENTS)
)
async def test_newly_accepted_openai_shapes_reach_a_translated_provider_as_a_body_main_already_sent(
    model: str, api_base: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    respx_mock.post(url__startswith=api_base).respond(status_code=400, json={"error": {"message": "stop"}})
    user_message: Final = {"role": "user", "content": "The package arrived broken."}
    new_shape: Final = {
        "input": [user_message, {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"}],
        "questions": [
            {
                "type": "predicate",
                "name": "is_defect",
                "instructions": [
                    {"type": "input_text", "text": "Is this"},
                    {"type": "input_text", "text": "a defect?"},
                ],
                "rubric": {"weight": 1},
            }
        ],
    }
    shape_main_sent: Final = {
        "input": [user_message],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this\n\na defect?"}],
    }

    for request in (new_shape, shape_main_sent):
        with pytest.raises(litellm.BadRequestError):
            await litellm.adecisions(model=model, api_base=api_base, drop_params=True, **request)

    assert len(respx_mock.calls) == 2
    assert json.loads(respx_mock.calls[0].request.content) == json.loads(respx_mock.calls[1].request.content)
