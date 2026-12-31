from __future__ import annotations

import asyncio
import base64
import gzip
import json
import random
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

import httpx
import jsonschema
import pytest
import respx
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from starlette.routing import Match

import litellm
from litellm.cost.shared.decisions_pricing import apply_decisions_pricing
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.proxy._lazy_features import LAZY_FEATURES, LazyFeature, attach_lazy_features
from litellm.proxy._types import SpendLogsPayload, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.decisions.google_format import GoogleDecisionsRequestBody
from litellm.proxy.decisions_endpoints.endpoints import decisions, google_decisions, router, systemone
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder
from litellm.proxy.proxy_server import (
    app,
    cleanup_router_config_variables,
    hash_token,
    initialize,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.decisions import DecisionsRequestBody, OpenAIDecisionRequestBody
from litellm.types.extraction import ExtractionRequestBody
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import CredentialItem, GenericGuardrailAPIInputs
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

_INPUT_TOKENS: Final[int] = 367
_OUTPUT_TOKENS: Final[int] = 3
_RESPONSE: Final[Mapping[str, object]] = {
    "model": "pplx-decider-v1-27b",
    "answers": {
        "is_defect": {"type": "noul", "noul": 0.9},
    },
    "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
}
_STRANDS_RESPONSE: Final[Mapping[str, object]] = {
    "model": "strands-decider-2B-hobson-v19",
    "answers": {
        "is_defect": {"type": "noul", "noul": 0.9},
    },
    "usage": {"input_tokens": 216, "output_tokens": 3},
    "latency_ms": 3722.17,
}
_REQUEST: Final[Mapping[str, object]] = {
    "model": "decider",
    "state": {"source": "proxy-test"},
    "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("OPENAI_API_BASE", "https://fake-openai.example")
    monkeypatch.setenv("REDIS_HOST", "localhost")
    cleanup_router_config_variables()
    config_path: Final = Path(__file__).parents[1] / "test_configs" / "test_config_no_auth.yaml"
    asyncio.run(initialize(config=str(config_path), debug=True))
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "decider",
                    "litellm_params": {
                        "model": "perplexity/pplx-decider-v1-27b",
                        "api_key": "test-key",
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield TestClient(app)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone"))
def test_proxy_decisions_route_returns_answers_and_cost(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=_REQUEST)

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert "_hidden_params" not in response.json()
    perplexity_cost: Final = litellm.model_cost["perplexity/pplx-decider-v1-27b"]
    expected_cost: Final = _INPUT_TOKENS * float(perplexity_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        perplexity_cost["output_cost_per_token"]
    )

    assert expected_cost > 0
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert upstream.calls[0].request.headers["authorization"] == "Bearer test-key"


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone"))
@pytest.mark.parametrize("question_count", (128, 129, 154))
def test_proxy_systemone_preserves_large_question_batches(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
    question_count: int,
) -> None:
    questions: Final = {
        f"q{index}": {"type": "noul", "instructions": f"Question {index}?"} for index in range(question_count)
    }
    answers: Final = {f"q{index}": {"type": "noul", "noul": index / question_count} for index in range(question_count)}
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        json={**_RESPONSE, "answers": answers}
    )

    response: Final = client.post(endpoint, json={**_REQUEST, "questions": questions})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_REQUEST,
        "model": "pplx-decider-v1-27b",
        "questions": questions,
    }
    assert response.json()["answers"] == answers


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone"))
@pytest.mark.parametrize(
    "questions",
    ({}, {"": {"type": "noul", "instructions": "Is this a defect?"}}, {"is_defect": {"type": "noul"}}),
    ids=("empty", "empty_name", "missing_instructions_or_criteria"),
)
def test_proxy_systemone_rejects_invalid_questions_before_http(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
    questions: Mapping[str, object],
) -> None:
    response: Final = client.post(endpoint, json={**_REQUEST, "questions": questions})

    assert response.status_code == 400, response.text
    assert len(respx_mock.calls) == 0


def test_proxy_decisions_dispatches_typesafe_deployment(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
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
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "jev",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "jev-latest",
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def test_proxy_decisions_sends_the_env_key_to_the_deployment_api_base(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("PERPLEXITYAI_API_KEY", "server-key")
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decider",
                "litellm_params": {
                    "model": "perplexity/pplx-decider-v1-27b",
                    "api_base": "https://egress.example/perplexity",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post("https://egress.example/perplexity/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/systemone", json=_REQUEST)

    assert response.status_code == 200, response.text
    assert upstream.call_count == 1
    assert upstream.calls[0].request.headers["authorization"] == "Bearer server-key"


def test_proxy_decisions_unknown_model_is_a_client_error(
    client: TestClient,
    respx_mock: respx.MockRouter,
) -> None:
    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "missing-model",
            "state": "review",
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert 400 <= response.status_code < 500, response.text
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    "request_body",
    (
        {
            "model": "decider",
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
        {
            "model": "decider",
            "state": {"source": "proxy-test"},
        },
    ),
    ids=("missing_state", "missing_questions"),
)
def test_proxy_decisions_missing_required_field_is_a_client_error(
    client: TestClient,
    respx_mock: respx.MockRouter,
    request_body: Mapping[str, object],
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/systemone", json=request_body)

    assert response.status_code == 400, response.text
    assert not upstream.called


def test_proxy_decisions_dispatches_strands_decider(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_BASE", raising=False)
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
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
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post("https://strands.example/v1/systemone").respond(json=_STRANDS_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "strands",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _STRANDS_RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "strands-decider-2B-hobson-v19",
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert "authorization" not in upstream.calls[0].request.headers


@pytest.mark.parametrize(
    ("model", "env_base", "env_key"),
    (
        ("laya/english", "LAYA_API_BASE", "LAYA_API_KEY"),
        ("bespoke/nimble-latest", "BESPOKE_API_BASE", "BESPOKE_API_KEY"),
    ),
    ids=("laya", "bespoke"),
)
def test_proxy_decisions_dispatches_oss_classifier_deployment(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    model: str,
    env_base: str,
    env_key: str,
) -> None:
    monkeypatch.delenv(env_base, raising=False)
    monkeypatch.delenv(env_key, raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "oss-classifier",
                "litellm_params": {
                    "model": model,
                    "api_base": "https://oss-decider.example",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post("https://oss-decider.example/v1/systemone").respond(json=_STRANDS_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "oss-classifier",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _STRANDS_RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "model": model.partition("/")[2],
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert "authorization" not in upstream.calls[0].request.headers


def test_proxy_systemone_dispatches_databricks_serving_endpoint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("DATABRICKS_API_BASE", raising=False)
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "databricks-decider",
                "litellm_params": {
                    "model": "databricks/databricks-openjev-qwen35-4b",
                    "api_base": "https://workspace.example/serving-endpoints",
                    "api_key": "dapi-deployment",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post(
        "https://workspace.example/serving-endpoints/databricks-openjev-qwen35-4b/invocations"
    ).respond(json={**_RESPONSE, "model": "/mosaicml/local_model"})

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "databricks-decider",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "databricks-openjev-qwen35-4b",
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert upstream.calls[0].request.headers["authorization"] == "Bearer dapi-deployment"


def test_proxy_systemone_dispatches_databricks_ai_decide(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("DATABRICKS_API_BASE", raising=False)
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "databricks-decider",
                "litellm_params": {
                    "model": "databricks/ai_decide",
                    "api_base": "https://workspace.example/serving-endpoints",
                    "api_key": "dapi-deployment",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    upstream: Final = respx_mock.post("https://workspace.example/api/2.0/ai-functions/ai-decide").respond(
        json={
            "response": {"answers": {"is_defect": {"type": "noul", "probability": 0.9}}},
            "metadata": {"version": "1.0"},
        }
    )

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "databricks-decider",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content) == {
        "state": {"source": "proxy-test"},
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert upstream.calls[0].request.headers["authorization"] == "Bearer dapi-deployment"


def test_proxy_decisions_without_model_uses_the_proxy_default_model(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_model", "decider")
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone", json={key: value for key, value in _REQUEST.items() if key != "model"}
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content)["model"] == "pplx-decider-v1-27b"


def test_a_request_body_cannot_turn_on_box_questions_for_a_proxy_without_a_router(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_model", "openai/gpt-6-luna")
    upstream: Final = respx_mock.post("https://fake-openai.example/v1/decisions").respond(json={})

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "openai/gpt-6-luna",
            "input": "A phone screen with a diagonal crack.",
            "questions": [{"type": "box", "name": "crack", "instructions": "Where is the crack?"}],
            "model_info": {"supports_box_questions": True},
        },
    )

    assert response.status_code == 400, response.text
    assert "['box questions']" in response.json()["error"]["message"]
    assert not upstream.called


_OPENAI_FORMAT_REQUEST: Final[Mapping[str, object]] = {
    "model": "decider",
    "input": [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "The package arrived with a broken screen."},
                {"type": "input_text", "text": "I want a refund."},
            ],
        },
        {"role": "user", "content": "Order 1234."},
    ],
    "questions": [
        {"type": "predicate", "name": "damaged", "instructions": "Does the customer report a damaged item?"},
        {
            "type": "choice",
            "instructions": "Should we refund?",
            "choices": [{"value": True, "description": "Refund now"}, {"value": "escalate"}],
        },
        {
            "type": "score",
            "name": "severity",
            "instructions": "How severe is the issue?",
            "levels": [{"label": "minor"}, {"label": "major", "description": "Product unusable"}],
        },
        {"type": "predicate", "name": "fraud", "instructions": "Is this fraud?"},
    ],
    "safety_identifier": "end-user-1",
}
_SYSTEMONE_ANSWERS_FOR_OPENAI_REQUEST: Final[Mapping[str, object]] = {
    "model": "pplx-decider-v1-27b",
    "answers": {
        "0": {"type": "noul", "noul": 0.95},
        "1": {"type": "choice", "choice": "true", "confidence": 0.8, "probabilities": {"true": 0.9, "escalate": 0.1}},
        "2": {
            "type": "score",
            "score": 0.7,
            "confidence": 0.6,
            "legend": {"0": "minor", "1": "major: Product unusable"},
            "probabilities": {"0": 0.3, "1": 0.7},
        },
    },
    "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
}

_OPENAI_FORMAT_ANSWERS: Final = [
    {"type": "predicate", "name": "damaged", "probability": 0.95},
    {
        "type": "choice",
        "name": None,
        "choice": True,
        "probabilities": [{"value": True, "probability": 0.9}, {"value": "escalate", "probability": 0.1}],
        "confidence": 0.8,
    },
    {
        "type": "score",
        "name": "severity",
        "score": 0.7,
        "probabilities": [
            {"value": 0, "label": "minor", "probability": 0.3},
            {"value": 1, "label": "major", "probability": 0.7},
        ],
        "confidence": 0.6,
    },
    {"type": "refusal", "name": "fraud"},
]


@pytest.mark.parametrize("endpoint", ("/v1/decisions", "/decisions"))
def test_openai_format_decisions_translate_through_systemone(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        json=_SYSTEMONE_ANSWERS_FOR_OPENAI_REQUEST
    )

    response: Final = client.post(endpoint, json=_OPENAI_FORMAT_REQUEST)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": "The package arrived with a broken screen.\n\nI want a refund.\n\nOrder 1234.",
        "questions": {
            "0": {"type": "noul", "instructions": "Does the customer report a damaged item?"},
            "1": {
                "type": "choice",
                "instructions": "Should we refund?",
                "criteria": {"true": "Refund now", "escalate": None},
            },
            "2": {
                "type": "score",
                "instructions": "How severe is the issue?",
                "criteria": ["minor", "major: Product unusable"],
            },
            "3": {"type": "noul", "instructions": "Is this fraud?"},
        },
    }
    body: Final = response.json()
    assert body["model"] == _OPENAI_FORMAT_REQUEST["model"]
    assert body["answers"] == _OPENAI_FORMAT_ANSWERS
    assert body["usage"] == {
        "input_tokens": _INPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": _OUTPUT_TOKENS,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
    }
    assert float(response.headers["x-litellm-response-cost"]) > 0


@pytest.mark.parametrize("endpoint", ("/v1/decisions", "/decisions"))
@pytest.mark.parametrize("question_count", (129, 1000))
def test_openai_format_decisions_preserve_large_question_batches(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
    question_count: int,
) -> None:
    questions: Final = [
        {"type": "predicate", "name": f"q{index}", "instructions": f"Question {index}?"}
        for index in range(question_count)
    ]
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        json={
            **_RESPONSE,
            "answers": {
                f"q{index}": {"type": "noul", "noul": index / question_count} for index in range(question_count)
            },
        }
    )

    response: Final = client.post(endpoint, json={"model": "decider", "input": "review", "questions": questions})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content)["questions"] == {
        f"q{index}": {"type": "noul", "instructions": f"Question {index}?"} for index in range(question_count)
    }
    assert response.json()["answers"] == [
        {"type": "predicate", "name": f"q{index}", "probability": index / question_count}
        for index in range(question_count)
    ]


@pytest.mark.parametrize(
    ("endpoint", "request_body", "upstream_response"),
    (
        ("/v1/systemone", _REQUEST, _RESPONSE),
        ("/v1/decisions", _OPENAI_FORMAT_REQUEST, _SYSTEMONE_ANSWERS_FOR_OPENAI_REQUEST),
    ),
    ids=("systemone", "openai_format"),
)
def test_decisions_return_guardrail_information_when_requested(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
    request_body: Mapping[str, object],
    upstream_response: Mapping[str, object],
) -> None:
    respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=upstream_response)

    response: Final = client.post(endpoint, json={**request_body, "include_guardrail_response": True})

    assert response.status_code == 200, response.text
    assert response.json()["guardrail_information"] == []


@pytest.mark.parametrize(
    "request_body",
    (
        _REQUEST,
        {
            "model": "decider",
            "input": "review",
            "questions": [
                {
                    "type": "choice",
                    "instructions": "Pick one",
                    "choices": [{"value": True}, {"value": "true"}],
                }
            ],
        },
    ),
    ids=("systemone_body", "colliding_choice_values"),
)
def test_openai_format_decisions_rejects_bodies_it_cannot_translate(
    client: TestClient,
    respx_mock: respx.MockRouter,
    request_body: Mapping[str, object],
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 400, response.text
    assert not upstream.called


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
@pytest.mark.parametrize("raw_body", (b"", b"{not json"), ids=("empty", "malformed"))
def test_a_body_that_is_not_json_is_a_client_error(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
    raw_body: bytes,
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, content=raw_body, headers={"Content-Type": "application/json"})

    assert response.status_code == 400, response.text
    assert not upstream.called


def test_openai_format_decisions_reach_an_openai_deployment_unchanged_including_images(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-6-luna",
        {
            **litellm.model_cost["gpt-6-luna"],
            "input_cost_per_token_decisions": 1e-07,
            "cache_read_input_token_cost_decisions": 1e-07,
            "output_cost_per_token_decisions": 0.0,
        },
    )
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[{"model_name": "decider", "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "k"}}]
        ),
    )
    image_message: Final = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "low"}],
    }
    request_body: Final = {**_OPENAI_FORMAT_REQUEST, "input": [*_OPENAI_FORMAT_REQUEST["input"], image_message]}
    cached_tokens: Final = 128
    upstream_usage: Final = {
        "input_tokens": _INPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
        "output_tokens": _OUTPUT_TOKENS,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
    }
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(
        json={"model": "gpt-6-luna", "answers": _OPENAI_FORMAT_ANSWERS, "usage": upstream_usage}
    )

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}
    body: Final = response.json()
    assert body["answers"] == _OPENAI_FORMAT_ANSWERS
    assert body["usage"] == upstream_usage
    luna_decisions_cost: Final = apply_decisions_pricing(litellm.model_cost["gpt-6-luna"])
    expected_cost: Final = _INPUT_TOKENS * float(luna_decisions_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        luna_decisions_cost["output_cost_per_token"]
    )
    assert expected_cost > 0
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)


_UNTRANSLATABLE_OPENAI_FORMAT_REQUEST: Final[Mapping[str, object]] = {
    "model": "decider",
    "input": [
        {"type": "message", "role": "developer", "content": "Judge for the refunds team."},
        {"role": "user", "content": [{"type": "input_json", "data": {"order": 1234}}]},
    ],
    "questions": [
        {"type": "choice", "instructions": "Pick one", "choices": [{"value": True}, {"value": "true"}]},
    ],
    "prompt_cache_key": "refunds-v2",
}
_UNTRANSLATABLE_OPENAI_FORMAT_ANSWERS: Final = [
    {
        "type": "choice",
        "name": None,
        "choice": True,
        "probabilities": [{"value": True, "probability": 1.0}],
        "confidence": 0.9,
    }
]


@pytest.mark.parametrize("model", ("openai/gpt-6-luna", "perplexity/pplx-decider-v1-27b"), ids=("openai", "translated"))
def test_only_a_deployment_that_cannot_take_an_openai_format_body_as_sent_refuses_it(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"model": model, "api_key": "k"})
    openai_upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(
        json={
            "model": "gpt-6-luna",
            "answers": _UNTRANSLATABLE_OPENAI_FORMAT_ANSWERS,
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": 1, "total_tokens": _INPUT_TOKENS + 1},
        }
    )
    perplexity_upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/decisions", json=_UNTRANSLATABLE_OPENAI_FORMAT_REQUEST)

    if model.startswith("perplexity/"):
        assert response.status_code == 400, response.text
        assert not perplexity_upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(openai_upstream.calls[0].request.content) == {
        **_UNTRANSLATABLE_OPENAI_FORMAT_REQUEST,
        "model": "gpt-6-luna",
    }
    assert response.json()["answers"] == _UNTRANSLATABLE_OPENAI_FORMAT_ANSWERS


@pytest.mark.parametrize("model", ("decider", "not-configured"), ids=("configured_model", "unconfigured_model"))
@pytest.mark.parametrize(
    "item",
    (
        {"type": "litellm_qa_item", "content": "review"},
        {"role": "user", "content": "review", "litellm_qa_item_field": "x"},
        {"role": "assistant", "content": "review", "litellm_qa_item_field": "x"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "review", "litellm_qa_item_field": "x"}]},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "no", "litellm_qa_item_field": "x"}]},
        {"type": "function_call", "call_id": "c", "name": "n", "arguments": "{}", "litellm_qa_item_field": "x"},
        {"type": "function_call_output", "call_id": "c", "output": "done", "litellm_qa_item_field": "x"},
        {"type": "custom_tool_call", "call_id": "c", "name": "n", "input": "go", "litellm_qa_item_field": "x"},
        {"type": "custom_tool_call_output", "call_id": "c", "output": "done", "litellm_qa_item_field": "x"},
    ),
    ids=(
        "item_type",
        "item_field",
        "assistant_field",
        "output_text_field",
        "refusal_field",
        "function_call_field",
        "function_call_output_field",
        "custom_tool_call_field",
        "custom_tool_call_output_field",
    ),
)
def test_an_input_item_outside_the_schema_is_a_client_error_before_routing(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    item: Mapping[str, object],
    model: str,
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k"})
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/decisions", json={"model": model, "input": [item], "questions": [_PREDICATE]})

    assert response.status_code == 400, response.text
    assert "Invalid Decisions request" in response.json()["error"]["message"]
    assert not upstream.called


_CLEF_OMNI_MEDIA: Final[Mapping[str, object]] = {
    "audio": ["data:audio/wav;base64,YQ==", {"content_type": "audio/webm;codecs=opus", "base64": "Yg=="}],
    "videos": ["data:video/mp4;base64,Yw=="],
}
_CLEF_OMNI_RESPONSE: Final[Mapping[str, object]] = {
    "success": True,
    "result": {
        "model": "clef-omni",
        "answers": {"heard": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 100, "output_tokens": 0},
    },
}
_CLEF_OMNI_UPSTREAM: Final = "https://cf.example/ai/run/@cf/cloudflare/clef-omni"


def _route_to_clef_omni(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "clef-omni",
                    "litellm_params": {
                        "model": "cloudflare/clef-omni",
                        "api_base": "https://cf.example",
                        "api_key": "cf-key",
                    },
                },
                {
                    "model_name": "decider",
                    "litellm_params": {"model": "perplexity/pplx-decider-v1-27b", "api_key": "k"},
                },
            ]
        ),
    )


def _clef_omni_request(endpoint: str) -> Mapping[str, object]:
    if endpoint.endswith("systemone"):
        return {
            "model": "clef-omni",
            "state": "Evaluate the clips",
            "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
            **_CLEF_OMNI_MEDIA,
        }
    return {
        "model": "clef-omni",
        "input": "Evaluate the clips",
        "questions": [{"type": "predicate", "name": "heard", "instructions": "Is there speech?"}],
        **_CLEF_OMNI_MEDIA,
    }


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone", "/v1/decisions", "/decisions"))
def test_proxy_forwards_clef_omni_media_on_every_decisions_route(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    _route_to_clef_omni(monkeypatch)
    upstream: Final = respx_mock.post(_CLEF_OMNI_UPSTREAM).respond(json=_CLEF_OMNI_RESPONSE)

    response: Final = client.post(endpoint, json=_clef_omni_request(endpoint))

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == (
        {"heard": {"type": "noul", "noul": 0.9}}
        if endpoint.endswith("systemone")
        else [{"type": "predicate", "name": "heard", "probability": 0.9}]
    )
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef-omni",
        "state": "Evaluate the clips",
        "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
        **_CLEF_OMNI_MEDIA,
    }


@pytest.mark.parametrize(
    ("endpoint", "request_body"),
    (
        ("/v1/systemone", {**_REQUEST, **_CLEF_OMNI_MEDIA}),
        ("/v1/decisions", {**_clef_omni_request("/v1/decisions"), "audio": [{"content_type": "audio/wav"}]}),
        ("/systemone", {**_clef_omni_request("/systemone"), "audio": ["data:image/png;base64,AA=="]}),
        ("/decisions", {**_clef_omni_request("/decisions"), "videos": ["data:video/mp4;base64,Yw=="] * 3}),
    ),
    ids=("model_without_media_support", "clip_missing_base64", "audio_slot_holding_an_image", "too_many_videos"),
)
def test_proxy_refuses_decisions_media_it_cannot_send(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    request_body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_to_clef_omni(monkeypatch)
    clef_upstream: Final = respx_mock.post(_CLEF_OMNI_UPSTREAM).respond(json=_CLEF_OMNI_RESPONSE)
    perplexity_upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 400, response.text
    assert not clef_upstream.called
    assert not perplexity_upstream.called


@pytest.mark.parametrize("safety_identifier", (7, ["end-user-1"]), ids=("numeric", "list"))
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_a_non_string_safety_identifier_is_forwarded_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    safety_identifier: object,
    deployment_drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "decider",
                    "litellm_params": {
                        "model": "openai/gpt-6-luna",
                        "api_key": "k",
                        "drop_params": deployment_drops_params,
                    },
                }
            ]
        ),
    )
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(
        json={
            "model": "gpt-6-luna",
            "answers": _OPENAI_FORMAT_ANSWERS[:1],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": _OUTPUT_TOKENS,
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            },
        }
    )
    request_body: Final = {
        "model": "decider",
        "input": "The package arrived with a broken screen.",
        "questions": _OPENAI_FORMAT_REQUEST["questions"][:1],
        "safety_identifier": safety_identifier,
    }

    response: Final = client.post("/v1/decisions", json=request_body)

    if not deployment_drops_params:
        assert response.status_code == 200, response.text
        assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "The package arrived with a broken screen.",
        "questions": _OPENAI_FORMAT_REQUEST["questions"][:1],
    }


_IMAGE_TEXT: Final = "Is the screen cracked?"
_PNG_DATA_URL: Final = "data:image/png;base64,AA=="
_IMAGE_ENDPOINTS: Final = ("/v1/decisions", "/v1/systemone")
_IMAGE_REQUEST_BODIES: Final[tuple[Mapping[str, object], ...]] = (
    {
        "model": "decider",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": _IMAGE_TEXT},
                    {"type": "input_image", "image_url": _PNG_DATA_URL},
                ],
            }
        ],
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    },
    {
        "model": "decider",
        "state": _IMAGE_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL],
    },
)
_IMAGE_REQUESTS: Final = tuple(zip(_IMAGE_ENDPOINTS, _IMAGE_REQUEST_BODIES, strict=True))
_IMAGE_REQUEST_IDS: Final = ("openai_format", "systemone_format")


def _route_decider_to(monkeypatch: pytest.MonkeyPatch, litellm_params: Mapping[str, object]) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "decider", "litellm_params": dict(litellm_params)}]),
    )


def test_a_request_body_use_litellm_proxy_flag_is_ignored(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://litellm-proxy.example")
    _route_decider_to(monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "deployment-key"})
    answer: Final = {
        "model": "gpt-6-luna",
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
        "usage": {
            "input_tokens": _INPUT_TOKENS,
            "output_tokens": _OUTPUT_TOKENS,
            "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }
    deployment: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=answer)
    litellm_proxy: Final = respx_mock.post("https://litellm-proxy.example/v1/decisions").respond(json=answer)

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "decider",
            "input": "The package arrived broken.",
            "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
            "use_litellm_proxy": True,
        },
    )

    assert response.status_code == 200, response.text
    assert not litellm_proxy.called
    assert deployment.calls[0].request.headers["authorization"] == "Bearer deployment-key"


_PROXY_FLAG_TARGET: Final[Mapping[str, object]] = {"model": "backup", "use_litellm_proxy": True}


@pytest.mark.parametrize(
    "fallback_settings",
    (
        pytest.param({"fallbacks": [_PROXY_FLAG_TARGET], "mock_testing_fallbacks": True}, id="fallbacks"),
        pytest.param(
            {"context_window_fallbacks": [{"decider": [_PROXY_FLAG_TARGET]}], "mock_testing_context_fallbacks": True},
            id="context_window_fallbacks",
        ),
        pytest.param(
            {
                "router_settings_override": {"content_policy_fallbacks": [{"decider": [_PROXY_FLAG_TARGET]}]},
                "mock_testing_content_policy_fallbacks": True,
            },
            id="router_settings_override",
        ),
    ),
)
@pytest.mark.parametrize(
    ("endpoint", "backup_model", "backup_url", "request_body", "answer"),
    (
        pytest.param(
            "/v1/decisions",
            "openai/gpt-6-luna",
            "https://api.openai.com/v1/decisions",
            {
                "input": "The package arrived broken.",
                "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
            },
            {
                "model": "gpt-6-luna",
                "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
                "usage": {
                    "input_tokens": _INPUT_TOKENS,
                    "output_tokens": _OUTPUT_TOKENS,
                    "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
                },
            },
            id="decisions",
        ),
        pytest.param(
            "/v1/systemone",
            "typesafe/jev-latest",
            "https://api.typesafe.ai/v1/systemone",
            {key: value for key, value in _REQUEST.items() if key != "model"},
            _RESPONSE,
            id="systemone",
        ),
    ),
)
def test_a_fallback_target_use_litellm_proxy_flag_is_ignored(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    fallback_settings: Mapping[str, object],
    endpoint: str,
    backup_model: str,
    backup_url: str,
    request_body: Mapping[str, object],
    answer: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://litellm-proxy.example")
    monkeypatch.setitem(
        litellm.proxy.proxy_server.general_settings, "dangerously_allow_mock_testing_request_params", True
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": "decider", "litellm_params": {"model": backup_model, "api_key": "primary-key"}},
                {"model_name": "backup", "litellm_params": {"model": backup_model, "api_key": "backup-key"}},
            ]
        ),
    )
    backup: Final = respx_mock.post(backup_url).respond(json=answer)
    litellm_proxy: Final = respx_mock.route(host="litellm-proxy.example").respond(json=answer)

    response: Final = client.post(endpoint, json={"model": "decider", **request_body, **fallback_settings})

    assert response.status_code == 200, response.text
    assert not litellm_proxy.called
    assert backup.call_count == 1


@pytest.mark.parametrize(("endpoint", "request_body"), _IMAGE_REQUESTS, ids=_IMAGE_REQUEST_IDS)
def test_images_reach_a_cloudflare_clef_deployment_as_its_images_field(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    request_body: Mapping[str, object],
) -> None:
    _route_decider_to(
        monkeypatch,
        {
            "model": "cloudflare/clef",
            "api_key": "cloudflare-key",
            "api_base": "https://api.cloudflare.com/client/v4/accounts/acct/ai/run",
        },
    )
    upstream: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
    ).respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef",
        "state": _IMAGE_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        "images": [_PNG_DATA_URL],
    }


@pytest.mark.parametrize(
    ("endpoint", "request_body", "param"),
    tuple(zip(_IMAGE_ENDPOINTS, _IMAGE_REQUEST_BODIES, ("input_image", "images"), strict=True)),
    ids=_IMAGE_REQUEST_IDS,
)
def test_images_to_a_text_only_deployment_are_refused_without_drop_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    request_body: Mapping[str, object],
    param: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 400, response.text
    assert f"['{param}']" in response.json()["error"]["message"]
    assert not upstream.called


@pytest.mark.parametrize(("endpoint", "request_body"), _IMAGE_REQUESTS, ids=_IMAGE_REQUEST_IDS)
def test_images_to_a_text_only_deployment_are_dropped_when_it_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    request_body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(
        monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key", "drop_params": True}
    )
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _IMAGE_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_CACHE_POLICY: Final = "A defect is damage that makes the item unusable."
_CACHED_POLICY_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "role": "developer",
    "content": [
        {"type": "input_text", "text": _CACHE_POLICY, "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}
    ],
}
_CACHED_POLICY_USER_MESSAGE: Final[Mapping[str, object]] = {**_CACHED_POLICY_MESSAGE, "role": "user"}
_IMAGE_TEXT_MESSAGE: Final[Mapping[str, object]] = {"type": "message", "role": "user", "content": _IMAGE_TEXT}
_PREDICATE: Final[Mapping[str, object]] = {
    "type": "predicate",
    "name": "is_defect",
    "instructions": "Is this a defect?",
}


def test_prompt_cache_controls_reach_an_openai_deployment_unchanged(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k"})
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(
        json={
            "model": "gpt-6-luna",
            "answers": [{**_OPENAI_FORMAT_ANSWERS[0], "name": _PREDICATE["name"]}],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": _OUTPUT_TOKENS,
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            },
        }
    )

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "decider",
            "input": [_CACHED_POLICY_MESSAGE, _IMAGE_TEXT_MESSAGE],
            "questions": [_PREDICATE],
            "prompt_cache_key": "defect-review",
            "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
        },
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": [_CACHED_POLICY_MESSAGE, _IMAGE_TEXT_MESSAGE],
        "questions": [_PREDICATE],
        "prompt_cache_key": "defect-review",
        "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
    }


def test_prompt_cache_fields_are_refused_by_a_deployment_without_prompt_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key"})
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "decider",
            "input": [_CACHED_POLICY_USER_MESSAGE, _IMAGE_TEXT_MESSAGE],
            "questions": [_PREDICATE],
            "prompt_cache_key": "defect-review",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        },
    )

    assert response.status_code == 400, response.text
    assert "['prompt_cache_key', 'prompt_cache_options']" in response.json()["error"]["message"]
    assert not upstream.called


@pytest.mark.parametrize("ttl", ("30m", "1h"), ids=("known_ttl", "unknown_ttl"))
def test_prompt_cache_controls_are_dropped_by_a_deployment_without_prompt_cache_that_drops_params(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, ttl: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(
        monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key", "drop_params": True}
    )
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "decider",
            "input": [_CACHED_POLICY_USER_MESSAGE, _IMAGE_TEXT_MESSAGE],
            "questions": [_PREDICATE],
            "prompt_cache_key": "defect-review",
            "prompt_cache_options": {"mode": "explicit", "ttl": ttl},
        },
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": f"{_CACHE_POLICY}\n\n{_IMAGE_TEXT}",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def test_developer_messages_are_refused_by_a_deployment_without_them(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key"})
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/decisions",
        json={"model": "decider", "input": [_CACHED_POLICY_MESSAGE, _IMAGE_TEXT_MESSAGE], "questions": [_PREDICATE]},
    )

    assert response.status_code == 400, response.text
    assert "developer and system messages" in response.json()["error"]["message"]
    assert not upstream.called


_MALFORMED_BREAKPOINT_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "role": "user",
    "content": [
        {
            "type": "input_text",
            "text": _CACHE_POLICY,
            "prompt_cache_breakpoint": {"mode": "always"},
        }
    ],
}


def test_malformed_prompt_cache_breakpoints_are_ignored_by_a_deployment_without_prompt_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key"})
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "decider",
            "input": [_MALFORMED_BREAKPOINT_MESSAGE, _IMAGE_TEXT_MESSAGE],
            "questions": [_PREDICATE],
        },
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": f"{_CACHE_POLICY}\n\n{_IMAGE_TEXT}",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


def _policy_message_marked(prompt_cache_breakpoint: object) -> Mapping[str, object]:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": _CACHE_POLICY, "prompt_cache_breakpoint": prompt_cache_breakpoint}],
    }


def _tool_output_marked(**marker: object) -> Mapping[str, object]:
    return {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [{"type": "input_text", "text": _CACHE_POLICY, **marker}],
    }


_UNMARKED_POLICY_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": _CACHE_POLICY}],
}
_PROMPT_CACHE_FIELDS: Final[Mapping[str, object]] = {
    "prompt_cache_key": "defect-review",
    "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
}
_MALFORMED_BREAKPOINT_REQUESTS: Final[tuple[tuple[Mapping[str, object], Mapping[str, object]], ...]] = (
    (
        {"input": [_MALFORMED_BREAKPOINT_MESSAGE, _IMAGE_TEXT_MESSAGE], **_PROMPT_CACHE_FIELDS},
        {"input": [_UNMARKED_POLICY_MESSAGE, _IMAGE_TEXT_MESSAGE], **_PROMPT_CACHE_FIELDS},
    ),
    (
        {"input": [_policy_message_marked({"mode": "explicit", "ttl": 30}), _IMAGE_TEXT_MESSAGE]},
        {"input": [_policy_message_marked({"mode": "explicit"}), _IMAGE_TEXT_MESSAGE]},
    ),
    (
        {"input": [_tool_output_marked(prompt_cache_breakpoint={"mode": "sometimes"}), _IMAGE_TEXT_MESSAGE]},
        {"input": [_tool_output_marked(), _IMAGE_TEXT_MESSAGE]},
    ),
)
_MALFORMED_PROMPT_CACHE_REQUESTS: Final[tuple[tuple[Mapping[str, object], Mapping[str, object]], ...]] = (
    (
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_key": 7},
        {"input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": _PROMPT_CACHE_FIELDS["prompt_cache_options"]},
    ),
    (
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": "explicit"},
        {"input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_key": _PROMPT_CACHE_FIELDS["prompt_cache_key"]},
    ),
    (
        {
            **_PROMPT_CACHE_FIELDS,
            "input": [_IMAGE_TEXT_MESSAGE],
            "prompt_cache_options": {"mode": "explicit", "ttl": 30},
        },
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": {"mode": "explicit"}},
    ),
)
_MALFORMED_BREAKPOINT_IDS: Final = ("breakpoint_mode", "breakpoint_ttl", "tool_output_breakpoint_mode")
_MALFORMED_PROMPT_CACHE_IDS: Final = (
    "non_string_key",
    "string_options",
    "options_ttl",
)
_UNACCEPTED_PROMPT_CACHE_REQUESTS: Final[tuple[tuple[Mapping[str, object], Mapping[str, object]], ...]] = (
    (
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_key": "k" * 65},
        {"input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": _PROMPT_CACHE_FIELDS["prompt_cache_options"]},
    ),
    (
        {
            **_PROMPT_CACHE_FIELDS,
            "input": [_IMAGE_TEXT_MESSAGE],
            "prompt_cache_options": {"mode": "explicit", "ttl": "7d"},
        },
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": {"mode": "explicit"}},
    ),
    (
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": {"mode": "always"}},
        {"input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_key": _PROMPT_CACHE_FIELDS["prompt_cache_key"]},
    ),
    (
        {
            **_PROMPT_CACHE_FIELDS,
            "input": [_IMAGE_TEXT_MESSAGE],
            "prompt_cache_options": {"mode": "always", "ttl": "12h"},
        },
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE], "prompt_cache_options": {"ttl": "12h"}},
    ),
    (
        {
            **_PROMPT_CACHE_FIELDS,
            "input": [_IMAGE_TEXT_MESSAGE],
            "prompt_cache_options": {"mode": "explicit", "ttl": "12h", "retention": "long"},
        },
        {**_PROMPT_CACHE_FIELDS, "input": [_IMAGE_TEXT_MESSAGE]},
    ),
    (
        {"input": [_policy_message_marked({"mode": "explicit", "ttl": "7d"}), _IMAGE_TEXT_MESSAGE]},
        {"input": [_policy_message_marked({"mode": "explicit"}), _IMAGE_TEXT_MESSAGE]},
    ),
    (
        {"input": [_policy_message_marked({"mode": "explicit", "ttl": "12h", "scope": "org"}), _IMAGE_TEXT_MESSAGE]},
        {"input": [_policy_message_marked({"mode": "explicit", "ttl": "12h"}), _IMAGE_TEXT_MESSAGE]},
    ),
)
_UNACCEPTED_PROMPT_CACHE_IDS: Final = (
    "key_over_64_characters",
    "options_ttl_7d",
    "options_mode",
    "options_mode_with_ttl",
    "options_unknown_key",
    "breakpoint_ttl_7d",
    "breakpoint_unknown_key",
)
_OPENAI_DECISION_RESPONSE: Final[Mapping[str, object]] = {
    "model": "gpt-6-luna",
    "answers": [{**_OPENAI_FORMAT_ANSWERS[0], "name": _PREDICATE["name"]}],
    "usage": {
        "input_tokens": _INPUT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
    },
}


@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    ("request_fields", "drop_params_wire_fields"), _MALFORMED_BREAKPOINT_REQUESTS, ids=_MALFORMED_BREAKPOINT_IDS
)
def test_malformed_breakpoints_are_refused_unless_the_openai_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_drops_params: bool,
    request_fields: Mapping[str, object],
    drop_params_wire_fields: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(
        monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k", "drop_params": deployment_drops_params}
    )
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)

    response: Final = client.post(
        "/v1/decisions", json={"model": "decider", "questions": [_PREDICATE], **request_fields}
    )

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert "prompt_cache_breakpoint" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "questions": [_PREDICATE],
        **drop_params_wire_fields,
    }


@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    ("request_fields", "drop_params_wire_fields"), _MALFORMED_PROMPT_CACHE_REQUESTS, ids=_MALFORMED_PROMPT_CACHE_IDS
)
def test_malformed_prompt_cache_values_reach_openai_as_written_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_drops_params: bool,
    request_fields: Mapping[str, object],
    drop_params_wire_fields: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(
        monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k", "drop_params": deployment_drops_params}
    )
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)

    response: Final = client.post(
        "/v1/decisions", json={"model": "decider", "questions": [_PREDICATE], **request_fields}
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "questions": [_PREDICATE],
        **(drop_params_wire_fields if deployment_drops_params else request_fields),
    }


@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize(
    ("request_fields", "drop_params_wire_fields"), _UNACCEPTED_PROMPT_CACHE_REQUESTS, ids=_UNACCEPTED_PROMPT_CACHE_IDS
)
def test_prompt_cache_values_openai_rejects_reach_it_as_written_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_drops_params: bool,
    request_fields: Mapping[str, object],
    drop_params_wire_fields: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(
        monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k", "drop_params": deployment_drops_params}
    )
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)

    response: Final = client.post(
        "/v1/decisions", json={"model": "decider", "questions": [_PREDICATE], **request_fields}
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "questions": [_PREDICATE],
        **(drop_params_wire_fields if deployment_drops_params else request_fields),
    }


@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_malformed_images_are_refused_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(
        monkeypatch,
        {
            "model": "cloudflare/clef",
            "api_key": "cloudflare-key",
            "api_base": "https://api.cloudflare.com/client/v4/accounts/acct/ai/run",
            "drop_params": deployment_drops_params,
        },
    )
    upstream: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
    ).respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone", json={**_IMAGE_REQUEST_BODIES[1], "images": [{"url": _PNG_DATA_URL}]}
    )

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert "images" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef",
        "state": _IMAGE_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_malformed_assets_for_a_deployment_without_asset_support_are_dropped_only_when_it_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(
        monkeypatch,
        {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key", "drop_params": deployment_drops_params},
    )
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        json={**_IMAGE_REQUEST_BODIES[1], "assets": {"photo-1": {"type": "image", "part": "file1"}}},
    )

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert "assets" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _IMAGE_TEXT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_clips_for_a_model_without_media_support_are_refused_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    deployment_drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "clef-flash",
                    "litellm_params": {
                        "model": "cloudflare/clef-flash",
                        "api_base": "https://cf.example",
                        "api_key": "cf-key",
                        "drop_params": deployment_drops_params,
                    },
                }
            ]
        ),
    )
    upstream: Final = respx_mock.post("https://cf.example/ai/run/@cf/cloudflare/clef-flash").respond(
        json=_CLEF_OMNI_RESPONSE
    )

    response: Final = client.post(endpoint, json={**_clef_omni_request(endpoint), "model": "clef-flash"})

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert "['audio', 'videos']" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef-flash",
        "state": "Evaluate the clips",
        "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
    }


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone", "/v1/decisions", "/decisions"))
def test_null_media_on_every_decisions_route_means_no_clips(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    _route_to_clef_omni(monkeypatch)
    upstream: Final = respx_mock.post(_CLEF_OMNI_UPSTREAM).respond(json=_CLEF_OMNI_RESPONSE)

    response: Final = client.post(endpoint, json={**_clef_omni_request(endpoint), "audio": None, "videos": None})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef-omni",
        "state": "Evaluate the clips",
        "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
    }


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_a_malformed_clip_for_a_model_without_media_support_is_dropped_only_when_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    deployment_drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "clef-flash",
                    "litellm_params": {
                        "model": "cloudflare/clef-flash",
                        "api_base": "https://cf.example",
                        "api_key": "cf-key",
                        "drop_params": deployment_drops_params,
                    },
                }
            ]
        ),
    )
    upstream: Final = respx_mock.post("https://cf.example/ai/run/@cf/cloudflare/clef-flash").respond(
        json=_CLEF_OMNI_RESPONSE
    )
    malformed: Final = {"audio": ["https://example.com/clip.wav"], "videos": [{"content_type": "video/mp4"}]}

    response: Final = client.post(endpoint, json={**_clef_omni_request(endpoint), "model": "clef-flash", **malformed})

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert "Invalid Decisions request" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "clef-flash",
        "state": "Evaluate the clips",
        "questions": {"heard": {"type": "noul", "instructions": "Is there speech?"}},
    }


def _decisions_feature() -> LazyFeature:
    return next(feature for feature in LAZY_FEATURES if feature.name == "decisions")


def _serving_endpoint(bare: FastAPI, path: str) -> object:
    scope: Final = {"type": "http", "method": "POST", "path": path, "root_path": "", "query_string": b"", "headers": ()}
    return next(
        route.endpoint for route in bare.routes if isinstance(route, APIRoute) and route.matches(scope)[0] is Match.FULL
    )


def test_a_config_pass_through_at_v1_decisions_keeps_its_route_and_the_native_api_serves_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)

    async def pass_through() -> dict[str, str]:
        return {"served_by": "pass-through"}

    bare: Final = FastAPI()
    attach_lazy_features(bare, (_decisions_feature(),))
    SafeRouteAdder.add_api_route_if_not_exists(bare, "/v1/decisions", pass_through, ["POST"])
    with TestClient(bare) as client:
        assert client.post("/v1/decisions", json={"model": "gpt-6-luna"}).json() == {"served_by": "pass-through"}
    assert _serving_endpoint(bare, "/v1/decisions") is pass_through
    assert _serving_endpoint(bare, "/decisions") is decisions
    assert _serving_endpoint(bare, "/v1/systemone") is systemone
    assert _serving_endpoint(bare, "/systemone") is systemone


def test_with_lazy_routes_disabled_a_config_pass_through_at_v1_decisions_still_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", "true")

    async def pass_through() -> dict[str, str]:
        return {"served_by": "pass-through"}

    @asynccontextmanager
    async def loads_the_config(app_: FastAPI) -> AsyncGenerator[None]:
        assert SafeRouteAdder.add_api_route_if_not_exists(app_, "/v1/decisions", pass_through, ["POST"]), (
            "the native route registered at startup must not block the config pass-through"
        )
        yield

    bare: Final = FastAPI(lifespan=loads_the_config)
    attach_lazy_features(bare, (_decisions_feature(),))
    with TestClient(bare) as client:
        assert client.post("/v1/decisions", json={"model": "gpt-6-luna"}).json() == {"served_by": "pass-through"}
    assert _serving_endpoint(bare, "/v1/decisions") is pass_through
    assert _serving_endpoint(bare, "/decisions") is decisions


def test_the_first_request_at_v1beta_decisions_loads_the_google_decisions_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    bare: Final = FastAPI()
    attach_lazy_features(bare, (_decisions_feature(),))

    with TestClient(bare, raise_server_exceptions=False) as client:
        assert client.post("/v1beta/decisions", json={}).status_code != 404

    assert _serving_endpoint(bare, "/v1beta/decisions") is google_decisions


@pytest.fixture(scope="module")
def decisions_openapi() -> dict[str, object]:
    app = FastAPI()
    app.include_router(router)
    return app.openapi()


@pytest.mark.parametrize(
    ("path", "body_adapter", "response_schema", "required"),
    (
        ("/v1/systemone", TypeAdapter(DecisionsRequestBody), "DecisionsResponse", {"model", "state", "questions"}),
        ("/systemone", TypeAdapter(DecisionsRequestBody), "DecisionsResponse", {"model", "state", "questions"}),
        (
            "/v1/decisions",
            TypeAdapter(OpenAIDecisionRequestBody),
            "OpenAIDecisionResponse",
            {"model", "input", "questions"},
        ),
        (
            "/decisions",
            TypeAdapter(OpenAIDecisionRequestBody),
            "OpenAIDecisionResponse",
            {"model", "input", "questions"},
        ),
        (
            "/v1beta/decisions",
            TypeAdapter(GoogleDecisionsRequestBody),
            "GoogleDecisionsResponse",
            {"model", "input", "questions"},
        ),
    ),
)
def test_swagger_documents_the_request_format_and_response_of_each_decisions_route(
    decisions_openapi: dict[str, object],
    path: str,
    body_adapter: TypeAdapter[DecisionsRequestBody]
    | TypeAdapter[OpenAIDecisionRequestBody]
    | TypeAdapter[GoogleDecisionsRequestBody],
    response_schema: str,
    required: set[str],
) -> None:
    operation = decisions_openapi["paths"][path]["post"]
    media = operation["requestBody"]["content"]["application/json"]

    assert "Decisions" in operation["summary"] or "System One" in operation["summary"]
    assert "docs.litellm.ai/docs/decisions" in operation["description"]
    assert required <= set(media["schema"]["required"])
    assert required <= set(media["schema"]["properties"])
    assert "$ref" not in json.dumps(media["schema"])
    assert media["schema"]["properties"]["model"]["description"]

    example = {key: value for key, value in media["example"].items() if key != "model"}
    assert len(body_adapter.validate_python(example).questions) == 3

    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert response_ref == f"#/components/schemas/{response_schema}"
    assert "answers" in decisions_openapi["components"]["schemas"][response_schema]["properties"]


@pytest.mark.parametrize(
    "answer",
    (
        {"type": "noul", "noul": 0.04},
        {"type": "choice", "choice": "refund", "confidence": 0.71, "probabilities": {"refuse": 0.29, "refund": 0.71}},
        {"type": "choice", "multiple": True, "choices": ["refund"], "probabilities": {"refuse": 0.1, "refund": 0.8}},
        {
            "type": "score",
            "score": 1,
            "confidence": 0.58,
            "legend": {"0": "Not urgent", "1": "Urgent"},
            "probabilities": {"0": 0.42, "1": 0.58},
        },
        {"type": "box", "box": None, "found": 0.03},
    ),
    ids=("noul", "single_choice", "multi_choice", "score", "box_not_found"),
)
def test_swagger_maps_each_system_one_answer_type_to_a_schema_that_accepts_the_answer(
    decisions_openapi: dict[str, object], answer: Mapping[str, object]
) -> None:
    answers: Final = decisions_openapi["components"]["schemas"]["DecisionsResponse"]["properties"]["answers"]
    mapped: Final = answers["additionalProperties"]["discriminator"]["mapping"][answer["type"]]

    validator: Final = jsonschema.Draft202012Validator({"$ref": mapped, "components": decisions_openapi["components"]})
    assert [error.message for error in validator.iter_errors(answer)] == []


@pytest.mark.parametrize("path", ("/v1/systemone", "/systemone"))
def test_swagger_documents_the_multipart_form_only_on_the_system_one_routes(
    decisions_openapi: dict[str, object], path: str
) -> None:
    content: Final = decisions_openapi["paths"][path]["post"]["requestBody"]["content"]
    form: Final = content["multipart/form-data"]
    request_part: Final = form["schema"]["properties"]["request"]

    assert form["schema"]["required"] == ["request"]
    jsonschema.validate(_IMAGE_REQUEST, request_part)
    jsonschema.validate(_inline_image_request(_IMAGE_REQUEST), request_part)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**_IMAGE_REQUEST, "assets": {"photo-1": {"type": "image"}}}, request_part)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_IMAGE_REQUEST, content["application/json"]["schema"])
    assert form["encoding"]["request"]["contentType"] == "application/json"
    assert form["schema"]["additionalProperties"] == {"type": "string", "format": "binary"}
    assert "multipart/form-data" not in decisions_openapi["paths"]["/v1/decisions"]["post"]["requestBody"]["content"]


def test_the_two_decisions_routes_document_different_request_formats(decisions_openapi: dict[str, object]) -> None:
    def properties(path: str) -> set[str]:
        operation = decisions_openapi["paths"][path]["post"]
        return set(operation["requestBody"]["content"]["application/json"]["schema"]["properties"])

    assert "state" in properties("/v1/systemone") and "state" not in properties("/v1/decisions")
    assert "input" in properties("/v1/decisions") and "input" not in properties("/v1/systemone")


_CLAIRIC_UPSTREAM: Final = "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clairic"
_CLAIRIC_INPUT_TOKENS: Final = 416
_CLAIRIC_RESULT: Final[Mapping[str, object]] = {
    "model": "clairic",
    "answers": {
        "vendor": {"type": "text", "p_null": 0.0177, "span": [19, 29], "confidence": 0.9998, "value": "Acme Tools"},
        "days_to_pay": {"type": "estimate", "value": 31, "mean": 30.76, "median": 30, "p10": 29, "p90": 34},
    },
    "truncated": False,
    "usage": {"input_tokens": _CLAIRIC_INPUT_TOKENS, "output_tokens": 0, "schema_tokens": 312, "passes": 2},
}
_EXTRACTION_REQUEST: Final[Mapping[str, object]] = {
    "model": "invoice-reader",
    "state": "Invoice #4471 from Acme Tools. Payment due in 30 days.",
    "fields": {
        "vendor": {"type": "text", "instructions": "Who sent the invoice?"},
        "days_to_pay": {"type": "estimate", "min": 0, "max": 90},
    },
    "images": ["data:image/png;base64,AA=="],
}


def _route_invoice_reader_to_clairic(
    monkeypatch: pytest.MonkeyPatch, drop_params: bool = False, additional_drop_params: tuple[str, ...] = ()
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "invoice-reader",
                    "litellm_params": {
                        "model": "cloudflare/clairic",
                        "api_key": "cloudflare-key",
                        "api_base": "https://api.cloudflare.com/client/v4/accounts/acct/ai/run",
                        "drop_params": drop_params,
                        **({"additional_drop_params": list(additional_drop_params)} if additional_drop_params else {}),
                    },
                }
            ]
        ),
    )


@pytest.mark.parametrize("endpoint", ("/v1/extraction", "/extraction"))
def test_proxy_extraction_forwards_the_body_to_clairic_and_returns_its_answers_and_cost(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(
        json={"result": _CLAIRIC_RESULT, "success": True, "errors": [], "messages": []}
    )

    response: Final = client.post(endpoint, json=_EXTRACTION_REQUEST)

    assert response.status_code == 200, response.text
    assert response.json() == {**_CLAIRIC_RESULT, "model": "invoice-reader"}
    expected_cost: Final = _CLAIRIC_INPUT_TOKENS * float(
        litellm.model_cost["cloudflare/clairic"]["input_cost_per_token"]
    )
    assert expected_cost > 0
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)
    assert json.loads(upstream.calls[0].request.content) == {**_EXTRACTION_REQUEST, "model": "clairic"}
    assert upstream.calls[0].request.headers["authorization"] == "Bearer cloudflare-key"


@pytest.mark.parametrize(
    "request_body",
    (
        {"model": "invoice-reader", "state": "Invoice #4471"},
        {"model": "invoice-reader", "state": "Invoice #4471", "fields": {"total": {"type": "money"}}},
        {**_EXTRACTION_REQUEST, "images": ["https://example.com/invoice.png"]},
    ),
    ids=("missing_fields", "unknown_field_type", "remote_image"),
)
def test_proxy_extraction_refuses_a_malformed_body_before_calling_clairic(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    request_body: Mapping[str, object],
) -> None:
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json=_CLAIRIC_RESULT)

    response: Final = client.post("/v1/extraction", json=request_body)

    assert response.status_code == 400, response.text
    assert "Invalid Extraction request" in response.text
    assert not upstream.called


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("language", "en"),
        ("priority", 1),
        ("extra_body", {"language": "en"}),
        ("temperature", 0.5),
        ("user", "end-user-1"),
    ),
)
def test_proxy_extraction_refuses_a_key_clairic_does_not_take_before_calling_clairic(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, key: str, value: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post("/v1/extraction", json={**_EXTRACTION_REQUEST, key: value})

    assert response.status_code == 400, response.text
    assert f"does not support parameters: ['{key}']" in response.text
    assert not upstream.called


@pytest.mark.parametrize(
    ("drop_params", "additional_drop_params"),
    ((True, ()), (False, ("language", "temperature", "user"))),
    ids=("drop_params", "additional_drop_params"),
)
def test_proxy_extraction_sends_only_the_clairic_request_when_the_deployment_drops_other_keys(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    drop_params: bool,
    additional_drop_params: tuple[str, ...],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_invoice_reader_to_clairic(monkeypatch, drop_params, additional_drop_params)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post(
        "/v1/extraction", json={**_EXTRACTION_REQUEST, "language": "en", "temperature": 0.2, "user": "end-user-1"}
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_EXTRACTION_REQUEST, "model": "clairic"}


def test_proxy_extraction_leaves_out_the_cli_generation_defaults(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_max_tokens", 256)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_temperature", 0.2)
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post("/v1/extraction", json=_EXTRACTION_REQUEST)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_EXTRACTION_REQUEST, "model": "clairic"}


class _PreCallRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> dict:
        self.calls += 1
        return data


def test_proxy_extraction_refuses_a_remote_image_before_any_pre_call_hook_runs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    recorder: Final = _PreCallRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post(
        "/v1/extraction", json={**_EXTRACTION_REQUEST, "images": ["https://example.com/invoice.png"]}
    )

    assert response.status_code == 400, response.text
    assert recorder.calls == 0
    assert not upstream.called


def test_proxy_extraction_refuses_stream_before_calling_clairic_unless_the_deployment_drops_params(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post("/v1/extraction", json={**_EXTRACTION_REQUEST, "stream": True})

    assert response.status_code == 400, response.text
    assert "does not support parameters: ['stream']" in response.text
    assert not upstream.called


def test_proxy_extraction_answers_a_dropped_stream_with_one_json_body(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _route_invoice_reader_to_clairic(monkeypatch, drop_params=True)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(json={"result": _CLAIRIC_RESULT, "success": True})

    response: Final = client.post("/v1/extraction", json={**_EXTRACTION_REQUEST, "stream": True})

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {**_CLAIRIC_RESULT, "model": "invoice-reader"}
    assert json.loads(upstream.calls[0].request.content) == {**_EXTRACTION_REQUEST, "model": "clairic"}


class _RequestEmailMasker(CustomGuardrail):
    def __init__(self, email: str) -> None:
        super().__init__(guardrail_name="mask-email", event_hook=GuardrailEventHooks.pre_call, default_on=True)
        self.email = email

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(
            texts=[text.replace(self.email, "[EMAIL]") for text in inputs.get("texts", [])]
        )


_EMAIL_STATE: Final = "Questions go to billing@acme.example today. The vendor is Acme Tools."
_MASKED_EMAIL_STATE: Final = "Questions go to [EMAIL] today. The vendor is Acme Tools."
_VENDOR_IN_MASKED_STATE: Final = {
    "type": "text",
    "value": "Acme Tools",
    "span": [_MASKED_EMAIL_STATE.index("Acme Tools"), _MASKED_EMAIL_STATE.index("Acme Tools") + len("Acme Tools")],
}


def _clairic_vendor_result(state_text: str | None = None) -> Mapping[str, object]:
    return {
        "model": "clairic",
        "answers": {"vendor": _VENDOR_IN_MASKED_STATE},
        "truncated": False,
        "usage": {"input_tokens": 52, "output_tokens": 0},
        **({"state_text": state_text} if state_text is not None else {}),
    }


@pytest.mark.parametrize(
    ("guardrail_email", "sent_state", "returned_vendor"),
    (
        ("billing@acme.example", _MASKED_EMAIL_STATE, {"type": "text", "value": "Acme Tools"}),
        ("nobody@example.com", _EMAIL_STATE, _VENDOR_IN_MASKED_STATE),
    ),
    ids=("state_masked", "state_untouched"),
)
def test_proxy_extraction_drops_spans_into_a_state_only_its_request_guardrail_saw(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    guardrail_email: str,
    sent_state: str,
    returned_vendor: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RequestEmailMasker(guardrail_email)])
    _route_invoice_reader_to_clairic(monkeypatch)
    upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM).respond(
        json={"result": _clairic_vendor_result(), "success": True}
    )

    response: Final = client.post(
        "/v1/extraction",
        json={"model": "invoice-reader", "state": _EMAIL_STATE, "fields": {"vendor": {"type": "text"}}},
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content)["state"] == sent_state
    assert response.json()["answers"] == {"vendor": returned_vendor}


def test_proxy_extraction_keeps_spans_into_the_masked_state_it_returns(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RequestEmailMasker("billing@acme.example")])
    _route_invoice_reader_to_clairic(monkeypatch)
    respx_mock.post(_CLAIRIC_UPSTREAM).respond(
        json={"result": _clairic_vendor_result(state_text=_MASKED_EMAIL_STATE), "success": True}
    )

    response: Final = client.post(
        "/v1/extraction",
        json={
            "model": "invoice-reader",
            "state": _EMAIL_STATE,
            "fields": {"vendor": {"type": "text"}},
            "options": {"return_state_text": True},
        },
    )

    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert body["answers"] == {"vendor": _VENDOR_IN_MASKED_STATE}
    assert body["state_text"][slice(*body["answers"]["vendor"]["span"])] == "Acme Tools"


@pytest.mark.parametrize("path", ("/v1/extraction", "/extraction"))
def test_swagger_documents_the_extraction_request_and_response(decisions_openapi: dict[str, object], path: str) -> None:
    operation = decisions_openapi["paths"][path]["post"]
    media = operation["requestBody"]["content"]["application/json"]

    assert {"model", "fields"} <= set(media["schema"]["required"])
    assert "$ref" not in json.dumps(media["schema"])
    example = {key: value for key, value in media["example"].items() if key != "model"}
    assert len(TypeAdapter(ExtractionRequestBody).validate_python(example).fields) == 5
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert response_ref == "#/components/schemas/ExtractionResponse"
    assert {"answers", "usage"} <= set(decisions_openapi["components"]["schemas"]["ExtractionResponse"]["properties"])


def test_proxy_systemone_reads_a_zstd_compressed_request_body(
    client: TestClient,
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        content=zstd.compress(json.dumps(_REQUEST).encode()),
        headers={"content-type": "application/json", "content-encoding": "zstd"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _RESPONSE["answers"]
    assert json.loads(upstream.calls[0].request.content)["questions"] == _REQUEST["questions"]


@pytest.mark.parametrize(
    ("content_encoding", "compress"),
    (("gzip", gzip.compress), ("zstd", zstd.compress)),
)
def test_a_compressed_body_naming_a_model_outside_the_key_is_refused_by_auth(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    content_encoding: str,
    compress: Callable[[bytes], bytes],
) -> None:
    user_key: Final = "sk-decider-only"
    user_api_key_cache: Final = UserApiKeyCache()
    user_api_key_cache.set_cache(
        key=AuthObject.virtual_key(hash_token(user_key)),
        value=UserAPIKeyAuth(token=hash_token(user_key), models=["decider"]),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        content=compress(json.dumps({**_REQUEST, "model": "not-on-this-key"}).encode()),
        headers={
            "content-type": "application/json",
            "content-encoding": content_encoding,
            "authorization": f"Bearer {user_key}",
        },
    )

    assert response.status_code == 403, response.text
    assert "not-on-this-key" in response.text
    assert not upstream.called


_PNG: Final = b"\x89PNG\r\n\x1a\n" + b"png image bytes"
_JPEG: Final = b"\xff\xd8\xff\xe0" + b"jpeg image bytes"
_IMAGE_REQUEST: Final[Mapping[str, object]] = {
    "model": "jev",
    "state": {"photo": "photo-1"},
    "assets": {"photo-1": {"type": "image", "part": "asset-0"}},
    "questions": {"has_red_square": {"type": "noul", "instructions": "Is there a red square in `photo`?"}},
}
_IMAGE_RESPONSE: Final[Mapping[str, object]] = {
    **_RESPONSE,
    "answers": {"has_red_square": {"type": "noul", "noul": 0.98}},
}
_IMAGES_HEADER: Final[Mapping[str, str]] = {"TypeSafe-Danger-Zone-Images": "true"}
_MultipartFiles = Mapping[str, tuple[str | None, bytes, str]]


@pytest.fixture
def typesafe_router(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[{"model_name": "jev", "litellm_params": {"model": "typesafe/jev-1.14.0", "api_key": "k"}}]
        ),
    )


def _multipart(
    request: Mapping[str, object], *parts: tuple[str, bytes, str], request_filename: str | None = None
) -> _MultipartFiles:
    return {
        "request": (request_filename, json.dumps(request).encode(), "application/json"),
        **{name: (name, content, content_type) for name, content, content_type in parts},
    }


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/systemone"))
@pytest.mark.parametrize(
    ("image", "content_type", "image_format"),
    ((_PNG, "image/png", "png"), (_JPEG, "application/octet-stream", "jpeg")),
    ids=("png", "unlabeled-jpeg"),
)
@pytest.mark.parametrize("request_filename", (None, "request.json"), ids=("request-field", "request-file"))
def test_a_multipart_systemone_request_reaches_typesafe_with_its_image_inline(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    endpoint: str,
    image: bytes,
    content_type: str,
    image_format: str,
    request_filename: str | None,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)

    response: Final = client.post(
        endpoint,
        files=_multipart(_IMAGE_REQUEST, ("asset-0", image, content_type), request_filename=request_filename),
        headers=_IMAGES_HEADER,
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == _IMAGE_RESPONSE["answers"]
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "jev-1.14.0",
        "state": {"photo": "photo-1"},
        "assets": {
            "photo-1": {"type": "image", "format": image_format, "data_base64": base64.b64encode(image).decode()}
        },
        "questions": _IMAGE_REQUEST["questions"],
    }


@pytest.mark.parametrize(
    "charset",
    (None, "iso-8859-15", "cp1252", "mac-roman", "no-such-charset"),
    ids=("default-charset", "iso-8859-15", "cp1252", "mac-roman", "unknown-charset"),
)
@pytest.mark.parametrize(
    "image",
    (_PNG, _JPEG, _PNG + bytes(range(256))),
    ids=("png", "jpeg", "png-with-every-byte"),
)
def test_an_image_part_sent_without_a_filename_reaches_typesafe_byte_for_byte(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    image: bytes,
    charset: str | None,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    declared_charset: Final = (
        {} if charset is None else {"Content-Type": f"multipart/form-data; boundary=litellm-test; charset={charset}"}
    )

    response: Final = client.post(
        "/v1/systemone",
        files={**_multipart(_IMAGE_REQUEST), "asset-0": (None, image, "image/png")},
        headers={**_IMAGES_HEADER, **declared_charset},
    )

    assert response.status_code == 200, response.text
    sent_asset: Final = json.loads(upstream.calls[0].request.content)["assets"]["photo-1"]
    assert base64.b64decode(sent_asset["data_base64"]) == image


def test_a_multipart_systemone_request_with_no_asset_parts_reaches_typesafe_as_sent(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    text_request: Final = {
        "model": "jev",
        "state": {"caption": "a red square on white"},
        "questions": {"has_red_square": {"type": "noul", "instructions": "Does `caption` mention a red square?"}},
    }

    response: Final = client.post("/v1/systemone", files=_multipart(text_request))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**text_request, "model": "jev-1.14.0"}


def test_a_multipart_request_part_holding_megabytes_of_state_reaches_typesafe_with_its_image_inline(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    long_request: Final = {**_IMAGE_REQUEST, "state": {"photo": "photo-1", "notes": "a" * (2 * 1024 * 1024)}}

    response: Final = client.post(
        "/v1/systemone", files=_multipart(long_request, ("asset-0", _PNG, "image/png")), headers=_IMAGES_HEADER
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_inline_image_request(long_request),
        "model": "jev-1.14.0",
    }


def test_an_inline_asset_next_to_a_multipart_asset_reaches_typesafe_unchanged(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    inline_asset: Final = {"type": "image", "format": "jpeg", "data_base64": base64.b64encode(_JPEG).decode()}
    request: Final = {
        **_IMAGE_REQUEST,
        "state": {"photo": "photo-1", "reference": "photo-2"},
        "assets": {"photo-1": {"type": "image", "part": "asset-0"}, "photo-2": inline_asset},
    }

    response: Final = client.post(
        "/v1/systemone", files=_multipart(request, ("asset-0", _PNG, "image/png")), headers=_IMAGES_HEADER
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content)["assets"] == {
        "photo-1": {"type": "image", "format": "png", "data_base64": base64.b64encode(_PNG).decode()},
        "photo-2": inline_asset,
    }


@pytest.mark.parametrize(
    "files",
    (
        _multipart(_IMAGE_REQUEST),
        _multipart(_IMAGE_REQUEST, ("asset-0", _PNG, "image/png"), ("asset-1", _PNG, "image/png")),
        _multipart(
            {
                **_IMAGE_REQUEST,
                "assets": {"a": {"type": "image", "part": "asset-0"}, "b": {"type": "image", "part": "asset-0"}},
            },
            ("asset-0", _PNG, "image/png"),
        ),
        {"asset-0": ("asset-0", _PNG, "image/png")},
        {"request": (None, b"{not json", "application/json"), "asset-0": ("asset-0", _PNG, "image/png")},
        _multipart({**_IMAGE_REQUEST, "assets": ["asset-0"]}, ("asset-0", _PNG, "image/png")),
    ),
    ids=(
        "missing-part",
        "unclaimed-part",
        "part-claimed-twice",
        "no-request-part",
        "request-not-json",
        "assets-not-an-object",
    ),
)
def test_a_multipart_systemone_request_typesafe_would_reject_is_refused_before_calling_it(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    files: _MultipartFiles,
) -> None:
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    response: Final = client.post("/v1/systemone", files=files, headers=_IMAGES_HEADER)

    assert response.status_code == 400, response.text
    assert not upstream.called


def test_two_asset_parts_sharing_a_name_are_refused_before_any_pre_call_hook_runs(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _PreCallRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)
    request: Final = {
        **_IMAGE_REQUEST,
        "assets": {"a": {"type": "image", "part": "asset-0"}, "b": {"type": "image", "part": "asset-0"}},
    }

    response: Final = client.post(
        "/v1/systemone",
        files=[
            ("request", (None, json.dumps(request).encode(), "application/json")),
            ("asset-0", ("a.png", _PNG, "image/png")),
            ("asset-0", ("b.jpg", _JPEG, "image/jpeg")),
        ],
        headers=_IMAGES_HEADER,
    )

    assert response.status_code == 400, response.text
    assert "asset-0" in response.text
    assert recorder.calls == 0
    assert not upstream.called


def test_a_multipart_body_naming_a_model_outside_the_key_is_refused_by_auth(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_key: Final = "sk-decider-only"
    user_api_key_cache: Final = UserApiKeyCache()
    user_api_key_cache.set_cache(
        key=AuthObject.virtual_key(hash_token(user_key)),
        value=UserAPIKeyAuth(token=hash_token(user_key), models=["decider"]),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        files=_multipart(_IMAGE_REQUEST, ("asset-0", _PNG, "image/png")),
        headers={**_IMAGES_HEADER, "authorization": f"Bearer {user_key}"},
    )

    assert response.status_code == 403, response.text
    assert "jev" in response.text
    assert not upstream.called


def _serve_cached_key(monkeypatch: pytest.MonkeyPatch, user_key: str, cached_key: UserAPIKeyAuth) -> None:
    user_api_key_cache: Final = UserApiKeyCache()
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hash_token(user_key)), value=cached_key)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())


def _inline_image_request(request: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **request,
        "assets": {"photo-1": {"type": "image", "format": "png", "data_base64": base64.b64encode(_PNG).decode()}},
    }


def _post_image_request(
    client: TestClient, request: Mapping[str, object], user_key: str, body_kind: Literal["multipart", "json"]
) -> httpx.Response:
    headers: Final = {**_IMAGES_HEADER, "authorization": f"Bearer {user_key}"}
    if body_kind == "multipart":
        return client.post("/v1/systemone", files=_multipart(request, ("asset-0", _PNG, "image/png")), headers=headers)
    return client.post("/v1/systemone", json=_inline_image_request(request), headers=headers)


@pytest.mark.parametrize("body_kind", ("multipart", "json"))
def test_a_key_over_its_model_budget_reaches_typesafe_on_its_budget_fallback_model(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    body_kind: Literal["multipart", "json"],
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": "jev", "litellm_params": {"model": "typesafe/jev-1.14.0", "api_key": "k"}},
                {"model_name": "jev-backup", "litellm_params": {"model": "typesafe/jev-1.13.0", "api_key": "k"}},
            ]
        ),
    )
    user_key: Final = "sk-jev-budget-spent"
    _serve_cached_key(
        monkeypatch,
        user_key,
        UserAPIKeyAuth(
            token=hash_token(user_key),
            model_max_budget={"jev": {"budget_limit": 0.0, "time_period": "1d"}},
            budget_fallbacks={"jev": ["jev-backup"]},
        ),
    )
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)

    response: Final = _post_image_request(client, _IMAGE_REQUEST, user_key, body_kind)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_inline_image_request(_IMAGE_REQUEST),
        "model": "jev-1.13.0",
    }


@pytest.mark.parametrize("body_kind", ("multipart", "json"))
def test_a_key_model_group_alias_reaches_typesafe_as_the_model_it_names(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    body_kind: Literal["multipart", "json"],
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[{"model_name": "jev", "litellm_params": {"model": "typesafe/jev-1.14.0", "api_key": "k"}}]
        ),
    )
    user_key: Final = "sk-jev-alias"
    _serve_cached_key(
        monkeypatch,
        user_key,
        UserAPIKeyAuth(
            token=hash_token(user_key), models=["jev"], router_settings={"model_group_alias": {"jev-stable": "jev"}}
        ),
    )
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    request: Final = {**_IMAGE_REQUEST, "model": "jev-stable"}

    response: Final = _post_image_request(client, request, user_key, body_kind)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_inline_image_request(request), "model": "jev-1.14.0"}


@pytest.mark.parametrize("body_kind", ("multipart", "json"))
def test_a_key_allowed_the_versioned_model_reaches_it_through_its_latest_alias(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    body_kind: Literal["multipart", "json"],
) -> None:
    versioned: Final = expand_model_latest_alias("perplexity/pplx-decider-latest")[-1]
    assert versioned != "perplexity/pplx-decider-latest"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "decider-latest",
                    "litellm_params": {"model": "perplexity/pplx-decider-latest", "api_key": "k"},
                },
                {"model_name": "decider-pinned", "litellm_params": {"model": versioned, "api_key": "k"}},
            ]
        ),
    )
    user_key: Final = "sk-decider-latest"
    _serve_cached_key(monkeypatch, user_key, UserAPIKeyAuth(token=hash_token(user_key), models=["decider-pinned"]))
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    request: Final = {**_REQUEST, "model": "decider-latest"}
    headers: Final = {"authorization": f"Bearer {user_key}"}

    response: Final = (
        client.post("/v1/systemone", files=_multipart(request), headers=headers)
        if body_kind == "multipart"
        else client.post("/v1/systemone", json=request, headers=headers)
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **request,
        "model": versioned.removeprefix("perplexity/"),
    }


class _RequesterMetadataRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.requester_tags: object = None

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> dict:
        self.requester_tags = next(
            metadata["requester_metadata"].get("tags")
            for metadata in (data.get("metadata"), data.get("litellm_metadata"))
            if isinstance(metadata, dict) and "requester_metadata" in metadata
        )
        return data


@pytest.mark.parametrize("body_kind", ("multipart", "json"))
def test_requester_metadata_keeps_only_the_tags_the_caller_sent(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    body_kind: Literal["multipart", "json"],
) -> None:
    recorder: Final = _RequesterMetadataRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    user_key: Final = "sk-jev-tagged"
    _serve_cached_key(monkeypatch, user_key, UserAPIKeyAuth(token=hash_token(user_key), metadata={"tags": ["key-tag"]}))
    respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    request: Final = {**_IMAGE_REQUEST, "metadata": {"tags": ["request-tag"]}}
    headers: Final = {**_IMAGES_HEADER, "authorization": f"Bearer {user_key}", "x-litellm-tags": "header-tag"}

    response: Final = (
        client.post("/v1/systemone", files=_multipart(request, ("asset-0", _PNG, "image/png")), headers=headers)
        if body_kind == "multipart"
        else client.post("/v1/systemone", json=_inline_image_request(request), headers=headers)
    )

    assert response.status_code == 200, response.text
    assert recorder.requester_tags == ["request-tag"]


async def _status_and_whether_the_body_was_read(multipart: httpx.Request, user_key: str) -> tuple[int, bool]:
    body_read: Final = asyncio.Event()
    payload: Final = multipart.read()

    async def body() -> AsyncIterator[bytes]:
        body_read.set()
        yield payload

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as proxy:
        response: Final = await proxy.post(
            multipart.url.path,
            content=body(),
            headers={
                **_IMAGES_HEADER,
                "content-type": multipart.headers["content-type"],
                "authorization": f"Bearer {user_key}",
            },
        )
    return response.status_code, body_read.is_set()


def test_a_blocked_key_is_refused_before_its_multipart_body_is_read(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_key: Final = "sk-blocked"
    _serve_cached_key(monkeypatch, user_key, UserAPIKeyAuth(token=hash_token(user_key), blocked=True))
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    multipart: Final = httpx.Request(
        "POST", "http://proxy/v1/systemone", files=_multipart(_IMAGE_REQUEST, ("asset-0", _PNG, "image/png"))
    )

    status_code, body_read = asyncio.run(_status_and_whether_the_body_was_read(multipart, user_key))

    assert (status_code, body_read) == (401, False)
    assert not upstream.called


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.key_aliases: tuple[str | None, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.key_aliases = (*self.key_aliases, user_api_key_dict.key_alias)


def test_a_malformed_multipart_body_is_refused_with_its_parse_error_and_logged_against_its_key(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_key: Final = "sk-image-uploads"
    _serve_cached_key(monkeypatch, user_key, UserAPIKeyAuth(token=hash_token(user_key), key_alias="image-uploads"))
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)

    response: Final = client.post(
        "/v1/systemone",
        content=b"--xyz\r\nnot a header\r\n\r\n{}\r\n--xyz--\r\n",
        headers={"content-type": "multipart/form-data; boundary=xyz", "authorization": f"Bearer {user_key}"},
    )

    assert response.status_code == 400, response.text
    assert "invalid character" in response.json()["error"]["message"]
    assert recorder.key_aliases == ("image-uploads",)
    assert not upstream.called


@pytest.mark.parametrize("authorization", ({}, {"authorization": "Bearer sk-unknown"}), ids=("no-key", "unknown-key"))
def test_a_multipart_body_whose_parts_break_under_its_declared_charset_still_needs_a_valid_key(
    client: TestClient,
    typesafe_router: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    authorization: Mapping[str, str],
) -> None:
    _serve_cached_key(monkeypatch, "sk-image-uploads", UserAPIKeyAuth(token=hash_token("sk-image-uploads")))
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(json=_IMAGE_RESPONSE)
    request: Final = {**_IMAGE_REQUEST, "assets": {"photo-1": {"type": "image", "format": "png", "part": "a"}}}
    punycode_named_parts: Final = (
        b'--xyz\r\nContent-Disposition: form-data; name="request-"; filename="r-"\r\n'
        + b"Content-Type: application/json\r\n\r\n"
        + json.dumps(request).encode()
        + b'\r\n--xyz\r\nContent-Disposition: form-data; name="a-"\r\nContent-Type: image/png\r\n\r\n'
        + b"+2AA-\r\n--xyz--\r\n"
    )

    response: Final = client.post(
        "/v1/systemone",
        content=punycode_named_parts,
        headers={"content-type": "multipart/form-data; boundary=xyz; charset=punycode", **authorization},
    )

    assert response.status_code == 401, response.text
    assert recorder.key_aliases == (None,)
    assert not upstream.called


@pytest.mark.parametrize("endpoint", ("/v1/decisions", "/v1/extraction"))
def test_a_multipart_body_on_a_json_only_route_is_a_client_error(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    response: Final = client.post(endpoint, files=_multipart(_REQUEST))

    assert response.status_code == 400, response.text
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
def test_json_sent_as_a_url_encoded_form_is_told_the_body_must_be_json(
    client: TestClient,
    respx_mock: respx.MockRouter,
    endpoint: str,
) -> None:
    response: Final = client.post(
        endpoint, content=json.dumps(_REQUEST).encode(), headers={"content-type": "application/x-www-form-urlencoded"}
    )

    assert response.status_code == 400, response.text
    assert "the body must be JSON" in response.json()["error"]["message"]
    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    ("content_encoding", "undecodable_body"),
    (("gzip", gzip.compress(b"{}", mtime=0)[:-8]), ("zstd", zstd.compress(b"{}") + b"trailing")),
)
def test_a_browser_can_read_the_error_for_a_compressed_body_the_proxy_cannot_decode(
    client: TestClient,
    respx_mock: respx.MockRouter,
    content_encoding: str,
    undecodable_body: bytes,
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    origin: Final = "https://app.example.test"

    response: Final = client.post(
        "/v1/systemone",
        content=undecodable_body,
        headers={"content-type": "application/json", "content-encoding": content_encoding, "origin": origin},
    )

    assert response.status_code == 400, response.text
    assert response.headers["access-control-allow-origin"] in ("*", origin)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert not upstream.called


def test_the_operator_request_size_limit_applies_to_the_decoded_body(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    max_request_size_mb: Final = 0.01
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setitem(litellm.proxy.proxy_server.general_settings, "max_request_size_mb", max_request_size_mb)
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)
    state_text: Final = "".join(random.Random(0).choices("abcd", k=20_000))
    compressed: Final = zstd.compress(json.dumps({**_REQUEST, "state": {"source": state_text}}).encode())

    response: Final = client.post(
        "/v1/systemone",
        content=compressed,
        headers={"content-type": "application/json", "content-encoding": "zstd"},
    )

    assert len(compressed) < max_request_size_mb * 1024 * 1024
    assert response.status_code == 413, response.text
    assert response.json()["error"]["message"] == f"Request body is larger than {max_request_size_mb} MB when decoded"
    assert not upstream.called


def test_a_whole_number_request_size_limit_is_named_as_configured_in_the_413(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setitem(litellm.proxy.proxy_server.general_settings, "max_request_size_mb", 1)
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post("/v1/systemone", json={**_REQUEST, "state": {"source": "a" * 1024 * 1024}})

    assert response.status_code == 413, response.text
    assert response.json() == {"error": "Request size is too large. Max size is 1 MB"}
    assert not upstream.called


@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
@pytest.mark.parametrize("api_key", (None, "deployment-key"))
def test_proxy_routes_lm_studio_decisions_with_optional_authentication(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    endpoint: str,
    api_key: str | None,
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    deployment_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "local-decision",
                "litellm_params": {
                    "model": "lm_studio/served-decision",
                    "api_base": "http://lmstudio.local:1234/v1",
                    "api_key": api_key,
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", deployment_router)
    upstream: Final = respx_mock.post("http://lmstudio.local:1234/v1/systemone").respond(json=_RESPONSE)
    fields: Final = (
        {"state": "review", "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}}
        if endpoint.endswith("systemone")
        else {
            "input": "review",
            "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        }
    )

    response: Final = client.post(endpoint, json={"model": "local-decision", **fields})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "served-decision",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert upstream.calls.last.request.headers.get("authorization") == (f"Bearer {api_key}" if api_key else None)
    expected: Final = (
        _RESPONSE["answers"]
        if endpoint.endswith("systemone")
        else [{"type": "predicate", "name": "is_defect", "probability": 0.9}]
    )
    assert response.json()["answers"] == expected


@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
@pytest.mark.parametrize("endpoint", ("/v1/systemone", "/v1/decisions"))
@pytest.mark.parametrize("api_key", (None, "deployment-key"))
def test_proxy_routes_ollama_decisions_with_optional_authentication(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    provider: str,
    endpoint: str,
    api_key: str | None,
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    deployment_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "local-decision",
                "litellm_params": {
                    "model": f"{provider}/d3:4b",
                    "api_base": "http://ollama.local:11434/v1",
                    "api_key": api_key,
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", deployment_router)
    upstream: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(json=_RESPONSE)
    fields: Final = (
        {"state": "review", "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}}
        if endpoint.endswith("systemone")
        else {
            "input": "review",
            "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        }
    )

    response: Final = client.post(endpoint, json={"model": "local-decision", **fields})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "d3:4b",
        "state": "review",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }
    assert upstream.calls.last.request.headers.get("authorization") == (f"Bearer {api_key}" if api_key else None)
    expected: Final = (
        _RESPONSE["answers"]
        if endpoint.endswith("systemone")
        else [{"type": "predicate", "name": "is_defect", "probability": 0.9}]
    )
    assert response.json()["answers"] == expected


def test_proxy_decisions_dispatches_vercel_ai_gateway_deployment(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")
    deployment_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gateway-decider",
                "litellm_params": {"model": "vercel_ai_gateway/openai/gpt-6-luna-decisions"},
                "model_info": {"mode": "decisions"},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", deployment_router)
    upstream: Final = respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json={
            "model": "openai/gpt-6-luna-decisions",
            "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": _OUTPUT_TOKENS,
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            },
        }
    )

    response: Final = client.post(
        "/v1/decisions",
        json={
            "model": "gateway-decider",
            "input": "The package arrived broken.",
            "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == [{"type": "predicate", "name": "is_defect", "probability": 0.9}]
    assert upstream.called
    assert str(upstream.calls.last.request.url) == "https://ai-gateway.vercel.sh/v1/decisions"
    assert upstream.calls.last.request.headers["authorization"] == "Bearer gateway-key"
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "openai/gpt-6-luna-decisions",
        "input": "The package arrived broken.",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    }
    gateway_cost: Final = litellm.model_cost["vercel_ai_gateway/openai/gpt-6-luna-decisions"]
    expected_cost: Final = _INPUT_TOKENS * float(gateway_cost["input_cost_per_token"]) + _OUTPUT_TOKENS * float(
        gateway_cost["output_cost_per_token"]
    )
    assert expected_cost > 0
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)


@pytest.mark.parametrize("gateway_cost", ("0.00005722", "0"), ids=("paid_call", "free_call"))
def test_proxy_decisions_report_the_billed_gateway_charge_in_the_header_and_body(
    gateway_cost: str,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_BASE", raising=False)
    monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setattr(litellm, "cost_margin_config", {"vercel_ai_gateway": 0.5})
    deployment_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gateway-decider",
                "litellm_params": {"model": "vercel_ai_gateway/example/unpriced-decider"},
                "model_info": {"mode": "decisions"},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", deployment_router)
    respx_mock.post("https://ai-gateway.vercel.sh/v1/decisions").respond(
        json={
            "model": "example/unpriced-decider",
            "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
            "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": 0, "total_tokens": _INPUT_TOKENS},
            "provider_metadata": {"gateway": {"cost": gateway_cost}},
        }
    )

    response: Final = client.post(
        "/v1/systemone",
        json={
            "model": "gateway-decider",
            "state": {"source": "proxy-test"},
            "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        },
    )

    assert response.status_code == 200, response.text
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(response.json()["usage"]["cost"])
    assert response.json()["usage"]["cost"] == pytest.approx(float(gateway_cost))


_OPENAI_UPSTREAM: Final = "https://api.openai.com/v1/decisions"
_PERPLEXITY_UPSTREAM: Final = "https://api.perplexity.ai/v1/decisions"
_NATIVE_INPUT: Final = "The package arrived with a broken screen."


def _route_decider_to_openai(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, **deployment_params: object
) -> respx.Route:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k", **deployment_params})
    return respx_mock.post(_OPENAI_UPSTREAM).respond(json=_OPENAI_DECISION_RESPONSE)


def _native_request(**fields: object) -> Mapping[str, object]:
    return {"model": "decider", "input": _NATIVE_INPUT, "questions": [_PREDICATE], **fields}


@pytest.mark.parametrize("endpoint", ("/v1/decisions", "/decisions"))
def test_a_field_litellm_does_not_know_reaches_openai_as_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, endpoint: str
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)
    request_body: Final = _native_request(
        litellm_qa_unknown_field={"depth": 2, "note": None, "levels": [None, False, 0, ""]},
        service_tier="flex",
    )

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}



_AZURE_UPSTREAM: Final = "https://decisions.openai.azure.com/openai/v1/decisions"
_NATIVE_PROVIDER_DEPLOYMENTS: Final[tuple[tuple[Mapping[str, object], str], ...]] = (
    ({"model": "openai/gpt-6-luna"}, _OPENAI_UPSTREAM),
    ({"model": "azure/luna-deployment", "api_base": "https://decisions.openai.azure.com"}, _AZURE_UPSTREAM),
)
_UPSTREAM_REQUEST_ID: Final = "req_litellm_qa_upstream"
_DROP_PARAMS_HINT: Final = (
    "To drop it, set `drop_params: true` in the request, in the deployment's litellm_params, or under litellm_settings."
)


def _provider_400(param: str, code: str) -> Mapping[str, object]:
    # The 400 body OpenAI's and Azure's /v1/decisions send for a refused field, read live 2026-12-29
    return {
        "error": {
            "message": f"Unknown parameter: '{param}'.",
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    }


def _route_decider_to_a_400(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    upstream_url: str,
    error_body: Mapping[str, object],
) -> respx.Route:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"api_key": "k", **deployment})
    return respx_mock.post(upstream_url).respond(400, json=error_body, headers={"x-request-id": _UPSTREAM_REQUEST_ID})


@pytest.mark.parametrize(("deployment", "upstream_url"), _NATIVE_PROVIDER_DEPLOYMENTS, ids=("openai", "azure"))
@pytest.mark.parametrize(
    ("param", "code"),
    (("instructions", "unknown_parameter"), ("input", "unknown_parameter"), ("instructions", "invalid_value")),
    ids=("hinted", "field_drop_params_keeps", "other_code"),
)
def test_a_providers_400_keeps_the_providers_headers_with_or_without_the_drop_params_hint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    upstream_url: str,
    param: str,
    code: str,
) -> None:
    upstream: Final = _route_decider_to_a_400(
        monkeypatch, respx_mock, deployment, upstream_url, _provider_400(param, code)
    )

    response: Final = client.post("/v1/decisions", json=_native_request(instructions="Be terse."))

    assert upstream.call_count == 1
    assert response.status_code == 400, response.text
    assert response.headers["llm_provider-x-request-id"] == _UPSTREAM_REQUEST_ID



@pytest.mark.parametrize(("deployment", "upstream_url"), _NATIVE_PROVIDER_DEPLOYMENTS, ids=("openai", "azure"))
def test_the_drop_params_hint_reaches_a_proxy_client_intact(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    upstream_url: str,
) -> None:
    _route_decider_to_a_400(
        monkeypatch, respx_mock, deployment, upstream_url, _provider_400("instructions", "unknown_parameter")
    )

    response: Final = client.post("/v1/decisions", json=_native_request(instructions="Be terse."))

    assert response.status_code == 400, response.text
    assert _DROP_PARAMS_HINT in response.json()["error"]["message"]


def _hide_secrets() -> CustomGuardrail:
    from litellm_enterprise.enterprise_callbacks.secret_detection import _ENTERPRISE_SecretDetection

    return _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )


def _request_quoting(text: str) -> Mapping[str, object]:
    return _native_request(
        input=f"The refund desk got {text}.",
        questions=[
            {**_PREDICATE, "instructions": f"Is {text} a defect report?", "notes": {"seen_in": f"ticket from {text}"}}
        ],
        context=f"Forwarded by {text}",
        extra_body={"routing_hint": f"desk of {text}"},
    )


_AWS_ACCESS_KEY_ID: Final = "AKIA" + "IOSFODNN7EXAMPLE"


@pytest.mark.parametrize(
    ("guardrail", "sent_text", "masked_text"),
    (
        (_hide_secrets, _AWS_ACCESS_KEY_ID, "[REDACTED]"),
        (lambda: _RequestEmailMasker("billing@acme.example"), "billing@acme.example", "[EMAIL]"),
    ),
    ids=("hide_secrets", "unified_guardrail"),
)
def test_a_guardrail_masks_every_field_openai_gets_from_a_decisions_request(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    guardrail: Callable[[], CustomGuardrail],
    sent_text: str,
    masked_text: str,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [guardrail()])
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_request_quoting(sent_text))

    assert response.status_code == 200, response.text
    masked_request: Final = _request_quoting(masked_text)
    assert json.loads(upstream.calls[0].request.content) == {
        **{name: value for name, value in masked_request.items() if name != "extra_body"},
        "routing_hint": f"desk of {masked_text}",
        "model": "gpt-6-luna",
    }


def _copied_responses_output(**part_fields: object) -> list[Mapping[str, object]]:
    return [
        {"role": "user", "id": "msg_0", "status": "completed", "content": "The screen arrived cracked."},
        {
            "id": "msg_1",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": "Sorry to hear that.",
                    "annotations": [],
                    "logprobs": [],
                    **part_fields,
                }
            ],
        },
    ]


def test_an_assistant_message_copied_from_a_responses_output_reaches_openai_as_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)
    request_body: Final = _native_request(input=_copied_responses_output())

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}


def test_a_part_field_openai_does_not_document_is_still_refused_before_openai(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post(
        "/v1/decisions", json=_native_request(input=_copied_responses_output(litellm_qa_part_field="x"))
    )

    assert response.status_code == 400, response.text
    assert "litellm_qa_part_field" in response.text
    assert not upstream.called


class _RecordingRequestGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="recording", event_hook=GuardrailEventHooks.pre_call, default_on=True)
        self.seen: list[GenericGuardrailAPIInputs] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen.append(inputs)
        return inputs


_INSTRUCTION_IMAGE: Final = "data:image/png;base64,iVBORw0KGgoINSTRUCTION"


def test_an_image_in_question_instructions_reaches_the_guardrail_as_an_image_and_openai_as_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    guardrail: Final = _RecordingRequestGuardrail()
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)
    request_body: Final = _native_request(
        questions=[
            {
                **_PREDICATE,
                "instructions": [
                    {"type": "input_text", "text": "Does the item look like this?"},
                    {"type": "input_image", "image_url": _INSTRUCTION_IMAGE},
                ],
            }
        ]
    )

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 200, response.text
    assert [inputs.get("images") for inputs in guardrail.seen] == [[_INSTRUCTION_IMAGE]]
    assert "Does the item look like this?" in guardrail.seen[0]["texts"]
    assert not [text for text in guardrail.seen[0]["texts"] if _INSTRUCTION_IMAGE in text]
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}


_QUESTIONS_ONLY_OPENAI_CAN_TAKE: Final[Mapping[str, list[Mapping[str, object]]]] = {
    "unknown_field": [{**_PREDICATE, "rubric": {"weight": None, "note": "visible damage"}}],
    "unknown_type": [{"type": "ranking", "name": "remedy", "options": ["refund", "replace"]}],
    "instruction_image": [
        {
            **_PREDICATE,
            "instructions": [
                {"type": "input_text", "text": "Does the item look like this?"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
            ],
        }
    ],
    "instruction_json": [
        {
            **_PREDICATE,
            "instructions": [
                {"type": "input_text", "text": "Does the order match this?"},
                {"type": "input_json", "data": {"order": 1234, "refund": None}},
            ],
        }
    ],
    "instruction_unknown_type": [
        {
            **_PREDICATE,
            "instructions": [
                {"type": "input_text", "text": "Is this a defect?"},
                {"type": "input_future", "value": 1},
            ],
        }
    ],
    "129_questions": [{**_PREDICATE, "name": f"question_{number}"} for number in range(129)],
    "one_option": [{"type": "choice", "instructions": "Pick one", "choices": [{"value": "refund"}]}],
    "colliding_options": [
        {"type": "choice", "instructions": "Pick one", "choices": [{"value": True}, {"value": "true"}]}
    ],
}


@pytest.mark.parametrize(
    "questions", tuple(_QUESTIONS_ONLY_OPENAI_CAN_TAKE.values()), ids=tuple(_QUESTIONS_ONLY_OPENAI_CAN_TAKE)
)
def test_questions_reach_openai_as_sent(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    questions: list[Mapping[str, object]],
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)
    request_body: Final = _native_request(questions=questions)

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}


def test_only_named_decisions_fields_and_extra_body_come_from_the_deployment(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = _route_decider_to_openai(
        monkeypatch,
        respx_mock,
        temperature=0.3,
        max_tokens=64,
        deployment_only_field="deployment value",
        prompt_cache_key="deployment-cache",
        safety_identifier="deployment-end-user",
        extra_body={"service_tier": "flex"},
    )

    response: Final = client.post("/v1/decisions", json=_native_request(caller_note="kept"))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_native_request(caller_note="kept"),
        "model": "gpt-6-luna",
        "prompt_cache_key": "deployment-cache",
        "safety_identifier": "deployment-end-user",
        "service_tier": "flex",
    }


@pytest.mark.parametrize(
    "caller_fields", ({}, {"credential_only_field": None}), ids=("field_omitted", "field_sent_as_null")
)
def test_named_credential_values_never_become_body_fields(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_fields: Mapping[str, object],
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="decisions-credential",
                credential_info={},
                credential_values={"credential_only_field": "credential value"},
            )
        ],
    )
    upstream: Final = _route_decider_to_openai(
        monkeypatch, respx_mock, litellm_credential_name="decisions-credential"
    )

    response: Final = client.post("/v1/decisions", json=_native_request(**caller_fields))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


def test_team_callback_variables_never_become_body_fields(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setitem(
        app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            team_id="decisions-team",
            team_metadata={"callback_settings": {"callback_vars": {"langsmith_project": "team value"}}},
        ),
    )
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(langsmith_project="caller value"))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


def test_the_cli_generation_defaults_never_replace_or_add_decisions_fields(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_max_tokens", 256)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_temperature", 0.2)
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(max_tokens=7))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(max_tokens=7), "model": "gpt-6-luna"}


@pytest.mark.parametrize(
    "setting",
    (
        {"user": "end-user-7"},
        {"metadata": {"trace": "caller"}},
        {"tags": ["decisions"]},
        {"num_retries": 0},
        {"disable_fallbacks": True},
        {"context_window_fallbacks": []},
        {"include_fallback_errors": True},
        {"model_id": "caller-model-id"},
        {"litellm_params": {}},
        {"priority": 1},
        {"additional_drop_params": []},
        {"guardrail_config": {}},
        {"include_guardrail_response": True},
    ),
    ids=lambda setting: next(iter(setting)),
)
def test_litellm_settings_are_never_sent_to_openai(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    setting: Mapping[str, object],
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(**setting))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


_EXTRA_QUERY: Final[Mapping[str, object]] = {"extra_query": {"probe": "1"}}
_EXTRA_QUERY_SOURCES: Final[Mapping[str, tuple[Mapping[str, object], Mapping[str, object]]]] = {
    "caller": (_EXTRA_QUERY, {}),
    "caller_extra_body": ({"extra_body": _EXTRA_QUERY}, {}),
    "deployment": ({}, _EXTRA_QUERY),
    "deployment_extra_body": ({}, {"extra_body": _EXTRA_QUERY}),
}


@pytest.mark.parametrize("source", tuple(_EXTRA_QUERY_SOURCES))
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_extra_query_is_never_sent_to_openai(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    source: str,
    deployment_drops_params: bool,
) -> None:
    caller_params, deployment_params = _EXTRA_QUERY_SOURCES[source]
    upstream: Final = _route_decider_to_openai(
        monkeypatch, respx_mock, drop_params=deployment_drops_params, **deployment_params
    )
    forwarded: Final = {"project": "caller-project", "idempotency_key": "caller-idempotency"}

    response: Final = client.post("/v1/decisions", json=_native_request(**forwarded, **caller_params))

    assert response.status_code == 200, response.text
    sent: Final = upstream.calls[0].request
    assert str(sent.url) == _OPENAI_UPSTREAM
    assert json.loads(sent.content) == {**_native_request(**forwarded), "model": "gpt-6-luna"}


class _RequestRewriter(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> dict:
        return {
            **data,
            "input": "The rewritten report.",
            "questions": [{**_PREDICATE, "instructions": "Rewritten question?"}],
            "caller_note": "rewritten note",
            "hook_only_field": "hook value",
        }


def test_a_value_a_hook_changed_is_sent_as_changed_and_a_field_a_hook_added_is_not_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RequestRewriter()])
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(caller_note="original note"))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gpt-6-luna",
        "input": "The rewritten report.",
        "questions": [{**_PREDICATE, "instructions": "Rewritten question?"}],
        "caller_note": "rewritten note",
    }


_CLAIMED_FIELD_NAMES: Final[tuple[object, ...]] = (["deployment_only_field"], "deployment_only_field", None)
_CLAIMED_FIELD_NAME_IDS: Final = ("list", "string", "null")


@pytest.mark.parametrize("claimed", _CLAIMED_FIELD_NAMES, ids=_CLAIMED_FIELD_NAME_IDS)
@pytest.mark.parametrize("in_fallback", (False, True), ids=("top_level", "fallback_entry"))
def test_a_caller_cannot_claim_a_deployment_param_as_its_own_field(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    claimed: object,
    in_fallback: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    deployment_params: Final = {"api_key": "k", "deployment_only_field": "deployment value"}
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        **deployment_params,
                        "model": "openai/gpt-6-luna",
                        "api_base": f"https://{name}.example/v1",
                    },
                }
                for name in ("decider", "backup")
            ],
            num_retries=0,
        ),
    )
    decider: Final = respx_mock.post("https://decider.example/v1/decisions").respond(
        status_code=500 if in_fallback else 200, json=_OPENAI_DECISION_RESPONSE
    )
    backup: Final = respx_mock.post("https://backup.example/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)
    claim: Final = {
        "proxy_server_request": {"caller_fields": claimed},
        "_litellm_caller_fields": claimed,
        "_litellm_proxy_caller_fields": claimed,
    }
    fields: Final = {"fallbacks": [{"model": "backup", **claim}]} if in_fallback else claim

    response: Final = client.post("/v1/decisions", json=_native_request(**fields))

    assert response.status_code == 200, response.text
    served: Final = backup if in_fallback else decider
    assert json.loads(served.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


@pytest.mark.parametrize("extra_body_from", ("caller", "deployment"))
def test_extra_body_adds_fields_but_never_replaces_the_named_ones(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, extra_body_from: str
) -> None:
    extra_body: Final = {
        "model": "other-model",
        "input": "other input",
        "questions": [{**_PREDICATE, "name": "other"}],
        "safety_identifier": "other-end-user",
        "prompt_cache_key": "other-cache",
        "service_tier": "flex",
    }
    deployment_params: Final = {"extra_body": extra_body} if extra_body_from == "deployment" else {}
    caller_params: Final = {"extra_body": extra_body} if extra_body_from == "caller" else {}
    upstream: Final = _route_decider_to_openai(
        monkeypatch, respx_mock, safety_identifier="enforced-end-user", **deployment_params
    )

    response: Final = client.post(
        "/v1/decisions", json=_native_request(prompt_cache_key="caller-cache", **caller_params)
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_native_request(prompt_cache_key="caller-cache"),
        "model": "gpt-6-luna",
        "safety_identifier": "enforced-end-user",
        "service_tier": "flex",
    }


def test_additional_drop_params_remove_top_level_and_nested_fields(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = _route_decider_to_openai(
        monkeypatch,
        respx_mock,
        additional_drop_params=["service_tier", "caller_options.removed", "prompt_cache_key"],
    )

    response: Final = client.post(
        "/v1/decisions",
        json=_native_request(
            service_tier="flex", prompt_cache_key="caller-cache", caller_options={"removed": 1, "kept": 2}
        ),
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        **_native_request(caller_options={"kept": 2}),
        "model": "gpt-6-luna",
    }


_LOOKUP_TOOLS: Final[list[Mapping[str, str]]] = [{"type": "function", "name": "lookup"}]
_FIELDS_DECISIONS_CANNOT_TAKE: Final[tuple[tuple[str, object], ...]] = (
    ("stream", True),
    ("stream", False),
    ("tools", _LOOKUP_TOOLS),
    ("tools", []),
    ("images", ["data:image/png;base64,AA=="]),
    ("assets", {"photo": {"url": "https://media.example/photo"}}),
)


@pytest.mark.parametrize(("field", "value"), _FIELDS_DECISIONS_CANNOT_TAKE)
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_a_field_decisions_cannot_take_is_refused_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    field: str,
    value: object,
    deployment_drops_params: bool,
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock, drop_params=deployment_drops_params)

    response: Final = client.post("/v1/decisions", json=_native_request(**{field: value}))

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert field in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


@pytest.mark.parametrize("field", ("stream", "tools", "unknown_field"))
def test_a_null_field_is_left_out(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, field: str
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(**{field: None}))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


@pytest.mark.parametrize(
    ("field", "value"),
    (("stream", False), ("stream", True), ("tools", []), ("tools", _LOOKUP_TOOLS)),
    ids=("stream_false", "stream_true", "empty_tools", "tools"),
)
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_stream_or_tools_in_a_callers_extra_body_are_refused_unless_the_deployment_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    field: str,
    value: object,
    deployment_drops_params: bool,
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock, drop_params=deployment_drops_params)

    response: Final = client.post("/v1/decisions", json=_native_request(extra_body={field: value}))

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert f"['{field}']" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


_INJECTED_STREAM_AND_TOOLS: Final[Mapping[str, Mapping[str, object]]] = {
    "stream_false": {"stream": False},
    "stream_true": {"stream": True},
    "empty_tools": {"tools": []},
    "tools": {"tools": _LOOKUP_TOOLS},
    "extra_body_stream": {"extra_body": {"stream": False}},
    "extra_body_streaming": {"extra_body": {"stream": True}},
    "extra_body_empty_tools": {"extra_body": {"tools": []}},
    "extra_body_tools": {"extra_body": {"tools": _LOOKUP_TOOLS}},
}


class _FieldInjector(CustomLogger):
    def __init__(self, fields: Mapping[str, object]) -> None:
        super().__init__()
        self._fields: Final = fields

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> dict:
        return {**data, **self._fields}


@pytest.mark.parametrize("injected", tuple(_INJECTED_STREAM_AND_TOOLS))
@pytest.mark.parametrize("injected_by", ("deployment", "hook"))
@pytest.mark.parametrize("caller_fields", ({}, {"stream": None, "tools": None}), ids=("omitted", "sent_as_null"))
def test_stream_or_tools_the_caller_did_not_send_is_neither_refused_nor_sent(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    injected: str,
    injected_by: str,
    caller_fields: Mapping[str, object],
) -> None:
    fields: Final = _INJECTED_STREAM_AND_TOOLS[injected]
    if injected_by == "hook":
        monkeypatch.setattr(litellm, "callbacks", [_FieldInjector(fields)])
    deployment_params: Final = fields if injected_by == "deployment" else {}
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock, **deployment_params)

    response: Final = client.post("/v1/decisions", json=_native_request(**caller_fields))

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


@pytest.mark.parametrize(("field", "value"), (("images", []), ("assets", {}), ("audio", []), ("videos", [])))
def test_an_empty_media_field_is_left_out(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, field: str, value: object
) -> None:
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)

    response: Final = client.post("/v1/decisions", json=_native_request(**{field: value}))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**_native_request(), "model": "gpt-6-luna"}


@pytest.mark.parametrize(
    ("field", "value"), (("stream", False), ("stream", True), ("tools", []), ("tools", _LOOKUP_TOOLS))
)
def test_a_translated_provider_still_ignores_stream_and_tools(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, field: str, value: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = respx_mock.post(_PERPLEXITY_UPSTREAM).respond(json=_RESPONSE)

    response: Final = client.post("/v1/decisions", json=_native_request(**{field: value}))

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _NATIVE_INPUT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


_TEXT_INSTRUCTIONS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "input_text", "text": "Is this a defect?"},
    {"type": "input_text", "text": "Count cracks only."},
)


def test_instruction_text_parts_reach_a_translated_provider_as_one_instruction(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = respx_mock.post(_PERPLEXITY_UPSTREAM).respond(json=_RESPONSE)

    response: Final = client.post(
        "/v1/decisions", json=_native_request(questions=[{**_PREDICATE, "instructions": list(_TEXT_INSTRUCTIONS)}])
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _NATIVE_INPUT,
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?\n\nCount cracks only."}},
    }


_UNTRANSLATABLE_INSTRUCTION_PARTS: Final[Mapping[str, tuple[object, str, tuple[str, ...]]]] = {
    "input_image": ({"type": "input_image", "image_url": "data:image/png;base64,AA=="}, "input_image", ()),
    "input_json": ({"type": "input_json", "data": {"order": 1234}}, "input_json", ()),
    "prompt_cache_breakpoint": (
        {"type": "input_text", "text": "Count cracks only.", "prompt_cache_breakpoint": {"mode": "explicit"}},
        "prompt_cache_breakpoint",
        ("Count cracks only.",),
    ),
    "unknown_type": ({"type": "input_future", "value": 1}, "input_future", ()),
    "unknown_text_field": (
        {"type": "input_text", "text": "Count cracks only.", "rubric": "strict"},
        "rubric",
        ("Count cracks only.",),
    ),
    "text_missing": ({"type": "input_text", "value": 1}, "input_text without text", ()),
    "text_not_a_string": ({"type": "input_text", "text": 7}, "input_text without text", ()),
    "type_missing": ({"text": "Count cracks only."}, "a part without a type", ()),
    "type_not_a_string": ({"type": 7}, "a part without a type", ()),
    "not_an_object": ("Count cracks only.", "a part without a type", ()),
}


@pytest.mark.parametrize("case", tuple(_UNTRANSLATABLE_INSTRUCTION_PARTS))
@pytest.mark.parametrize("deployment_drops_params", (False, True), ids=("strict", "drop_params"))
def test_instruction_parts_a_translated_provider_cannot_take_are_refused_unless_it_drops_params(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    case: str,
    deployment_drops_params: bool,
) -> None:
    part, named, kept_texts = _UNTRANSLATABLE_INSTRUCTION_PARTS[case]
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to(
        monkeypatch,
        {"model": "perplexity/pplx-decider-v1-27b", "api_key": "k", "drop_params": deployment_drops_params},
    )
    upstream: Final = respx_mock.post(_PERPLEXITY_UPSTREAM).respond(json=_RESPONSE)
    instructions: Final = [_TEXT_INSTRUCTIONS[0], part]

    response: Final = client.post(
        "/v1/decisions", json=_native_request(questions=[{**_PREDICATE, "instructions": instructions}])
    )

    if not deployment_drops_params:
        assert response.status_code == 400, response.text
        assert f"{named} in question instructions" in response.json()["error"]["message"]
        assert not upstream.called
        return
    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _NATIVE_INPUT,
        "questions": {
            "is_defect": {"type": "noul", "instructions": "\n\n".join(("Is this a defect?", *kept_texts))}
        },
    }


@pytest.mark.parametrize("case", ("input_image", "unknown_type", "text_missing", "type_missing", "not_an_object"))
def test_a_question_left_without_instructions_after_the_drop_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, case: str
) -> None:
    _route_decider_to(monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "k", "drop_params": True})
    upstream: Final = respx_mock.post(_PERPLEXITY_UPSTREAM).respond(json=_RESPONSE)
    part: Final = _UNTRANSLATABLE_INSTRUCTION_PARTS[case][0]
    questions: Final = [_PREDICATE, {**_PREDICATE, "name": "is_damaged", "instructions": [part]}]

    response: Final = client.post("/v1/decisions", json=_native_request(questions=questions))

    assert response.status_code == 400, response.text
    assert "leaves no question instructions" in response.json()["error"]["message"]
    assert not upstream.called


@pytest.mark.parametrize(
    "questions",
    (
        {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
        [{"type": "ranking", "name": "remedy", "instructions": "Rank the remedies"}],
        "not questions",
        [],
        [{**_PREDICATE, "instructions": []}],
    ),
    ids=("map", "unknown_type", "string", "empty", "empty_instructions"),
)
@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
def test_questions_a_translated_provider_cannot_hold_are_a_client_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    questions: object,
    drop_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    upstream: Final = respx_mock.post(_PERPLEXITY_UPSTREAM).respond(json=_RESPONSE)

    response: Final = client.post("/v1/decisions", json=_native_request(questions=questions))

    assert response.status_code == 400, response.text
    assert not upstream.called


def test_a_caller_field_reaches_the_fallback_deployment_as_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": "openai/gpt-6-luna",
                        "api_key": "k",
                        "api_base": f"https://{name}.example/v1",
                        "deployment_only_field": "deployment value",
                    },
                }
                for name in ("decider", "backup")
            ],
            fallbacks=[{"decider": ["backup"]}],
            num_retries=0,
        ),
    )
    respx_mock.post("https://decider.example/v1/decisions").respond(status_code=500, json={"error": "down"})
    backup: Final = respx_mock.post("https://backup.example/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)

    response: Final = client.post("/v1/decisions", json=_native_request(caller_note="kept"))

    assert response.status_code == 200, response.text
    assert json.loads(backup.calls[0].request.content) == {
        **_native_request(caller_note="kept"),
        "model": "gpt-6-luna",
    }


@pytest.mark.parametrize(
    "items",
    (
        [{"role": "assistant", "content": [{"type": "output_text", "text": "It shipped yesterday."}]}],
        [
            {"type": "function_call", "call_id": "call_1", "name": "get_order", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "shipped"},
        ],
        [
            {"type": "custom_tool_call", "call_id": "call_2", "name": "lookup", "input": "order 4411"},
            {"type": "custom_tool_call_output", "call_id": "call_2", "output": "shipped"},
        ],
    ),
    ids=("assistant_message", "function_call", "custom_tool_call"),
)
def test_assistant_and_tool_items_reach_openai_as_sent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, items: list[Mapping[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    _route_decider_to(monkeypatch, {"model": "openai/gpt-6-luna", "api_key": "k"})
    upstream: Final = respx_mock.post("https://api.openai.com/v1/decisions").respond(json=_OPENAI_DECISION_RESPONSE)
    sent: Final = {"input": [{"role": "user", "content": "Where is order 4411?"}, *items], "questions": [_PREDICATE]}

    response: Final = client.post("/v1/decisions", json={"model": "decider", **sent})

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {"model": "gpt-6-luna", **sent}


@pytest.mark.parametrize(
    ("path", "call_type"),
    [
        ("/v1/decisions", "adecisions"),
        ("/v1/systemone", "asystemone"),
        ("/v1beta/decisions", "asystemone"),
        ("/v1/extraction", "aextraction"),
    ],
)
def test_an_invalid_body_logs_the_route_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    path: str,
    call_type: str,
) -> None:
    response: Final = admin_proxy_client.post(path, json={"model": 123})

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)


class _SpendRowRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: Final[list[SpendLogsPayload]] = []  # mutable-ok: collects the rows the callbacks build

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.rows.append(
            get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time)
        )

    async def update_database(
        self,
        *,
        kwargs: dict[str, object],
        completion_response: object,
        start_time: datetime,
        end_time: datetime,
        **_: object,
    ) -> None:
        self.rows.append(
            get_logging_payload(
                kwargs=kwargs, response_obj=completion_response, start_time=start_time, end_time=end_time
            )
        )


@pytest.mark.parametrize("upstream_status", (200, 400))
@pytest.mark.parametrize(
    ("endpoint", "request_body"),
    (
        ("/v1/systemone", _REQUEST),
        ("/systemone", _REQUEST),
        ("/v1/decisions", _OPENAI_FORMAT_REQUEST),
        ("/decisions", _OPENAI_FORMAT_REQUEST),
        ("/v1/extraction", _EXTRACTION_REQUEST),
        ("/extraction", _EXTRACTION_REQUEST),
    ),
)
def test_the_spend_row_of_a_routed_request_names_the_session_and_client_the_proxy_saw(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    request_body: Mapping[str, object],
    upstream_status: int,
) -> None:
    recorder: Final = _SpendRowRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder, ProxyDBLogger(spend_writer=lambda: recorder)])
    monkeypatch.setitem(litellm.proxy.proxy_server.general_settings, "missing_session_id", "omit")
    if "extraction" in endpoint:
        _route_invoice_reader_to_clairic(monkeypatch)
        upstream: Final = respx_mock.post(_CLAIRIC_UPSTREAM)
        answer: Final[Mapping[str, object]] = {"result": _CLAIRIC_RESULT, "success": True}
    else:
        upstream = respx_mock.post("https://api.perplexity.ai/v1/decisions")
        answer = _RESPONSE if request_body is _REQUEST else _SYSTEMONE_ANSWERS_FOR_OPENAI_REQUEST
    upstream.respond(upstream_status, json=answer if upstream_status == 200 else {"error": {"message": "rejected"}})

    response: Final = client.post(
        endpoint,
        json=request_body,
        headers={"user-agent": "billing-agent/2.0", "x-litellm-session-id": "refund-conversation"},
    )

    assert response.status_code == upstream_status, response.text
    (row,) = recorder.rows
    metadata: Final = json.loads(row["metadata"])
    assert (row["session_id"], metadata["user_agent"], metadata["requester_ip_address"]) == (
        "refund-conversation",
        "billing-agent/2.0",
        "testclient",
    )


_GOOGLE_INPUT: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "text", "text": "A mug arrived with a crack along the handle."},
    {"type": "image", "data": "AA==", "mime_type": "image/png"},
    {"type": "text", "text": "The customer asks for a refund."},
)
_GOOGLE_STATE: Final = "A mug arrived with a crack along the handle.\n\nThe customer asks for a refund."
_GOOGLE_QUESTIONS: Final[Mapping[str, object]] = {
    "damaged": {
        "type": "noul",
        "instructions": "Is the item damaged?",
        "criteria": {"true_description": "Broken", "false_description": "Intact"},
    },
    "action": {
        "type": "choice",
        "instructions": [{"type": "text", "text": "What should support do?"}],
        "criteria": {"refund": "Damaged on arrival", "deny": "No damage"},
    },
    "severity": {"type": "score", "instructions": "How bad is it?", "criteria": ["None", "Minor", "Severe"]},
}
_GOOGLE_CHOICE_QUESTION: Final[Mapping[str, object]] = {
    "type": "choice",
    "instructions": "What should support do?",
    "criteria": {"refund": "Damaged on arrival", "deny": "No damage"},
}
_GEMINI_ANSWERS: Final[Mapping[str, object]] = {
    "damaged": {"type": "noul", "noul": 0.97, "confidence": 0.97},
    "action": {
        "type": "choice",
        "choice": "refund",
        "confidence": 0.9,
        "probabilities": {"refund": 0.9, "deny": 0.1},
    },
    "severity": {
        "type": "score",
        "score": 0.6,
        "confidence": 0.5,
        "legend": {"0": "None", "1": "Minor", "2": "Severe"},
        "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
    },
}
_GEMINI_USAGE: Final[Mapping[str, object]] = {
    "total_input_tokens": 1158,
    "total_output_tokens": 0,
    "total_tokens": 1158,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 69}, {"modality": "image", "tokens": 1089}],
}
_GEMINI_DECISIONS_URL: Final = "https://generativelanguage.googleapis.com/v1beta/decisions"


def _route_decider_to_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    _route_decider_to(monkeypatch, {"model": "gemini/gemini-decision-2", "api_key": "test-key"})


@pytest.mark.parametrize(
    ("gemini_answer", "input_tokens"),
    (
        ({"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}, 1158),
        (
            {
                "prompt_feedback": {"block_reason": "SAFETY", "block_reason_message": "The input was blocked"},
                "usage": {"total_input_tokens": 40, "total_output_tokens": 0, "total_tokens": 40},
            },
            40,
        ),
    ),
    ids=("answered", "blocked"),
)
def test_a_google_genai_request_reaches_a_gemini_deployment_and_returns_googles_answer(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    gemini_answer: Mapping[str, object],
    input_tokens: int,
) -> None:
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(json=gemini_answer)

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": _GOOGLE_INPUT, "questions": _GOOGLE_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    assert response.json() == gemini_answer
    assert upstream.calls[0].request.headers["x-goog-api-key"] == "test-key"
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "gemini-decision-2",
        "input": list(_GOOGLE_INPUT),
        "questions": _GOOGLE_QUESTIONS,
    }
    expected_cost: Final = input_tokens * float(litellm.model_cost["gemini/gemini-decision-2"]["input_cost_per_token"])
    assert expected_cost > 0
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)


_PPLX_LEGEND: Final = {"0": "None", "1": "Minor", "2": "Severe"}
_PPLX_GOOGLE_ANSWER: Final[Mapping[str, object]] = {
    "model": "pplx-decider-v1-27b",
    "answers": {
        "damaged": {"type": "noul", "noul": 0.2},
        "action": {
            "type": "choice",
            "choice": "deny",
            "confidence": 0.7,
            "probabilities": {"refund": 0.3, "deny": 0.7},
        },
        "severity": {
            "type": "score",
            "score": 0.1,
            "confidence": 0.75,
            "legend": _PPLX_LEGEND,
            "probabilities": {"0": 0.8, "1": 0.15, "2": 0.05},
        },
    },
    "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
}


def test_a_google_genai_request_to_a_non_google_deployment_is_translated_both_ways(
    client: TestClient, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_PPLX_GOOGLE_ANSWER)

    response: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_GOOGLE_INPUT[0], _GOOGLE_INPUT[2]], "questions": _GOOGLE_QUESTIONS},
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {
        "model": "pplx-decider-v1-27b",
        "state": _GOOGLE_STATE,
        "questions": {
            "damaged": {"type": "noul", "instructions": "Is the item damaged?", "criteria": {"true": "Broken", "false": "Intact"}},
            "action": _GOOGLE_CHOICE_QUESTION,
            "severity": _GOOGLE_QUESTIONS["severity"],
        },
    }
    assert response.json() == {
        "answers": {
            "damaged": {"type": "noul", "noul": 0.2, "confidence": pytest.approx(0.8)},
            "action": {
                "type": "choice",
                "choice": "deny",
                "probabilities": {"refund": 0.3, "deny": 0.7},
                "confidence": 0.7,
            },
            "severity": {
                "type": "score",
                "score": 0.1,
                "legend": _PPLX_LEGEND,
                "probabilities": {"0": 0.8, "1": 0.15, "2": 0.05},
                "confidence": 0.75,
            },
        },
        "usage": {
            "total_input_tokens": _INPUT_TOKENS,
            "total_output_tokens": _OUTPUT_TOKENS,
            "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }


_BLOCKS_ONLY_GEMINI_TAKES: Final = pytest.mark.parametrize(
    ("unsupported_block", "named"),
    (
        ({"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"}, "parameters: ['documents']"),
        (
            {"type": "text", "text": "Photo taken at delivery.", "annotations": [{"type": "url_citation"}]},
            "text block field `annotations`",
        ),
        (
            {"type": "audio", "uri": "https://example.com/call.mp3", "mime_type": "audio/mpeg"},
            "audio block without `data`",
        ),
    ),
    ids=("document", "block_field", "audio_uri"),
)


@_BLOCKS_ONLY_GEMINI_TAKES
def test_a_google_block_other_providers_cannot_take_reaches_gemini_as_sent(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    unsupported_block: Mapping[str, object],
    named: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_GOOGLE_INPUT[0], unsupported_block], "questions": _GOOGLE_QUESTIONS},
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content)["input"] == [_GOOGLE_INPUT[0], unsupported_block]


_PDF_BLOCK: Final = {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"}
_AUDIO_URI_BLOCK: Final = {"type": "audio", "uri": "https://example.com/call.mp3", "mime_type": "audio/mpeg"}
_EMAIL_INPUT: Final = ({"type": "text", "text": _EMAIL_STATE}, _GOOGLE_INPUT[1], _PDF_BLOCK, _GOOGLE_INPUT[2])
_EMAIL_QUESTIONS: Final[Mapping[str, object]] = {
    **_GOOGLE_QUESTIONS,
    "action": {**_GOOGLE_CHOICE_QUESTION, "instructions": [{"type": "text", "text": f"Reply to {_EMAIL_STATE}"}]},
}


@pytest.mark.parametrize(
    ("guardrail_email", "sent"),
    (
        (
            "billing@acme.example",
            {
                "input": [{"type": "text", "text": _MASKED_EMAIL_STATE}, _GOOGLE_INPUT[1], _PDF_BLOCK, _GOOGLE_INPUT[2]],
                "questions": {
                    **_GOOGLE_QUESTIONS,
                    "action": {
                        **_GOOGLE_CHOICE_QUESTION,
                        "instructions": [{"type": "text", "text": f"Reply to {_MASKED_EMAIL_STATE}"}],
                    },
                },
            },
        ),
        ("nobody@example.com", {"input": list(_EMAIL_INPUT), "questions": _EMAIL_QUESTIONS}),
    ),
    ids=("masked", "untouched"),
)
def test_a_guardrail_masks_the_google_request_gemini_gets_in_place(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    guardrail_email: str,
    sent: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "callbacks", [_RequestEmailMasker(guardrail_email)])
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": _EMAIL_INPUT, "questions": _EMAIL_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**sent, "model": "gemini-decision-2"}


def test_a_guardrail_masks_the_google_request_before_it_is_translated_for_another_provider(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RequestEmailMasker("billing@acme.example")])
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_PPLX_GOOGLE_ANSWER)

    response: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_EMAIL_INPUT[0], _EMAIL_INPUT[3]], "questions": _EMAIL_QUESTIONS},
    )

    assert response.status_code == 200, response.text
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert (sent["state"], sent["questions"]["action"]["instructions"]) == (
        f"{_MASKED_EMAIL_STATE}\n\n{_GOOGLE_INPUT[2]['text']}",
        f"Reply to {_MASKED_EMAIL_STATE}",
    )


class _StateRewriter(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "state": str(data["state"]).upper()}


def test_a_hook_that_rewrites_the_translated_request_names_itself_in_the_400_for_a_gemini_only_block(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "callbacks", [_StateRewriter()])
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_GOOGLE_INPUT[0], _AUDIO_URI_BLOCK], "questions": _GOOGLE_QUESTIONS},
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"].startswith(
        "litellm.UnsupportedParamsError: A proxy hook changed this request, so the proxy has to translate it for gemini"
    )
    assert not upstream.called


class _DocumentAdder(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "documents": ["https://files.example.com/added.pdf"]}


@pytest.mark.parametrize(
    ("hook", "google_input", "document"),
    (
        (_DocumentAdder(), [_GOOGLE_INPUT[0]], {"uri": "https://files.example.com/added.pdf"}),
        (_StateRewriter(), [_GOOGLE_INPUT[0], _PDF_BLOCK], {"data": _PDF_BLOCK["data"]}),
    ),
    ids=("hook_adds_a_document", "hook_changes_a_request_with_a_document"),
)
def test_gemini_gets_the_documents_of_a_google_request_a_hook_changed(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    hook: CustomLogger,
    google_input: list[Mapping[str, object]],
    document: Mapping[str, str],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": google_input, "questions": _GOOGLE_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    sent_documents: Final = [
        part for part in json.loads(upstream.calls[0].request.content)["input"] if part["type"] == "document"
    ]
    assert sent_documents == [{"type": "document", **document, "mime_type": "application/pdf"}]


class _EmailForwarder(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "state": f"{data['state']} Forwarded by billing@acme.example"}


def test_a_guardrail_after_a_hook_masks_the_request_the_hook_wrote(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_EmailForwarder(), _RequestEmailMasker("billing@acme.example")])
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": [_GOOGLE_INPUT[0]], "questions": _GOOGLE_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    sent: Final = upstream.calls[0].request.content.decode()
    assert "Forwarded by [EMAIL]" in sent
    assert "billing@acme.example" not in sent


def test_a_blocked_gemini_reply_to_a_google_request_a_hook_changed_returns_its_prompt_feedback(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked: Final = {
        "prompt_feedback": {"block_reason": "SAFETY", "block_reason_message": "The input was blocked"},
        "usage": {"total_input_tokens": 40, "total_output_tokens": 0, "total_tokens": 40},
    }
    monkeypatch.setattr(litellm, "callbacks", [_StateRewriter()])
    _route_decider_to_gemini(monkeypatch)
    respx_mock.post(_GEMINI_DECISIONS_URL).respond(json=blocked)

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": [_GOOGLE_INPUT[0]], "questions": _GOOGLE_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    assert response.json() == blocked


def test_gemini_gets_more_images_than_the_proxy_caps_a_system_one_request_at_when_they_come_in_googles_format(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )
    images: Final = [_GOOGLE_INPUT[1]] * 17

    systemone: Final = client.post(
        "/v1/systemone",
        json={
            "model": "decider",
            "state": _GOOGLE_STATE,
            "questions": {"damaged": {"type": "noul", "instructions": "Is the item damaged?"}},
            "images": [{"content_type": "image/png", "base64": "AA=="}] * 17,
        },
    )
    google: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_GOOGLE_INPUT[0], *images], "questions": _GOOGLE_QUESTIONS},
    )

    assert systemone.status_code == 400, systemone.text
    assert google.status_code == 200, google.text
    assert json.loads(upstream.calls[0].request.content)["input"] == [_GOOGLE_INPUT[0], *images]


def test_the_spend_log_stores_the_google_request_text_once(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _SpendRowRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setitem(litellm.proxy.proxy_server.general_settings, "store_prompts_in_spend_logs", True)
    _route_decider_to_gemini(monkeypatch)
    respx_mock.post(_GEMINI_DECISIONS_URL).respond(json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE})

    response: Final = client.post(
        "/v1beta/decisions", json={"model": "decider", "input": [_GOOGLE_INPUT[0]], "questions": _GOOGLE_QUESTIONS}
    )

    assert response.status_code == 200, response.text
    (row,) = recorder.rows
    assert row["proxy_server_request"].count(str(_GOOGLE_INPUT[0]["text"])) == 1


@_BLOCKS_ONLY_GEMINI_TAKES
@pytest.mark.parametrize("drop_flag", ("drop_params", "best_effort", "deployment"))
def test_a_google_block_the_proxy_cannot_send_elsewhere_is_a_400_unless_drop_params_drops_it(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    unsupported_block: Mapping[str, object],
    named: str,
    drop_flag: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_PPLX_GOOGLE_ANSWER)
    request: Final = {"model": "decider", "input": [_GOOGLE_INPUT[0], unsupported_block], "questions": _GOOGLE_QUESTIONS}

    rejected: Final = client.post("/v1beta/decisions", json=request)

    assert rejected.status_code == 400, rejected.text
    assert named in rejected.json()["error"]["message"]
    assert not upstream.called

    if drop_flag == "deployment":
        _route_decider_to(
            monkeypatch, {"model": "perplexity/pplx-decider-v1-27b", "api_key": "test-key", "drop_params": True}
        )
    dropped: Final = client.post(
        "/v1beta/decisions", json=request if drop_flag == "deployment" else {**request, drop_flag: True}
    )

    assert dropped.status_code == 200, dropped.text
    sent: Final = json.loads(upstream.calls[0].request.content)
    expected_state: Final = "\n\n".join(
        block["text"] for block in (_GOOGLE_INPUT[0], unsupported_block) if block["type"] == "text"
    )
    assert (sent["state"], "audio" in sent, "documents" in sent) == (expected_state, False, False)


@pytest.mark.parametrize(
    "gcs_block",
    (
        {"type": "image", "uri": "gs://private-bucket/photo.png", "mime_type": "image/png"},
        {"type": "document", "uri": "gs://private-bucket/contract.pdf", "mime_type": "application/pdf"},
        {"type": "video", "uri": "gs://private-bucket/clip.mp4", "mime_type": "video/mp4"},
    ),
    ids=("image", "document", "video"),
)
@pytest.mark.parametrize("drop_flag", ("drop_params", "best_effort", "deployment"))
def test_a_google_block_with_a_non_http_uri_never_reaches_gemini(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    gcs_block: Mapping[str, object],
    drop_flag: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )
    request: Final = {"model": "decider", "input": [_GOOGLE_INPUT[0], gcs_block], "questions": _GOOGLE_QUESTIONS}

    rejected: Final = client.post("/v1beta/decisions", json=request)

    assert rejected.status_code == 400, rejected.text
    assert not upstream.called

    if drop_flag == "deployment":
        _route_decider_to(
            monkeypatch, {"model": "gemini/gemini-decision-2", "api_key": "test-key", "drop_params": True}
        )
    dropped: Final = client.post(
        "/v1beta/decisions", json=request if drop_flag == "deployment" else {**request, drop_flag: True}
    )

    assert dropped.status_code == 200, dropped.text
    assert json.loads(upstream.calls[0].request.content)["input"] == [_GOOGLE_INPUT[0]]


@pytest.mark.parametrize(
    "document_block",
    (
        {"type": "document", "data": "aGVsbG8=", "mime_type": "text/plain"},
        {"type": "document", "data": "JVBERi0="},
    ),
    ids=("not_a_pdf", "no_mime_type"),
)
@pytest.mark.parametrize("drops_params", (False, True), ids=("strict", "drop_params"))
def test_a_google_document_block_system_one_cannot_take_never_reaches_gemini(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    document_block: Mapping[str, object],
    drops_params: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drops_params)
    _route_decider_to_gemini(monkeypatch)
    upstream: Final = respx_mock.post(_GEMINI_DECISIONS_URL).respond(
        json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE}
    )

    response: Final = client.post(
        "/v1beta/decisions",
        json={"model": "decider", "input": [_GOOGLE_INPUT[0], document_block], "questions": _GOOGLE_QUESTIONS},
    )

    assert response.status_code == 400, response.text
    assert "documents" in response.json()["error"]["message"]
    assert not upstream.called


class _LoggedKwargsRecorder(CustomLogger):
    def __init__(self, opt_out: str) -> None:
        super().__init__(
            turn_off_message_logging=opt_out == "turn_off_message_logging", message_logging=opt_out != "message_logging"
        )
        self.logged: Final[list[dict[str, str]]] = []  # mutable-ok: collects what each success event hands the callback

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged.append(
            {
                "kwargs": str(kwargs),
                "litellm_params": str(kwargs.get("litellm_params")),
                "standard_logging_object": str(kwargs.get("standard_logging_object")),
            }
        )


_PROMPT_SECRET: Final = "order-7731-for-jane.doe@example.com-arrived-cracked"
_DECISIONS_PROMPT_REQUESTS: Final = pytest.mark.parametrize(
    ("endpoint", "request_body", "upstream"),
    (
        (
            "/v1beta/decisions",
            {"model": "decider", "input": [{"type": "text", "text": _PROMPT_SECRET}], "questions": _GOOGLE_QUESTIONS},
            "gemini",
        ),
        ("/v1/systemone", {**_REQUEST, "state": _PROMPT_SECRET}, "perplexity"),
        (
            "/v1/systemone",
            {
                "model": "decider",
                "state": "Is the item in this delivery note damaged?",
                "questions": {"damaged": {"type": "noul", "instructions": "Is the item damaged?"}},
                "documents": [f"https://files.example.com/{_PROMPT_SECRET}.pdf"],
            },
            "gemini",
        ),
    ),
    ids=("google", "systemone", "systemone_document"),
)


def _logged_decisions_call(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    request_body: Mapping[str, object],
    upstream: str,
    opt_out: str,
) -> Mapping[str, str]:
    recorder: Final = _LoggedKwargsRecorder(opt_out)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "turn_off_message_logging", opt_out == "proxy")
    if upstream == "gemini":
        _route_decider_to_gemini(monkeypatch)
        respx_mock.post(_GEMINI_DECISIONS_URL).respond(json={"answers": _GEMINI_ANSWERS, "usage": _GEMINI_USAGE})
    else:
        respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(json=_RESPONSE)

    response: Final = client.post(endpoint, json=request_body)

    assert response.status_code == 200, response.text
    (logged,) = recorder.logged
    return logged


def test_callbacks_and_the_spend_row_never_receive_the_field_names_a_decisions_caller_sent(
    client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged_kwargs: Final = _LoggedKwargsRecorder("none")
    spend_rows: Final = _SpendRowRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [logged_kwargs, spend_rows, ProxyDBLogger(spend_writer=lambda: spend_rows)]
    )
    upstream: Final = _route_decider_to_openai(monkeypatch, respx_mock)
    request_body: Final = _native_request(litellm_qa_unknown_field={"depth": 2})

    response: Final = client.post("/v1/decisions", json=request_body)

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls[0].request.content) == {**request_body, "model": "gpt-6-luna"}
    (logged,) = logged_kwargs.logged
    assert "caller_fields" not in logged["kwargs"]
    assert spend_rows.rows
    assert not [row for row in spend_rows.rows if "caller_fields" in json.dumps(row, default=str)]


@pytest.mark.parametrize("opt_out", ("proxy", "message_logging"))
@_DECISIONS_PROMPT_REQUESTS
def test_a_callback_with_message_logging_off_never_receives_the_decisions_input(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    request_body: Mapping[str, object],
    upstream: str,
    opt_out: str,
) -> None:
    logged: Final = _logged_decisions_call(client, respx_mock, monkeypatch, endpoint, request_body, upstream, opt_out)

    assert _PROMPT_SECRET not in logged["kwargs"]


@_DECISIONS_PROMPT_REQUESTS
def test_a_callback_that_turns_off_message_logging_gets_redacted_decisions_params_and_payload(
    client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    request_body: Mapping[str, object],
    upstream: str,
) -> None:
    logged: Final = _logged_decisions_call(
        client, respx_mock, monkeypatch, endpoint, request_body, upstream, "turn_off_message_logging"
    )

    assert _PROMPT_SECRET not in logged["litellm_params"]
    assert _PROMPT_SECRET not in logged["standard_logging_object"]
