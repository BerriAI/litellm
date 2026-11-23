from __future__ import annotations

import asyncio
import gzip
import json
import random
import sys
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final, Literal

import pytest
import respx
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from starlette.routing import Match

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.decisions_pricing import apply_decisions_pricing
from litellm.proxy._lazy_features import LAZY_FEATURES, LazyFeature, attach_lazy_features
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.decisions_endpoints.endpoints import decisions, router, systemone
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder
from litellm.proxy.proxy_server import (
    app,
    cleanup_router_config_variables,
    hash_token,
    initialize,
)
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
    assert body["model"] == _SYSTEMONE_ANSWERS_FOR_OPENAI_REQUEST["model"]
    assert body["answers"] == _OPENAI_FORMAT_ANSWERS
    assert body["usage"] == {
        "input_tokens": _INPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": _OUTPUT_TOKENS,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
    }
    assert float(response.headers["x-litellm-response-cost"]) > 0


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
    ),
)
def test_swagger_documents_the_request_format_and_response_of_each_decisions_route(
    decisions_openapi: dict[str, object],
    path: str,
    body_adapter: TypeAdapter[DecisionsRequestBody] | TypeAdapter[OpenAIDecisionRequestBody],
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
                "model_info": {"mode": "evaluation"},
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
                "model_info": {"mode": "evaluation"},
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
    claim: Final = {"proxy_server_request": {"caller_fields": claimed}, "_litellm_caller_fields": claimed}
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
        _QUESTIONS_ONLY_OPENAI_CAN_TAKE["129_questions"],
        [{**_PREDICATE, "instructions": []}],
    ),
    ids=("map", "unknown_type", "string", "empty", "129_questions", "empty_instructions"),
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
