from typing import Final

import httpx
import pytest

from litellm.llms.base_llm.decisions.transformation import (
    ir_to_systemone_response,
    systemone_request_to_ir,
)
from litellm.llms.nvidia_nim.decisions.transformation import (
    NvidiaNimDecisionsConfig,
)
from litellm.types.decisions import DecisionsRequestBody
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


_MODEL: Final = "nvidia/nemotron-3.5-decision-8b"
_PROVIDER: Final = "nvidia_nim"
_BASE: Final = "https://integrate.api.nvidia.com/v1"
_ENDPOINT: Final = f"{_BASE}/systemone"

_REQUEST: Final = {
    "state": "Implement a Java REST API",
    "questions": {
        "task_type": {
            "type": "choice",
            "instructions": "Classify the task",
            "criteria": {
                "coding": "Software development",
                "other": "Other tasks",
            },
        },
    },
}


def test_registered_provider_routes_to_nvidia_systemone() -> None:
    config: Final = ProviderConfigManager.get_provider_decisions_config(
        model=_MODEL,
        provider=LlmProviders.NVIDIA_NIM,
    )

    assert config is not None
    assert config.get_default_api_base() == _BASE
    assert config.get_complete_url(_BASE, _MODEL) == _ENDPOINT


@pytest.mark.parametrize(
    "api_base",
    (_BASE, f"{_BASE}/"),
)
def test_nvidia_systemone_url(api_base: str) -> None:
    config: Final = NvidiaNimDecisionsConfig()

    assert config.get_complete_url(api_base, _MODEL) == _ENDPOINT


def test_nvidia_request_preserves_model_state_and_questions() -> None:
    config: Final = NvidiaNimDecisionsConfig()
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(_REQUEST)
    )

    body: Final = config.transform_decisions_request(
        _MODEL, request, _PROVIDER
    )

    assert body == {"model": _MODEL, **_REQUEST}


def test_nvidia_response_preserves_decision_and_usage() -> None:
    config: Final = NvidiaNimDecisionsConfig()
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(_REQUEST)
    )

    payload: Final = {
        "object": "structured_decision",
        "model": _MODEL,
        "answers": {
            "task_type": {
                "type": "choice",
                "choice": "coding",
                "confidence": 0.99,
                "probabilities": {
                    "coding": 0.99,
                    "other": 0.01,
                },
            },
        },
        "usage": {
            "input_tokens": 141,
            "output_tokens": 1,
        },
    }

    parsed: Final = config.transform_decisions_response(
        _MODEL,
        _PROVIDER,
        httpx.Response(200, json=payload),
        request,
    )

    response: Final = ir_to_systemone_response(
        parsed, request
    ).model_dump(mode="json")

    assert response["model"] == _MODEL
    assert response["answers"] == payload["answers"]
    assert response["usage"]["input_tokens"] == 141
    assert response["usage"]["output_tokens"] == 1


def test_nvidia_connection_reads_provider_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "synthetic-nvidia-key")
    monkeypatch.setenv("NVIDIA_NIM_API_BASE", _BASE)

    connection: Final = NvidiaNimDecisionsConfig().connection(
        None, None
    )

    assert connection.api_base == _BASE
    assert connection.api_key == "synthetic-nvidia-key"


def test_explicit_nvidia_key_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "environment-key")

    connection: Final = NvidiaNimDecisionsConfig().connection(
        _BASE, "explicit-key"
    )

    assert connection.api_base == _BASE
    assert connection.api_key == "explicit-key"
