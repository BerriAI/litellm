from __future__ import annotations

import json
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.opencode.decisions.transformation import OpenCodeGoDecisionsConfig
from litellm.types.decisions import NoulAnswer, OpenAIPredicateAnswer
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

_DECISIONS_URL: Final = "https://opencode.ai/inference/openai/v1/decisions"
_MODEL: Final = "opencode_go/glm-5.3"
_UPSTREAM_MODEL: Final = "glm-5.3"
_QUESTIONS: Final = ({"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"},)
_UPSTREAM_RESPONSE: Final = {
    "model": _UPSTREAM_MODEL,
    "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
    "usage": {
        "input_tokens": 367,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 3,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 370,
    },
}
_OPENCODE_CREDENTIAL_VARS: Final = (
    "OPENCODE_API_KEY",
    "OPENCODE_GO_API_KEY",
    "OPENCODE_API_BASE",
    "OPENCODE_GO_API_BASE",
)
_OPENAI_CREDENTIAL_VARS: Final = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE")
_OPENAI_DECISIONS_URLS: Final = ("https://api.openai.com/v1/decisions", "https://openai-base.example/v1/decisions")


@pytest.fixture(autouse=True)
def _clean_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_OPENCODE_CREDENTIAL_VARS, *_OPENAI_CREDENTIAL_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
async def test_opencode_go_decisions_posts_to_the_openai_compatible_inference_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "opencode-env-key")
    route: Final = respx_mock.post(_DECISIONS_URL).respond(json=_UPSTREAM_RESPONSE)

    response: Final = await litellm.adecisions(
        model=_MODEL,
        input="The package arrived broken.",
        questions=list(_QUESTIONS),
    )

    assert route.called
    assert len(respx_mock.calls) == 1
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer opencode-env-key"
    assert json.loads(request.content) == {
        "model": _UPSTREAM_MODEL,
        "input": "The package arrived broken.",
        "questions": list(_QUESTIONS),
    }
    assert response._hidden_params["custom_llm_provider"] == "opencode_go"
    answer: Final = response.answers[0]
    assert isinstance(answer, OpenAIPredicateAnswer)
    assert answer.probability == 0.9


@pytest.mark.asyncio
async def test_opencode_go_systemone_requests_use_the_same_decisions_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "opencode-go-env-key")
    route: Final = respx_mock.post(_DECISIONS_URL).respond(json=_UPSTREAM_RESPONSE)

    response: Final = await litellm.asystemone(
        model=_MODEL,
        state="The package arrived broken.",
        questions={"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    )

    assert route.called
    request: Final = respx_mock.calls[0].request
    assert request.headers["authorization"] == "Bearer opencode-go-env-key"
    assert json.loads(request.content) == {
        "model": _UPSTREAM_MODEL,
        "input": "The package arrived broken.",
        "questions": list(_QUESTIONS),
    }
    answer: Final = response.answers["is_defect"]
    assert isinstance(answer, NoulAnswer)
    assert answer.noul == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("key_var", ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"))
async def test_opencode_go_decisions_never_send_the_openai_key_to_opencode(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    key_var: str,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-base.example/v1")
    monkeypatch.setenv(key_var, "opencode-env-key")
    openai_routes: Final = tuple(
        respx_mock.post(url).respond(json=_UPSTREAM_RESPONSE) for url in _OPENAI_DECISIONS_URLS
    )
    route: Final = respx_mock.post(_DECISIONS_URL).respond(json=_UPSTREAM_RESPONSE)

    await litellm.adecisions(
        model=_MODEL,
        input="The package arrived broken.",
        questions=list(_QUESTIONS),
    )

    assert route.called
    assert respx_mock.calls[0].request.headers["authorization"] == "Bearer opencode-env-key"
    assert not any(openai_route.called for openai_route in openai_routes)


@pytest.mark.asyncio
async def test_opencode_go_without_an_opencode_key_never_borrows_the_openai_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-base.example/v1")
    respx_mock.post(_DECISIONS_URL).respond(json=_UPSTREAM_RESPONSE)

    with pytest.raises(litellm.AuthenticationError, match="Missing API key for Decisions provider 'opencode_go'"):
        await litellm.adecisions(
            model=_MODEL,
            input="The package arrived broken.",
            questions=list(_QUESTIONS),
        )

    assert len(respx_mock.calls) == 0


def test_opencode_go_is_a_registered_decisions_provider() -> None:
    config: Final = ProviderConfigManager.get_provider_decisions_config(
        model="glm-5.3", provider=LlmProviders.OPENCODE_GO
    )
    assert isinstance(config, OpenCodeGoDecisionsConfig)
    assert config.path == "/inference/openai/v1/decisions"
    assert config.get_complete_url("https://opencode.ai", "glm-5.3") == _DECISIONS_URL


def test_opencode_go_resolve_api_base_normalizes_the_injected_chat_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENCODE_GO_API_BASE", raising=False)
    monkeypatch.delenv("OPENCODE_API_BASE", raising=False)
    config: Final = OpenCodeGoDecisionsConfig()

    # get_llm_provider injects go_api_base(...) (the chat endpoint) as the api_base
    assert config.resolve_api_base("https://opencode.ai/inference/go/openai/v1") == "https://opencode.ai"
    assert config.resolve_api_base("https://opencode.ai") == "https://opencode.ai"
    assert config.resolve_api_base("https://self-hosted.example") == "https://self-hosted.example"


def test_opencode_go_resolve_api_key_ignores_openai_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    config: Final = OpenCodeGoDecisionsConfig()

    assert config.resolve_api_key(None) is None
    assert config.resolve_api_key("caller-key") == "caller-key"


def test_opencode_go_resolve_credential_returns_the_resolved_key() -> None:
    config: Final = OpenCodeGoDecisionsConfig()

    assert config.resolve_credential("resolved-key", "https://opencode.ai", {}) == "resolved-key"
