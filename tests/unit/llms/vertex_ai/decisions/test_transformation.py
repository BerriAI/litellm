import json
from typing import Final
from uuid import uuid4

import google.auth
import pytest
import respx
from google.auth.credentials import Credentials

import litellm
from litellm.types.decisions import NoulAnswer, OpenAIPredicateAnswer

_MODEL: Final = "vertex_ai/gemini-decision-2"
_QUESTION: Final = "Is the item damaged?"
_TEXT: Final = "The mug arrived cracked."
_ANSWER: Final = 0.92
_TOKENS: Final = 81


class _Credentials(Credentials):
    def refresh(self, request: object) -> None:
        self.token = uuid4().hex


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> _Credentials:
    creds: Final = _Credentials()
    monkeypatch.setattr(google.auth, "default", lambda scopes: (creds, "default-project"))
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", uuid4().hex)
    monkeypatch.setenv("GEMINI_API_BASE", "https://example.invalid")
    return creds


def _endpoint(router: respx.MockRouter, host: str, project: str, location: str) -> respx.Route:
    return router.post(f"https://{host}/v1beta1/projects/{project}/locations/{location}/decisions").respond(
        json={
            "answers": {"damage": {"type": "noul", "noul": _ANSWER, "confidence": _ANSWER}},
            "usage": {"total_input_tokens": _TOKENS, "total_output_tokens": 0},
        }
    )


def test_vertex_decisions_translates_openai_questions_and_uses_adc(
    credentials: _Credentials, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    project: Final = f"test-{uuid4().hex[:12]}"
    monkeypatch.setenv("VERTEXAI_PROJECT", project)
    route: Final = _endpoint(respx_mock, "aiplatform.googleapis.com", project, "global")

    response: Final = litellm.decisions(
        model=_MODEL,
        input=_TEXT,
        questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
        extra_headers={"X-Goog-Api-Key": uuid4().hex, "x-goog-user-project": "other", "X-Trace": "trace"},
    )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {credentials.token}"
    assert request.headers["x-goog-user-project"] == project
    assert request.headers["x-trace"] == "trace"
    assert "x-goog-api-key" not in request.headers
    assert json.loads(request.content) == {
        "model": _MODEL.removeprefix("vertex_ai/"),
        "input": [{"type": "text", "text": _TEXT}],
        "questions": {"damage": {"type": "noul", "instructions": _QUESTION}},
    }
    assert response.answers == (OpenAIPredicateAnswer(name="damage", probability=_ANSWER),)
    assert response.usage.input_tokens == _TOKENS
    assert response._hidden_params["response_cost"] == pytest.approx(
        _TOKENS * litellm.model_cost[_MODEL]["input_cost_per_token"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ("eu", "us"))
async def test_vertex_systemone_uses_the_deployment_location_for_routing_and_cost(
    location: str, credentials: _Credentials, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setenv("VERTEXAI_LOCATION", "global")
    project: Final = f"test-{uuid4().hex[:12]}"
    route: Final = _endpoint(respx_mock, f"aiplatform.{location}.rep.googleapis.com", project, location)

    response: Final = await litellm.asystemone(
        model=_MODEL,
        state=_TEXT,
        questions={"damage": {"type": "noul", "instructions": _QUESTION}},
        vertex_project=project,
        vertex_location=location,
    )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {credentials.token}"
    assert response.model == _MODEL
    assert response.answers["damage"] == NoulAnswer(type="noul", noul=_ANSWER, confidence=_ANSWER)
    assert response.usage is not None and response.usage.input_tokens == _TOKENS
    rates: Final = litellm.model_cost[_MODEL]
    assert response._hidden_params["response_cost"] == pytest.approx(
        _TOKENS * rates["input_cost_per_token"] * rates["regional_endpoint_uplift_multiplier"]
    )


@pytest.mark.parametrize(
    ("param", "value"),
    (
        ("api_base", "https://example.invalid"),
        ("base_url", "https://example.invalid"),
        ("vertex_project", "bad/project"),
        ("vertex_location", "bad location"),
    ),
)
def test_vertex_decisions_rejects_invalid_destinations_before_authentication(
    param: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERTEXAI_PROJECT", "test-project")
    with pytest.raises(litellm.BadRequestError, match="api_base" if param == "base_url" else param):
        litellm.decisions(
            model=_MODEL,
            input=_TEXT,
            questions=[{"type": "predicate", "instructions": _QUESTION}],
            **{param: value},
        )


def test_vertex_decisions_reports_how_to_supply_the_missing_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERTEXAI_PROJECT", raising=False)
    monkeypatch.setattr(litellm, "vertex_project", None)
    with pytest.raises(litellm.BadRequestError, match="VERTEXAI_PROJECT"):
        litellm.systemone(model=_MODEL, state=_TEXT, questions={"damage": {"type": "noul", "instructions": _QUESTION}})
