import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.github_copilot.decisions.transformation import (
    GithubCopilotDecisionsConfig,
    GithubCopilotSystemOneDecisionsConfig,
)
from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

COPILOT_USER_URL: Final = "https://api.github.com/copilot_internal/user"
TENANT_API: Final = "https://api.tenant.githubcopilot.com"
OPENAI_ROUTE: Final = f"{TENANT_API}/v1/decisions"
SYSTEMONE_ROUTE: Final = f"{TENANT_API}/v1/systemone"
OPENAI_MODEL: Final = "test-openai-decider"
SYSTEMONE_MODEL: Final = "test-systemone-decider"
UNMAPPED_MODEL: Final = "test-unmapped-decider"
OPENAI_ANSWER: Final = {
    "model": OPENAI_MODEL,
    "answers": [{"type": "predicate", "name": "is_bug", "probability": 0.92}],
    "usage": {"input_tokens": 165, "output_tokens": 0, "total_tokens": 165},
}
SYSTEMONE_ANSWER: Final = {
    "model": SYSTEMONE_MODEL,
    "answers": {"is_bug": {"type": "noul", "noul": 0.99}},
    "usage": {"input_tokens": 34, "output_tokens": 1},
}


@pytest.fixture(autouse=True)
def decision_models(monkeypatch: pytest.MonkeyPatch) -> None:
    for model, endpoint in ((OPENAI_MODEL, "/v1/decisions"), (SYSTEMONE_MODEL, "/v1/systemone")):
        monkeypatch.setitem(
            litellm.model_cost,
            f"github_copilot/{model}",
            {"litellm_provider": "github_copilot", "mode": "decisions", "supported_endpoints": [endpoint]},
        )
    monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@pytest.fixture
def token_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def copilot_token(token_dir: Path, respx_mock: respx.MockRouter) -> str:
    token: Final = f"test-token-{token_dir.name}"
    (token_dir / "access-token").write_text(token)
    respx_mock.get(COPILOT_USER_URL).respond(json={"endpoints": {"api": TENANT_API}})
    return token


def _ask_openai_shape(model: str, **kwargs: object) -> None:
    _ = litellm.decisions(
        model=f"github_copilot/{model}",
        input="App crashes on Save.",
        questions=[{"type": "predicate", "name": "is_bug", "instructions": "Is this a bug report?"}],
        **kwargs,
    )


def _ask_systemone_shape(model: str, **kwargs: object) -> None:
    _ = litellm.systemone(
        model=f"github_copilot/{model}",
        state="App crashes on Save.",
        questions={"is_bug": {"type": "noul", "instructions": "Is this a bug report?"}},
        **kwargs,
    )


@pytest.mark.parametrize("ask", (_ask_openai_shape, _ask_systemone_shape), ids=("decisions", "systemone"))
@pytest.mark.parametrize(
    ("model", "route", "answer"),
    (
        (OPENAI_MODEL, OPENAI_ROUTE, OPENAI_ANSWER),
        (SYSTEMONE_MODEL, SYSTEMONE_ROUTE, SYSTEMONE_ANSWER),
        (UNMAPPED_MODEL, OPENAI_ROUTE, OPENAI_ANSWER),
    ),
    ids=("openai_endpoint", "systemone_endpoint", "unmapped"),
)
def test_each_model_is_asked_on_the_route_its_cost_map_row_names(
    copilot_token: str,
    respx_mock: respx.MockRouter,
    ask: Callable[[str], None],
    model: str,
    route: str,
    answer: dict[str, object],
) -> None:
    upstream: Final = respx_mock.post(route).respond(json=answer)

    ask(model)

    assert upstream.call_count == 1
    request: Final = upstream.calls.last.request
    assert request.headers["authorization"] == f"Bearer {copilot_token}"
    assert request.headers["copilot-integration-id"] == "vscode-chat"
    assert json.loads(request.content)["model"] == model


def test_an_openai_endpoint_model_gets_the_openai_request_body(
    copilot_token: str, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(OPENAI_ROUTE).respond(json=OPENAI_ANSWER)

    _ask_systemone_shape(OPENAI_MODEL)

    assert json.loads(upstream.calls.last.request.content) == {
        "model": OPENAI_MODEL,
        "input": "App crashes on Save.",
        "questions": [{"type": "predicate", "name": "is_bug", "instructions": "Is this a bug report?"}],
    }


def test_a_systemone_endpoint_model_gets_the_systemone_request_body(
    copilot_token: str, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(SYSTEMONE_ROUTE).respond(json=SYSTEMONE_ANSWER)

    _ask_openai_shape(SYSTEMONE_MODEL)

    assert json.loads(upstream.calls.last.request.content) == {
        "model": SYSTEMONE_MODEL,
        "state": "App crashes on Save.",
        "questions": {"is_bug": {"type": "noul", "instructions": "Is this a bug report?"}},
    }


def test_unnamed_questions_are_named_for_copilot_and_answered_without_a_name(
    copilot_token: str, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(OPENAI_ROUTE).respond(
        json={
            **OPENAI_ANSWER,
            "answers": [
                {"type": "predicate", "name": "0", "probability": 0.92},
                {"type": "predicate", "name": "1", "probability": 0.08},
            ],
        }
    )

    response: Final = litellm.decisions(
        model=f"github_copilot/{OPENAI_MODEL}",
        input="App crashes on Save.",
        questions=[
            {"type": "predicate", "instructions": "Is this a bug report?"},
            {"type": "predicate", "instructions": "Is this a feature request?"},
        ],
    )

    sent: Final = json.loads(upstream.calls.last.request.content)["questions"]
    assert [question["name"] for question in sent] == ["0", "1"]
    assert [(answer.name, answer.probability) for answer in response.answers] == [(None, 0.92), (None, 0.08)]


def test_caller_headers_replace_copilot_defaults_but_never_the_token(
    copilot_token: str, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(OPENAI_ROUTE).respond(json=OPENAI_ANSWER)

    _ask_openai_shape(
        OPENAI_MODEL,
        extra_headers={"Copilot-Integration-Id": "caller-integration", "Authorization": "Bearer caller"},
    )

    request: Final = upstream.calls.last.request
    assert request.headers.get_list("copilot-integration-id") == ["caller-integration"]
    assert request.headers.get_list("authorization") == [f"Bearer {copilot_token}"]


def test_a_per_user_session_is_sent_to_its_own_copilot_host(token_dir: Path, respx_mock: respx.MockRouter) -> None:
    session_api: Final = "https://api.other-tenant.githubcopilot.com"
    session: Final = GithubCopilotUserSession(token=f"session-{token_dir.name}", api_base=session_api)
    upstream: Final = respx_mock.post(f"{session_api}/v1/decisions").respond(json=OPENAI_ANSWER)

    _ask_openai_shape(OPENAI_MODEL, github_copilot_user_session=session)

    assert upstream.calls.last.request.headers["authorization"] == f"Bearer {session.token}"


def test_a_github_app_session_keeps_its_own_integration_id(token_dir: Path, respx_mock: respx.MockRouter) -> None:
    session: Final = GithubCopilotUserSession(token=f"app-{token_dir.name}", api_base=TENANT_API, is_app=True)
    upstream: Final = respx_mock.post(OPENAI_ROUTE).respond(json=OPENAI_ANSWER)

    _ask_openai_shape(
        OPENAI_MODEL,
        github_copilot_user_session=session,
        extra_headers={"Copilot-Integration-Id": "caller-integration"},
    )

    request: Final = upstream.calls.last.request
    assert request.headers.get_list("copilot-integration-id") == [session.integration_id]
    assert request.headers.get_list("authorization") == [f"Bearer {session.token}"]


@pytest.mark.parametrize("config", (GithubCopilotDecisionsConfig(), GithubCopilotSystemOneDecisionsConfig()))
def test_a_missing_copilot_connection_never_falls_back_to_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, config: BaseDecisionsConfig
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example")
    monkeypatch.setattr(litellm, "api_key", "global-key")
    monkeypatch.setattr(litellm, "api_base", "https://global.example")

    assert config.resolve_connection(None, None) == (None, None)
    assert config.resolve_credential(None, TENANT_API, {}) is None


@pytest.mark.asyncio
async def test_adecisions_reaches_the_same_route(copilot_token: str, respx_mock: respx.MockRouter) -> None:
    upstream: Final = respx_mock.post(SYSTEMONE_ROUTE).respond(json=SYSTEMONE_ANSWER)

    _ = await litellm.adecisions(
        model=f"github_copilot/{SYSTEMONE_MODEL}",
        input="App crashes on Save.",
        questions=[{"type": "predicate", "name": "is_bug", "instructions": "Is this a bug report?"}],
    )

    assert upstream.calls.last.request.headers["authorization"] == f"Bearer {copilot_token}"
