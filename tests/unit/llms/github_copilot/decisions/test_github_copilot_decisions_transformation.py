import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.github_copilot.decisions.transformation import (
    GithubCopilotDecisionsConfig,
    GithubCopilotSystemOneConfig,
)
from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

COPILOT_BASE: Final = "https://api.githubcopilot.com"
SHARED_TOKEN: Final = "-".join(("shared", "copilot", "login"))
SESSION_TOKEN: Final = "-".join(("per", "user", "session"))
OPENAI_FIELDS: Final[Mapping[str, object]] = {
    "input": "App crashes when I click Save.",
    "questions": [{"type": "predicate", "name": "bug", "instructions": "Is this a bug report?"}],
}
SYSTEMONE_FIELDS: Final[Mapping[str, object]] = {
    "state": "App crashes when I click Save.",
    "questions": {"bug": {"type": "noul", "instructions": "Is this a bug report?"}},
}
OPENAI_PAYLOAD: Final[Mapping[str, object]] = {
    "model": "gpt-6-luna-decisions",
    "answers": [{"type": "predicate", "name": "bug", "probability": 0.97}],
    "usage": {"input_tokens": 40, "output_tokens": 1, "total_tokens": 41},
}
SYSTEMONE_PAYLOAD: Final[Mapping[str, object]] = {
    "model": "microsoft-decision-1-1",
    "answers": {"bug": {"type": "noul", "noul": 0.97}},
    "usage": {"input_tokens": 40, "output_tokens": 0},
}


@pytest.fixture
def copilot_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "access-token").write_text(SHARED_TOKEN)
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


def _probability(response: object) -> float:
    dumped: Final = json.loads(json.dumps(response, default=lambda value: value.model_dump()))
    answers: Final = dumped["answers"]
    return answers["bug"]["noul"] if isinstance(answers, dict) else answers[0]["probability"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("copilot_login")
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("surface", ["decisions", "systemone"])
@pytest.mark.parametrize(
    ("model", "copilot_route", "payload"),
    [
        ("gpt-6-luna-decisions", "/v1/decisions", OPENAI_PAYLOAD),
        ("microsoft-decision-1-1", "/v1/systemone", SYSTEMONE_PAYLOAD),
    ],
)
async def test_each_copilot_decision_model_reaches_its_own_copilot_route_from_either_surface(
    use_async: bool,
    surface: str,
    model: str,
    copilot_route: str,
    payload: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(f"{COPILOT_BASE}{copilot_route}").respond(json=payload)
    fields: Final = SYSTEMONE_FIELDS if surface == "systemone" else OPENAI_FIELDS
    sync_call: Final = litellm.systemone if surface == "systemone" else litellm.decisions
    async_call: Final = litellm.asystemone if surface == "systemone" else litellm.adecisions
    connection: Final = {"model": f"github_copilot/{model}", "api_base": COPILOT_BASE, "num_retries": 0}

    response: Final = await async_call(**connection, **fields) if use_async else sync_call(**connection, **fields)

    sent: Final = route.calls.last.request
    body: Final = json.loads(sent.content)
    assert body["model"] == model
    if copilot_route == "/v1/systemone":
        assert body["state"] == SYSTEMONE_FIELDS["state"]
        assert body["questions"]["bug"]["type"] == "noul"
    else:
        assert body["input"] == OPENAI_FIELDS["input"]
        assert body["questions"][0]["type"] == "predicate"
    assert sent.headers["authorization"] == f"Bearer {SHARED_TOKEN}"
    assert sent.headers["editor-version"]
    assert sent.headers["copilot-integration-id"] == "vscode-chat"
    assert _probability(response) == 0.97
    await GLOBAL_LOGGING_WORKER.clear_queue()


@pytest.mark.usefixtures("copilot_login")
def test_unnamed_questions_get_wire_names_and_answers_come_back_under_the_callers_names(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(f"{COPILOT_BASE}/v1/decisions").respond(
        json={
            "model": "gpt-6-luna",
            "answers": [
                {"type": "predicate", "name": "0", "probability": 0.97},
                {
                    "type": "choice",
                    "name": "1",
                    "choice": "editor",
                    "probabilities": [{"value": "editor", "probability": 0.9}, {"value": "build", "probability": 0.1}],
                    "confidence": 0.8,
                },
            ],
            "usage": {"input_tokens": 40, "output_tokens": 0, "total_tokens": 40},
        }
    )

    response: Final = litellm.decisions(
        model="github_copilot/gpt-6-luna-decisions",
        api_base=COPILOT_BASE,
        num_retries=0,
        input="App crashes when I click Save.",
        questions=[
            {"type": "predicate", "instructions": "Is this a bug report?"},
            {
                "type": "choice",
                "name": "area",
                "instructions": "Which area?",
                "choices": [{"value": "editor"}, {"value": "build"}],
            },
        ],
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert [question["name"] for question in sent["questions"]] == ["0", "1"]
    answers: Final = response.model_dump()["answers"]
    assert [(answer.get("name"), answer["type"]) for answer in answers] == [(None, "predicate"), ("area", "choice")]
    assert answers[0]["probability"] == 0.97
    assert answers[1]["choice"] == "editor"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-6-luna-decisions", GithubCopilotDecisionsConfig),
        ("microsoft-decision-1-1", GithubCopilotSystemOneConfig),
        ("a-decision-model-the-cost-map-does-not-list-yet", GithubCopilotDecisionsConfig),
    ],
)
def test_provider_routing_picks_the_copilot_wire_format_from_the_cost_map(model: str, expected: type) -> None:
    config: Final = ProviderConfigManager.get_provider_decisions_config(model, LlmProviders.GITHUB_COPILOT)
    assert type(config) is expected


def test_github_copilot_is_listed_as_a_decisions_provider() -> None:
    from litellm.decisions.call import supported_decisions_providers

    assert "github_copilot" in supported_decisions_providers()


@pytest.mark.parametrize("config", [GithubCopilotDecisionsConfig(), GithubCopilotSystemOneConfig()])
def test_caller_headers_cannot_replace_the_copilot_credential(
    config: GithubCopilotDecisionsConfig | GithubCopilotSystemOneConfig,
) -> None:
    headers: Final = config.validate_environment(
        {"Authorization": "Bearer caller", "Content-Type": "text/plain", "X-Trace": "trace-1"},
        "gpt-6-luna-decisions",
        SHARED_TOKEN,
        {},
    )
    assert [value for name, value in headers.items() if name.lower() == "authorization"] == [f"Bearer {SHARED_TOKEN}"]
    assert [value for name, value in headers.items() if name.lower() == "content-type"] == ["application/json"]
    assert headers["X-Trace"] == "trace-1"


def test_per_user_session_token_and_app_identity_win_over_the_shared_login() -> None:
    session: Final = GithubCopilotUserSession(SESSION_TOKEN, COPILOT_BASE, is_app=True)
    headers: Final = GithubCopilotSystemOneConfig().validate_environment(
        {"Copilot-Integration-Id": "caller-chosen"},
        "microsoft-decision-1-1",
        SHARED_TOKEN,
        {"github_copilot_user_session": session},
    )
    assert headers["Authorization"] == f"Bearer {SESSION_TOKEN}"
    assert [value for name, value in headers.items() if name.lower() == "copilot-integration-id"] == [
        session.integration_id
    ]


def test_missing_copilot_credential_is_an_authentication_error() -> None:
    with pytest.raises(litellm.AuthenticationError):
        GithubCopilotDecisionsConfig().validate_environment({}, "gpt-6-luna-decisions", None, {})


@pytest.mark.parametrize("config", [GithubCopilotDecisionsConfig(), GithubCopilotSystemOneConfig()])
def test_copilot_credentials_never_fall_back_to_openai_environment(
    config: GithubCopilotDecisionsConfig | GithubCopilotSystemOneConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example")
    assert config.resolve_connection(None, None) == (COPILOT_BASE, None)
