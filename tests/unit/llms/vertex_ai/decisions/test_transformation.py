import base64
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final
from uuid import uuid4

import google.auth
import httpx
import pytest
import respx
import responses
from google.auth.credentials import Credentials

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.decisions import NoulAnswer, OpenAIPredicateAnswer

_MODEL: Final = "vertex_ai/gemini-decision-2"
_QUESTION: Final = "Is the item damaged?"
_TEXT: Final = "The mug arrived cracked."
_ANSWER: Final = 0.92
_TOKENS: Final = 81
_TOKEN_URI: Final = "https://oauth2.googleapis.com/token"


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
    return _route(router, f"https://{host}/v1/projects/{project}/locations/{location}/decisions")


def _route(router: respx.MockRouter, url: str) -> respx.Route:
    return router.post(url).respond(
        json={
            "answers": {"damage": {"type": "noul", "noul": _ANSWER, "confidence": _ANSWER}},
            "usage": {"total_input_tokens": _TOKENS, "total_output_tokens": 0},
        }
    )


def _user_credentials(project: str) -> str:
    return json.dumps(
        {
            "type": "authorized_user",
            "client_id": uuid4().hex,
            "client_secret": uuid4().hex,
            "refresh_token": uuid4().hex,
            "quota_project_id": project,
        }
    )


@pytest.fixture
def token_endpoint() -> Iterator[str]:
    token: Final = uuid4().hex
    with responses.RequestsMock() as google:
        google.post(_TOKEN_URI, json={"access_token": token, "expires_in": 3600, "token_type": "Bearer"})
        yield token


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
    assert request.headers["x-goog-user-project"] == "other"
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


def test_vertex_decisions_rejects_an_invalid_project_before_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERTEXAI_PROJECT", "test-project")
    with pytest.raises(litellm.BadRequestError, match="vertex_project"):
        litellm.decisions(
            model=_MODEL,
            input=_TEXT,
            questions=[{"type": "predicate", "instructions": _QUESTION}],
            vertex_project="bad/project",
        )


def _default_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, credentials: _Credentials, project: str | None
) -> None:
    key_file: Final = tmp_path / f"{uuid4().hex}.json"
    key_file.write_text(json.dumps({"type": "service_account", "project_id": project}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(key_file))
    monkeypatch.setattr(google.auth, "default", lambda scopes: (credentials, project))
    monkeypatch.delenv("VERTEXAI_PROJECT", raising=False)
    monkeypatch.setattr(litellm, "vertex_project", None)


@pytest.mark.parametrize("default_credentials", (False, True))
def test_vertex_decisions_reports_how_to_supply_the_missing_project(
    default_credentials: bool, credentials: _Credentials, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_credentials(monkeypatch, tmp_path, credentials, None)
    explicit: Final = {} if default_credentials else {"vertex_credentials": _user_credentials("")}
    with pytest.raises(litellm.BadRequestError, match="VERTEXAI_PROJECT"):
        litellm.systemone(
            model=_MODEL, state=_TEXT, questions={"damage": {"type": "noul", "instructions": _QUESTION}}, **explicit
        )


def test_vertex_decisions_takes_the_project_from_default_credentials(
    credentials: _Credentials, tmp_path: Path, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    project: Final = f"test-{uuid4().hex[:12]}"
    _default_credentials(monkeypatch, tmp_path, credentials, project)
    route: Final = _endpoint(respx_mock, "aiplatform.googleapis.com", project, "global")

    litellm.decisions(
        model=_MODEL, input=_TEXT, questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}]
    )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {credentials.token}"
    assert request.headers["x-goog-user-project"] == project


@pytest.mark.parametrize("project", ("plain-project-123", "example.com:domain-project"))
def test_vertex_decisions_takes_the_project_from_the_credentials(
    project: str,
    credentials: _Credentials,
    token_endpoint: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VERTEXAI_PROJECT", raising=False)
    monkeypatch.setattr(litellm, "vertex_project", None)
    route: Final = _endpoint(respx_mock, "aiplatform.googleapis.com", project, "global")

    litellm.decisions(
        model=_MODEL,
        input=_TEXT,
        questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
        vertex_credentials=_user_credentials(project),
    )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {token_endpoint}"
    assert request.headers["x-goog-user-project"] == project


@pytest.mark.parametrize(
    ("api_base", "path"),
    (
        ("https://gateway.example", "/v1/projects/{project}/locations/eu/decisions"),
        ("https://gateway.example/", "/v1/projects/{project}/locations/eu/decisions"),
        ("https://gateway.example/v1beta1", "/v1beta1/projects/{project}/locations/eu/decisions"),
        ("https://gateway.example/vertex/route", "/vertex/route/decisions"),
    ),
)
def test_vertex_decisions_sends_explicit_credentials_to_a_custom_api_base(
    api_base: str,
    path: str,
    credentials: _Credentials,
    token_endpoint: str,
    respx_mock: respx.MockRouter,
) -> None:
    project: Final = f"test-{uuid4().hex[:12]}"
    route: Final = _route(respx_mock, "https://gateway.example" + path.format(project=project))

    litellm.decisions(
        model=_MODEL,
        input=_TEXT,
        questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
        api_base=api_base,
        vertex_project=project,
        vertex_location="eu",
        vertex_credentials=_user_credentials(project),
    )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {token_endpoint}"


@pytest.mark.asyncio
async def test_router_vertex_deployment_api_base_uses_the_deployment_default_credentials(
    credentials: _Credentials, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    project: Final = f"test-{uuid4().hex[:12]}"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "vertex-decisions",
                "litellm_params": {"model": _MODEL, "vertex_project": project, "api_base": "https://psc.example"},
            }
        ],
        num_retries=0,
    )
    route: Final = _endpoint(respx_mock, "psc.example", project, "global")

    await router.adecisions(
        model="vertex-decisions",
        input=_TEXT,
        questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
    )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {credentials.token}"


@pytest.mark.asyncio
@pytest.mark.parametrize("systemone", (False, True))
async def test_router_vertex_custom_base_cannot_receive_deployment_credentials(
    systemone: bool, credentials: _Credentials, respx_mock: respx.MockRouter
) -> None:
    project: Final = f"test-{uuid4().hex[:12]}"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "vertex-decisions",
                "litellm_params": {
                    "model": _MODEL,
                    "vertex_project": project,
                    "vertex_credentials": _user_credentials(project),
                },
            }
        ],
        num_retries=0,
    )
    destination: Final = respx_mock.post(url__startswith="https://gateway.example")
    if systemone:
        with pytest.raises(litellm.BadRequestError, match="your own vertex_credentials"):
            await router.asystemone(
                model="vertex-decisions",
                state=_TEXT,
                questions={"damage": {"type": "noul", "instructions": _QUESTION}},
                api_base="https://gateway.example",
            )
    else:
        with pytest.raises(litellm.BadRequestError, match="your own vertex_credentials"):
            await router.adecisions(
                model="vertex-decisions",
                input=_TEXT,
                questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
                api_base="https://gateway.example",
            )
    assert destination.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_param", ("vertex_ai_credentials", "vertex_credentials"))
async def test_router_vertex_caller_credentials_must_be_their_own_to_reach_a_custom_base(
    caller_param: str, credentials: _Credentials, tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    project: Final = f"test-{uuid4().hex[:12]}"
    deployment_key_file: Final = tmp_path / "deployment.json"
    deployment_key_file.write_text(_user_credentials(project))
    caller_credentials: Final = (
        _user_credentials(project) if caller_param == "vertex_ai_credentials" else str(deployment_key_file)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "vertex-decisions",
                "litellm_params": {
                    "model": _MODEL,
                    "vertex_project": project,
                    "vertex_credentials": _user_credentials(project),
                },
            }
        ],
        num_retries=0,
    )
    destination: Final = respx_mock.post(url__startswith="https://gateway.example")

    with responses.RequestsMock(assert_all_requests_are_fired=False) as google:
        google.post(_TOKEN_URI, json={"access_token": uuid4().hex, "expires_in": 3600, "token_type": "Bearer"})
        with pytest.raises(litellm.BadRequestError, match="your own vertex_credentials as inline JSON"):
            await router.adecisions(
                model="vertex-decisions",
                input=_TEXT,
                questions=[{"name": "damage", "type": "predicate", "instructions": _QUESTION}],
                api_base="https://gateway.example",
                **{caller_param: caller_credentials},
            )
        assert len(google.calls) == 0
    assert destination.call_count == 0


@pytest.mark.parametrize("from_environment", (False, True))
def test_vertex_decisions_moves_an_unserved_location_to_the_first_served_one(
    from_environment: bool, credentials: _Credentials, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost[_MODEL], "supported_regions", ["eu", "global"])
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-central1")
    project: Final = f"test-{uuid4().hex[:12]}"
    route: Final = _endpoint(respx_mock, "aiplatform.eu.rep.googleapis.com", project, "eu")
    location: Final = {} if from_environment else {"vertex_location": "us-central1"}

    response: Final = litellm.systemone(
        model=_MODEL,
        state=_TEXT,
        questions={"damage": {"type": "noul", "instructions": _QUESTION}},
        vertex_project=project,
        **location,
    )

    assert route.call_count == 1
    rates: Final = litellm.model_cost[_MODEL]
    assert response._hidden_params["response_cost"] == pytest.approx(
        _TOKENS * rates["input_cost_per_token"] * rates["regional_endpoint_uplift_multiplier"]
    )


class _PreCallInputs(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[object] = []  # mutable-ok: records what the logging hook received

    def log_pre_api_call(self, model: object, messages: object, kwargs: Mapping[str, object]) -> None:
        self.inputs.append(kwargs.get("input"))


@pytest.fixture
def remote_images(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()))
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.usefixtures("remote_images")
@pytest.mark.asyncio
async def test_vertex_systemone_inlines_remote_images_and_logs_their_urls(
    credentials: _Credentials, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger: Final = _PreCallInputs()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    project: Final = f"test-{uuid4().hex[:12]}"
    image: Final = b"\x89PNG\r\n\x1a\n" + uuid4().bytes
    url: Final = f"https://images.example/{uuid4().hex}.png"
    respx_mock.get(url).respond(200, content=image, headers={"content-type": "image/png"})
    route: Final = _endpoint(respx_mock, "aiplatform.googleapis.com", project, "global")

    await litellm.asystemone(
        model=_MODEL,
        state=_TEXT,
        questions={"damage": {"type": "noul", "instructions": _QUESTION}},
        images=(url,),
        vertex_project=project,
    )

    encoded: Final = base64.b64encode(image).decode()
    sent: Final = json.loads(route.calls.last.request.content)
    assert {"type": "image", "data": encoded, "mime_type": "image/png"} in sent["input"]
    logged: Final = json.dumps(logger.inputs)
    assert url in logged
    assert encoded not in logged


@pytest.mark.usefixtures("remote_images")
@pytest.mark.asyncio
async def test_vertex_systemone_stops_image_downloads_at_the_request_budget(
    credentials: _Credentials, respx_mock: respx.MockRouter
) -> None:
    budget: Final = 20 * 1024 * 1024
    image: Final = b"x" * (budget // 2 + 1)
    first: Final = respx_mock.get("https://images.example/first.png").respond(
        200, content=image, headers={"content-type": "image/png"}
    )
    second: Final = respx_mock.get("https://images.example/second.png").respond(
        200, content=image, headers={"content-type": "image/png"}
    )
    provider: Final = respx_mock.post(url__regex=r".*/decisions$")

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await litellm.asystemone(
            model=_MODEL,
            state=_TEXT,
            questions={"damage": {"type": "noul", "instructions": _QUESTION}},
            images=("https://images.example/first.png", "https://images.example/second.png"),
            vertex_project="test-project",
        )

    assert first.call_count == second.call_count == 1
    assert provider.call_count == 0
