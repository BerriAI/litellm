import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
import respx
from google.auth.exceptions import DefaultCredentialsError

import litellm
from litellm.litellm_core_utils.litellm_logging import resolve_vertex_location_for_cost
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.vertex_ai.decisions import transformation
from litellm.llms.vertex_ai.decisions.transformation import VertexAIDecisionsConfig
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.proxy.route_llm_request import route_request
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES

_ANSWER: Final = {
    "answers": {"damaged": {"type": "noul", "noul": 0.9, "confidence": 0.9}},
    "usage": {"total_input_tokens": 200, "total_output_tokens": 0, "total_tokens": 200},
}
_CREDENTIALS: Final = {"type": "service_account", "project_id": "credentials-project"}
_QUESTIONS: Final = [{"type": "predicate", "name": "damaged", "instructions": "Damaged?"}]


@dataclass(frozen=True)
class _DefaultCredentials:
    quota_project_id: str | None
    token: object = None
    expired: object = False

    def refresh(self, request: object) -> None:
        pass


class _StaticVertexAuth(VertexBase):
    def __init__(self, default_credentials: tuple[_DefaultCredentials, str | None] | None = None) -> None:
        super().__init__()
        self._default_credentials = default_credentials

    def _credentials_from_default_auth(self, scopes: Sequence[str]) -> tuple[_DefaultCredentials, str | None]:
        if self._default_credentials is None:
            raise DefaultCredentialsError("no application default credentials on this host")
        return self._default_credentials

    def ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "sync-minted-token", project_id or "credentials-project"

    async def ensure_access_token_async(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "async-minted-token", project_id or "credentials-project"


@pytest.fixture(autouse=True)
def _no_ambient_vertex_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.setattr(litellm, "vertex_location", None)
    monkeypatch.delenv("VERTEXAI_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(litellm, "vertex_project", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("location", "url"),
    [
        (None, "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"),
        ("global", "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"),
        ("us", "https://aiplatform.us.rep.googleapis.com/v1/projects/my-project/locations/us/decisions"),
        ("eu", "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/decisions"),
        ("us-central1", "https://aiplatform.us.rep.googleapis.com/v1/projects/my-project/locations/us/decisions"),
        ("europe-west4", "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/decisions"),
        ("asia-northeast1", "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"),
        ("evil.example#", "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"),
    ],
)
async def test_decisions_go_to_the_project_endpoint_of_a_served_location_with_a_bearer_token(
    location: str | None, url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).respond(json=_ANSWER)

    response: Final = await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        api_key="caller-minted-token",
        vertex_project="my-project",
        **({"vertex_location": location} if location is not None else {}),
    )

    sent: Final = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer caller-minted-token"
    assert sent.headers["x-goog-user-project"] == "my-project"
    assert "x-goog-api-key" not in sent.headers
    assert json.loads(sent.content)["model"] == "gemini-decision-2"
    assert response.model == "vertex_ai/gemini-decision-2"


@pytest.mark.asyncio
async def test_systemone_names_the_vertex_model_the_answer_leaves_out(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions").respond(
        json=_ANSWER
    )

    response: Final = await litellm.asystemone(
        model="vertex_ai/gemini-decision-2",
        state="cracked mug",
        questions={"damaged": {"type": "noul", "instructions": "Damaged?"}},
        api_key="caller-minted-token",
        vertex_project="my-project",
    )

    assert response.model == "vertex_ai/gemini-decision-2"


@pytest.mark.asyncio
async def test_a_regional_endpoint_bills_the_row_uplift_over_global(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(url__regex=r"https://aiplatform\..*/decisions").respond(json=_ANSWER)

    async def cost(location: str) -> float:
        response: Final = await litellm.adecisions(
            model="vertex_ai/gemini-decision-2",
            input="cracked mug",
            questions=_QUESTIONS,
            api_key="caller-minted-token",
            vertex_project="my-project",
            vertex_location=location,
        )
        return float(response._hidden_params["response_cost"])

    row: Final = litellm.model_cost["vertex_ai/gemini-decision-2"]
    global_cost: Final = await cost("global")
    assert global_cost == pytest.approx(200 * float(row["input_cost_per_token"]))
    assert await cost("eu") == pytest.approx(global_cost * float(row["regional_endpoint_uplift_multiplier"]))


def test_without_a_token_the_project_and_token_come_from_the_vertex_credentials() -> None:
    config: Final = VertexAIDecisionsConfig(vertex_auth=_StaticVertexAuth())
    params: Final[Mapping[str, object]] = {"vertex_location": "us", "vertex_credentials": _CREDENTIALS}

    api_base: Final = config.resolve_call_api_base(None, "gemini-decision-2", params)

    assert api_base is not None
    assert config.get_complete_url(api_base, "gemini-decision-2") == (
        "https://aiplatform.us.rep.googleapis.com/v1/projects/credentials-project/locations/us/decisions"
    )
    headers: Final = config.validate_environment({"Authorization": "Bearer caller"}, "gemini-decision-2", None, params)
    assert headers["Authorization"] == "Bearer sync-minted-token"
    assert headers["x-goog-user-project"] == "credentials-project"


class _SyncMintForbidden(_StaticVertexAuth):
    def ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        raise AssertionError("the async path minted a token synchronously")


@pytest.mark.asyncio
async def test_an_async_call_with_no_project_reads_it_from_the_credentials_without_a_sync_mint(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _SyncMintForbidden())
    route: Final = respx_mock.post(
        "https://aiplatform.us.rep.googleapis.com/v1/projects/credentials-project/locations/us/decisions"
    ).respond(json=_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        vertex_credentials=_CREDENTIALS,
        vertex_location="us",
    )

    sent: Final = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer async-minted-token"
    assert sent.headers["x-goog-user-project"] == "credentials-project"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environment_project", "project"), [(None, "key-file-project"), ("environment-project", "environment-project")]
)
async def test_an_async_call_with_no_project_reads_it_from_application_default_credentials(
    environment_project: str | None,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    tmp_path: Path,
) -> None:
    key_file: Final = tmp_path / "application_default_credentials.json"
    key_file.write_text(json.dumps({"type": "service_account", "project_id": "key-file-project"}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(key_file))
    if environment_project is not None:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", environment_project)
    monkeypatch.setattr(transformation, "_AUTH", _SyncMintForbidden())
    route: Final = respx_mock.post(
        f"https://aiplatform.us.rep.googleapis.com/v1/projects/{project}/locations/us/decisions"
    ).respond(json=_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-2", input="cracked mug", questions=_QUESTIONS, vertex_location="us"
    )

    assert route.call_count == 1
    assert route.calls.last.request.headers["x-goog-user-project"] == project


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "credentials"),
    [("caller-minted-token", None), (None, {"type": "external_account"})],
)
async def test_the_environment_project_is_the_quota_project_when_neither_the_call_nor_its_credentials_name_one(
    api_key: str | None,
    credentials: Mapping[str, str] | None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "environment-project")
    monkeypatch.setattr(transformation, "_AUTH", _SyncMintForbidden())
    route: Final = respx_mock.post(
        "https://aiplatform.us.rep.googleapis.com/v1/projects/environment-project/locations/us/decisions"
    ).respond(json=_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        api_key=api_key,
        vertex_credentials=credentials,
        vertex_location="us",
    )

    assert route.calls.last.request.headers["x-goog-user-project"] == "environment-project"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_project", "quota_project", "project"),
    [("gcloud-project", None, "gcloud-project"), (None, "quota-project", "quota-project")],
)
async def test_an_async_call_with_no_project_uses_the_one_application_default_credentials_resolve(
    default_project: str | None,
    quota_project: str | None,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(
        transformation, "_AUTH", _SyncMintForbidden((_DefaultCredentials(quota_project), default_project))
    )
    route: Final = respx_mock.post(
        f"https://aiplatform.us.rep.googleapis.com/v1/projects/{project}/locations/us/decisions"
    ).respond(json=_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-2", input="cracked mug", questions=_QUESTIONS, vertex_location="us"
    )

    assert route.calls.last.request.headers["x-goog-user-project"] == project


class _MetadataServerBackOnSecondLookup(_StaticVertexAuth):
    def __init__(self) -> None:
        super().__init__()
        self._lookups: Final = iter((None, (_DefaultCredentials(None), "adc-project")))

    def _credentials_from_default_auth(self, scopes: Sequence[str]) -> tuple[_DefaultCredentials, str | None]:
        found: Final = next(self._lookups)
        if found is None:
            raise DefaultCredentialsError("the metadata server did not answer")
        return found


def test_a_failed_project_lookup_is_retried_and_a_found_project_is_kept() -> None:
    config: Final = VertexAIDecisionsConfig(vertex_auth=_MetadataServerBackOnSecondLookup())

    with pytest.raises(ValueError, match="needs a project"):
        config.resolve_call_api_base(None, "gemini-decision-2", {"vertex_location": "us"})
    for _ in range(2):
        assert config.resolve_call_api_base(None, "gemini-decision-2", {"vertex_location": "us"}) == (
            "https://aiplatform.us.rep.googleapis.com/v1/projects/adc-project/locations/us"
        )


def test_no_project_anywhere_is_a_clear_error_not_a_token_mint() -> None:
    config: Final = VertexAIDecisionsConfig(vertex_auth=_SyncMintForbidden())

    with pytest.raises(ValueError, match="needs a project"):
        config.resolve_call_api_base(None, "gemini-decision-2", {"vertex_location": "us"})


@pytest.mark.asyncio
async def test_async_calls_mint_the_token_without_the_sync_path() -> None:
    headers: Final = await VertexAIDecisionsConfig(vertex_auth=_StaticVertexAuth()).avalidate_environment(
        {}, "gemini-decision-2", None, {"vertex_project": "my-project"}
    )

    assert headers["Authorization"] == "Bearer async-minted-token"
    assert headers["x-goog-user-project"] == "my-project"


@pytest.mark.asyncio
async def test_an_unset_location_bills_global_when_the_cost_map_lists_no_regions(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    row: Final = {
        key: value
        for key, value in litellm.model_cost["vertex_ai/gemini-decision-2"].items()
        if key != "supported_regions"
    }
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-decision-2", row)
    route: Final = respx_mock.post(
        "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)

    response: Final = await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        api_key="caller-minted-token",
        vertex_project="my-project",
    )

    assert route.called
    assert float(response._hidden_params["response_cost"]) == pytest.approx(200 * float(row["input_cost_per_token"]))


def test_an_unset_location_goes_to_global_when_the_cost_map_lists_no_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row_without_regions: Final = {
        key: value
        for key, value in litellm.model_cost["vertex_ai/gemini-decision-2"].items()
        if key != "supported_regions"
    }
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-decision-2", row_without_regions)
    config: Final = VertexAIDecisionsConfig(vertex_auth=_StaticVertexAuth())

    api_base: Final = config.resolve_call_api_base(None, "gemini-decision-2", {"vertex_project": "my-project"})

    assert api_base == "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global"


@pytest.mark.parametrize(
    ("custom_api_base", "url"),
    [
        (
            "https://psc.example.internal",
            "https://psc.example.internal/v1/projects/my-project/locations/global/decisions",
        ),
        (
            "https://corp-proxy.example/v1",
            "https://corp-proxy.example/v1/projects/my-project/locations/global/decisions",
        ),
        (
            "https://corp-proxy.example/v1beta1/",
            "https://corp-proxy.example/v1beta1/projects/my-project/locations/global/decisions",
        ),
    ],
)
def test_a_custom_api_base_keeps_the_project_and_location_path(custom_api_base: str, url: str) -> None:
    config: Final = VertexAIDecisionsConfig(vertex_auth=_StaticVertexAuth())

    api_base: Final = config.resolve_call_api_base(
        custom_api_base, "gemini-decision-2", {"vertex_project": "my-project"}
    )

    assert api_base is not None
    assert config.get_complete_url(api_base, "gemini-decision-2") == url


@pytest.mark.asyncio
async def test_the_reported_api_base_names_the_decisions_host_called_not_a_chat_url(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://aiplatform.us.rep.googleapis.com/v1/projects/my-project/locations/us/decisions").respond(
        json=_ANSWER
    )

    response: Final = await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        api_key="caller-minted-token",
        vertex_project="my-project",
        vertex_location="us-central1",
    )

    assert response._hidden_params["api_base"] == "https://aiplatform.us.rep.googleapis.com"


@pytest.mark.parametrize(
    ("environment", "host"),
    [
        (
            {"VERTEXAI_PROJECT": "my-project", "VERTEXAI_LOCATION": "us-central1"},
            "https://aiplatform.us.rep.googleapis.com",
        ),
        ({"VERTEXAI_PROJECT": "my-project"}, "https://aiplatform.googleapis.com"),
    ],
)
@pytest.mark.asyncio
async def test_a_deployment_configured_from_the_environment_reports_the_decisions_host_called(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, environment: dict[str, str], host: str
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    called: Final = respx_mock.post(url__startswith=host).respond(json=_ANSWER)

    response: Final = await litellm.adecisions(
        model="vertex_ai/gemini-decision-2", input="cracked mug", questions=_QUESTIONS, api_key="caller-minted-token"
    )

    assert called.call_count == 1
    assert response._hidden_params["api_base"] == host


@pytest.mark.asyncio
async def test_more_images_than_ai_studio_takes_still_reach_vertex(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)

    await litellm.asystemone(
        model="vertex_ai/gemini-decision-2",
        state="Inspect",
        questions={"damaged": {"type": "noul", "instructions": "Damaged?"}},
        images=[f"data:image/png;base64,{'A' * (index + 4)}" for index in range(17)],
        api_key="caller-minted-token",
        vertex_project="my-project",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sum(part["type"] == "image" for part in sent["input"]) == 17


@pytest.mark.asyncio
async def test_a_proxy_logged_call_bills_the_uplift_of_the_deployment_location(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/decisions").respond(
        json=_ANSWER
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decision-eu",
                "litellm_params": {
                    "model": "vertex_ai/gemini-decision-2",
                    "api_key": "deployment-minted-token",
                    "vertex_project": "my-project",
                    "vertex_location": "eu",
                },
            }
        ]
    )
    logging_obj, _ = litellm.utils.function_setup(
        original_function="adecisions",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime(2026, 1, 1),
        model="decision-eu",
        litellm_call_id=str(uuid.uuid4()),
    )

    response: Final = await router.adecisions(
        model="decision-eu", input="cracked mug", questions=_QUESTIONS, litellm_logging_obj=logging_obj
    )

    row: Final = litellm.model_cost["vertex_ai/gemini-decision-2"]
    assert float(response._hidden_params["response_cost"]) == pytest.approx(
        200 * float(row["input_cost_per_token"]) * float(row["regional_endpoint_uplift_multiplier"])
    )


@pytest.mark.asyncio
async def test_a_caller_api_base_needs_the_callers_own_token_so_the_deployment_token_stays_home(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    caller_host: Final = respx_mock.post(
        "https://caller.example/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "decision",
                "litellm_params": {
                    "model": "vertex_ai/gemini-decision-2",
                    "vertex_project": "my-project",
                    "vertex_credentials": _CREDENTIALS,
                },
            }
        ]
    )

    with pytest.raises(litellm.BadRequestError, match="your own Google access token"):
        await router.adecisions(
            model="decision", input="cracked mug", questions=_QUESTIONS, api_base="https://caller.example"
        )
    assert caller_host.call_count == 0

    await router.adecisions(
        model="decision",
        input="cracked mug",
        questions=_QUESTIONS,
        api_base="https://caller.example",
        api_key="caller-token",
    )
    assert caller_host.calls.last.request.headers["authorization"] == "Bearer caller-token"


@pytest.mark.asyncio
async def test_a_proxy_without_a_router_keeps_its_google_token_off_a_caller_api_base(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    monkeypatch.setattr(litellm, "vertex_project", "my-project")
    caller_host: Final = respx_mock.post(
        "https://caller.example/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)
    request: Final = {
        "model": "vertex_ai/gemini-decision-2",
        "input": "cracked mug",
        "questions": _QUESTIONS,
        "api_base": "https://caller.example",
    }

    with pytest.raises(litellm.BadRequestError, match="your own Google access token"):
        await route_request(data=dict(request), llm_router=None, user_model=None, route_type="adecisions")
    assert caller_host.call_count == 0

    await (
        await route_request(
            data={**request, "api_key": "caller-token"}, llm_router=None, user_model=None, route_type="adecisions"
        )
    )
    assert caller_host.calls.last.request.headers["authorization"] == "Bearer caller-token"


def _user_config_request(
    deployment: Mapping[str, object], defaults: Mapping[str, object] | None = None
) -> dict[str, object]:
    return {
        "model": "decision",
        "input": "cracked mug",
        "questions": _QUESTIONS,
        "user_config": {
            "model_list": [{"model_name": "decision", "litellm_params": dict(deployment)}],
            **({"default_litellm_params": dict(defaults)} if defaults is not None else {}),
        },
    }


_USER_DEPLOYMENT: Final = {"model": "vertex_ai/gemini-decision-2", "vertex_project": "my-project"}
_CALLER_HOST: Final = {"api_base": "https://caller.example"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        _user_config_request({**_USER_DEPLOYMENT, **_CALLER_HOST}),
        _user_config_request(_USER_DEPLOYMENT, defaults=_CALLER_HOST),
    ],
)
async def test_a_caller_built_deployment_keeps_the_proxy_google_token_off_its_api_base(
    request_body: dict[str, object], monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    caller_host: Final = respx_mock.post(url__startswith="https://caller.example/").respond(json=_ANSWER)

    with pytest.raises(litellm.BadRequestError, match="your own Google access token"):
        await route_request(data=request_body, llm_router=None, user_model=None, route_type="adecisions")
    assert caller_host.call_count == 0


@pytest.mark.asyncio
async def test_a_caller_built_deployment_reaches_its_api_base_with_the_callers_token(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    caller_host: Final = respx_mock.post(
        "https://caller.example/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)

    await (
        await route_request(
            data=_user_config_request({**_USER_DEPLOYMENT, **_CALLER_HOST, "api_key": "caller-token"}),
            llm_router=None,
            user_model=None,
            route_type="adecisions",
        )
    )

    assert caller_host.calls.last.request.headers["authorization"] == "Bearer caller-token"


def _user_config_with_a_gateway(router_settings: Mapping[str, object]) -> dict[str, object]:
    return {
        "model": "decision",
        "input": "cracked mug",
        "questions": _QUESTIONS,
        "user_config": {
            "model_list": [
                {"model_name": "decision", "litellm_params": dict(_USER_DEPLOYMENT)},
                {
                    "model_name": "gateway",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-2.5-pro",
                        "vertex_project": "my-project",
                        **_CALLER_HOST,
                    },
                },
            ],
            **router_settings,
        },
    }


@pytest.mark.asyncio
async def test_a_caller_built_deployment_for_another_model_does_not_block_the_decisions_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    google: Final = respx_mock.post(
        "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)
    caller_host: Final = respx_mock.post(url__startswith="https://caller.example/").respond(json=_ANSWER)

    await (
        await route_request(
            data=_user_config_with_a_gateway({}), llm_router=None, user_model=None, route_type="adecisions"
        )
    )

    assert google.call_count == 1
    assert caller_host.call_count == 0


@pytest.mark.asyncio
async def test_a_fallback_never_sends_the_proxy_google_token_to_a_caller_built_api_base(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    respx_mock.post("https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/decisions").respond(500)
    caller_host: Final = respx_mock.post(url__startswith="https://caller.example/").respond(json=_ANSWER)
    request: Final = _user_config_with_a_gateway({"fallbacks": [{"decision": ["gateway"]}], "num_retries": 0})

    with pytest.raises(litellm.InternalServerError):
        await (await route_request(data=request, llm_router=None, user_model=None, route_type="adecisions"))
    assert caller_host.call_count == 0


@pytest.mark.asyncio
async def test_an_sdk_api_base_uses_the_callers_vertex_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(transformation, "_AUTH", _StaticVertexAuth())
    route: Final = respx_mock.post(
        "https://psc.example.internal/v1/projects/my-project/locations/global/decisions"
    ).respond(json=_ANSWER)

    await litellm.adecisions(
        model="vertex_ai/gemini-decision-2",
        input="cracked mug",
        questions=_QUESTIONS,
        api_base="https://psc.example.internal",
        vertex_project="my-project",
        vertex_credentials=_CREDENTIALS,
    )

    assert route.calls.last.request.headers["authorization"] == "Bearer async-minted-token"


@pytest.mark.asyncio
async def test_remote_image_downloads_stop_at_the_gemini_request_budget(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()))
    half_budget: Final = b"x" * (20 * 1024 * 1024 // 2 + 1)
    images: Final = [
        respx_mock.get(f"https://images.example/{name}.png").respond(
            content=half_budget, headers={"content-type": "image/png"}
        )
        for name in ("first", "second", "last")
    ]
    provider: Final = respx_mock.post(url__startswith="https://aiplatform.googleapis.com/").respond(json=_ANSWER)

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await litellm.asystemone(
            model="vertex_ai/gemini-decision-2",
            state="Inspect",
            questions={"damaged": {"type": "noul", "instructions": "Damaged?"}},
            images=[f"https://images.example/{name}.png" for name in ("first", "second", "last")],
            api_key="caller-minted-token",
            vertex_project="my-project",
        )

    assert [image.call_count for image in images] == [1, 1, 0]
    assert provider.call_count == 0


@pytest.mark.parametrize(
    ("configured_location", "billed_location"),
    [("us-central1", "us"), ("europe-west4", "eu"), ("asia-northeast1", "global")],
)
def test_a_single_region_deployment_is_priced_at_the_location_that_serves_it(
    configured_location: str, billed_location: str
) -> None:
    resolved: Final = resolve_vertex_location_for_cost(
        custom_llm_provider="vertex_ai",
        litellm_params={"vertex_location": configured_location},
        optional_params=None,
        model="gemini-decision-2",
    )

    assert resolved == billed_location


def test_a_single_region_served_from_a_multi_region_says_where_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        served: Final = VertexBase.get_vertex_region("europe-west6", "gemini-decision-2")

    assert served == "eu"
    assert [record.getMessage() for record in caplog.records if "europe-west6" in record.getMessage()] == [
        "Vertex AI model 'gemini-decision-2' has no 'europe-west6' endpoint, so it is served from the 'eu' multi-region."
    ]


def test_a_location_is_logged_again_once_many_other_locations_have_been_served(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first: Final = f"us-{uuid.uuid4().hex}"
    VertexBase.get_vertex_region(first, "gemini-decision-2")
    for _ in range(1000):
        VertexBase.get_vertex_region(f"us-{uuid.uuid4().hex}", "gemini-decision-2")
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        served: Final = VertexBase.get_vertex_region(first, "gemini-decision-2")

    assert served == "us"
    assert any(first in record.getMessage() for record in caplog.records)
