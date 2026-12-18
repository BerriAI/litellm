import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

import httpx
import openai
import pytest
import respx
from azure.core.credentials import AccessToken

import litellm
from litellm.constants import DEFAULT_MAX_RETRIES
from litellm.proxy.proxy_cli import run_server
from litellm.types.utils import LiteLLMFineTuningJob, admin_api_key_secret_reference

API_BASE: Final = "https://fine-tuning.test"
BASE_MODEL: Final = "gpt-4.1-nano-2025-04-14"
PROVIDER_JOB: Final = {
    "id": "ftjob-abc123",
    "object": "fine_tuning.job",
    "created_at": 1700000000,
    "error": None,
    "fine_tuned_model": None,
    "finished_at": None,
    "hyperparameters": {"n_epochs": 3},
    "model": BASE_MODEL,
    "organization_id": "org-test",
    "result_files": [],
    "seed": 42,
    "status": "validating_files",
    "trained_tokens": None,
    "training_file": "file-abc123",
    "validation_file": None,
}


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("custom_llm_provider", "route"),
    [("openai", f"{API_BASE}/v1/fine_tuning/jobs"), ("azure", f"{API_BASE}/openai/fine_tuning/jobs")],
)
@pytest.mark.parametrize("prefixed", [True, False], ids=["provider-prefixed", "bare"])
async def test_create_sends_the_model_without_the_provider_prefix(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, route: str, prefixed: bool
) -> None:
    sent: Final = respx.post(url__startswith=route).mock(return_value=httpx.Response(200, json=PROVIDER_JOB))

    async with httpx.AsyncClient() as session:
        monkeypatch.setattr(litellm, "aclient_session", session)
        await litellm.acreate_fine_tuning_job(
            model=f"{custom_llm_provider}/{BASE_MODEL}" if prefixed else BASE_MODEL,
            training_file="file-abc123",
            custom_llm_provider=custom_llm_provider,
            api_key="sk-test",
            api_base=f"{API_BASE}/v1" if custom_llm_provider == "openai" else API_BASE,
            **({"api_version": "2024-10-21"} if custom_llm_provider == "azure" else {}),
        )

    assert json.loads(sent.calls.last.request.content)["model"] == BASE_MODEL


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("custom_llm_provider", "api_base", "route", "sent_api_version"),
    [
        ("openai", f"{API_BASE}/v1", f"{API_BASE}/v1/fine_tuning/jobs", None),
        ("azure", API_BASE, f"{API_BASE}/openai/fine_tuning/jobs", "2024-10-21"),
    ],
)
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_create_with_api_version_reaches_the_provider_and_only_azure_gets_it(
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: Literal["openai", "azure"],
    api_base: str,
    route: str,
    sent_api_version: str | None,
    is_async: bool,
) -> None:
    sent: Final = respx.post(url__startswith=route).mock(return_value=httpx.Response(200, json=PROVIDER_JOB))
    request: Final = {
        "model": BASE_MODEL,
        "training_file": "file-abc123",
        "custom_llm_provider": custom_llm_provider,
        "api_key": "sk-test",
        "api_base": api_base,
        "api_version": "2024-10-21",
    }

    async with httpx.AsyncClient() as session:
        monkeypatch.setattr(litellm, "aclient_session", session)
        job: Final = (
            await litellm.acreate_fine_tuning_job(**request) if is_async else litellm.create_fine_tuning_job(**request)
        )

    assert isinstance(job, LiteLLMFineTuningJob)
    assert job.id == PROVIDER_JOB["id"]
    assert sent.calls.last.request.url.params.get("api-version") == sent_api_version


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_list_jobs_sends_the_token_behind_an_admin_oidc_env_api_key(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_SA_TOKEN", "env-token")
    listed: Final = respx.get(f"{API_BASE}/v1/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": [PROVIDER_JOB], "has_more": False})
    )
    request: Final = {
        "custom_llm_provider": "openai",
        "api_base": f"{API_BASE}/v1",
        **admin_api_key_secret_reference({"api_key": "oidc/env/OPENAI_SA_TOKEN", "api_base": f"{API_BASE}/v1"}),
    }

    await litellm.alist_fine_tuning_jobs(**request) if is_async else litellm.list_fine_tuning_jobs(**request)

    assert listed.calls.last.request.headers["Authorization"] == "Bearer env-token"


_AZURE_API_VERSION: Final = "2024-10-21"
_AZURE_CREDENTIAL_ENV_VARS: Final = (
    "AZURE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_AD_TOKEN",
    "AZURE_OPENAI_AD_TOKEN",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
    "AZURE_USERNAME",
    "AZURE_PASSWORD",
    "AZURE_FEDERATED_TOKEN_FILE",
)


class _EntraClientSecretCredential:
    def __init__(self, tenant_id: str, client_id: str, client_secret: str) -> None:
        self.issued_token: Final = f"entra-token-{tenant_id}-{client_id}-{client_secret}"

    def get_token(self, *scopes: str, **options: object) -> AccessToken:
        return AccessToken(self.issued_token, 4102444800)


_STATIC_TOKEN_CREDENTIALS: Final = MappingProxyType({"azure_ad_token": "static-entra-token"})
_CLIENT_SECRET_CREDENTIALS: Final = MappingProxyType(
    {"tenant_id": "fine-tuning-tenant", "client_id": "fine-tuning-client", "client_secret": "fine-tuning-secret"}
)
_ENV_API_KEY: Final = MappingProxyType({"AZURE_API_KEY": "env-api-key"})
_NO_ENV: Final = MappingProxyType({})

_AZURE_AUTH_CASES: Final = (
    pytest.param(_STATIC_TOKEN_CREDENTIALS, "static-entra-token", _NO_ENV, (True, None), id="azure-ad-token"),
    pytest.param(
        _CLIENT_SECRET_CREDENTIALS,
        "entra-token-fine-tuning-tenant-fine-tuning-client-fine-tuning-secret",
        _NO_ENV,
        (True, None),
        id="client-secret",
    ),
    pytest.param(
        _STATIC_TOKEN_CREDENTIALS, "static-entra-token", _ENV_API_KEY, (True, None), id="azure-ad-token-over-env-key"
    ),
    pytest.param(
        _CLIENT_SECRET_CREDENTIALS,
        "entra-token-fine-tuning-tenant-fine-tuning-client-fine-tuning-secret",
        _ENV_API_KEY,
        (True, None),
        id="client-secret-over-env-key",
    ),
    pytest.param(
        MappingProxyType({**_CLIENT_SECRET_CREDENTIALS, "api_key": "explicit-deployment-key"}),
        "entra-token-fine-tuning-tenant-fine-tuning-client-fine-tuning-secret",
        _ENV_API_KEY,
        (False, "explicit-deployment-key"),
        id="explicit-api-key-over-client-secret",
    ),
)

_AZURE_JOB_CALLS: Final = (
    pytest.param("create", "POST", "/openai/fine_tuning/jobs", PROVIDER_JOB, id="create"),
    pytest.param("retrieve", "GET", "/openai/fine_tuning/jobs/ftjob-abc123", PROVIDER_JOB, id="retrieve"),
    pytest.param(
        "cancel",
        "POST",
        "/openai/fine_tuning/jobs/ftjob-abc123/cancel",
        {**PROVIDER_JOB, "status": "cancelled"},
        id="cancel",
    ),
    pytest.param(
        "list",
        "GET",
        "/openai/fine_tuning/jobs",
        {"object": "list", "data": [PROVIDER_JOB], "has_more": False},
        id="list",
    ),
)


async def _call_azure_job_api(operation: str, is_async: bool, call_kwargs: Mapping[str, object]) -> tuple[str, ...]:
    match operation, is_async:
        case "create", True:
            created: Final = await litellm.acreate_fine_tuning_job(
                model=BASE_MODEL, training_file="file-abc123", **call_kwargs
            )
            return (created.id,)
        case "create", False:
            return (litellm.create_fine_tuning_job(model=BASE_MODEL, training_file="file-abc123", **call_kwargs).id,)
        case "retrieve", True:
            return ((await litellm.aretrieve_fine_tuning_job(fine_tuning_job_id="ftjob-abc123", **call_kwargs)).id,)
        case "retrieve", False:
            return (litellm.retrieve_fine_tuning_job(fine_tuning_job_id="ftjob-abc123", **call_kwargs).id,)
        case "cancel", True:
            return ((await litellm.acancel_fine_tuning_job(fine_tuning_job_id="ftjob-abc123", **call_kwargs)).id,)
        case "cancel", False:
            return (litellm.cancel_fine_tuning_job(fine_tuning_job_id="ftjob-abc123", **call_kwargs).id,)
        case "list", True:
            return tuple(job.id for job in (await litellm.alist_fine_tuning_jobs(**call_kwargs)).data)
        case _:
            return tuple(job.id for job in litellm.list_fine_tuning_jobs(**call_kwargs).data)


@pytest.mark.parametrize("credentials, bearer_token, env, expected_auth", _AZURE_AUTH_CASES)
@pytest.mark.parametrize("operation, method, path, answer", _AZURE_JOB_CALLS)
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_azure_fine_tuning_jobs_prefer_deployment_entra_credentials_over_env_key(
    is_async: bool,
    operation: str,
    method: str,
    path: str,
    answer: Mapping[str, object],
    credentials: Mapping[str, str],
    bearer_token: str,
    env: Mapping[str, str],
    expected_auth: tuple[bool, str | None],
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    for env_var, value in env.items():
        monkeypatch.setenv(env_var, value)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("azure.identity.ClientSecretCredential", _EntraClientSecretCredential)
    api_base: Final = f"https://{request.node.callspec.id.lower()}.openai.azure.test"
    azure_route: Final = respx_mock.route(method=method, url__startswith=f"{api_base}{path}").respond(
        200, json=dict(answer)
    )

    job_ids: Final = await _call_azure_job_api(
        operation,
        is_async,
        {"custom_llm_provider": "azure", "api_base": api_base, "api_version": _AZURE_API_VERSION, **credentials},
    )

    assert job_ids == ("ftjob-abc123",)
    assert {
        (call.request.headers.get("authorization") == f"Bearer {bearer_token}", call.request.headers.get("api-key"))
        for call in azure_route.calls
    } == {expected_auth}


@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_azure_fine_tuning_create_ignores_a_caller_timeout_and_retries_so_it_cannot_multiply_job_creates(
    is_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://create-retries-{'async' if is_async else 'sync'}.openai.azure.test"
    create_route: Final = respx_mock.post(url__startswith=f"{api_base}/openai/fine_tuning/jobs").respond(
        500, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}}
    )

    with pytest.raises(openai.InternalServerError):
        await _call_azure_job_api(
            "create",
            is_async,
            {
                "custom_llm_provider": "azure",
                "api_base": api_base,
                "api_version": _AZURE_API_VERSION,
                "api_key": "create-retries-key",
                "max_retries": 6,
                "timeout": 0.5,
            },
        )

    assert [call.request.extensions["timeout"]["read"] for call in create_route.calls] == [
        openai.DEFAULT_TIMEOUT.read
    ] * (DEFAULT_MAX_RETRIES + 1)


# Azure 2025-02-01-preview answered 400 "try a newer API version that lets you set training_type explicitly" for a
# gpt-4.1 job naming trainingType GlobalStandard, and 2025-04-01-preview created it (live probe, 2026-12-15)
_FIRST_AZURE_API_VERSION_THAT_SETS_TRAINING_TYPE: Final = "2025-04-01-preview"
_PROXY_CLI_AZURE_API_VERSION: Final = next(param.default for param in run_server.params if param.name == "api_version")


@pytest.mark.parametrize("operation, method, path, answer", _AZURE_JOB_CALLS)
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize("proxy_wrote_its_default", [False, True], ids=["env-unset", "env-written-by-proxy-cli-default"])
async def test_azure_fine_tuning_jobs_with_no_api_version_use_one_that_can_set_the_training_type(
    proxy_wrote_its_default: bool,
    is_async: bool,
    operation: str,
    method: str,
    path: str,
    answer: Mapping[str, object],
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AZURE_API_VERSION", raising=False)
    if proxy_wrote_its_default:
        monkeypatch.setenv("AZURE_API_VERSION", _PROXY_CLI_AZURE_API_VERSION)
    monkeypatch.setattr(
        litellm, "azure_api_version_proxy_default", _PROXY_CLI_AZURE_API_VERSION if proxy_wrote_its_default else None
    )
    monkeypatch.setattr(litellm, "api_version", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://default-version-{request.node.callspec.id.lower()}.openai.azure.test"
    azure_route: Final = respx_mock.route(method=method, url__startswith=f"{api_base}{path}").respond(
        200, json=dict(answer)
    )

    await _call_azure_job_api(
        operation, is_async, {"custom_llm_provider": "azure", "api_base": api_base, "api_key": "default-version-key"}
    )

    (sent_version,) = {call.request.url.params["api-version"] for call in azure_route.calls}
    assert sent_version >= _FIRST_AZURE_API_VERSION_THAT_SETS_TRAINING_TYPE


@pytest.mark.parametrize(
    ("source", "version"),
    [
        ("env", _AZURE_API_VERSION),
        ("env", _PROXY_CLI_AZURE_API_VERSION),
        ("litellm.api_version", _AZURE_API_VERSION),
        ("litellm.api_version", _PROXY_CLI_AZURE_API_VERSION),
        ("litellm.AZURE_DEFAULT_API_VERSION", _AZURE_API_VERSION),
        ("litellm.AZURE_DEFAULT_API_VERSION-with-empty-env", _AZURE_API_VERSION),
    ],
)
async def test_azure_fine_tuning_create_keeps_an_operator_set_api_version(
    source: str,
    version: str,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AZURE_API_VERSION", raising=False)
    monkeypatch.setattr(litellm, "azure_api_version_proxy_default", None)
    monkeypatch.setattr(litellm, "api_version", None)
    match source:
        case "env":
            monkeypatch.setenv("AZURE_API_VERSION", version)
        case "litellm.AZURE_DEFAULT_API_VERSION":
            monkeypatch.setattr(litellm, "AZURE_DEFAULT_API_VERSION", version)
        case "litellm.AZURE_DEFAULT_API_VERSION-with-empty-env":
            monkeypatch.setenv("AZURE_API_VERSION", "")
            monkeypatch.setattr(litellm, "AZURE_DEFAULT_API_VERSION", version)
        case _:
            monkeypatch.setattr(litellm, "api_version", version)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://operator-version-{request.node.callspec.id.lower().replace('.', '-')}.openai.azure.test"
    create_route: Final = respx_mock.post(url__startswith=f"{api_base}/openai/fine_tuning/jobs").respond(
        200, json=PROVIDER_JOB
    )

    await _call_azure_job_api(
        "create", True, {"custom_llm_provider": "azure", "api_base": api_base, "api_key": "operator-version-key"}
    )

    assert create_route.calls.last.request.url.params["api-version"] == version


@pytest.mark.parametrize(
    ("named", "sent"),
    [
        ({"trainingType": "GlobalStandard"}, {"trainingType": "GlobalStandard"}),
        ({"extra_body": {"trainingType": "GlobalStandard"}}, {"trainingType": "GlobalStandard"}),
        ({}, {}),
    ],
    ids=["named", "named-in-extra-body", "none"],
)
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_azure_fine_tuning_create_sends_only_the_training_type_the_caller_named(
    named: Mapping[str, str],
    sent: Mapping[str, str],
    is_async: bool,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://training-type-{request.node.callspec.id.lower()}.openai.azure.test"
    create_route: Final = respx_mock.post(url__startswith=f"{api_base}/openai/fine_tuning/jobs").respond(
        200, json=PROVIDER_JOB
    )

    await _call_azure_job_api(
        "create",
        is_async,
        {
            "custom_llm_provider": "azure",
            "api_base": api_base,
            "api_key": "training-type-key",
            "api_version": _FIRST_AZURE_API_VERSION_THAT_SETS_TRAINING_TYPE,
            **named,
        },
    )

    body: Final = json.loads(create_route.calls.last.request.content)
    assert {key: value for key, value in body.items() if key == "trainingType"} == sent


@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_azure_fine_tuning_create_keeps_the_files_and_model_it_was_given_over_extra_body(
    is_async: bool, request: pytest.FixtureRequest, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://extra-body-{request.node.callspec.id.lower()}.openai.azure.test"
    create_route: Final = respx_mock.post(url__startswith=f"{api_base}/openai/fine_tuning/jobs").respond(
        200, json=PROVIDER_JOB
    )

    await _call_azure_job_api(
        "create",
        is_async,
        {
            "custom_llm_provider": "azure",
            "api_base": api_base,
            "api_key": "extra-body-key",
            "api_version": _FIRST_AZURE_API_VERSION_THAT_SETS_TRAINING_TYPE,
            "validation_file": "file-val123",
            "extra_body": {
                "trainingType": "GlobalStandard",
                "model": "another-base-model",
                "training_file": "file-someone-else",
                "validation_file": "file-someone-else-val",
                "suffix": "from-extra-body",
            },
        },
    )

    body: Final = json.loads(create_route.calls.last.request.content)
    sent: Final = ("model", "training_file", "validation_file", "suffix", "trainingType")
    assert {key: body.get(key) for key in sent} == {
        "model": BASE_MODEL,
        "training_file": "file-abc123",
        "validation_file": "file-val123",
        "suffix": None,
        "trainingType": "GlobalStandard",
    }


@pytest.mark.parametrize(
    ("operation", "kwargs"),
    [
        ("create_fine_tuning_job", {"model": BASE_MODEL, "training_file": "file-abc123"}),
        ("cancel_fine_tuning_job", {"fine_tuning_job_id": "ftjob-abc123"}),
        ("list_fine_tuning_jobs", {}),
        ("retrieve_fine_tuning_job", {"fine_tuning_job_id": "ftjob-abc123"}),
    ],
)
def test_unsupported_provider_error_names_the_operation_that_was_called(
    operation: str, kwargs: Mapping[str, str]
) -> None:
    with pytest.raises(litellm.exceptions.BadRequestError) as exc_info:
        getattr(litellm, operation)(**kwargs, custom_llm_provider="cohere")

    assert f"cohere for '{operation}'" in exc_info.value.message
    assert exc_info.value.response.request.method.lower() == operation
