"""
require_managed_files enforcement for litellm/proxy/fine_tuning_endpoints/endpoints.py

Ownership rows only exist for LiteLLM managed ids. A raw provider id sent to these
routes is forwarded to the provider under the shared proxy credentials with no tenant
check, so any caller who learns another tenant's file id can train on it, and any
caller who learns another tenant's job id can read or cancel it.

Each test asserts BOTH that the request is rejected AND that every downstream provider
seam stayed untouched, so a guard that raises after the provider call would still fail.
"""

import base64
from contextlib import ExitStack
from dataclasses import dataclass
from collections.abc import Callable
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest
import respx


from fastapi import Response
from fastapi.testclient import TestClient

import litellm
import litellm.proxy.fine_tuning_endpoints.endpoints as endpoints
import litellm.proxy.proxy_server as proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.llms.openai import LiteLLMFineTuningJobCreate
from litellm.types.utils import LiteLLMFineTuningJob, SpecialEnums

RAW_FILE_ID = "file-victim-abc123"
RAW_JOB_ID = "ftjob-victim-abc123"


def _unified_file_id(unified_id: str = "victim-unified-id", provider_file_id: str = RAW_FILE_ID) -> str:
    unified = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/json", unified_id, "gpt-4o-mini", provider_file_id, "gpt-4o-mini-id"
    )
    return base64.urlsafe_b64encode(unified.encode()).decode().rstrip("=")


def _unified_job_id() -> str:
    unified = SpecialEnums.LITELLM_MANAGED_GENERIC_RESPONSE_COMPLETE_STR.value.format("gpt-4o-mini-id", RAW_JOB_ID)
    return base64.urlsafe_b64encode(unified.encode()).decode().rstrip("=")


def _decode_unified_id(encoded_id: str) -> str:
    padding: Final = "=" * (-len(encoded_id) % 4)
    return base64.urlsafe_b64decode(f"{encoded_id}{padding}").decode()


def _job(validation_file: str | None = None) -> LiteLLMFineTuningJob:
    job = LiteLLMFineTuningJob(
        id=RAW_JOB_ID,
        created_at=1234567890,
        fine_tuned_model=None,
        finished_at=None,
        hyperparameters={"n_epochs": 1},
        model="gpt-4o-mini",
        object="fine_tuning.job",
        organization_id="org-test",
        result_files=[],
        seed=0,
        status="running",
        trained_tokens=None,
        training_file=RAW_FILE_ID,
        validation_file=validation_file,
    )
    job._hidden_params = {}
    return job


class FakeRequest:
    def __init__(self):
        self.headers = {}
        self.query_params = {}

    async def json(self):
        return {}


@dataclass(frozen=True)
class ManagedResourceAccessCheckerStub:
    file_access: bool = True
    object_access: bool = True

    async def can_user_call_unified_file_id(
        self,
        unified_file_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        return self.file_access

    async def can_user_call_unified_object_id(
        self,
        unified_object_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        return self.object_access


class Seams:
    def __init__(self, router: MagicMock, litellm_calls: dict[str, AsyncMock], logging: MagicMock):
        self.router = router
        self.litellm_calls = litellm_calls
        self.logging = logging

    def assert_no_provider_call(self) -> None:
        for name, mock in self.litellm_calls.items():
            assert mock.call_count == 0, f"litellm.{name} was called"
        for name in ("acreate_fine_tuning_job", "aretrieve_fine_tuning_job", "acancel_fine_tuning_job"):
            assert getattr(self.router, name).call_count == 0, f"router.{name} was called"


@pytest.fixture
def seams():
    logging = MagicMock(spec=ProxyLogging)
    logging.post_call_success_hook = AsyncMock(side_effect=lambda **kw: kw["response"])
    logging.post_call_failure_hook = AsyncMock()
    logging.update_request_status = AsyncMock()
    logging.get_proxy_hook = MagicMock(return_value=None)

    router = MagicMock(spec=Router)
    router.acreate_fine_tuning_job = AsyncMock(return_value=_job())
    router.aretrieve_fine_tuning_job = AsyncMock(return_value=_job())
    router.acancel_fine_tuning_job = AsyncMock(return_value=_job())

    litellm_calls = {
        name: AsyncMock(return_value=_job())
        for name in ("acreate_fine_tuning_job", "aretrieve_fine_tuning_job", "acancel_fine_tuning_job")
    }

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "common_processing_pre_call_logic",
                AsyncMock(side_effect=lambda self=None, **kw: (self.data if self else {}, MagicMock())),
            )
        )
        stack.enter_context(patch.object(ProxyBaseLLMRequestProcessing, "get_custom_headers", MagicMock(return_value={})))
        for name, mock in litellm_calls.items():
            stack.enter_context(patch.object(litellm, name, mock))
        stack.enter_context(patch.object(proxy_server, "llm_router", router))
        stack.enter_context(patch.object(proxy_server, "proxy_logging_obj", logging))
        stack.enter_context(patch.object(proxy_server, "premium_user", True))
        stack.enter_context(patch.object(proxy_server, "general_settings", {}))
        stack.enter_context(patch.object(proxy_server, "proxy_config", MagicMock()))
        stack.enter_context(patch.object(proxy_server, "version", "test-version"))
        stack.enter_context(patch.object(endpoints, "fine_tuning_config", [{"custom_llm_provider": "openai"}]))
        yield Seams(router=router, litellm_calls=litellm_calls, logging=logging)


async def _create(training_file: str, validation_file: str | None = None):
    return await endpoints.create_fine_tuning_job(
        request=FakeRequest(),
        fastapi_response=Response(),
        fine_tuning_request=LiteLLMFineTuningJobCreate(
            model="gpt-4o-mini",
            training_file=training_file,
            validation_file=validation_file,
            custom_llm_provider="openai",
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )


async def _retrieve(job_id: str):
    return await endpoints.retrieve_fine_tuning_job(
        request=FakeRequest(),
        fastapi_response=Response(),
        fine_tuning_job_id=job_id,
        custom_llm_provider="openai",
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )


async def _cancel(job_id: str):
    return await endpoints.cancel_fine_tuning_job(
        request=FakeRequest(),
        fastapi_response=Response(),
        fine_tuning_job_id=job_id,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )


@pytest.mark.asyncio
async def test_create__raw_training_file_rejected_when_managed_files_required(seams):
    with patch.object(litellm, "require_managed_files", True):
        with pytest.raises(ProxyException) as exc:
            await _create(RAW_FILE_ID)

    assert exc.value.code == "400"
    seams.assert_no_provider_call()


@pytest.mark.asyncio
async def test_create__raw_validation_file_rejected_when_managed_files_required(seams):
    """The validation file is uploaded and readable exactly like the training file,
    so a managed training_file must not smuggle a raw validation_file past the guard."""
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub()

    with patch.object(litellm, "require_managed_files", True):
        with pytest.raises(ProxyException) as exc:
            await _create(_unified_file_id(), validation_file=RAW_FILE_ID)

    assert exc.value.code == "400"
    seams.assert_no_provider_call()


@pytest.mark.asyncio
async def test_create__unified_training_file_allowed_when_managed_files_required(seams):
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub()
    unified_file_id: Final = _unified_file_id()

    with patch.object(litellm, "require_managed_files", True):
        response: Final = await _create(unified_file_id)

    assert seams.router.acreate_fine_tuning_job.call_count == 1
    assert response.hidden_params["unified_file_id"] == _decode_unified_id(unified_file_id)


MANAGED_VALIDATION_FILE_ID: Final = _unified_file_id("validation-unified-id", "file-provider-validation")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("validation_file", "provider_validation_file", "expected_validation_file"),
    [
        (None, None, None),
        (RAW_FILE_ID, RAW_FILE_ID, RAW_FILE_ID),
        (MANAGED_VALIDATION_FILE_ID, "file-provider-validation", MANAGED_VALIDATION_FILE_ID),
    ],
    ids=["no-validation-file", "raw-validation-file", "managed-validation-file"],
)
async def test_create__managed_job_returns_the_callers_file_ids(
    seams, validation_file: str | None, provider_validation_file: str | None, expected_validation_file: str | None
):
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub()
    seams.router.acreate_fine_tuning_job.return_value = _job(validation_file=provider_validation_file)
    training_file: Final = _unified_file_id()

    response: Final = await _create(training_file, validation_file=validation_file)

    assert (response.training_file, response.validation_file) == (training_file, expected_validation_file)


@pytest.mark.asyncio
async def test_create__other_teams_unified_training_file_rejected(seams):
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub(file_access=False)

    with patch.object(litellm, "require_managed_files", True):
        with pytest.raises(ProxyException) as exc:
            await _create(_unified_file_id())

    assert exc.value.code == "403"
    seams.assert_no_provider_call()


@pytest.mark.asyncio
async def test_create__raw_training_file_allowed_when_managed_files_not_required(seams):
    with patch.object(litellm, "require_managed_files", False):
        await _create(RAW_FILE_ID)

    assert seams.litellm_calls["acreate_fine_tuning_job"].call_count == 1


@pytest.mark.asyncio
async def test_retrieve__raw_job_id_rejected_when_managed_files_required(seams):
    with patch.object(litellm, "require_managed_files", True):
        with pytest.raises(ProxyException) as exc:
            await _retrieve(RAW_JOB_ID)

    assert exc.value.code == "400"
    seams.assert_no_provider_call()


@pytest.mark.asyncio
async def test_retrieve__unified_job_id_allowed_when_managed_files_required(seams):
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub()
    unified_job_id: Final = _unified_job_id()

    with patch.object(litellm, "require_managed_files", True):
        response: Final = await _retrieve(unified_job_id)

    assert seams.router.aretrieve_fine_tuning_job.call_count == 1
    assert response.hidden_params["unified_finetuning_job_id"] == _decode_unified_id(unified_job_id)


@pytest.mark.asyncio
async def test_cancel__raw_job_id_rejected_when_managed_files_required(seams):
    with patch.object(litellm, "require_managed_files", True):
        with pytest.raises(ProxyException) as exc:
            await _cancel(RAW_JOB_ID)

    assert exc.value.code == "400"
    seams.assert_no_provider_call()


@pytest.mark.asyncio
async def test_cancel__unified_job_id_allowed_when_managed_files_required(seams):
    seams.logging.get_proxy_hook.return_value = ManagedResourceAccessCheckerStub()
    unified_job_id: Final = _unified_job_id()

    with patch.object(litellm, "require_managed_files", True):
        response: Final = await _cancel(unified_job_id)

    assert seams.router.acancel_fine_tuning_job.call_count == 1
    assert response.hidden_params["unified_finetuning_job_id"] == _decode_unified_id(unified_job_id)


FINE_TUNING_API_BASE: Final = "https://fine-tuning.test/v1"
PROVIDER_JOBS_PAGE: Final = {
    "object": "list",
    "data": [
        {
            "id": RAW_JOB_ID,
            "created_at": 1234567890,
            "fine_tuned_model": None,
            "finished_at": None,
            "hyperparameters": {"n_epochs": 1},
            "model": "gpt-4o-mini",
            "object": "fine_tuning.job",
            "organization_id": "org-test",
            "result_files": [],
            "seed": 0,
            "status": "running",
            "trained_tokens": None,
            "training_file": RAW_FILE_ID,
            "validation_file": None,
        }
    ],
    "has_more": False,
}


async def _list(custom_llm_provider: str | None):
    return await endpoints.list_fine_tuning_jobs(
        request=FakeRequest(),
        fastapi_response=Response(),
        custom_llm_provider=custom_llm_provider,
        target_model_names=None,
        after=None,
        limit=None,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )


@pytest.mark.asyncio
async def test_list__rejected_when_neither_a_provider_nor_a_target_model_is_named(seams):
    with pytest.raises(ProxyException) as exc:
        await _list(custom_llm_provider=None)

    assert exc.value.code == "400"
    assert exc.value.message == "Invalid request, No litellm managed file id or custom_llm_provider provided."


@pytest.mark.asyncio
@respx.mock
async def test_list__returns_the_jobs_the_configured_provider_lists(seams):
    respx.get(f"{FINE_TUNING_API_BASE}/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=PROVIDER_JOBS_PAGE)
    )
    provider_config: Final = {
        "custom_llm_provider": "openai",
        "api_key": "sk-provider",
        "api_base": FINE_TUNING_API_BASE,
    }

    with patch.object(endpoints, "fine_tuning_config", [provider_config]):
        page: Final = await _list(custom_llm_provider="openai")

    assert [job.id for job in page.data] == [RAW_JOB_ID]
    assert page.has_more is False


@pytest.mark.parametrize(
    ("method", "path", "payload", "call_type"),
    [
        (
            "POST",
            "/v1/fine_tuning/jobs",
            {"model": "gpt-5.4-mini", "training_file": "file-1"},
            "acreate_fine_tuning_job",
        ),
        ("GET", "/v1/fine_tuning/jobs", None, "alist_fine_tuning_jobs"),
        ("POST", "/v1/fine_tuning/jobs/ftjob-1/cancel", None, "acancel_fine_tuning_job"),
    ],
)
def test_a_rejected_fine_tuning_request_logs_the_fine_tuning_call_type(
    monkeypatch: pytest.MonkeyPatch,
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    method: str,
    path: str,
    payload: dict[str, str] | None,
    call_type: str,
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", False)

    response: Final = admin_proxy_client.request(method, path, json=payload)

    assert response.is_error, response.text
    assert failed_spend_row() == ("failure", call_type)


AZURE_API_BASE: Final = "https://fine-tuning-azure.test"
AZURE_FINE_TUNING_CONFIG: Final = {
    "custom_llm_provider": "azure",
    "api_base": AZURE_API_BASE,
    "api_key": "azure-provider-key",
    "api_version": "2025-04-01-preview",
}
OPENAI_FINE_TUNING_CONFIG: Final = {
    "custom_llm_provider": "openai",
    "api_base": FINE_TUNING_API_BASE,
    "api_key": "openai-provider-key",
}


@dataclass(frozen=True)
class FineTuningProviders:
    azure: respx.Route
    openai: respx.Route


def _provider_answer(request: httpx.Request) -> httpx.Response:
    if request.method == "GET" and request.url.path.endswith("/fine_tuning/jobs"):
        return httpx.Response(200, json=PROVIDER_JOBS_PAGE)
    return httpx.Response(200, json=PROVIDER_JOBS_PAGE["data"][0])


@pytest.fixture
def fine_tuning_providers(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> FineTuningProviders:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.proxy_server import ProxyConfig

    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(endpoints, "fine_tuning_config", [AZURE_FINE_TUNING_CONFIG, OPENAI_FINE_TUNING_CONFIG])
    for name, value in (
        ("premium_user", True),
        ("llm_router", None),
        ("prisma_client", None),
        ("general_settings", {}),
        ("proxy_config", ProxyConfig()),
        ("proxy_logging_obj", ProxyLogging(user_api_key_cache=cache)),
        ("user_api_key_cache", cache),
        ("version", "test-version"),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    return FineTuningProviders(
        azure=respx_mock.route(url__startswith=AZURE_API_BASE).mock(side_effect=_provider_answer),
        openai=respx_mock.route(url__startswith=FINE_TUNING_API_BASE).mock(side_effect=_provider_answer),
    )


FINE_TUNING_ROUTES: Final = {
    "create": ("POST", "/v1/fine_tuning/jobs", {"model": "gpt-4.1-2025-04-14", "training_file": RAW_FILE_ID}),
    "retrieve": ("GET", f"/v1/fine_tuning/jobs/{RAW_JOB_ID}", {}),
    "list": ("GET", "/v1/fine_tuning/jobs", {}),
    "cancel": ("POST", f"/v1/fine_tuning/jobs/{RAW_JOB_ID}/cancel", {}),
}
PROVIDER_PATHS: Final = {
    "create": ("POST", "/openai/fine_tuning/jobs"),
    "retrieve": ("GET", f"/openai/fine_tuning/jobs/{RAW_JOB_ID}"),
    "list": ("GET", "/openai/fine_tuning/jobs"),
    "cancel": ("POST", f"/openai/fine_tuning/jobs/{RAW_JOB_ID}/cancel"),
}


def _send(
    client: TestClient,
    route: str,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    body: dict[str, str] | None = None,
) -> httpx.Response:
    method, path, route_body = FINE_TUNING_ROUTES[route]
    payload: Final = {**route_body, **(body or {})}
    return client.request(method, path, headers=headers, params=params, json=payload or None)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", list(FINE_TUNING_ROUTES))
@pytest.mark.parametrize(
    ("headers", "params", "body"),
    [
        ({"custom-llm-provider": "azure"}, None, None),
        (None, {"custom_llm_provider": "azure"}, None),
        (None, None, {"custom_llm_provider": "azure"}),
        ({"custom-llm-provider": "azure"}, {"custom_llm_provider": "openai"}, None),
        (None, {"custom_llm_provider": "azure"}, {"custom_llm_provider": "openai"}),
        ({"custom-llm-provider": "azure"}, None, {"custom_llm_provider": "openai"}),
    ],
    ids=["header", "query", "body", "header-over-query", "query-over-body", "header-over-body"],
)
def test_a_fine_tuning_route_sends_the_job_to_the_provider_the_caller_names(
    admin_proxy_client: TestClient,
    fine_tuning_providers: FineTuningProviders,
    route: str,
    headers: dict[str, str] | None,
    params: dict[str, str] | None,
    body: dict[str, str] | None,
) -> None:
    response: Final = _send(admin_proxy_client, route, headers=headers, params=params, body=body)

    assert response.status_code == 200, response.text
    assert fine_tuning_providers.openai.call_count == 0
    assert [(call.request.method, call.request.url.path) for call in fine_tuning_providers.azure.calls] == [
        PROVIDER_PATHS[route]
    ]
    assert fine_tuning_providers.azure.calls.last.request.headers["api-key"] == "azure-provider-key"


@pytest.mark.respx(assert_all_called=False)
def test_a_cancel_for_a_provider_with_no_fine_tuning_settings_never_reaches_openai(
    admin_proxy_client: TestClient,
    fine_tuning_providers: FineTuningProviders,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(endpoints, "fine_tuning_config", [OPENAI_FINE_TUNING_CONFIG])
    monkeypatch.setenv("AZURE_API_BASE", AZURE_API_BASE)
    monkeypatch.setenv("AZURE_API_KEY", "azure-env-key")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")

    response: Final = _send(admin_proxy_client, "cancel", headers={"custom-llm-provider": "azure"})

    assert response.status_code == 200, response.text
    assert fine_tuning_providers.openai.call_count == 0
    assert [(call.request.method, call.request.url.path) for call in fine_tuning_providers.azure.calls] == [
        PROVIDER_PATHS["cancel"]
    ]


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", list(FINE_TUNING_ROUTES))
def test_a_fine_tuning_route_rejects_a_provider_it_does_not_support_without_echoing_it(
    admin_proxy_client: TestClient,
    fine_tuning_providers: FineTuningProviders,
    route: str,
) -> None:
    unsupported: Final = "not-a-fine-tuning-provider-" + "x" * 2000

    response: Final = _send(admin_proxy_client, route, headers={"custom-llm-provider": unsupported})

    assert response.status_code == 400, response.text
    assert "openai, azure, vertex_ai" in response.text
    assert unsupported not in response.text
    assert fine_tuning_providers.azure.call_count == 0
    assert fine_tuning_providers.openai.call_count == 0
