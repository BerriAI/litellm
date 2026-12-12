import json
from collections.abc import Coroutine
from typing import Final, cast

import httpx
import pytest
import respx

import litellm
from litellm.llms.azure.fine_tuning.handler import AzureOpenAIFineTuningAPI
from litellm.llms.openai.fine_tuning.handler import OpenAIFineTuningAPI
from litellm.types.llms.openai import CreateFineTuningJobRequest

API_BASE: Final = "https://fine-tuning.test"
PROVIDER_JOB: Final = {
    "id": "ftjob-abc123",
    "object": "fine_tuning.job",
    "created_at": 1700000000,
    "error": None,
    "fine_tuned_model": None,
    "finished_at": None,
    "hyperparameters": {"n_epochs": 2},
    "model": "gpt-4.1-nano-2025-04-14",
    "organization_id": "org-test",
    "result_files": [],
    "seed": 42,
    "status": "validating_files",
    "trained_tokens": None,
    "training_file": "file-abc123",
    "validation_file": None,
}
JOB_DATA: Final[CreateFineTuningJobRequest] = {
    "model": "gpt-4.1-nano-2025-04-14",
    "training_file": "file-abc123",
    "hyperparameters": {"n_epochs": 2},
    "metadata": {"team": "search"},
    "method": {"type": "dpo", "dpo": {"hyperparameters": {"beta": 0.1}}},
    "suffix": "ranker",
    "extra_query": {"q": "1"},
    "timeout": 7.5,
}
SENT_BODY: Final = {
    "model": "gpt-4.1-nano-2025-04-14",
    "training_file": "file-abc123",
    "hyperparameters": {"n_epochs": 2},
    "metadata": {"team": "search"},
    "method": {"type": "dpo", "dpo": {"hyperparameters": {"beta": 0.1}}},
    "suffix": "ranker",
}


HANDLERS: Final = pytest.mark.parametrize(
    ("handler", "api_base", "api_version", "route", "provider_body"),
    [
        (OpenAIFineTuningAPI(), f"{API_BASE}/v1", None, f"{API_BASE}/v1/fine_tuning/jobs", {}),
        (AzureOpenAIFineTuningAPI(), API_BASE, "2024-10-21", f"{API_BASE}/openai/fine_tuning/jobs", {"trainingType": 1}),
    ],
    ids=["openai", "azure"],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
@HANDLERS
async def test_a_direct_handler_create_sends_every_job_field_query_and_timeout_it_was_given(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    handler: OpenAIFineTuningAPI,
    api_base: str,
    api_version: str | None,
    route: str,
    provider_body: dict[str, int],
    is_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    sent: Final = respx_mock.post(url__startswith=route).mock(return_value=httpx.Response(200, json=PROVIDER_JOB))

    created: Final = handler.create_fine_tuning_job(
        _is_async=is_async,
        create_fine_tuning_job_data=JOB_DATA,
        api_key="sk-test",
        api_base=api_base,
        api_version=api_version,
        timeout=600.0,
        max_retries=0,
        organization=None,
    )
    job: Final = await created if isinstance(created, Coroutine) else created

    request: Final = sent.calls.last.request
    assert json.loads(request.content) == {**SENT_BODY, **provider_body}
    assert request.url.params["q"] == "1"
    assert request.extensions["timeout"]["read"] == 7.5
    assert job.id == PROVIDER_JOB["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
@HANDLERS
async def test_a_direct_handler_create_with_extra_body_none_sends_keys_it_has_no_argument_for(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    handler: OpenAIFineTuningAPI,
    api_base: str,
    api_version: str | None,
    route: str,
    provider_body: dict[str, int],
    is_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    sent: Final = respx_mock.post(url__startswith=route).mock(return_value=httpx.Response(200, json=PROVIDER_JOB))
    job_data: Final = cast(
        CreateFineTuningJobRequest,
        {"model": "gpt-4.1-nano-2025-04-14", "training_file": "file-abc123", "extra_body": None, "user": "team-a"},
    )

    created: Final = handler.create_fine_tuning_job(
        _is_async=is_async,
        create_fine_tuning_job_data=job_data,
        api_key="sk-test",
        api_base=api_base,
        api_version=api_version,
        timeout=600.0,
        max_retries=0,
        organization=None,
    )
    job: Final = await created if isinstance(created, Coroutine) else created

    assert json.loads(sent.calls.last.request.content) == {
        "model": "gpt-4.1-nano-2025-04-14",
        "training_file": "file-abc123",
        "user": "team-a",
        **provider_body,
    }
    assert job.id == PROVIDER_JOB["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize(
    ("training_type_fields", "sent_training_type"),
    [({}, 1), ({"trainingType": 2}, 2), ({"extra_body": {"trainingType": 2}}, 2)],
    ids=["omitted-defaults-to-supervised", "top-level-kept", "extra-body-kept"],
)
async def test_a_direct_azure_handler_create_keeps_the_callers_training_type_wherever_it_is_given(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    training_type_fields: dict[str, object],
    sent_training_type: int,
    is_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    sent: Final = respx_mock.post(url__startswith=f"{API_BASE}/openai/fine_tuning/jobs").mock(
        return_value=httpx.Response(200, json=PROVIDER_JOB)
    )
    job_data: Final = cast(
        CreateFineTuningJobRequest,
        {"model": "gpt-4.1-nano-2025-04-14", "training_file": "file-abc123", **training_type_fields},
    )

    created: Final = AzureOpenAIFineTuningAPI().create_fine_tuning_job(
        _is_async=is_async,
        create_fine_tuning_job_data=job_data,
        api_key="sk-test",
        api_base=API_BASE,
        api_version="2024-10-21",
        timeout=600.0,
        max_retries=0,
        organization=None,
    )
    if isinstance(created, Coroutine):
        await created

    assert json.loads(sent.calls.last.request.content)["trainingType"] == sent_training_type
