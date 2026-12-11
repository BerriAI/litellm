from __future__ import annotations

import json

import httpx
import openai
import pytest
import respx

import litellm
from litellm.types.utils import LiteLLMFineTuningJob
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-ft-key"


def _ft_job_payload(
    *,
    job_id: str = "ftjob-sdk-1",
    model: str = "gpt-4o-mini-2024-07-18",
    training_file: str = "file-train-1",
    status: str = "queued",
) -> dict[str, object]:
    return {
        "id": job_id,
        "object": "fine_tuning.job",
        "model": model,
        "created_at": 1700000000,
        "finished_at": None,
        "fine_tuned_model": None,
        "organization_id": "org-test",
        "result_files": [],
        "status": status,
        "validation_file": None,
        "training_file": training_file,
        "hyperparameters": {
            "n_epochs": 3,
            "batch_size": "auto",
            "learning_rate_multiplier": "auto",
        },
        "trained_tokens": None,
        "error": {"code": None, "message": None, "param": None},
        "seed": 42,
    }


def test_create_fine_tuning_job_sync_sends_hyperparameters_and_returns_job() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/fine_tuning/jobs").mock(
            return_value=httpx.Response(200, json=_ft_job_payload())
        )

        result = litellm.create_fine_tuning_job(
            model="openai/gpt-4o-mini-2024-07-18",
            training_file="file-train-1",
            validation_file="file-val-1",
            hyperparameters={"n_epochs": 3},
            suffix="sdk-test",
            seed=42,
            custom_llm_provider="openai",
            extra_headers={"X-FT-Trace": "ft-1"},
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMFineTuningJob)
    assert result.id == "ftjob-sdk-1"
    assert result.status == "queued"

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert "x-ft-trace" not in sent.headers
    body = json.loads(sent.content)
    assert body["model"] == "gpt-4o-mini-2024-07-18"
    assert body["training_file"] == "file-train-1"
    assert body["validation_file"] == "file-val-1"
    assert body["hyperparameters"]["n_epochs"] == 3
    assert body["suffix"] == "sdk-test"
    assert body["seed"] == 42


@pytest.mark.asyncio
async def test_acreate_fine_tuning_job_creates_job_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/fine_tuning/jobs").mock(
            return_value=httpx.Response(200, json=_ft_job_payload(job_id="ftjob-async-1"))
        )

        result = await litellm.acreate_fine_tuning_job(
            model="gpt-4o-mini-2024-07-18",
            training_file="file-train-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMFineTuningJob)
    assert result.id == "ftjob-async-1"
    assert json.loads(route.calls[0].request.content)["training_file"] == "file-train-2"


def test_retrieve_fine_tuning_job_sync_fetches_by_id() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/fine_tuning/jobs/ftjob-sdk-1").mock(
            return_value=httpx.Response(200, json=_ft_job_payload(status="succeeded"))
        )

        result = litellm.retrieve_fine_tuning_job(
            fine_tuning_job_id="ftjob-sdk-1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMFineTuningJob)
    assert result.id == "ftjob-sdk-1"
    assert result.status == "succeeded"
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_aretrieve_fine_tuning_job_fetches_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/fine_tuning/jobs/ftjob-sdk-2").mock(
            return_value=httpx.Response(200, json=_ft_job_payload(job_id="ftjob-sdk-2", status="running"))
        )

        result = await litellm.aretrieve_fine_tuning_job(
            fine_tuning_job_id="ftjob-sdk-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "ftjob-sdk-2"
    assert result.status == "running"


def test_cancel_fine_tuning_job_sync_posts_cancel() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/fine_tuning/jobs/ftjob-sdk-1/cancel").mock(
            return_value=httpx.Response(200, json=_ft_job_payload(status="cancelled"))
        )

        result = litellm.cancel_fine_tuning_job(
            fine_tuning_job_id="ftjob-sdk-1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, LiteLLMFineTuningJob)
    assert result.status == "cancelled"
    assert route.calls[0].request.method == "POST"


@pytest.mark.asyncio
async def test_acancel_fine_tuning_job_posts_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/fine_tuning/jobs/ftjob-sdk-3/cancel").mock(
            return_value=httpx.Response(200, json=_ft_job_payload(job_id="ftjob-sdk-3", status="cancelled"))
        )

        result = await litellm.acancel_fine_tuning_job(
            fine_tuning_job_id="ftjob-sdk-3",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "ftjob-sdk-3"
    assert result.status == "cancelled"


def test_list_fine_tuning_jobs_sync_passes_pagination_params() -> None:
    payload = {
        "object": "list",
        "data": [_ft_job_payload(job_id="ftjob-1"), _ft_job_payload(job_id="ftjob-2")],
        "has_more": False,
    }
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/fine_tuning/jobs").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = litellm.list_fine_tuning_jobs(
            after="ftjob-0",
            limit=2,
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 2
    assert result.data[0].id == "ftjob-1"
    params = route.calls[0].request.url.params
    assert params.get("after") == "ftjob-0"
    assert params.get("limit") == "2"


@pytest.mark.asyncio
async def test_alist_fine_tuning_jobs_returns_jobs_page(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "object": "list",
        "data": [_ft_job_payload(job_id="ftjob-a1")],
        "has_more": False,
    }

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/fine_tuning/jobs").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = await litellm.alist_fine_tuning_jobs(
            limit=5,
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 1
    assert result.data[0].id == "ftjob-a1"


def test_fine_tuning_azure_retrieve_routes_to_azure_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(
            "https://test-ft.openai.azure.com/openai/fine_tuning/jobs/ftjob-az-1?api-version=2024-07-01-preview"
        ).mock(return_value=httpx.Response(200, json=_ft_job_payload(job_id="ftjob-az-1")))

        result = litellm.retrieve_fine_tuning_job(
            fine_tuning_job_id="ftjob-az-1",
            custom_llm_provider="azure",
            api_key=TEST_API_KEY,
            api_base="https://test-ft.openai.azure.com",
            api_version="2024-07-01-preview",
        )

    assert result.id == "ftjob-az-1"
    assert route.calls[0].request.headers["api-key"] == TEST_API_KEY


def test_retrieve_fine_tuning_job_raises_on_upstream_not_found() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/fine_tuning/jobs/ftjob-missing").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "No fine-tuning job found", "type": "invalid_request_error"}},
            )
        )

        with pytest.raises((litellm.NotFoundError, openai.NotFoundError)):
            litellm.retrieve_fine_tuning_job(
                fine_tuning_job_id="ftjob-missing",
                custom_llm_provider="openai",
                api_key=TEST_API_KEY,
                max_retries=0,
            )
