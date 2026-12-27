import base64
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.vertex import service_account_json
from integration._support.wire import Reply, Request, Wire, wire_server

PROJECT: Final = "cc-scripted-project"
LOCATION: Final = "us-central1"
MODEL: Final = "vertex_ai/gemini-2.5-flash"
VERTEX_MODEL_RESOURCE: Final = "publishers/google/models/gemini-2.5-flash"
BUCKET: Final = "integration-batch-bucket"
INPUT_FILE_ID: Final = f"gs://{BUCKET}/litellm-vertex-files/{VERTEX_MODEL_RESOURCE}/input.jsonl"
OUTPUT_PREFIX: Final = INPUT_FILE_ID.rsplit("/", 1)[0]
JOBS_BASE: Final = f"/v1/projects/{PROJECT}/locations/{LOCATION}/batchPredictionJobs"


def _encoded(raw: str, model: str, prefix: str) -> str:
    return prefix + base64.urlsafe_b64encode(f"litellm:{raw};model,{model}".encode()).decode().rstrip("=")


def _vertex_job(
    job_id: str,
    state: str,
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    completion_stats: dict[str, object] | None = None,
    error: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "name": f"projects/{PROJECT}/locations/{LOCATION}/batchPredictionJobs/{job_id}",
        "displayName": f"litellm-vertex-batch-{job_id}",
        "model": VERTEX_MODEL_RESOURCE,
        "inputConfig": {"gcsSource": {"uris": [INPUT_FILE_ID]}, "instancesFormat": "jsonl"},
        "outputConfig": {"predictionsFormat": "jsonl", "gcsDestination": {"outputUriPrefix": OUTPUT_PREFIX}},
        "state": state,
        "createTime": "2026-12-09T15:17:08.803832Z",
        "updateTime": "2026-12-09T15:21:10.084028Z",
        **({"startTime": start_time} if start_time is not None else {}),
        **({"endTime": end_time} if end_time is not None else {}),
        **({"completionStats": completion_stats} if completion_stats is not None else {}),
        **({"error": error} if error is not None else {}),
    }


JOBS: Final[dict[str, dict[str, object]]] = {
    "4333135957394980864": _vertex_job(
        "4333135957394980864",
        "JOB_STATE_SUCCEEDED",
        start_time="2026-12-09T15:18:23.986446Z",
        end_time="2026-12-09T15:21:10.084028Z",
        completion_stats={"successfulCount": "3"},
    ),
    "4333135957394980865": _vertex_job(
        "4333135957394980865",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
        start_time="2026-12-09T15:18:23.986446Z",
        end_time="2026-12-09T15:21:10.084028Z",
        completion_stats={"successfulCount": "2", "failedCount": "1", "incompleteCount": "1"},
    ),
    "8878160372536705024": _vertex_job(
        "8878160372536705024",
        "JOB_STATE_FAILED",
        end_time="2026-12-06T14:21:57.340108Z",
        error={"code": 3, "message": "Invalid input"},
    ),
    "823458557650272256": _vertex_job(
        "823458557650272256",
        "JOB_STATE_CANCELLED",
        end_time="2026-12-18T02:03:19.881676Z",
        error={"code": 1, "message": "CANCELED"},
    ),
    "9999135957394980866": _vertex_job(
        "9999135957394980866",
        "JOB_STATE_EXPIRED",
        start_time="2026-12-09T15:18:23Z",
        completion_stats={"successfulCount": "1", "incompleteCount": "2"},
    ),
    "9999135957394980867": _vertex_job(
        "9999135957394980867",
        "JOB_STATE_RUNNING",
        start_time="2026-12-09T15:18:23Z",
        completion_stats={"successfulCount": "1", "failedCount": "0", "incompleteCount": "4"},
    ),
    "9999135957394980868": _vertex_job(
        "9999135957394980868",
        "JOB_STATE_RUNNING",
        start_time="2026-12-09T15:18:23Z",
        completion_stats={},
    ),
}


def _vertex_peer(request: Request) -> Reply:
    path: Final = request.target.split("?", 1)[0]
    if request.method == "POST" and path == "/_oauth/token":
        return Reply(body=b'{"access_token":"scripted-token","token_type":"Bearer","expires_in":3600}')
    assert request.headers.get("authorization") == "Bearer scripted-token", request.headers
    if request.method == "POST" and path.endswith(":cancel"):
        return Reply(body=b"{}")
    if request.method == "GET" and path.startswith(f"{JOBS_BASE}/"):
        job_id: Final = path.rsplit("/", 1)[-1]
        job: Final = JOBS.get(job_id)
        if job is not None:
            return Reply(body=json.dumps(job).encode())
    return Reply(status=404, body=f"unexpected {request.method} {request.target}".encode())


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    api: Wire


def _config_allowing(directory: Path, api: Wire) -> Path:
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration: Final = {
        **shipped,
        "litellm_settings": {**shipped["litellm_settings"], "user_url_allowed_hosts": [urlsplit(api.url).netloc]},
    }
    path: Final = directory / "vertex-batch-timestamps.yaml"
    path.write_text(yaml.safe_dump(configuration))
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("vertex-batch-timestamps")
    with (
        gateway_from_environment() as environment,
        wire_server(_vertex_peer) as api,
        owned_proxy(
            environment,
            directory,
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
            config=_config_allowing(directory, api),
        ) as candidate,
    ):
        yield Rig(candidate, api)


@pytest.mark.parametrize(
    (
        "job_id",
        "expected_status",
        "expected_in_progress_at",
        "expected_completed_at",
        "expected_failed_at",
        "expected_cancelled_at",
        "expected_expired_at",
        "expected_request_counts",
    ),
    [
        (
            "4333135957394980864",
            "completed",
            1796829503,
            1796829670,
            None,
            None,
            None,
            {"completed": 3, "failed": 0, "total": 3},
        ),
        (
            "4333135957394980865",
            "completed",
            1796829503,
            1796829670,
            None,
            None,
            None,
            {"completed": 2, "failed": 1, "total": 4},
        ),
        (
            "8878160372536705024",
            "failed",
            None,
            None,
            1796566917,
            None,
            None,
            None,
        ),
        (
            "823458557650272256",
            "cancelled",
            None,
            None,
            None,
            1797559399,
            None,
            None,
        ),
        (
            "9999135957394980866",
            "expired",
            1796829503,
            None,
            None,
            None,
            1796829670,
            {"completed": 1, "failed": 0, "total": 3},
        ),
        (
            "9999135957394980867",
            "in_progress",
            1796829503,
            None,
            None,
            None,
            None,
            {"completed": 1, "failed": 0, "total": 5},
        ),
        (
            "9999135957394980868",
            "in_progress",
            1796829503,
            None,
            None,
            None,
            None,
            None,
        ),
    ],
)
def test_vertex_batch_retrieve_maps_timestamps_and_request_counts(
    rig: Rig,
    job_id: str,
    expected_status: str,
    expected_in_progress_at: int | None,
    expected_completed_at: int | None,
    expected_failed_at: int | None,
    expected_cancelled_at: int | None,
    expected_expired_at: int | None,
    expected_request_counts: dict[str, int] | None,
) -> None:
    with rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=MODEL,
            api_key=None,
            api_base=rig.api.url,
            vertex_project=PROJECT,
            vertex_location=LOCATION,
            vertex_credentials=service_account_json(PROJECT, rig.api.url),
        )
        encoded_batch_id: Final = _encoded(job_id, model, "batch_")
        response: Final = rig.gateway.request("GET", f"/v1/batches/{encoded_batch_id}")
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert (
            body["status"],
            body["in_progress_at"],
            body["completed_at"],
            body["failed_at"],
            body["cancelled_at"],
            body["expired_at"],
            body["request_counts"],
        ) == (
            expected_status,
            expected_in_progress_at,
            expected_completed_at,
            expected_failed_at,
            expected_cancelled_at,
            expected_expired_at,
            expected_request_counts,
        ), response.text


def test_vertex_batch_cancel_maps_cancelled_at(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=MODEL,
            api_key=None,
            api_base=rig.api.url,
            vertex_project=PROJECT,
            vertex_location=LOCATION,
            vertex_credentials=service_account_json(PROJECT, rig.api.url),
        )
        encoded_batch_id: Final = _encoded("823458557650272256", model, "batch_")
        response: Final = rig.gateway.request("POST", f"/v1/batches/{encoded_batch_id}/cancel", {})
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert (
            body["status"],
            body["cancelled_at"],
            body["completed_at"],
            body["failed_at"],
            body["expired_at"],
        ) == ("cancelled", 1797559399, None, None, None), response.text
