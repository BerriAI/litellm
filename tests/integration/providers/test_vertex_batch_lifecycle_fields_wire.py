import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import Gateway, JsonValue
from integration._support.process import owned_proxy
from integration._support.vertex import service_account_json
from integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.timeout(240)

_PROJECT: Final = "scripted-project"
_LOCATION: Final = "us-central1"
_BACKEND: Final = "gemini-2.5-flash"
_MODEL_RESOURCE: Final = f"publishers/google/models/{_BACKEND}"
_BUCKET: Final = "scripted-batch-bucket"
_JOBS_PATH: Final = f"/v1/projects/{_PROJECT}/locations/{_LOCATION}/batchPredictionJobs"
_CREATE_TIME: Final = "2026-07-24T20:00:00Z"
_START_TIME: Final = "2026-07-24T20:01:30Z"
_END_TIME: Final = "2026-07-24T20:04:45Z"
# Vertex serialises these int64 counts as JSON strings and leaves out the ones that are zero.
_COMPLETION_STATS: Final = {"successfulCount": "2", "failedCount": "1", "incompleteCount": "1"}


@dataclass(frozen=True, slots=True)
class _FinalState:
    job_id: str
    vertex_state: str
    openai_status: str
    ended_at_field: str


_FINAL_STATES: Final[Mapping[str, _FinalState]] = {
    "succeeded": _FinalState("7400000000000000001", "JOB_STATE_SUCCEEDED", "completed", "completed_at"),
    "failed": _FinalState("7400000000000000002", "JOB_STATE_FAILED", "failed", "failed_at"),
    "cancelled": _FinalState("7400000000000000003", "JOB_STATE_CANCELLED", "cancelled", "cancelled_at"),
}


def _epoch(timestamp: str) -> int:
    return int(datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp())


def _input_file(case: str) -> str:
    return f"gs://{_BUCKET}/litellm-vertex-files/{_MODEL_RESOURCE}/{case}.jsonl"


def _job(case: str, *, finished: bool) -> bytes:
    final: Final = _FINAL_STATES[case]
    job: Final[dict[str, JsonValue]] = {
        "name": f"{_JOBS_PATH.removeprefix('/v1/')}/{final.job_id}",
        "displayName": "litellm-vertex-batch-scripted",
        "model": _MODEL_RESOURCE,
        "inputConfig": {"gcsSource": {"uris": [_input_file(case)]}, "instancesFormat": "jsonl"},
        "state": final.vertex_state if finished else "JOB_STATE_PENDING",
        "createTime": _CREATE_TIME,
        "updateTime": _END_TIME if finished else _CREATE_TIME,
    }
    if finished:
        job |= {"startTime": _START_TIME, "endTime": _END_TIME, "completionStats": _COMPLETION_STATS}
    return json.dumps(job).encode()


def _vertex_peer(request: Request) -> Reply:
    path: Final = urlsplit(request.target).path
    if request.method == "POST" and path == "/_oauth/token":
        return Reply(body=b'{"access_token":"scripted-token","expires_in":3600,"token_type":"Bearer"}')
    if request.method == "POST" and path == _JOBS_PATH:
        uri: Final = json.loads(request.body)["inputConfig"]["gcsSource"]["uris"][0]
        case: Final = next(case for case in _FINAL_STATES if uri == _input_file(case))
        return Reply(body=_job(case, finished=False))
    if request.method == "GET" and path.startswith(f"{_JOBS_PATH}/"):
        job_id: Final = path.rsplit("/", 1)[-1]
        case_for_id: Final = next(case for case, final in _FINAL_STATES.items() if final.job_id == job_id)
        return Reply(body=_job(case_for_id, finished=True))
    return Reply(status=404, body=b'{"error": {"code": 404, "message": "not scripted"}}')


def _config_allowing(directory: Path, vertex: Wire) -> Path:
    # Batch retrieve fetches the job through the SSRF guard, which rejects the peer's loopback address.
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration: Final = {
        **shipped,
        "litellm_settings": {**shipped["litellm_settings"], "user_url_allowed_hosts": [urlsplit(vertex.url).netloc]},
    }
    path: Final = directory / "vertex-batch-lifecycle.yaml"
    path.write_text(yaml.safe_dump(configuration))
    return path


@pytest.fixture(scope="module")
def retrieved_batches(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Mapping[str, dict[str, JsonValue]]]:
    directory: Final = tmp_path_factory.mktemp("vertex-batch-lifecycle")
    with (
        wire_server(_vertex_peer) as vertex,
        owned_proxy(session_gateway, directory, {}, config=_config_allowing(directory, vertex)) as candidate,
        candidate.scenario() as scenario,
    ):
        try:
            model: Final = scenario.model(
                model=f"vertex_ai/{_BACKEND}",
                api_key=None,
                api_base=vertex.url,
                vertex_project=_PROJECT,
                vertex_location=_LOCATION,
                vertex_credentials=service_account_json(_PROJECT, vertex.url),
                num_retries=0,
            )
        except AssertionError as error:
            pytest.fail(f"could not register the scripted Vertex deployment: {error}")
        batches: Final[dict[str, dict[str, JsonValue]]] = {}
        for case in _FINAL_STATES:
            created = candidate.request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": _input_file(case),
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "model": model,
                },
            )
            if created.status_code != 200:
                pytest.fail(f"{case}: POST /v1/batches returned {created.status_code}: {created.text}")
            retrieved = candidate.request("GET", f"/v1/batches/{created.json()['id']}")
            if retrieved.status_code != 200:
                pytest.fail(f"{case}: GET /v1/batches/{{id}} returned {retrieved.status_code}: {retrieved.text}")
            batches[case] = retrieved.json()
        yield batches


@pytest.mark.parametrize("case", list(_FINAL_STATES))
def test_guard_retrieved_vertex_batch_reports_its_final_status_and_create_time(
    retrieved_batches: Mapping[str, dict[str, JsonValue]], case: str
) -> None:
    batch: Final = retrieved_batches[case]
    assert (batch["status"], batch["created_at"]) == (_FINAL_STATES[case].openai_status, _epoch(_CREATE_TIME)), batch


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BUG: Vertex batches drop startTime, endTime and completionStats "
    "https://github.com/BerriAI/litellm/issues/59648",
)
@pytest.mark.parametrize("case", list(_FINAL_STATES))
def test_regression_retrieved_vertex_batch_reports_when_it_ran_and_its_row_counts(
    retrieved_batches: Mapping[str, dict[str, JsonValue]], case: str
) -> None:
    batch: Final = retrieved_batches[case]
    ended_at_field: Final = _FINAL_STATES[case].ended_at_field
    assert (batch.get("in_progress_at"), batch.get(ended_at_field)) == (_epoch(_START_TIME), _epoch(_END_TIME)), (
        f"the batch should start at Vertex's startTime and end, in {ended_at_field}, at its endTime: {batch}"
    )
    counts: Final = batch.get("request_counts")
    assert isinstance(counts, dict), f"the batch should carry Vertex's completionStats as request_counts: {batch}"
    assert (counts.get("completed"), counts.get("failed")) == (2, 1), counts
    total: Final = counts.get("total")
    assert isinstance(total, int) and total >= 3, counts
