"""A provider registered in `custom_provider_map` with a `BaseVideoConfig` serves /v1/videos create, status and content."""

import json
import shutil
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

from integration._support.client import Gateway, eventually, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

_SUPPORT_MODULE: Final = Path(__file__).resolve().parents[1] / "_support" / "custom_video_provider.py"
_PROMPT: Final = "a cat walking across a bridge"
_MP4: Final = b"\x00\x00\x00\x18ftypmp42" + b"queue-video-bytes"
_TIMED_POLL: Final = "timed-video-poll"
_TIMED_POLLS: Final = (
    "SELECT spend, (metadata::jsonb->'guardrail_information'->0->>'duration')::double precision AS seconds "
    'FROM "LiteLLM_SpendLogs" WHERE call_type = %s '
    "AND metadata::jsonb->'guardrail_information'->0->>'guardrail_name' = %s ORDER BY spend"
)
_JOB_CHARGES: Final = (
    'SELECT request_id, spend FROM "LiteLLM_SpendLogs" WHERE call_type = %s AND right(request_id, 11) = %s'
)


def _queue_backend(request: Request) -> Reply:
    if (request.method, request.target) == ("POST", "/jobs"):
        return Reply(body=json.dumps({"job_id": "job-7", "state": "queued"}).encode())
    if (request.method, request.target) == ("GET", "/jobs/job-7"):
        return Reply(body=json.dumps({"job_id": "job-7", "state": "done", "seconds": 8}).encode())
    if (request.method, request.target) == ("GET", "/jobs/job-7/file"):
        return Reply(body=_MP4, content_type="video/mp4")
    return Reply(status=404, body=json.dumps({"error": f"no route {request.method} {request.target}"}).encode())


def _write_config(path: Path, wire: Wire, *, billable: bool = False) -> Path:
    shutil.copy(_SUPPORT_MODULE, path.parent / "custom_video_provider.py")
    queue_handler: Final = "BILLABLE_VIDEO_CONFIG" if billable else "VIDEO_CONFIG"
    path.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": "queue-video",
                        "litellm_params": {
                            "model": "queue-video/seedance-1",
                            "api_base": wire.url,
                            "api_key": "queue-secret",
                        },
                    },
                    {
                        "model_name": "image-only-video",
                        "litellm_params": {
                            "model": "image-only/seedance-1",
                            "api_base": wire.url,
                            "api_key": "unused",
                        },
                    },
                ],
                "litellm_settings": {
                    "custom_provider_map": [
                        {"provider": "queue-video", "custom_handler": f"custom_video_provider.{queue_handler}"},
                        {"provider": "image-only", "custom_handler": "custom_video_provider.IMAGE_ONLY_HANDLER"},
                    ]
                },
                **(
                    {
                        "guardrails": [
                            {
                                "guardrail_name": _TIMED_POLL,
                                "litellm_params": {
                                    "guardrail": "custom_video_provider.TimedVideoPoll",
                                    "mode": "pre_call",
                                    "default_on": True,
                                },
                            }
                        ],
                        "general_settings": {"use_spend_logs_ledger": False, "proxy_batch_write_at": 1},
                    }
                    if billable
                    else {}
                ),
            }
        ),
        encoding="utf-8",
    )
    return path


def _lower_headers(request: Request) -> dict[str, str]:
    return {name.lower(): value for name, value in request.headers.items()}


def test_custom_provider_map_base_video_config_serves_create_status_and_content(
    gateway: Gateway, tmp_path: Path
) -> None:
    with ExitStack() as stack:
        wire: Final = stack.enter_context(wire_server(_queue_backend))
        config: Final = _write_config(tmp_path / "custom-video.yaml", wire)
        owned: Final = stack.enter_context(owned_proxy_process(gateway, tmp_path, {}, config=config))

        created: Final = owned.gateway.request(
            "POST", "/v1/videos", {"model": "queue-video", "prompt": _PROMPT, "seconds": "8"}
        )
        assert created.status_code == 200, created.text
        created_body: Final = created.json()
        assert created_body["status"] == "queued", created_body
        video_id: Final = created_body["id"]
        assert isinstance(video_id, str) and video_id.startswith("video_"), created_body

        submits: Final = wire.drain()
        assert [(r.method, r.target) for r in submits] == [("POST", "/jobs")], submits
        assert json.loads(submits[0].body) == {"model": "seedance-1", "prompt": _PROMPT, "seconds": "8"}
        assert _lower_headers(submits[0])["x-api-key"] == "queue-secret"

        status: Final = owned.gateway.request("GET", f"/v1/videos/{video_id}")
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "completed", status.text
        assert status.json()["id"] == video_id, status.text

        content: Final = owned.gateway.request("GET", f"/v1/videos/{video_id}/content")
        assert content.status_code == 200, content.text
        assert content.content == _MP4

        polls: Final = wire.drain()
        assert [(r.method, r.target) for r in polls] == [("GET", "/jobs/job-7"), ("GET", "/jobs/job-7/file")], polls
        assert all(_lower_headers(r)["x-api-key"] == "queue-secret" for r in polls)


def test_custom_provider_without_a_video_config_is_refused_with_400(gateway: Gateway, tmp_path: Path) -> None:
    with ExitStack() as stack:
        wire: Final = stack.enter_context(wire_server(_queue_backend))
        config: Final = _write_config(tmp_path / "custom-video.yaml", wire)
        owned: Final = stack.enter_context(owned_proxy_process(gateway, tmp_path, {}, config=config))

        refused: Final = owned.gateway.request("POST", "/v1/videos", {"model": "image-only-video", "prompt": _PROMPT})
        assert refused.status_code == 400, refused.text
        assert "video generation is not supported for image-only" in refused.text
        assert wire.drain() == ()


def test_completed_video_poll_records_one_timed_charge_across_duplicate_polls(gateway: Gateway, tmp_path: Path) -> None:
    poll_states: Final = iter(("running", "done", "done", "done"))

    def backend(request: Request) -> Reply:
        if (request.method, request.target) != ("GET", "/jobs/job-7"):
            return _queue_backend(request)
        state: Final = next(poll_states)
        return Reply(
            body=json.dumps({"job_id": "job-7", "state": state, "seconds": 8}).encode(),
            headers={"X-Job-Cost": "0.43"} if state == "done" else {},
        )

    today: Final = datetime.now(timezone.utc).date()
    window: Final = {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": today.isoformat()}
    with wire_server(backend) as wire, scratch_database("guardrail_video_poll") as database:
        config: Final = _write_config(tmp_path / "custom-video.yaml", wire, billable=True)
        with owned_proxy_process(gateway, tmp_path, {"DATABASE_URL": database}, config=config) as owned:
            proxy: Final = owned.gateway
            created: Final = proxy.post("/v1/videos", {"model": "queue-video", "prompt": _PROMPT, "seconds": "8"})
            assert created["status"] == "queued", created
            path: Final = f"/v1/videos/{created['id']}"
            running: Final = proxy.get(path)
            assert (running["id"], running["status"]) == (created["id"], "in_progress"), running
            assert read_rows(_JOB_CHARGES, ("avideo_status", "_video_cost"), database_url=database) == []

            completed: Final = proxy.get(path)
            assert (completed["id"], completed["status"]) == (created["id"], "completed"), completed
            for _ in range(2):
                assert proxy.get(path) == completed

            def usage() -> dict[str, object]:
                rows: Final = proxy.get("/guardrails/usage/overview", window)["rows"]
                assert isinstance(rows, list), rows
                return next(object_value(row) for row in rows if object_value(row)["name"] == _TIMED_POLL)

            overview: Final = eventually(usage, lambda row: row["requestsEvaluated"] == 2, seconds=70)
            detail: Final = proxy.get(f"/guardrails/usage/detail/{overview['id']}", window)
            assert detail["requestsEvaluated"] == 2, detail
            assert overview["avgLatency"] == detail["avgLatency"] == 42.0, (overview, detail)

        requests: Final = wire.drain()
        assert [(request.method, request.target) for request in requests] == [
            ("POST", "/jobs"),
            *(("GET", "/jobs/job-7"),) * 4,
        ], requests
        charges: Final = read_rows(_JOB_CHARGES, ("avideo_status", "_video_cost"), database_url=database)
        assert [charge["spend"] for charge in charges] == [0.43], charges
        assert read_rows(_TIMED_POLLS, ("avideo_status", _TIMED_POLL), database_url=database) == [
            {"spend": 0, "seconds": 0.042},
            {"spend": 0.43, "seconds": 0.042},
        ]
