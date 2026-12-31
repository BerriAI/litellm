import json
import os
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, object_value, string_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from integration.providers._dashscope_video_support import deployed, rate, settled_spend

_MODEL: Final = "kling-4.5-preview"
_PROMPT: Final = "A sailboat passes a lighthouse."
_KEY: Final = uuid4().hex
_VIDEO: Final = b"\x00\x00\x00\x18ftypmp42" + uuid4().bytes


def _provider(task_id: str, request: Request) -> Reply:
    if request.target == "/clip.mp4":
        return Reply(body=_VIDEO, content_type="video/mp4")
    if request.method == "POST":
        return Reply(body=json.dumps({"code": 0, "data": {"id": task_id, "status": "submitted"}}).encode())
    task: Final = {
        "id": task_id,
        "status": "succeeded",
        "create_time": 1763000000000,
        "update_time": 1763000008000,
        "outputs": [{"type": "video", "url": f"http://{request.headers['host']}/clip.mp4", "duration": "3"}],
    }
    return Reply(body=json.dumps({"code": 0, "data": [{"id": "other", "status": "failed"}, task]}).encode())


@pytest.fixture(scope="module")
def media_gateway(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("kling-media")
    config: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    path: Final = directory / "kling.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "general_settings": {
                    **object_value(config["general_settings"]),
                    "user_url_allowed_hosts": ["127.0.0.1"],
                },
            }
        )
    )
    with owned_proxy(session_gateway, directory, {"DATABASE_URL": os.environ["DATABASE_URL"]}, config=path) as proxy:
        yield proxy


@pytest.mark.parametrize("with_frame", [False, True])
def test_kling_video_create_poll_and_download_bills_once(media_gateway: Gateway, with_frame: bool) -> None:
    gateway: Final = media_gateway
    frame: Final = "https://example.org/initial.png"
    resolution: Final = "480p" if with_frame else "1080p"
    task_id: Final = uuid4().hex
    with wire_server(partial(_provider, task_id)) as wire, gateway.scenario() as scenario:
        model: Final = deployed(gateway, scenario, model=f"kling/{_MODEL}", api_base=wire.url, api_key=_KEY)
        key: Final = scenario.key(models=[model])
        created: Final = gateway.request(
            "POST",
            "/v1/videos",
            {
                "model": model,
                "prompt": _PROMPT,
                "seconds": "3",
                **({"input_reference": frame, "resolution": resolution} if with_frame else {"size": "1920x1080"}),
            },
            key=key,
        )
        assert created.status_code == 200, created.text
        video: Final = JSON_OBJECT.validate_json(created.content)
        assert video["status"] == "queued"
        video_id: Final = string_value(video["id"])
        path: Final = f"/v1/videos/{video_id}"
        status: Final = gateway.request("GET", path, key=key)
        assert status.status_code == 200, status.text
        completed: Final = JSON_OBJECT.validate_json(status.content)
        assert completed["status"] == "completed"
        assert completed["id"] == video_id
        assert completed["completed_at"] == 1763000008
        content: Final = gateway.request("GET", f"{path}/content", key=key)
        assert content.status_code == 200, content.text
        assert content.content == _VIDEO
        create, poll, content_poll, download = wire.drain()
        kind: Final = "image" if with_frame else "text"
        assert (create.method, create.target) == ("POST", f"/{kind}-to-video/{_MODEL}")
        settings: Final = {"duration": 3, "resolution": resolution}
        assert json.loads(create.body) == (
            {
                "contents": [{"type": "prompt", "text": _PROMPT}, {"type": "first_frame", "url": frame}],
                "settings": settings,
            }
            if with_frame
            else {"prompt": _PROMPT, "settings": {**settings, "aspect_ratio": "16:9"}}
        )
        assert poll.method == content_poll.method == "GET"
        assert poll.target == content_poll.target == f"/tasks?task_ids={task_id}"
        for request in (create, poll, content_poll):
            assert request.headers["authorization"] == f"Bearer {_KEY}"
        assert (download.method, download.target) == ("GET", "/clip.mp4")
        assert "authorization" not in download.headers
        settled_spend(key, 3 * rate("kling", f"output_cost_per_second_{resolution}", _MODEL))


@pytest.mark.parametrize(
    ("code", "expected"),
    [(1102, 402), (1303, 429)],
)
def test_kling_distinguishes_funding_errors_from_throttling(gateway: Gateway, code: int, expected: int) -> None:
    request_id: Final = uuid4().hex

    def refused(_: Request) -> Reply:
        return Reply(
            status=429, body=json.dumps({"code": code, "request_id": request_id, "message": "denied"}).encode()
        )

    with wire_server(refused) as wire, gateway.scenario() as scenario:
        model: Final = deployed(gateway, scenario, model=f"kling/{_MODEL}", api_base=wire.url, api_key=_KEY)
        response: Final = gateway.request("POST", "/v1/videos", {"model": model, "prompt": _PROMPT, "seconds": "3"})
        assert response.status_code == expected, response.text
        assert str(code) in response.text and request_id in response.text
        if expected == 402:
            assert len(wire.drain()) == 1


def test_kling_rejects_invalid_settings_before_submitting_a_billable_job(gateway: Gateway) -> None:
    task_id: Final = uuid4().hex
    with wire_server(partial(_provider, task_id)) as wire, gateway.scenario() as scenario:
        model: Final = deployed(gateway, scenario, model=f"kling/{_MODEL}", api_base=wire.url, api_key=_KEY)
        for size in ("1280x720", "1920x1080"):
            response: Final = gateway.request(
                "POST", "/v1/videos", {"model": model, "prompt": _PROMPT, "seconds": "3", "size": size}
            )
            assert response.status_code == (400 if size == "1280x720" else 200), response.text
        (request,) = wire.drain()
        assert json.loads(request.body)["settings"]["resolution"] == "1080p"


def test_deployment_rate_applies_to_the_default_duration(gateway: Gateway) -> None:
    override: Final = 0.015
    with wire_server(partial(_provider, uuid4().hex)) as wire, gateway.scenario() as scenario:
        model: Final = deployed(
            gateway,
            scenario,
            model=f"kling/{_MODEL}",
            api_base=wire.url,
            api_key=_KEY,
            output_cost_per_second_1080p=override,
        )
        key: Final = scenario.key(models=[model])
        response: Final = gateway.request("POST", "/v1/videos", {"model": model, "prompt": _PROMPT}, key=key)
        assert response.status_code == 200, response.text
        (create,) = wire.drain()
        assert json.loads(create.body)["settings"] == {"duration": 30, "resolution": "1080p"}
        settled_spend(key, 30 * override)


def test_malformed_accepted_job_is_not_created_twice(gateway: Gateway) -> None:
    def accepted(_: Request) -> Reply:
        return Reply(body=json.dumps({"code": 0, "data": {"status": "submitted"}}).encode())

    with wire_server(accepted) as wire, gateway.scenario() as scenario:
        model: Final = deployed(gateway, scenario, model=f"kling/{_MODEL}", api_base=wire.url, api_key=_KEY)
        response: Final = gateway.request("POST", "/v1/videos", {"model": model, "prompt": _PROMPT, "seconds": "3"})
        assert response.status_code == 502, response.text
        assert "provider accepted the create" in response.text
        assert len(wire.drain()) == 1
