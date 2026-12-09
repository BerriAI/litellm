from collections.abc import Callable
from typing import Final
from urllib.parse import quote

import pytest
from integration._support.client import JSON_OBJECT, gateway_from_environment, string_value
from integration._support.wire import Reply, Request, wire_server

_ROUTE: Final = "/v1/3d/generations"
_TASK_PATH: Final = "/api/v3/contents/generations/tasks"
_SEED3D: Final = "doubao-seed3d-2-0-260328"
_HITEM3D: Final = "hitem3d-2-0-251223"
_HYPER3D: Final = "hyper3d-gen2-260112"
_IMAGE: Final = "https://example.com/product.png"
_IMAGE_CONTENT: Final = {"type": "image_url", "image_url": {"url": _IMAGE}}
_UPSTREAM_BODIES: Final = {
    _SEED3D: {"model": _SEED3D, "content": [_IMAGE_CONTENT], "file_format": "obj", "subdivision_level": "high"},
    _HITEM3D: {
        "model": _HITEM3D,
        "content": [
            {"type": "text", "text": "--resolution 1536pro --request_type 1 --ff 1 --face 1000000"},
            _IMAGE_CONTENT,
        ],
    },
}
_EXTRA_BODIES: Final = {_SEED3D: None, _HITEM3D: {"resolution": "1536pro", "request_type": 1}}


def _ark(model: str) -> Callable[[Request], Reply]:
    def handle(request: Request) -> Reply:
        match request.method:
            case "POST":
                assert request.target == _TASK_PATH
                assert JSON_OBJECT.validate_json(request.body) == _UPSTREAM_BODIES[model]
                return Reply(body=b'{"id":"task-3d"}')
            case "GET":
                assert request.target == f"{_TASK_PATH}/task-3d"
                return Reply(body=b'{"id":"task-3d","status":"queued","created_at":100}')
            case "DELETE":
                assert request.target == f"{_TASK_PATH}/task-3d"
                return Reply(status=204, body=b"")
            case _:
                return Reply(status=405)

    return handle


@pytest.mark.parametrize("model_id", [_SEED3D, _HITEM3D])
@pytest.mark.parametrize("provider", ["volcengine", "byteplus"])
def test_3d_task_lifecycle_keeps_the_creating_key_and_deployment(provider: str, model_id: str) -> None:
    with gateway_from_environment() as gateway, gateway.scenario() as scenario, wire_server(_ark(model_id)) as wire:
        reserved: Final = scenario.model(
            model=f"{provider}/{model_id}",
            api_base=f"{wire.url}/reserved",
            output_cost_per_token=0.003,
            model_info={
                "access_windows": [
                    {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": ["reserved-team"]},
                    {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": ["reserved-team"]},
                ]
            },
        )
        model: Final = scenario.model(
            name=reserved, model=f"{provider}/{model_id}", api_base=f"{wire.url}/api/v3", output_cost_per_token=0.003
        )
        owner: Final = scenario.key(models=[model])
        other_key: Final = scenario.key(models=[model])
        created: Final = gateway.post(
            _ROUTE,
            {
                "model": model,
                "image": _IMAGE,
                "output_format": "obj",
                "detail": "high",
                "extra_body": _EXTRA_BODIES[model_id],
            },
            key=owner,
        )
        task: Final = f"{_ROUTE}/{quote(string_value(created['id']), safe='')}"
        assert gateway.request("GET", task, key=other_key).status_code == 404
        status: Final = gateway.request("GET", task, key=owner)
        assert status.status_code == 200, status.text
        assert JSON_OBJECT.validate_json(status.content) == {**created, "created_at": 100}
        content: Final = gateway.request("GET", f"{task}/content", key=owner)
        assert content.status_code == 409, content.text
        cancelled: Final = gateway.request("DELETE", task, key=owner)
        assert cancelled.status_code == 200, cancelled.text
        assert JSON_OBJECT.validate_json(cancelled.content) == {**created, "created_at": 100, "status": "cancelled"}


def _hyper3d_ark(request: Request) -> Reply:
    match request.method:
        case "POST":
            assert request.target == _TASK_PATH
            assert JSON_OBJECT.validate_json(request.body) == {
                "model": _HYPER3D,
                "content": [
                    {
                        "type": "text",
                        "text": "A small wooden chair --fileformat stl --subdivisionlevel medium --mesh_mode Raw",
                    }
                ],
                "seed": 7,
            }
            return Reply(body=b'{"id":"task-hyper3d"}')
        case "GET":
            assert request.target == f"{_TASK_PATH}/task-hyper3d"
            return Reply(body=b'{"id":"task-hyper3d","status":"running","created_at":100}')
        case _:
            return Reply(status=405)


@pytest.mark.parametrize("provider", ["volcengine", "byteplus"])
def test_hyper3d_text_to_3d_sends_unified_fields_as_text_commands(provider: str) -> None:
    with gateway_from_environment() as gateway, gateway.scenario() as scenario, wire_server(_hyper3d_ark) as wire:
        model: Final = scenario.model(
            model=f"{provider}/{_HYPER3D}", api_base=f"{wire.url}/api/v3", output_cost_per_token=0.00001
        )
        owner: Final = scenario.key(models=[model])
        created: Final = gateway.post(
            _ROUTE,
            {
                "model": model,
                "prompt": "A small wooden chair",
                "output_format": "stl",
                "extra_body": {"mesh_mode": "Raw", "seed": 7},
            },
            key=owner,
        )
        assert created["output_format"] == "stl"
        status: Final = gateway.request("GET", f"{_ROUTE}/{string_value(created['id'])}", key=owner)
        assert status.status_code == 200, status.text
        assert JSON_OBJECT.validate_json(status.content) == {**created, "created_at": 100, "status": "in_progress"}
        rejected: Final = gateway.request(
            "POST", _ROUTE, {"model": model, "prompt": "A chair", "output_format": "usd"}, key=owner
        )
        assert rejected.status_code == 400, rejected.text
