from collections.abc import Callable
from typing import Final

import pytest
from integration._support.client import JSON_OBJECT, gateway_from_environment, string_value
from integration._support.wire import Reply, Request, wire_server

_ROUTE: Final = "/v1/3d/generations"
_TASK_PATH: Final = "/api/v3/contents/generations/tasks"
_SEED3D: Final = "doubao-seed3d-2-0-260328"
_HITEM3D: Final = "hitem3d-2-0-251223"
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
            model_info={
                "access_windows": [
                    {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": ["reserved-team"]},
                    {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": ["reserved-team"]},
                ]
            },
        )
        model: Final = scenario.model(name=reserved, model=f"{provider}/{model_id}", api_base=f"{wire.url}/api/v3")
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
        task: Final = f"{_ROUTE}/{string_value(created['id'])}"
        assert gateway.request("GET", task, key=other_key).status_code == 404
        status: Final = gateway.request("GET", task, key=owner)
        assert status.status_code == 200, status.text
        assert JSON_OBJECT.validate_json(status.content) == {**created, "created_at": 100}
        content: Final = gateway.request("GET", f"{task}/content", key=owner)
        assert content.status_code == 409, content.text
        cancelled: Final = gateway.request("DELETE", task, key=owner)
        assert cancelled.status_code == 200, cancelled.text
        assert JSON_OBJECT.validate_json(cancelled.content) == {**created, "created_at": 100, "status": "cancelled"}
