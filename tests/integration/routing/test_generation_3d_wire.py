from typing import Final
from urllib.parse import quote

import pytest
from integration._support.client import JSON_OBJECT, gateway_from_environment, string_value
from integration._support.wire import Reply, Request, wire_server

_ROUTE: Final = "/v1/3d/generations"
_TASK_PATH: Final = "/api/v3/contents/generations/tasks"
_MODEL: Final = "doubao-seed3d-2-0-260328"
_IMAGE: Final = "https://example.com/product.png"


def _ark(request: Request) -> Reply:
    match request.method:
        case "POST":
            assert request.target == _TASK_PATH
            assert JSON_OBJECT.validate_json(request.body) == {
                "model": _MODEL,
                "content": [{"type": "image_url", "image_url": {"url": _IMAGE}}],
                "file_format": "obj",
                "subdivision_level": "high",
            }
            return Reply(body=b'{"id":"task-3d"}')
        case "GET":
            assert request.target == f"{_TASK_PATH}/task-3d"
            return Reply(body=b'{"id":"task-3d","status":"queued","created_at":100}')
        case "DELETE":
            assert request.target == f"{_TASK_PATH}/task-3d"
            return Reply(status=204, body=b"")
        case _:
            return Reply(status=405)


@pytest.mark.parametrize("provider", ["volcengine", "byteplus"])
def test_3d_task_lifecycle_keeps_the_creating_key_and_deployment(provider: str) -> None:
    with gateway_from_environment() as gateway, gateway.scenario() as scenario, wire_server(_ark) as wire:
        reserved: Final = scenario.model(
            model=f"{provider}/{_MODEL}",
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
            name=reserved, model=f"{provider}/{_MODEL}", api_base=f"{wire.url}/api/v3", output_cost_per_token=0.003
        )
        owner: Final = scenario.key(models=[model])
        other_key: Final = scenario.key(models=[model])
        created: Final = gateway.post(
            _ROUTE,
            {"model": model, "image": _IMAGE, "output_format": "obj", "detail": "high"},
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
