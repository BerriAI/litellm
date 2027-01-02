import json
from typing import Final
from urllib.parse import parse_qs, urlsplit

from integration._support.client import Gateway
from integration._support.wire import Reply, Request, Wire, wire_server

_DEPLOYMENT: Final = "gpt-5.4-mini"
_PROJECT_PATH: Final = "/api/projects/integration-project/openai/v1"
_FILE: Final = {
    "id": "file-abc123",
    "object": "file",
    "bytes": 2,
    "created_at": 1,
    "filename": "notes.txt",
    "purpose": "assistants",
    "status": "processed",
}
_VECTOR_STORE: Final = {
    "id": "vs_abc",
    "object": "vector_store",
    "created_at": 1,
    "name": "notes",
    "usage_bytes": 0,
    "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
    "status": "completed",
    "expires_after": None,
    "expires_at": None,
    "last_active_at": 1,
    "metadata": {},
}


def _reply(request: Request) -> Reply:
    path: Final = urlsplit(request.target).path
    if path.endswith("/files"):
        return Reply(body=json.dumps(_FILE).encode())
    if path.endswith("/vector_stores"):
        return Reply(body=json.dumps(_VECTOR_STORE).encode())
    return Reply(status=404, body=b'{"error": {"message": "not found"}}')


def _only_post(wire: Wire) -> tuple[str, dict[str, list[str]]]:
    posts: Final = tuple(request for request in wire.drain() if request.method == "POST")
    assert len(posts) == 1, [request.target for request in posts]
    target: Final = urlsplit(posts[0].target)
    return target.path, parse_qs(target.query)


def test_a_file_upload_routed_to_a_foundry_project_v1_deployment_reaches_the_v1_files_route(
    gateway: Gateway,
) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"azure/{_DEPLOYMENT}",
            api_base=f"{wire.url}{_PROJECT_PATH}",
            api_key="synthetic-azure-key",
            api_version="2025-04-01-preview",
        )
        response: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "assistants", "model": model},
            {"file": ("notes.txt", b"hi", "text/plain")},
            key=scenario.key(),
        )

        assert response.status_code == 200, response.text
        assert (_only_post(wire)) == (f"{_PROJECT_PATH}/files", {})


def test_a_vector_store_routed_to_a_foundry_project_v1_deployment_reaches_the_v1_route(gateway: Gateway) -> None:
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"azure/{_DEPLOYMENT}",
            api_base=f"{wire.url}{_PROJECT_PATH}",
            api_key="synthetic-azure-key",
            api_version="2025-04-01-preview",
        )
        response: Final = gateway.request(
            "POST", "/v1/vector_stores", {"name": "notes", "model": model}, key=scenario.key()
        )

        assert response.status_code == 200, response.text
        assert response.json()["id"] == "vs_abc", response.text
        assert _only_post(wire) == (f"{_PROJECT_PATH}/vector_stores", {})
