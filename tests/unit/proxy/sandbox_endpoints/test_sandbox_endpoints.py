import contextlib
from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

import litellm
import litellm.proxy.proxy_server as ps
from litellm.llms.base_llm.sandbox.transformation import CodeExecutionResult, ContainerHandle
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.proxy_server import app
from litellm.sandbox import sandbox_tools

client: Final = TestClient(app)

_OWNER: Final = UserAPIKeyAuth(token="hashed-owner", user_role=LitellmUserRoles.INTERNAL_USER)
_OTHER: Final = UserAPIKeyAuth(token="hashed-other", user_role=LitellmUserRoles.INTERNAL_USER)
_ADMIN: Final = UserAPIKeyAuth(token="hashed-admin", user_role=LitellmUserRoles.PROXY_ADMIN)


@contextlib.contextmanager
def _as(key: UserAPIKeyAuth) -> Iterator[None]:
    app.dependency_overrides[ps.user_api_key_auth] = lambda: key
    try:
        yield
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


def _tool(name: str, provider: str, fallbacks: list[str] | None = None) -> dict[str, object]:
    params: Final = {"sandbox_provider": provider, "api_key": f"{provider}-credential", "fallbacks": fallbacks or []}
    return {"sandbox_tool_name": name, "litellm_params": params}


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(ps, "master_key", "unit-test-master")
    sandbox_tools.clear_sandbox_tools()
    sandbox_tools.register_sandbox_tools([_tool("primary", "modal", ["backup"]), _tool("backup", "e2b")])
    yield
    sandbox_tools.clear_sandbox_tools()


def _handle(provider: str) -> ContainerHandle:
    handle: Final = ContainerHandle(id="sbx-1", provider=provider)
    handle.hidden_params.update({"access_token": "sandbox-access", "api_key": f"{provider}-credential"})
    return handle


def _create_on(provider_that_works: str) -> AsyncMock:
    async def create(provider: str, **_: object) -> ContainerHandle:
        if provider != provider_that_works:
            raise RuntimeError(f"{provider} is down")
        return _handle(provider)

    return AsyncMock(side_effect=create)


def _created_sandbox_id(key: UserAPIKeyAuth = _OWNER) -> str:
    with _as(key), patch.object(litellm, "acreate_sandbox", _create_on("e2b")):
        response: Final = client.post("/v1/sandboxes", json={"sandbox_tool_name": "backup"})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def test_create_uses_the_fallback_tool_when_the_primary_provider_fails() -> None:
    create: Final = _create_on("e2b")
    with _as(_OWNER), patch.object(litellm, "acreate_sandbox", create):
        response: Final = client.post("/v1/sandboxes", json={"sandbox_tool_name": "primary"})

    assert response.status_code == 200, response.text
    assert (response.json()["sandbox_tool_name"], response.json()["provider"]) == ("backup", "e2b")
    assert [(c.kwargs["provider"], c.kwargs["api_key"]) for c in create.await_args_list] == [
        ("modal", "modal-credential"),
        ("e2b", "e2b-credential"),
    ]


def test_create_reports_every_attempt_when_all_providers_fail() -> None:
    with _as(_OWNER), patch.object(litellm, "acreate_sandbox", _create_on("none")):
        response: Final = client.post("/v1/sandboxes", json={"sandbox_tool_name": "primary"})

    assert response.status_code == 502, response.text
    assert response.json()["detail"]["attempts"] == ["primary: modal is down", "backup: e2b is down"]


def test_create_with_an_unknown_tool_is_not_found() -> None:
    with _as(_OWNER):
        response: Final = client.post("/v1/sandboxes", json={"sandbox_tool_name": "nope"})
    assert response.status_code == 404, response.text


def test_run_reaches_the_sandbox_with_the_provider_state_from_create_and_not_the_provider_key() -> None:
    sandbox_id: Final = _created_sandbox_id()
    run: Final = AsyncMock(
        return_value=CodeExecutionResult(stdout="45", stderr="", results=[], error=None, execution_count=1)
    )
    with _as(_OWNER), patch.object(litellm, "arun_code", run):
        response: Final = client.post(f"/v1/sandboxes/{sandbox_id}/run", json={"code": "print(45)"})

    assert response.status_code == 200, response.text
    assert response.json()["stdout"] == "45"
    container: Final = run.await_args.kwargs["container"]
    assert (container.id, container.hidden_params) == ("sbx-1", {"access_token": "sandbox-access"})
    assert run.await_args.kwargs["api_key"] == "e2b-credential"


def test_another_key_cannot_run_code_in_or_delete_the_sandbox() -> None:
    sandbox_id: Final = _created_sandbox_id()
    run: Final = AsyncMock()
    with _as(_OTHER), patch.object(litellm, "arun_code", run):
        ran: Final = client.post(f"/v1/sandboxes/{sandbox_id}/run", json={"code": "print(1)"})
        deleted: Final = client.delete(f"/v1/sandboxes/{sandbox_id}")

    assert (ran.status_code, deleted.status_code) == (404, 404), (ran.text, deleted.text)
    assert run.await_count == 0


def test_a_proxy_admin_can_reach_a_sandbox_another_key_created() -> None:
    sandbox_id: Final = _created_sandbox_id()
    run: Final = AsyncMock(
        return_value=CodeExecutionResult(stdout="1", stderr="", results=[], error=None, execution_count=1)
    )
    with _as(_ADMIN), patch.object(litellm, "arun_code", run):
        response: Final = client.post(f"/v1/sandboxes/{sandbox_id}/run", json={"code": "print(1)"})
    assert response.status_code == 200, response.text


def test_a_sandbox_id_that_was_not_issued_by_this_proxy_is_not_found() -> None:
    with _as(_OWNER):
        response: Final = client.post("/v1/sandboxes/not-a-real-id/run", json={"code": "print(1)"})
    assert response.status_code == 404, response.text


@pytest.mark.parametrize(
    ("typed_key", "expected_key"),
    [(None, "stored-credential"), ("typed-credential", "typed-credential")],
)
def test_testing_a_saved_tool_uses_its_stored_key_unless_one_is_typed(
    monkeypatch: pytest.MonkeyPatch, typed_key: str | None, expected_key: str
) -> None:
    from litellm.proxy.sandbox_endpoints import sandbox_tool_management as management

    stored: Final = {
        "sandbox_tool_id": "tool-1",
        "sandbox_tool_name": "saved",
        "litellm_params": {"sandbox_provider": "e2b", "api_key": "stored-credential"},
    }
    monkeypatch.setattr(management, "_prisma_client", lambda: object())
    monkeypatch.setattr(management, "get_all_sandbox_tools_from_db", AsyncMock(return_value=(stored,)))
    run: Final = AsyncMock(return_value=CodeExecutionResult(stdout="42\n", stderr="", exit_code=0))
    params: Final = {"sandbox_provider": "e2b"} | ({"api_key": typed_key} if typed_key else {})

    with _as(_ADMIN), patch.object(litellm, "acode_interpreter_tool", run):
        response: Final = client.post(
            "/sandbox_tools/test_connection", json={"litellm_params": params, "sandbox_tool_id": "tool-1"}
        )

    assert response.status_code == 200, response.text
    assert run.await_args.kwargs["api_key"] == expected_key
