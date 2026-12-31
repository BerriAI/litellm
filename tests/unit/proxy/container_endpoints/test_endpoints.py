import asyncio
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx2 as httpx
import pytest
import respx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.container_endpoints import endpoints, ownership
from litellm.types.containers.main import ContainerListResponse, ContainerObject

PROXY_SERVER_STUB = SimpleNamespace(
    general_settings={},
    prisma_client=None,
    llm_router=None,
    proxy_config=None,
    proxy_logging_obj=None,
    select_data_generator=None,
    user_api_base=None,
    user_max_tokens=None,
    user_model=None,
    user_request_timeout=None,
    user_temperature=None,
    version="test",
)
ADMIN = UserAPIKeyAuth(user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN)
NON_ADMIN = UserAPIKeyAuth(user_id="user-1")


@pytest.fixture(autouse=True)
def clear_allowed_container_ids_cache():
    ownership._ALLOWED_CONTAINER_IDS_CACHE.cache_dict.clear()
    ownership._ALLOWED_CONTAINER_IDS_CACHE.ttl_dict.clear()
    yield
    ownership._ALLOWED_CONTAINER_IDS_CACHE.cache_dict.clear()
    ownership._ALLOWED_CONTAINER_IDS_CACHE.ttl_dict.clear()


def _client(auth: UserAPIKeyAuth) -> TestClient:
    app = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: auth
    return TestClient(app)


def _container(container_id: str) -> ContainerObject:
    return ContainerObject(id=container_id, object="container", created_at=1, status="active")


def _page(*container_ids: str, has_more: bool) -> ContainerListResponse:
    return ContainerListResponse(
        object="list",
        data=[_container(container_id) for container_id in container_ids],
        has_more=has_more,
    )


def _upstream_pages(monkeypatch, pages_by_after) -> MagicMock:
    processor_cls = MagicMock(
        side_effect=lambda data: SimpleNamespace(
            base_process_llm_request=AsyncMock(return_value=pages_by_after[data["after"]])
        )
    )
    monkeypatch.setattr(endpoints, "ProxyBaseLLMRequestProcessing", processor_cls)
    return processor_cls


def _forwarded_pages(processor_cls: MagicMock):
    return [(call.kwargs["data"]["after"], call.kwargs["data"]["limit"]) for call in processor_cls.call_args_list]


def test_list_containers_forwards_typed_pagination_params_for_admins(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", PROXY_SERVER_STUB)
    processor_cls = _upstream_pages(monkeypatch, {"cntr_prev": _page("cntr_next", has_more=True)})

    response = _client(ADMIN).get(
        "/v1/containers",
        params={"limit": "1", "order": "desc", "after": "cntr_prev"},
        headers={"Authorization": "Bearer sk-test"},
    )

    assert response.status_code == 200
    assert [item["id"] for item in response.json()["data"]] == ["cntr_next"]
    assert response.json()["has_more"] is True
    assert _forwarded_pages(processor_cls) == [("cntr_prev", 1)]
    assert processor_cls.call_args.kwargs["data"]["order"] == "desc"


def test_list_containers_rejects_a_non_integer_limit(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", PROXY_SERVER_STUB)
    processor_cls = _upstream_pages(monkeypatch, {})

    response = _client(ADMIN).get(
        "/v1/containers",
        params={"limit": "abc"},
        headers={"Authorization": "Bearer sk-test"},
    )

    assert response.status_code == 422
    processor_cls.assert_not_called()


def test_list_containers_pages_upstream_until_non_admin_keys_see_their_containers(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", PROXY_SERVER_STUB)
    table = AsyncMock()
    table.find_many.return_value = [SimpleNamespace(model_object_id="container:openai:cntr_owned")]
    monkeypatch.setattr(
        ownership,
        "_get_prisma_client",
        AsyncMock(return_value=SimpleNamespace(db=SimpleNamespace(litellm_managedobjecttable=table))),
    )
    processor_cls = _upstream_pages(
        monkeypatch,
        {
            None: _page("cntr_other", has_more=True),
            "cntr_other": _page("cntr_owned", has_more=False),
        },
    )

    response = _client(NON_ADMIN).get(
        "/v1/containers",
        params={"limit": "1"},
        headers={"Authorization": "Bearer sk-test"},
    )

    assert response.status_code == 200
    body = response.json()
    assert [item["id"] for item in body["data"]] == ["cntr_owned"]
    assert body["first_id"] == "cntr_owned"
    assert body["last_id"] == "cntr_owned"
    assert body["has_more"] is False
    assert _forwarded_pages(processor_cls) == [(None, 100), ("cntr_other", 100)]


CONTAINERS_URL: Final = "https://api.openai.com/v1/containers"
USER_HEADER: Final = "X-OpenWebUI-User-Email"
OWNERSHIP_REFUSAL: Final = "Unable to record container ownership: caller has no identity scope."
DEV_MODE_BEARER: Final = " ".join(("Bearer", "dev-mode-caller"))


ADMIN_WITHOUT_IDENTITY_AUTH: Final = """
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


async def user_api_key_auth(request, api_key):
    return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
"""


class FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: Final[list[tuple[Exception, object]]] = []  # mutable-ok: records each failure the proxy reports

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.failures.append((original_exception, request_data.get("litellm_call_id")))


class HeaderUserPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: object,
        data: dict[str, object],
        call_type: str,
    ) -> None:
        user_api_key_dict.user_id = "user-from-operator-hook"


def _boot_proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, general_settings: dict[str, object]) -> TestClient:
    from litellm.proxy.proxy_server import app, cleanup_router_config_variables, initialize

    for name in ("LITELLM_MASTER_KEY", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-for-tests")
    config: Final = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"general_settings": general_settings}))
    cleanup_router_config_variables()
    asyncio.run(initialize(config=str(config)))
    return TestClient(app)


@pytest.fixture
def keyless_proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, httpx_transport: None) -> Iterator[TestClient]:
    yield _boot_proxy(
        monkeypatch,
        tmp_path,
        {"user_header_mappings": [{"header_name": USER_HEADER, "litellm_user_role": "internal_user"}]},
    )


@pytest.fixture
def admin_without_identity_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, httpx_transport: None
) -> Iterator[TestClient]:
    (tmp_path / "admin_without_identity_auth.py").write_text(ADMIN_WITHOUT_IDENTITY_AUTH)
    yield _boot_proxy(monkeypatch, tmp_path, {"custom_auth": "admin_without_identity_auth.user_api_key_auth"})


def _provider_create(respx_mock: respx.MockRouter, name: str) -> respx.Route:
    return respx_mock.post(CONTAINERS_URL).mock(
        return_value=httpx.Response(
            200, json={"id": "cntr_provider", "object": "container", "created_at": 1, "status": "running", "name": name}
        )
    )


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    "headers",
    [[], [(USER_HEADER, "")], [(USER_HEADER, "dev@example.com"), (USER_HEADER, "")]],
    ids=["no_identity", "empty_mapped_header", "repeated_mapped_header_ending_empty"],
)
def test_create_container_refuses_a_caller_it_cannot_own_without_calling_the_provider(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, headers: list[tuple[str, str]]
) -> None:
    provider_create: Final = _provider_create(respx_mock, "unowned")

    response: Final = keyless_proxy.post("/v1/containers", json={"name": "unowned"}, headers=headers)

    assert response.status_code == 403
    assert response.json()["error"]["message"] == OWNERSHIP_REFUSAL
    assert provider_create.call_count == 0


@pytest.mark.parametrize(
    "headers",
    [
        [(USER_HEADER, "dev@example.com")],
        [(USER_HEADER, ""), (USER_HEADER, "dev@example.com")],
        [("Authorization", DEV_MODE_BEARER)],
    ],
    ids=["mapped_header_user", "repeated_mapped_header_ending_with_the_user", "dev_mode_bearer"],
)
def test_create_container_sends_a_caller_it_can_own_to_the_provider_once(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, headers: list[tuple[str, str]]
) -> None:
    provider_create: Final = _provider_create(respx_mock, "owned")

    response: Final = keyless_proxy.post("/v1/containers", json={"name": "owned"}, headers=headers)

    assert response.status_code == 200, response.text
    assert response.json()["name"] == "owned"
    assert provider_create.call_count == 1


@pytest.mark.respx(assert_all_called=False)
def test_create_container_refuses_an_admin_with_no_identity_without_calling_the_provider(
    admin_without_identity_proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    provider_create: Final = _provider_create(respx_mock, "unowned")

    response: Final = admin_without_identity_proxy.post(
        "/v1/containers", json={"name": "unowned"}, headers={"Authorization": DEV_MODE_BEARER}
    )

    assert response.status_code == 403
    assert response.json()["error"]["message"] == OWNERSHIP_REFUSAL
    assert provider_create.call_count == 0


@pytest.mark.respx(assert_all_called=False)
def test_create_container_reports_a_refused_create_to_failure_callbacks(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    provider_create: Final = _provider_create(respx_mock, "unowned")

    response: Final = keyless_proxy.post(
        "/v1/containers", json={"name": "unowned"}, headers={"x-litellm-call-id": "caller-call-id"}
    )

    assert response.status_code == 403
    assert provider_create.call_count == 0
    assert [(getattr(failure, "status_code", None), call_id) for failure, call_id in recorder.failures] == [
        (403, "caller-call-id")
    ]


class FailingFailureLogger(CustomLogger):
    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        raise RuntimeError("failure logger is down")


class RewritingFailureLogger(CustomLogger):
    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException:
        return HTTPException(status_code=451, detail="refused by the operator's hook")


@pytest.mark.respx(assert_all_called=False)
def test_create_container_keeps_the_refusal_when_a_failure_callback_breaks(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [FailingFailureLogger()])
    provider_create: Final = _provider_create(respx_mock, "unowned")

    response: Final = keyless_proxy.post("/v1/containers", json={"name": "unowned"})

    assert response.status_code == 403
    assert response.json()["error"]["message"] == OWNERSHIP_REFUSAL
    assert provider_create.call_count == 0


@pytest.mark.respx(assert_all_called=False)
def test_create_container_answers_with_the_error_a_failure_callback_returns(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [RewritingFailureLogger()])
    provider_create: Final = _provider_create(respx_mock, "unowned")

    response: Final = keyless_proxy.post("/v1/containers", json={"name": "unowned"})

    assert response.status_code == 451
    assert response.json()["error"]["message"] == "refused by the operator's hook"
    assert provider_create.call_count == 0


@pytest.mark.respx(assert_all_called=False)
def test_create_container_still_answers_a_missing_name_before_the_ownership_refusal(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    provider_create: Final = _provider_create(respx_mock, "unnamed")

    response: Final = keyless_proxy.post("/v1/containers", json={})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "name"
    assert provider_create.call_count == 0


def test_create_container_sends_a_caller_an_operator_pre_call_hook_identifies_to_the_provider(
    keyless_proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [HeaderUserPreCallHook()])
    provider_create: Final = _provider_create(respx_mock, "hooked")

    response: Final = keyless_proxy.post("/v1/containers", json={"name": "hooked"})

    assert response.status_code == 200, response.text
    assert provider_create.call_count == 1
