import sys
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.container_endpoints import endpoints, ownership
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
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


@pytest.mark.parametrize(
    "auth",
    [UserAPIKeyAuth(), UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)],
    ids=["no_identity", "admin_with_no_identity"],
)
def test_create_container_refuses_a_caller_it_cannot_record_as_owner_before_the_provider_create(monkeypatch, auth):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", PROXY_SERVER_STUB)
    provider_create = AsyncMock(return_value=_container("cntr_unowned"))
    monkeypatch.setattr(
        endpoints,
        "ProxyBaseLLMRequestProcessing",
        MagicMock(return_value=SimpleNamespace(base_process_llm_request=provider_create)),
    )

    response = _client(auth).post("/v1/containers", json={"name": "unowned"})

    assert response.status_code == 403
    assert response.json()["detail"] == "Unable to record container ownership: caller has no identity scope."
    provider_create.assert_not_awaited()


def test_create_container_sends_a_key_only_caller_upstream_and_records_the_key_as_owner(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", PROXY_SERVER_STUB)
    table = AsyncMock()
    table.find_unique.return_value = None
    monkeypatch.setattr(
        ownership,
        "_get_prisma_client",
        AsyncMock(return_value=SimpleNamespace(db=SimpleNamespace(litellm_managedobjecttable=table))),
    )
    processor_cls = MagicMock(
        return_value=SimpleNamespace(base_process_llm_request=AsyncMock(return_value=_container("cntr_created")))
    )
    monkeypatch.setattr(endpoints, "ProxyBaseLLMRequestProcessing", processor_cls)

    response = _client(UserAPIKeyAuth(token="hashed-key")).post("/v1/containers", json={"name": "keyed"})

    assert response.status_code == 200
    assert response.json()["id"] == "cntr_created"
    processor_cls.assert_called_once()
    assert table.create.await_args.kwargs["data"]["created_by"] == "key:hashed-key"


def _proxy_server_with_user_header_mapping() -> SimpleNamespace:
    return SimpleNamespace(
        **{
            **vars(PROXY_SERVER_STUB),
            "general_settings": {
                "user_header_mappings": [{"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "internal_user"}]
            },
        }
    )


@pytest.mark.parametrize(
    "user_headers",
    [
        [("X-OpenWebUI-User-Email", "dev@example.com")],
        [("X-OpenWebUI-User-Email", ""), ("X-OpenWebUI-User-Email", "dev@example.com")],
    ],
    ids=["one_header", "repeated_header_ending_with_the_user"],
)
def test_create_container_records_the_mapped_header_user_for_a_caller_with_no_identity_of_its_own(
    monkeypatch, user_headers
):
    proxy_server = _proxy_server_with_user_header_mapping()
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_server)
    table = AsyncMock()
    table.find_unique.return_value = None
    monkeypatch.setattr(
        ownership,
        "_get_prisma_client",
        AsyncMock(return_value=SimpleNamespace(db=SimpleNamespace(litellm_managedobjecttable=table))),
    )

    user_ids_reaching_pre_call: Final[list[str | None]] = []  # mutable-ok: records what the pipeline received

    async def provider_create_after_pre_call_attribution(**kwargs):
        user_ids_reaching_pre_call.append(kwargs["user_api_key_dict"].user_id)
        LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
            proxy_server.general_settings, kwargs["user_api_key_dict"], dict(kwargs["request"].headers.items())
        )
        return _container("cntr_header_user")

    provider_create = AsyncMock(side_effect=provider_create_after_pre_call_attribution)
    monkeypatch.setattr(
        endpoints,
        "ProxyBaseLLMRequestProcessing",
        MagicMock(return_value=SimpleNamespace(base_process_llm_request=provider_create)),
    )

    response = _client(UserAPIKeyAuth()).post("/v1/containers", json={"name": "mapped"}, headers=user_headers)

    assert response.status_code == 200
    assert user_ids_reaching_pre_call == [None]
    assert table.create.await_args.kwargs["data"]["created_by"] == "dev@example.com"


@pytest.mark.parametrize(
    "user_headers",
    [[], [("X-OpenWebUI-User-Email", "dev@example.com"), ("X-OpenWebUI-User-Email", "")]],
    ids=["no_header", "repeated_header_ending_empty"],
)
def test_create_container_refuses_a_caller_with_no_identity_when_the_mapped_user_header_is_missing(
    monkeypatch, user_headers
):
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", _proxy_server_with_user_header_mapping())
    provider_create = AsyncMock(return_value=_container("cntr_unowned"))
    monkeypatch.setattr(
        endpoints,
        "ProxyBaseLLMRequestProcessing",
        MagicMock(return_value=SimpleNamespace(base_process_llm_request=provider_create)),
    )

    response = _client(UserAPIKeyAuth()).post("/v1/containers", json={"name": "unmapped"}, headers=user_headers)

    assert response.status_code == 403
    provider_create.assert_not_awaited()
