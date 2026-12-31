import json
import sys
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Final
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
import responses
import respx
from fastapi.testclient import TestClient

import litellm
from litellm._version import version
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import BadRequestError
from litellm.llms.databricks.common_utils import DatabricksBase, DatabricksException
from litellm.proxy._types import UserAPIKeyAuth


def test_databricks_validate_environment():
    databricks_base = DatabricksBase()

    with patch.object(
        databricks_base, "_get_databricks_credentials"
    ) as mock_get_credentials:
        try:
            databricks_base.databricks_validate_environment(
                api_key=None,
                api_base="my_api_base",
                endpoint_type="chat_completions",
                custom_endpoint=False,
                headers=None,
            )
        except Exception:
            pass
        mock_get_credentials.assert_called_once()


SDK_HOST: Final = "https://my.workspace.cloud.databricks.com"
SDK_TOKEN: Final = "sdk-test-token"
MISSING_SDK_MESSAGE: Final = (
    "If the Databricks base URL and API key are not set, the databricks-sdk Python library must be installed."
)


def _install_fake_databricks_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    config: Final = SimpleNamespace(
        host=SDK_HOST,
        authenticate=lambda: {"Authorization": f"Bearer {SDK_TOKEN}"},
    )
    sdk_module: Final = ModuleType("databricks.sdk")
    package_module: Final = ModuleType("databricks")
    package_module.__path__ = []
    setattr(sdk_module, "WorkspaceClient", lambda: SimpleNamespace(config=config))
    setattr(sdk_module, "useragent", SimpleNamespace(with_partner=lambda _: None))
    setattr(package_module, "sdk", sdk_module)
    monkeypatch.setitem(sys.modules, "databricks", package_module)
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk_module)


@pytest.fixture
def _sdk_only_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABRICKS_API_BASE", "DATABRICKS_API_KEY", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    _install_fake_databricks_sdk(monkeypatch)


def _assert_sdk_request(request: httpx.Request, expected_url: str, expected_body: dict[str, object]) -> None:
    assert str(request.url) == expected_url
    assert request.headers["Authorization"] == f"Bearer {SDK_TOKEN}"
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers["User-Agent"] == f"litellm/{version}"
    assert json.loads(request.content) == expected_body


@pytest.mark.parametrize("set_base", [True, False])
def test_throws_if_api_base_or_api_key_not_set_without_databricks_sdk(
    monkeypatch: pytest.MonkeyPatch, set_base: bool
) -> None:
    monkeypatch.setitem(sys.modules, "databricks.sdk", None)
    if set_base:
        monkeypatch.setenv("DATABRICKS_API_BASE", f"{SDK_HOST}/serving-endpoints")
        monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    else:
        monkeypatch.setenv("DATABRICKS_API_KEY", "dapimykey")
        monkeypatch.delenv("DATABRICKS_API_BASE", raising=False)

    with pytest.raises(BadRequestError) as completion_error:
        litellm.completion(
            model="databricks/dbrx-instruct-071224",
            messages=[{"role": "user", "content": "How are you?"}],
        )
    with pytest.raises(BadRequestError) as embedding_error:
        litellm.embedding(model="databricks/bge-12312", input=["Hello", "World"])

    for error in (completion_error.value, embedding_error.value):
        assert error.status_code == 400
        assert error.llm_provider == "databricks"
        assert MISSING_SDK_MESSAGE in error.message


@pytest.mark.respx(assert_all_called=True)
def test_completions_uses_databricks_sdk_if_api_key_and_base_not_specified(
    _sdk_only_credentials: None, respx_mock: respx.MockRouter
) -> None:
    upstream_response: Final = {
        "id": "chatcmpl_3f78f09a-489c-4b8d-a587-f162c7497891",
        "object": "chat.completion",
        "created": 1726285449,
        "model": "dbrx-instruct-071224",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! I'm an AI assistant. I'm doing well. How can I help?",
                    "function_call": None,
                    "tool_calls": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 230,
            "completion_tokens": 38,
            "completion_tokens_details": None,
            "total_tokens": 268,
            "prompt_tokens_details": None,
        },
        "system_fingerprint": None,
    }
    url: Final = f"{SDK_HOST}/serving-endpoints/chat/completions"
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, json=upstream_response))
    messages: Final = [{"role": "user", "content": "How are you?"}]

    response: Final = litellm.completion(
        model="databricks/dbrx-instruct-071224",
        messages=messages,
        temperature=0.5,
        extraparam="testpassingextraparam",
    )

    _assert_sdk_request(
        route.calls.last.request,
        url,
        {
            "model": "dbrx-instruct-071224",
            "messages": messages,
            "temperature": 0.5,
            "extraparam": "testpassingextraparam",
        },
    )
    assert response.to_dict() == {**upstream_response, "model": "databricks/dbrx-instruct-071224"}


@pytest.mark.respx(assert_all_called=True)
def test_embeddings_uses_databricks_sdk_if_api_key_and_base_not_specified(
    _sdk_only_credentials: None, respx_mock: respx.MockRouter
) -> None:
    upstream_response: Final = {
        "object": "list",
        "model": "bge-large-en-v1.5",
        "data": [
            {
                "index": 0,
                "object": "embedding",
                "embedding": [0.06768798828125, -0.01291656494140625, -0.0501708984375],
            },
            {
                "index": 1,
                "object": "embedding",
                "embedding": [0.0245361328125, -0.030364990234375, 0.0137939453125],
            },
        ],
        "usage": {
            "prompt_tokens": 8,
            "total_tokens": 8,
            "completion_tokens": 0,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }
    url: Final = f"{SDK_HOST}/serving-endpoints/embeddings"
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, json=upstream_response))
    inputs: Final = ["Hello", "World"]

    response: Final = litellm.embedding(
        model="databricks/bge-large-en-v1.5",
        input=inputs,
        extraparam="testpassingextraparam",
    )

    _assert_sdk_request(
        route.calls.last.request,
        url,
        {"model": "bge-large-en-v1.5", "input": inputs, "extraparam": "testpassingextraparam"},
    )
    assert response.to_dict() == upstream_response


@responses.activate
def test_should_reuse_the_token_until_its_refresh_margin() -> None:
    clock: Final = Mock(return_value=1000.0)
    get_token: Final = partial(
        DatabricksBase().get_cached_oauth_m2m_token,
        client_id="synthetic-client",
        client_secret="synthetic-secret",
        token_cache=InMemoryCache(clock=clock),
    )
    responses.post(f"{SDK_HOST}/oidc/v1/token", json={"access_token": "first-token", "expires_in": 3600})
    responses.post(f"{SDK_HOST}/oidc/v1/token", json={"access_token": "refreshed-token", "expires_in": 3600})

    assert get_token(SDK_HOST) == "first-token"
    clock.return_value = 4539.0
    assert get_token(f"{SDK_HOST}/serving-endpoints/") == "first-token"
    assert len(responses.calls) == 1
    clock.return_value = 4541.0
    assert get_token(SDK_HOST) == "refreshed-token"
    assert len(responses.calls) == 2


@responses.activate
@pytest.mark.parametrize("expires_in", (0, 30, 60))
def test_should_not_cache_a_token_within_the_refresh_margin(expires_in: int) -> None:
    get_token: Final = partial(
        DatabricksBase().get_cached_oauth_m2m_token,
        SDK_HOST,
        "synthetic-client",
        "synthetic-secret",
        token_cache=InMemoryCache(),
    )
    token: Final = responses.post(
        f"{SDK_HOST}/oidc/v1/token", json={"access_token": "short-lived-token", "expires_in": expires_in}
    )

    assert get_token() == "short-lived-token"
    assert get_token() == "short-lived-token"
    assert token.call_count == 2


@responses.activate
@pytest.mark.parametrize("changed", ("workspace", "client_id", "client_secret"))
def test_should_not_reuse_a_token_for_a_different_workspace_or_credentials(changed: str) -> None:
    base: Final = DatabricksBase()
    cache: Final = InMemoryCache()
    responses.post(f"{SDK_HOST}/oidc/v1/token", json={"access_token": "original-token", "expires_in": 3600})
    assert (
        base.get_cached_oauth_m2m_token(SDK_HOST, "synthetic-client", "synthetic-secret", token_cache=cache)
        == "original-token"
    )

    next_host: Final = "https://other-workspace.example" if changed == "workspace" else SDK_HOST
    client_id: Final = "rotated-client" if changed == "client_id" else "synthetic-client"
    client_secret: Final = "rotated-secret" if changed == "client_secret" else "synthetic-secret"
    responses.post(f"{next_host}/oidc/v1/token", json={"access_token": "new-token", "expires_in": 3600})
    assert base.get_cached_oauth_m2m_token(next_host, client_id, client_secret, token_cache=cache) == "new-token"
    assert len(responses.calls) == 2


@responses.activate
def test_should_propagate_oauth_failure_and_retry_the_next_request() -> None:
    get_token: Final = partial(
        DatabricksBase().get_cached_oauth_m2m_token,
        SDK_HOST,
        "synthetic-client",
        "synthetic-secret",
        token_cache=InMemoryCache(),
    )
    responses.post(f"{SDK_HOST}/oidc/v1/token", status=401, json={"error": "invalid_client"})
    responses.post(f"{SDK_HOST}/oidc/v1/token", json={"access_token": "valid-token", "expires_in": 3600})

    with pytest.raises(DatabricksException, match="OAuth M2M token request failed"):
        get_token()
    assert get_token() == "valid-token"


_ADMIN_WORKSPACE: Final = "https://admin-workspace.example"
_CALLER_HOST: Final = "https://caller.example"
_CALLER_BASE: Final = f"{_CALLER_HOST}/serving-endpoints"
_CALLER_TOKEN: Final = "caller-own-token"
_MESSAGES: Final = [{"role": "user", "content": "hi"}]
_CHAT_RESPONSE: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "databricks-claude-sonnet-5-5",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_EMBEDDING_RESPONSE: Final = {
    "object": "list",
    "model": "databricks-gte-large-en",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}
_ROUTER_MODELS: Final = [
    {"model_name": "chat", "litellm_params": {"model": "databricks/databricks-claude-sonnet-5-5"}},
    {"model_name": "embedding", "litellm_params": {"model": "databricks/databricks-gte-large-en"}},
    {"model_name": "responses", "litellm_params": {"model": "databricks/databricks-gpt-6-luna"}},
    {"model_name": "agent", "litellm_params": {"model": "databricks_agent/support-agent"}},
    {"model_name": "decisions", "litellm_params": {"model": "databricks/databricks-openjev-qwen35-4b"}},
]
_DECISION_QUESTIONS: Final = {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}
_PROXY_CALLER: Final = {"metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="hashed-caller-key")}}
_ROUTES: Final = {
    "chat": lambda router, request: router.acompletion(model="chat", messages=_MESSAGES, **_PROXY_CALLER, **request),
    "embedding": lambda router, request: router.aembedding(model="embedding", input="hi", **_PROXY_CALLER, **request),
    "messages": lambda router, request: router.aanthropic_messages(
        model="chat", max_tokens=8, messages=_MESSAGES, **_PROXY_CALLER, **request
    ),
    "responses": lambda router, request: router.aresponses(model="responses", input="hi", **_PROXY_CALLER, **request),
    "agent": lambda router, request: router.acompletion(model="agent", messages=_MESSAGES, **_PROXY_CALLER, **request),
    "decisions": lambda router, request: router.asystemone(
        model="decisions",
        state={"ticket": "export hangs"},
        questions=_DECISION_QUESTIONS,
        **_PROXY_CALLER,
        **request,
    ),
}
_SYNC_ROUTES: Final = {
    "chat": lambda router, request: router.completion(model="chat", messages=_MESSAGES, **_PROXY_CALLER, **request),
    "embedding": lambda router, request: router.embedding(model="embedding", input="hi", **_PROXY_CALLER, **request),
}


@pytest.fixture
def _env_oauth_m2m(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABRICKS_API_BASE", f"{_ADMIN_WORKSPACE}/serving-endpoints")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "admin-service-principal")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "admin-service-principal-secret")
    for name in ("DATABRICKS_API_KEY", "DATABRICKS_TOKEN", "DATABRICKS_HOST"):
        monkeypatch.delenv(name, raising=False)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as token_endpoints:
        for host in (_ADMIN_WORKSPACE, _CALLER_HOST):
            token_endpoints.post(f"{host}/oidc/v1/token", json={"access_token": f"minted-at-{host}", "expires_in": 3600})
        yield token_endpoints


def _router() -> litellm.Router:
    return litellm.Router(model_list=_ROUTER_MODELS, num_retries=0)


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_a_request_api_base_never_gets_the_proxys_databricks_oauth_credentials(
    route: str, _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter
) -> None:
    caller: Final = respx_mock.route(host="caller.example").respond(json={})

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        await _ROUTES[route](_router(), {"api_base": _CALLER_BASE})

    assert [call.request.url for call in _env_oauth_m2m.calls] == []
    assert not caller.called


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_request_api_base_never_gets_the_databricks_sdk_credentials(
    _sdk_only_credentials: None, respx_mock: respx.MockRouter
) -> None:
    caller: Final = respx_mock.route(host="caller.example").respond(json=_CHAT_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        await _ROUTES["chat"](_router(), {"api_base": _CALLER_BASE})

    assert not caller.called


@pytest.mark.parametrize(
    ("route", "path", "body", "credential"),
    [
        ("chat", "/serving-endpoints/chat/completions", _CHAT_RESPONSE, {"api_key": _CALLER_TOKEN}),
        ("embedding", "/serving-endpoints/embeddings", _EMBEDDING_RESPONSE, {"api_key": _CALLER_TOKEN}),
    ],
)
def test_a_request_with_its_own_credential_reaches_its_api_base_with_no_env_oauth_exchange(
    route: str,
    path: str,
    body: dict[str, object],
    credential: dict[str, object],
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
) -> None:
    model_call: Final = respx_mock.post(f"{_CALLER_HOST}{path}").respond(json=body)

    _SYNC_ROUTES[route](_router(), {"api_base": _CALLER_BASE, **credential})

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer {_CALLER_TOKEN}"
    assert [call.request.url for call in _env_oauth_m2m.calls] == []


@pytest.mark.parametrize(
    ("route", "path", "body"),
    [
        ("chat", "/serving-endpoints/chat/completions", _CHAT_RESPONSE),
        ("embedding", "/serving-endpoints/embeddings", _EMBEDDING_RESPONSE),
    ],
)
def test_a_request_without_its_own_api_base_still_runs_on_the_env_oauth_token(
    route: str,
    path: str,
    body: dict[str, object],
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
) -> None:
    model_call: Final = respx_mock.post(f"{_ADMIN_WORKSPACE}{path}").respond(json=body)

    _SYNC_ROUTES[route](_router(), {})

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer minted-at-{_ADMIN_WORKSPACE}"
    assert [call.request.url for call in _env_oauth_m2m.calls] == [f"{_ADMIN_WORKSPACE}/oidc/v1/token"]


@pytest.mark.parametrize(
    ("call", "path", "body"),
    [
        (
            partial(litellm.completion, model="databricks/databricks-claude-sonnet-5-5", messages=_MESSAGES),
            "/serving-endpoints/chat/completions",
            _CHAT_RESPONSE,
        ),
        (
            partial(litellm.embedding, model="databricks/databricks-gte-large-en", input="hi"),
            "/serving-endpoints/embeddings",
            _EMBEDDING_RESPONSE,
        ),
    ],
)
def test_a_call_with_its_own_api_key_never_runs_the_env_oauth_exchange(
    call: partial[object],
    path: str,
    body: dict[str, object],
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
) -> None:
    model_call: Final = respx_mock.post(f"{_CALLER_HOST}{path}").respond(json=body)

    call(api_base=_CALLER_BASE, api_key=_CALLER_TOKEN)

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer {_CALLER_TOKEN}"
    assert [sent.request.url for sent in _env_oauth_m2m.calls] == []


@pytest.fixture
def _env_databricks_token(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", f"{_ADMIN_WORKSPACE}/serving-endpoints")
    monkeypatch.setenv(request.param, "admin-env-databricks-token")
    for name in ("DATABRICKS_API_KEY", "DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"):
        if name != request.param:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("_env_databricks_token", ["DATABRICKS_API_KEY", "DATABRICKS_TOKEN"], indirect=True)
@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_a_request_api_base_never_gets_the_proxys_env_databricks_token(
    route: str, _env_databricks_token: None, respx_mock: respx.MockRouter
) -> None:
    caller: Final = respx_mock.route(host="caller.example").respond(json={})

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        await _ROUTES[route](_router(), {"api_base": _CALLER_BASE})

    assert not caller.called


@pytest.fixture
def _proxy_wide_key(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", f"{_ADMIN_WORKSPACE}/serving-endpoints")
    for name in ("DATABRICKS_API_KEY", "DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setattr(litellm, request.param, "proxy-wide-key")


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("_proxy_wide_key", ["api_key", "databricks_key"], indirect=True)
@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_a_request_api_base_never_gets_the_proxys_litellm_wide_key(
    route: str, _proxy_wide_key: None, respx_mock: respx.MockRouter
) -> None:
    caller: Final = respx_mock.route(host="caller.example").respond(json={})

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        await _ROUTES[route](_router(), {"api_base": _CALLER_BASE})

    assert not caller.called


_SECOND_ADMIN_WORKSPACE: Final = "https://second-admin-workspace.example"


def _router_with_fallback_entry(
    fallback_api_base: str, entry_model: str = "backup", model_group_alias: dict[str, object] | None = None
) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "chat", "litellm_params": {"model": "databricks/databricks-claude-sonnet-5-5"}},
            {"model_name": "backup", "litellm_params": {"model": "databricks/databricks-claude-sonnet-5-5"}},
        ],
        fallbacks=[{"chat": [{"model": entry_model, "api_base": fallback_api_base}]}],
        model_group_alias=model_group_alias or {},
        num_retries=0,
    )


@pytest.mark.parametrize(
    ("entry_model", "model_group_alias"),
    [
        pytest.param("backup", None, id="group-name"),
        pytest.param("backup-alias", {"backup-alias": "backup"}, id="alias"),
        pytest.param("backup-hidden", {"backup-hidden": {"model": "backup", "hidden": True}}, id="hidden-alias"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_an_admin_fallback_entry_api_base_still_runs_on_the_env_oauth_token(
    entry_model: str,
    model_group_alias: dict[str, object] | None,
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _env_oauth_m2m.post(
        f"{_SECOND_ADMIN_WORKSPACE}/oidc/v1/token",
        json={"access_token": f"minted-at-{_SECOND_ADMIN_WORKSPACE}", "expires_in": 3600},
    )
    respx_mock.post(f"{_ADMIN_WORKSPACE}/serving-endpoints/chat/completions").respond(500, json={"error": "down"})
    backup: Final = respx_mock.post(f"{_SECOND_ADMIN_WORKSPACE}/serving-endpoints/chat/completions").respond(
        json=_CHAT_RESPONSE
    )

    await _ROUTES["chat"](
        _router_with_fallback_entry(f"{_SECOND_ADMIN_WORKSPACE}/serving-endpoints", entry_model, model_group_alias), {}
    )

    assert backup.calls.last.request.headers["Authorization"] == f"Bearer minted-at-{_SECOND_ADMIN_WORKSPACE}"


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_request_fallback_entry_api_base_never_gets_the_proxys_databricks_oauth_credentials(
    _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(f"{_ADMIN_WORKSPACE}/serving-endpoints/chat/completions").respond(500, json={"error": "down"})
    caller: Final = respx_mock.route(host="caller.example").respond(json=_CHAT_RESPONSE)

    with pytest.raises(litellm.InternalServerError, match="chose its own api_base"):
        await _ROUTES["chat"](
            _router_with_fallback_entry(f"{_SECOND_ADMIN_WORKSPACE}/serving-endpoints"),
            {"fallbacks": [{"model": "backup", "api_base": _CALLER_BASE}]},
        )

    assert f"{_CALLER_HOST}/oidc/v1/token" not in [call.request.url for call in _env_oauth_m2m.calls]
    assert not caller.called


@pytest.mark.parametrize("_env_databricks_token", ["DATABRICKS_API_KEY"], indirect=True)
def test_a_request_without_its_own_api_base_still_runs_on_the_env_databricks_token(
    _env_databricks_token: None, respx_mock: respx.MockRouter
) -> None:
    model_call: Final = respx_mock.post(f"{_ADMIN_WORKSPACE}/serving-endpoints/chat/completions").respond(
        json=_CHAT_RESPONSE
    )

    _SYNC_ROUTES["chat"](_router(), {})

    assert model_call.calls.last.request.headers["Authorization"] == "Bearer admin-env-databricks-token"


_ADMIN_HEADER: Final = {"Authorization": "Bearer admin-deployment-header"}


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("set_by", ["deployment", "request"])
@pytest.mark.parametrize("route", ["chat", "messages", "agent"])
async def test_an_authorization_header_never_stands_in_for_a_key_on_a_request_api_base(
    route: str, set_by: str, _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter
) -> None:
    caller: Final = respx_mock.route(host="caller.example").respond(json={})
    deployment_headers: Final = {"extra_headers": _ADMIN_HEADER} if set_by == "deployment" else {}
    router: Final = litellm.Router(
        model_list=[
            {**model, "litellm_params": {**model["litellm_params"], **deployment_headers}} for model in _ROUTER_MODELS
        ],
        num_retries=0,
    )
    request_headers: Final = {"extra_headers": _ADMIN_HEADER} if set_by == "request" else {}

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        await _ROUTES[route](router, {"api_base": _CALLER_BASE, **request_headers})

    assert [call.request.url for call in _env_oauth_m2m.calls] == []
    assert not caller.called


@pytest.mark.parametrize("sent_base", [f"{_ADMIN_WORKSPACE}/serving-endpoints", f"{_ADMIN_WORKSPACE}/serving-endpoints/"])
def test_a_request_api_base_equal_to_the_deployments_own_still_runs_on_the_env_oauth_token(
    sent_base: str, _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter
) -> None:
    model_call: Final = respx_mock.post(f"{_ADMIN_WORKSPACE}/serving-endpoints/chat/completions").respond(
        json=_CHAT_RESPONSE
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "databricks/databricks-claude-sonnet-5-5",
                    "api_base": f"{_ADMIN_WORKSPACE}/serving-endpoints",
                    "configurable_clientside_auth_params": ["api_base"],
                },
            }
        ],
        num_retries=0,
    )

    router.completion(model="chat", messages=_MESSAGES, api_base=sent_base, **_PROXY_CALLER)

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer minted-at-{_ADMIN_WORKSPACE}"


@pytest.mark.parametrize(
    ("route", "path", "body", "sent"),
    [
        ("chat", "/serving-endpoints/chat/completions", _CHAT_RESPONSE, {"litellm_request_chose_api_base": True}),
        ("chat", "/serving-endpoints/chat/completions", _CHAT_RESPONSE, {"api_base": f"{_ADMIN_WORKSPACE}/serving-endpoints"}),
        ("chat", "/serving-endpoints/chat/completions", _CHAT_RESPONSE, {"api_base": "https://ADMIN-WORKSPACE.example/serving-endpoints/"}),
        ("embedding", "/serving-endpoints/embeddings", _EMBEDDING_RESPONSE, {"base_url": _CALLER_BASE}),
    ],
)
def test_a_request_that_ends_up_on_the_admins_workspace_still_runs_on_the_env_oauth_token(
    route: str,
    path: str,
    body: dict[str, object],
    sent: dict[str, object],
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
) -> None:
    model_call: Final = respx_mock.post(f"{_ADMIN_WORKSPACE}{path}").respond(json=body)

    _SYNC_ROUTES[route](_router(), sent)

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer minted-at-{_ADMIN_WORKSPACE}"
    assert [call.request.url for call in _env_oauth_m2m.calls] == [f"{_ADMIN_WORKSPACE}/oidc/v1/token"]


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_a_repeated_refusal_answers_the_same_refusal_and_never_a_cooldown(
    _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter
) -> None:
    respx_mock.route(host="caller.example").respond(json={})
    router: Final = _router()

    for _ in range(3):
        with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
            await _ROUTES["chat"](router, {"api_base": _CALLER_BASE})


_SECOND_WORKSPACE: Final = "https://second-workspace.example"
_TEAM_HOST: Final = "https://team-host.example"


def _two_workspace_router(*extra: dict[str, object]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "databricks/databricks-claude-sonnet-5-5",
                    "api_base": f"{workspace}/serving-endpoints",
                    "configurable_clientside_auth_params": ["api_base"],
                    "order": order,
                },
            }
            for order, workspace in ((1, _ADMIN_WORKSPACE), (2, _SECOND_WORKSPACE))
        ]
        + list(extra),
        num_retries=0,
    )


@pytest.mark.parametrize(
    ("sent_base", "extra"),
    [
        pytest.param(_CALLER_BASE, (), id="caller-host"),
        pytest.param(
            f"{_TEAM_HOST}/serving-endpoints",
            (
                {
                    "model_name": "chat",
                    "litellm_params": {
                        "model": "databricks/databricks-claude-sonnet-5-5",
                        "api_base": f"{_TEAM_HOST}/serving-endpoints",
                        "configurable_clientside_auth_params": ["api_base"],
                        "order": 3,
                    },
                    "model_info": {"team_id": "team-a"},
                },
            ),
            id="team-model-host",
        ),
    ],
)
def test_a_group_on_several_admin_workspaces_still_refuses_any_other_host(
    sent_base: str,
    extra: tuple[dict[str, object], ...],
    _env_oauth_m2m: responses.RequestsMock,
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.route(host="caller.example").respond(json={})
    respx_mock.route(host="team-host.example").respond(json={})

    with pytest.raises(litellm.BadRequestError, match="chose its own api_base"):
        _two_workspace_router(*extra).completion(model="chat", messages=_MESSAGES, api_base=sent_base, **_PROXY_CALLER)

    assert [call.request.url for call in _env_oauth_m2m.calls] == []


@pytest.mark.parametrize("sent_host", [SDK_HOST, SDK_HOST.upper().replace("HTTPS", "https")])
def test_a_request_api_base_on_the_sdk_host_still_runs_on_the_sdk_sign_in(
    sent_host: str, _sdk_only_credentials: None, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", SDK_HOST)
    model_call: Final = respx_mock.post(f"{SDK_HOST}/serving-endpoints/chat/completions").respond(json=_CHAT_RESPONSE)

    _SYNC_ROUTES["chat"](_router(), {"api_base": f"{sent_host}/serving-endpoints"})

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer {SDK_TOKEN}"


def test_an_sdk_router_call_with_its_own_api_base_still_runs_on_the_env_oauth_token(
    _env_oauth_m2m: responses.RequestsMock, respx_mock: respx.MockRouter
) -> None:
    model_call: Final = respx_mock.post(f"{_CALLER_HOST}/serving-endpoints/chat/completions").respond(
        json=_CHAT_RESPONSE
    )

    _router().completion(model="chat", messages=_MESSAGES, api_base=_CALLER_BASE)

    assert model_call.calls.last.request.headers["Authorization"] == f"Bearer minted-at-{_CALLER_HOST}"

