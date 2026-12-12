import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral

from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as endpoints


class _RedactPrompt(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: Mapping[str, object],
        call_type: CallTypesLiteral,
    ) -> Mapping[str, object]:
        return {**data, "prompt": "[REDACTED]"}


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix,domain", [("tripo", "openapi.tripo3d.ai"), ("cn.tripo", "openapi.tripo3d.com")])
async def test_tripo_forwards_body_returned_by_pre_call_hook(
    monkeypatch: pytest.MonkeyPatch, prefix: str, domain: str
) -> None:
    import httpx
    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.types.llms.custom_http import httpxSpecialProvider

    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "callbacks", [_RedactPrompt()])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-test",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": f"https://{domain}/v3", "use_in_pass_through": True,
        },
    }])
    original: Final = b'{"prompt":"secret"}'
    sanitized: Final = {"prompt": "[REDACTED]"}

    async def receive() -> Message:
        return {"type": "http.request", "body": original, "more_body": False}

    def upstream(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == sanitized
        return httpx.Response(200, json={"code": 1}, request=request)

    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_key: Final = next(key for key, value in litellm.in_memory_llm_clients_cache.cache_dict.items() if value is handler)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(litellm.in_memory_llm_clients_cache.cache_dict, cache_key, SimpleNamespace(client=client))
        request: Final = Request({
            "type": "http", "method": "POST", "path": f"/{prefix}/v3/generation/text-to-model",
            "headers": [(b"content-type", b"application/json")], "query_string": b"",
            "scheme": "http", "server": ("test", 80),
        }, receive=receive)
        response: Final = await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=request,
            user_api_key_dict=UserAPIKeyAuth(models=["tripo-test"]),
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )
        assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix,domain", [("tripo", "openapi.tripo3d.ai"), ("cn.tripo", "openapi.tripo3d.com")])
@pytest.mark.parametrize("scope", ["key", "team", "project"])
@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("body", [
    b'{"prompt":"a chair"}',
    b'{"model":"unrelated","prompt":"a chair"}',
    b'{"prompt":"a chair","stream":false}',
])
async def test_tripo_authorizes_selected_deployment_before_forwarding(
    monkeypatch: pytest.MonkeyPatch, prefix: str, domain: str, scope: str, allowed: bool, body: bytes
) -> None:
    from typing import Final

    import httpx
    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj, ModelAccessDeniedProxyException, UserAPIKeyAuth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.types.llms.custom_http import httpxSpecialProvider

    content_type: Final = "application/json; charset=utf-8"
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    router: Final = litellm.Router(model_list=[{
        "model_name": f"tripo-{region}",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": f"{region}-key",
            "api_base": f"https://openapi.tripo3d{suffix}/v3",
            "use_in_pass_through": True,
        },
    } for region, suffix in (("cn.tripo", ".com"), ("tripo", ".ai"))] + [{
        "model_name": "unrelated",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "other-deployment-key",
            "api_base": f"https://{domain}/v3", "use_in_pass_through": True,
        },
    }])

    granted: Final = [f"tripo-{prefix}"] if allowed else ["unrelated"]
    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    if scope == "project":
        await cache.async_set_cache(
            key=AuthObject.project("tripo-project"),
            value=LiteLLM_ProjectTableCachedObj(project_id="tripo-project", models=granted),
            model_type=LiteLLM_ProjectTableCachedObj,
        )
    token: Final = UserAPIKeyAuth(
        api_key="hashed",
        models=granted if scope == "key" else [f"tripo-{prefix}"],
        team_id="tripo-team" if scope == "team" else None,
        team_models=granted if scope == "team" else [],
        project_id="tripo-project" if scope == "project" else None,
    )

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    def upstream(request: httpx.Request) -> httpx.Response:
        assert allowed, "Unauthorized request reached upstream"
        assert request.headers["content-type"] == content_type
        assert request.headers["authorization"] == f"Bearer {prefix}-key"
        assert request.content == body
        assert str(request.url) == f"https://{domain}/v3/generation/text-to-model"
        return httpx.Response(200, json={"code": 0, "data": {}}, request=request)

    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    client_cache: Final = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key: Final = next(key for key, value in client_cache.items() if value is handler)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(client_cache, cache_key, SimpleNamespace(client=client))
        request: Final = Request({
            "type": "http", "method": "POST", "path": f"/{prefix}/v3/generation/text-to-model",
            "headers": [(b"content-type", content_type.encode()), (b"authorization", b"Bearer proxy-key")],
            "query_string": b"", "scheme": "http", "server": ("test", 80),
        }, receive=receive)
        if not allowed:
            with pytest.raises(ModelAccessDeniedProxyException):
                await endpoints.tripo_proxy_route(
                    endpoint="v3/generation/text-to-model", request=request,
                    user_api_key_dict=token,
                    credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
                )
            return
        result: Final = await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=request,
            user_api_key_dict=token,
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )
        assert result.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["tripo", "cn.tripo"])
@pytest.mark.parametrize("stream", [True, 1, "true", "false"])
async def test_tripo_forwards_stream_flag_and_returns_the_json_task(
    monkeypatch: pytest.MonkeyPatch, prefix: str, stream: bool | int | str
) -> None:
    import json
    from typing import Final

    import httpx
    from starlette.requests import Request
    from starlette.responses import StreamingResponse
    from starlette.types import Message

    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.types.llms.custom_http import httpxSpecialProvider

    domain: Final = "openapi.tripo3d.com" if prefix == "cn.tripo" else "openapi.tripo3d.ai"
    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-stream-test",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": f"https://{domain}/v3",
            "use_in_pass_through": True,
        },
    }])
    task: Final = {"code": 0, "data": {"task_id": "96ac02ef-dccb-42b4-917c-61bc9e601353"}}

    async def receive() -> Message:
        return {
            "type": "http.request",
            "body": json.dumps({"prompt": "a chair", "stream": stream}).encode(),
            "more_body": False,
        }

    request: Final = Request({
        "type": "http", "method": "POST", "path": f"/{prefix}/v3/generation/text-to-model",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
    }, receive=receive)
    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    client_cache: Final = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key: Final = next(key for key, value in client_cache.items() if value is handler)

    def upstream(upstream_request: httpx.Request) -> httpx.Response:
        assert json.loads(upstream_request.content) == {"prompt": "a chair", "stream": stream}
        assert str(upstream_request.url) == f"https://{domain}/v3/generation/text-to-model"
        return httpx.Response(200, json=task, request=upstream_request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(client_cache, cache_key, SimpleNamespace(client=client))
        result: Final = await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=request,
            user_api_key_dict=UserAPIKeyAuth(models=["tripo-stream-test"]),
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )
    assert not isinstance(result, StreamingResponse)
    assert result.status_code == 200
    assert json.loads(result.body) == task


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["tripo", "cn.tripo"])
@pytest.mark.parametrize("stream", [True, False])
async def test_tripo_non_streaming_guardrail_runs_whatever_the_body_stream_says(
    monkeypatch: pytest.MonkeyPatch, prefix: str, stream: bool
) -> None:
    import json
    from typing import Final

    import httpx
    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import GuardrailEventHooks
    from litellm.types.llms.custom_http import httpxSpecialProvider

    class _NonStreamingRedactor(CustomGuardrail):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: Mapping[str, object],
            call_type: CallTypesLiteral,
        ) -> Mapping[str, object]:
            return {**data, "prompt": "[REDACTED]"}

    guardrail: Final = _NonStreamingRedactor(
        guardrail_name="tripo-non-streaming", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    guardrail.apply_stream_scope("non_streaming")
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    domain: Final = "openapi.tripo3d.com" if prefix == "cn.tripo" else "openapi.tripo3d.ai"
    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-guardrail-test",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": f"https://{domain}/v3", "use_in_pass_through": True,
        },
    }])
    forwarded: Final[list[object]] = []  # mutable-ok: records the upstream body

    async def receive() -> Message:
        return {
            "type": "http.request",
            "body": json.dumps({"prompt": "secret", "stream": stream}).encode(),
            "more_body": False,
        }

    def upstream(upstream_request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(upstream_request.content))
        return httpx.Response(200, json={"code": 0, "data": {"task_id": "t1"}}, request=upstream_request)

    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    client_cache: Final = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key: Final = next(key for key, value in client_cache.items() if value is handler)
    request: Final = Request({
        "type": "http", "method": "POST", "path": f"/{prefix}/v3/generation/text-to-model",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
    }, receive=receive)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(client_cache, cache_key, SimpleNamespace(client=client))
        response: Final = await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=request,
            user_api_key_dict=UserAPIKeyAuth(models=["tripo-guardrail-test"]),
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )

    assert response.status_code == 200
    assert forwarded == [{"prompt": "[REDACTED]", "stream": stream}]


class _RejectRateLimit(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: Mapping[str, object],
        call_type: CallTypesLiteral,
    ) -> Mapping[str, object]:
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        raise ProxyRateLimitError(
            detail="Rate limit exceeded for api_key: alias. Limit type: requests. Current limit: 0, Remaining: 0.",
            headers={"retry-after": "60"},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["tripo", "cn.tripo"])
async def test_tripo_route_keeps_proxy_rate_limit_for_the_tripo_body(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    import json
    from typing import Final

    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.proxy.proxy_server import otlp_http_exception_handler
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "callbacks", [_RejectRateLimit()])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    domain: Final = "openapi.tripo3d.com" if prefix == "cn.tripo" else "openapi.tripo3d.ai"
    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-rate-limit",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": f"https://{domain}/v3", "use_in_pass_through": True,
        },
    }])

    async def receive() -> Message:
        return {"type": "http.request", "body": b'{"prompt":"a chair"}', "more_body": False}

    request: Final = Request({
        "type": "http", "method": "POST", "path": f"/{prefix}/v3/generation/text-to-model",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
    }, receive=receive)
    with pytest.raises(ProxyRateLimitError) as caught:
        await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=request,
            user_api_key_dict=UserAPIKeyAuth(models=["tripo-rate-limit"]),
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )
    response: Final = await otlp_http_exception_handler(request, caught.value)
    body: Final = json.loads(response.body)
    assert response.status_code == 429
    assert body["code"] == 1007
    assert body["message"].startswith("Rate limit exceeded for api_key: alias.")
    assert body["suggestion"] == "Retry after the limit resets"
    assert response.headers["retry-after"] == "60"
    assert response.headers["x-litellm-call-id"]
    assert "error" not in body


@pytest.mark.asyncio
async def test_other_passthrough_still_wraps_proxy_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Final

    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import pass_through_request
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "callbacks", [_RejectRateLimit()])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))

    async def receive() -> Message:
        return {"type": "http.request", "body": b'{"model":"gpt-4o-mini"}', "more_body": False}

    request: Final = Request({
        "type": "http", "method": "POST", "path": "/openai/v1/chat/completions",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
    }, receive=receive)
    with pytest.raises(ProxyException) as caught:
        await pass_through_request(
            request=request,
            target="https://api.openai.com/v1/chat/completions",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(),
            custom_llm_provider="openai",
        )
    assert caught.value.type == "throttling_error"
    assert caught.value.code == "429"


async def _call_tripo(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    endpoint: str,
    token: UserAPIKeyAuth,
    *,
    api_base: str = "https://openapi.tripo3d.ai/v3",
    method: str = "GET",
    body: bytes = b"",
    upstream_status: int = 200,
) -> tuple[int, dict[str, object], tuple[str, ...]]:
    import httpx
    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.types.llms.custom_http import httpxSpecialProvider

    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-test",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": api_base, "use_in_pass_through": True,
        },
    }])
    forwarded: Final[list[str]] = []  # mutable-ok: records upstream calls

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded.append(str(request.url))
        return httpx.Response(upstream_status, json={"code": 0, "data": {"balance": 1}}, request=request)

    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    client_cache: Final = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key: Final = next(key for key, value in client_cache.items() if value is handler)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(client_cache, cache_key, SimpleNamespace(client=client))
        response: Final = await endpoints.tripo_proxy_route(
            endpoint=endpoint,
            request=Request({
                "type": "http", "method": method, "path": path,
                "headers": [(b"content-type", b"application/json")] if body else [],
                "query_string": b"", "scheme": "http", "server": ("test", 80),
            }, receive=receive),
            user_api_key_dict=token,
            credentials_router=PassthroughEndpointRouter(llm_router_getter=lambda: router),
        )
    return response.status_code, json.loads(response.body), tuple(forwarded)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["v3/account/balance", "v3/account/usage/history", "v3/Account/usage"])
async def test_tripo_account_endpoints_need_a_proxy_admin_key(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    from litellm.proxy._types import LitellmUserRoles

    member: Final = await _call_tripo(
        monkeypatch, f"/tripo/{endpoint}", endpoint, UserAPIKeyAuth(models=["tripo-test"])
    )
    admin: Final = await _call_tripo(
        monkeypatch,
        f"/tripo/{endpoint}",
        endpoint,
        UserAPIKeyAuth(models=["tripo-test"], user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert member[0] == 403
    assert member[1]["code"] == 9105
    assert member[2] == ()
    assert admin[0] == 200
    assert admin[2] == (f"https://openapi.tripo3d.ai/{endpoint}",)


@pytest.mark.asyncio
async def test_tripo_task_reads_stay_open_to_keys_with_model_access(monkeypatch: pytest.MonkeyPatch) -> None:
    status_code, _, forwarded = await _call_tripo(
        monkeypatch, "/tripo/v3/tasks/abc", "v3/tasks/abc", UserAPIKeyAuth(models=["tripo-test"])
    )

    assert status_code == 200
    assert forwarded == ("https://openapi.tripo3d.ai/v3/tasks/abc",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "v3",
        "v4/tasks/abc",
        "v3/../v3/account/balance",
        "v3/./account/balance",
        "v3/tasks//abc",
        "v3/tasks/%2e%2e",
        "v3/tasks/abc;v=1",
        "v3/tasks/a:b",
        "v3/tasks/a b",
        "v3/tasks/a\\b",
        "v3/task",
        "v3/openai/images/generations",
        "v3/OpenAI/images/edits",
    ],
)
async def test_tripo_rejects_paths_outside_the_v3_api(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    from litellm.proxy._types import LitellmUserRoles

    status_code, body, forwarded = await _call_tripo(
        monkeypatch,
        f"/tripo/{endpoint}",
        endpoint,
        UserAPIKeyAuth(models=["tripo-test"], user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert status_code == 400
    assert body["code"] == 9107
    assert forwarded == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "v3/generation/text-to-model",
        "v3/models/texture",
        "v3/mesh/uv",
        "v3/animations/rig",
        "v3/tasks/list",
        "v3/files/presign",
    ],
)
async def test_tripo_forwards_every_tripo_api_group(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    status_code, _, forwarded = await _call_tripo(
        monkeypatch,
        f"/tripo/{endpoint}",
        endpoint,
        UserAPIKeyAuth(models=["tripo-test"]),
        method="POST",
        body=b'{"prompt": "a red chair"}',
    )

    assert status_code == 200
    assert forwarded == (f"https://openapi.tripo3d.ai/{endpoint}",)


@pytest.mark.asyncio
async def test_tripo_deployment_behind_a_custom_host_serves_the_global_route(monkeypatch: pytest.MonkeyPatch) -> None:
    status_code, _, forwarded = await _call_tripo(
        monkeypatch,
        "/tripo/v3/tasks/abc",
        "v3/tasks/abc",
        UserAPIKeyAuth(models=["tripo-test"]),
        api_base="https://tripo-gateway.example.internal/v3",
    )

    assert status_code == 200
    assert forwarded == ("https://tripo-gateway.example.internal/v3/tasks/abc",)


@pytest.mark.asyncio
async def test_tripo_task_create_asking_to_stream_still_gets_one_json_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    status_code, body, forwarded = await _call_tripo(
        monkeypatch,
        "/tripo/v3/generation/text-to-model",
        "v3/generation/text-to-model",
        UserAPIKeyAuth(models=["tripo-test"]),
        method="POST",
        body=b'{"prompt": "a red chair", "stream": true}',
    )

    assert status_code == 200
    assert body == {"code": 0, "data": {"balance": 1}}
    assert forwarded == ("https://openapi.tripo3d.ai/v3/generation/text-to-model",)


@pytest.mark.asyncio
async def test_tripo_region_without_a_deployment_answers_in_tripo_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    status_code, body, forwarded = await _call_tripo(
        monkeypatch, "/cn.tripo/v3/tasks/abc", "v3/tasks/abc", UserAPIKeyAuth(models=["tripo-test"])
    )

    assert status_code == 503
    assert body["code"] == 9106
    assert body["status"] == "error"
    assert "cn" in str(body["message"])
    assert forwarded == ()


class _FailureModels(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.models: list[object] = []  # mutable-ok: records the model each failure is logged under

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.models.append(request_data.get("model"))


@pytest.mark.asyncio
async def test_tripo_failed_task_create_is_logged_under_the_tripo_task_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    failures: Final = _FailureModels()
    monkeypatch.setattr(litellm, "callbacks", [failures])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))

    status_code, _, _ = await _call_tripo(
        monkeypatch,
        "/tripo/v3/generation/text-to-model",
        "v3/generation/text-to-model",
        UserAPIKeyAuth(models=["tripo-test"]),
        method="POST",
        body=b'{"prompt": "a red chair", "model": "caller-chosen-name"}',
        upstream_status=400,
    )

    assert status_code == 400
    assert failures.models == ["tripo/task"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    b'{"model":"v3.0-20250812","prompt":"a chair"}',
    b'{"prompt":"a chair"}',
])
async def test_tripo_model_rate_limit_counts_calls_under_the_deployment(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    import httpx
    from starlette.requests import Request
    from starlette.types import Message

    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
    from litellm.proxy.hooks.parallel_request_limiter_v3_native import native_parallel_request_limiter
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import resolve_pass_through_request_timeout
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
    from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
    from litellm.types.llms.custom_http import httpxSpecialProvider

    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
    monkeypatch.setattr(litellm, "callbacks", [native_parallel_request_limiter(limiter), limiter])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    router: Final = litellm.Router(model_list=[{
        "model_name": "tripo-limited",
        "litellm_params": {
            "model": "tripo/task", "custom_llm_provider": "tripo", "api_key": "test-key",
            "api_base": "https://openapi.tripo3d.ai/v3", "use_in_pass_through": True,
        },
    }])
    forwarded: Final[list[object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(200, json={"code": 0, "data": {}}, request=request)

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    def tripo_request() -> Request:
        return Request({
            "type": "http", "method": "POST", "path": "/tripo/v3/generation/text-to-model",
            "headers": [(b"content-type", b"application/json")], "query_string": b"",
            "scheme": "http", "server": ("test", 80),
        }, receive=receive)

    key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-tripo-limited"), models=["tripo-limited"],
        metadata={"model_rpm_limit": {"tripo-limited": 1}},
    )
    credentials_router: Final = PassthroughEndpointRouter(llm_router_getter=lambda: router)
    handler: Final = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_key: Final = next(key for key, value in litellm.in_memory_llm_clients_cache.cache_dict.items() if value is handler)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        monkeypatch.setitem(litellm.in_memory_llm_clients_cache.cache_dict, cache_key, SimpleNamespace(client=client))
        first: Final = await endpoints.tripo_proxy_route(
            endpoint="v3/generation/text-to-model", request=tripo_request(),
            user_api_key_dict=key, credentials_router=credentials_router,
        )
        with pytest.raises(ProxyRateLimitError):
            await endpoints.tripo_proxy_route(
                endpoint="v3/generation/text-to-model", request=tripo_request(),
                user_api_key_dict=key, credentials_router=credentials_router,
            )

    assert first.status_code == 200
    assert forwarded == [json.loads(body)]


@pytest.mark.parametrize("prefix", ["/tripo", "/cn.tripo"])
def test_a_pass_through_configured_at_a_tripo_prefix_keeps_serving_it_when_built_in_routes_come_first(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    import respx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import litellm
    from litellm.proxy._lazy_features import LAZY_FEATURES, attach_lazy_features, reserve_lazy_slot
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        _registered_pass_through_routes,
    )

    monkeypatch.setenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", "true")
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    features: Final = tuple(feature for feature in LAZY_FEATURES if feature.name == "llm_passthrough")
    app: Final = FastAPI()
    reserve_lazy_slot(app, "llm_passthrough", features=features)
    attach_lazy_features(app, features)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path=prefix,
            target="https://operator.example/3d",
            custom_headers={"x-operator": "on"},
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="operator-tripo",
        )
        with respx.mock(assert_all_called=True) as upstream, TestClient(app) as client:
            operator: Final = upstream.get("https://operator.example/3d/v3/tasks/abc").respond(
                200, json={"operator": True}
            )
            response: Final = client.get(f"{prefix}/v3/tasks/abc")
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)

    assert (response.status_code, response.json()) == (200, {"operator": True})
    assert operator.calls.last.request.headers["x-operator"] == "on"
