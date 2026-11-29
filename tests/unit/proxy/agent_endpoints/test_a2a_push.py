import socket
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import datetime, timezone
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.a2a_push import (
    PushContext,
    push_router,
    restore_client_push_configs,
    seal_push_config,
)
from litellm.proxy.utils import hash_token
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs
from tests.unit.proxy.rust_auth_stores import install_rust_auth_stores

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_MASTER_KEY: Final = "sk-push-master"
_CLIENT_HOOK: Final = "https://1.1.1.1/hook"
_AGENT_URL: Final = "http://backend-agent:10001"
_PUSH_URL: Final = "http://proxy.test/a2a/agent-1/push"
_CLIENT_CONFIG: Final = {
    "id": "cfg-1",
    "url": _CLIENT_HOOK,
    "token": "client-token",
    "authentication": {"schemes": ["Bearer"], "credentials": "client-secret"},
}


@pytest.fixture(autouse=True)
def proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt")
    monkeypatch.setenv("PROXY_BASE_URL", "http://proxy.test")


async def _sealed_token(
    key_hash: str,
    agent_id: str = "agent-1",
    config: Mapping[str, object] = _CLIENT_CONFIG,
    *,
    served_version: Literal["0.3", "1.0"] = "0.3",
    guardrails: tuple[str, ...] | None = None,
) -> str:
    from a2a.compat.v0_3.types import PushNotificationConfig

    context: Final = PushContext(
        agent_id=agent_id, model="a2a_agent/Agent One", served_version=served_version, guardrails=guardrails
    )
    sealed: Final = await seal_push_config(
        PushNotificationConfig.model_validate(config), context=context, key_hash=key_hash, push_url=_PUSH_URL
    )
    assert sealed.token is not None
    return sealed.token


def _prisma_without_registered_agents() -> MagicMock:
    prisma: Final = MagicMock()
    prisma.configure_mock(**{"writer_db.litellm_agentstable.find_unique": AsyncMock(return_value=None)})
    return prisma


async def _notify(
    token: str | None,
    body: bytes = b'{"id":"task-1","kind":"task"}',
    *,
    cache: object | None = None,
    general_settings: Mapping[str, object] | None = None,
) -> httpx.Response:
    app: Final = FastAPI()
    app.include_router(push_router)
    headers: Final = {"X-A2A-Notification-Token": token} if token is not None else {}
    with ExitStack() as stack:
        stack.enter_context(patch("litellm.proxy.proxy_server.master_key", _MASTER_KEY))
        if cache is not None:
            stack.enter_context(patch("litellm.proxy.proxy_server.prisma_client", _prisma_without_registered_agents()))
            stack.enter_context(patch("litellm.proxy.proxy_server.user_api_key_cache", cache))
        if general_settings is not None:
            stack.enter_context(patch("litellm.proxy.proxy_server.general_settings", dict(general_settings)))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            return await client.post("/a2a/agent-1/push", content=body, headers=headers)


@pytest.mark.asyncio
async def test_notification_reaches_the_client_webhook_with_the_client_credentials(respx_mock: respx.MockRouter):
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    body: Final = b'{"id":"task-1","kind":"task","status":{"state":"completed"}}'

    response: Final = await _notify(await _sealed_token(hash_token(_MASTER_KEY)), body)

    assert response.status_code == 200
    delivered: Final = hook.calls.last.request
    assert _JSON_OBJECT.validate_json(delivered.content) == _JSON_OBJECT.validate_json(body)
    assert delivered.headers["X-A2A-Notification-Token"] == "client-token"
    assert delivered.headers["Authorization"] == "Bearer client-secret"


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(None, id="missing"),
        pytest.param("litellm-a2a-push.forged", id="forged"),
        pytest.param("client-token", id="client-token-replayed"),
    ],
)
@pytest.mark.asyncio
async def test_notification_without_a_proxy_sealed_token_is_refused(token: str | None, respx_mock: respx.MockRouter):
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))

    response: Final = await _notify(token)

    assert response.status_code == 401
    assert not hook.called


@pytest.mark.asyncio
async def test_token_sealed_for_another_agent_is_refused(respx_mock: respx.MockRouter):
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))

    response: Final = await _notify(await _sealed_token(hash_token(_MASTER_KEY), agent_id="agent-2"))

    assert response.status_code == 401
    assert not hook.called


@pytest.mark.parametrize(
    ("key_fields", "team_blocked", "relayed"),
    [
        pytest.param({}, None, 200, id="live-key"),
        pytest.param({"blocked": True}, None, 401, id="blocked-key"),
        pytest.param({"expires": datetime(2020, 1, 1, tzinfo=timezone.utc)}, None, 401, id="expired-key"),
        pytest.param({"team_id": "team-1"}, False, 200, id="live-team"),
        pytest.param({"team_id": "team-1"}, True, 403, id="team-blocked-after-the-key-was-cached"),
        pytest.param({"project_id": "project-1"}, False, 200, id="live-project"),
        pytest.param({"project_id": "project-1"}, True, 403, id="project-blocked-after-the-key-was-cached"),
        pytest.param(
            {"object_permission": LiteLLM_ObjectPermissionTable(object_permission_id="p", agents=["agent-1"])},
            None,
            200,
            id="agent-granted",
        ),
        pytest.param(
            {"object_permission": LiteLLM_ObjectPermissionTable(object_permission_id="p", agents=["other-agent"])},
            None,
            403,
            id="agent-not-granted",
        ),
    ],
)
@pytest.mark.asyncio
async def test_registering_key_must_still_be_live_and_allowed_the_agent(
    key_fields: Mapping[str, object], team_blocked: bool | None, relayed: int, respx_mock: respx.MockRouter
):
    from litellm.proxy.proxy_server import UserApiKeyCache

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    key_hash: Final = hash_token("sk-client-key")
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.virtual_key(key_hash), value=UserAPIKeyAuth.model_validate({"token": key_hash, **key_fields})
    )
    if team_blocked is not None:
        await cache.async_set_cache(
            key=AuthObject.team("team-1"), value=LiteLLM_TeamTableCachedObj(team_id="team-1", blocked=team_blocked)
        )
        await cache.async_set_cache(
            key=AuthObject.project("project-1"),
            value=LiteLLM_ProjectTableCachedObj(project_id="project-1", blocked=team_blocked),
        )

    response: Final = await _notify(await _sealed_token(key_hash), cache=cache)

    assert response.status_code == relayed, response.text
    assert hook.called is (relayed == 200)


@pytest.mark.parametrize(("owner_role", "relayed"), [("proxy_admin", 200), ("internal_user", 403)])
@pytest.mark.asyncio
async def test_default_deny_lets_a_key_through_only_when_its_owner_is_an_admin(
    owner_role: str, relayed: int, respx_mock: respx.MockRouter
):
    from litellm.proxy.proxy_server import UserApiKeyCache

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    key_hash: Final = hash_token("sk-owned-key")
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.virtual_key(key_hash), value=UserAPIKeyAuth(token=key_hash, user_id="owner-1")
    )
    await cache.async_set_cache(
        key=AuthObject.user("owner-1"), value=LiteLLM_UserTable(user_id="owner-1", user_role=owner_role)
    )

    response: Final = await _notify(
        await _sealed_token(key_hash), cache=cache, general_settings={"agent_access_default_deny": True}
    )

    assert response.status_code == relayed, response.text
    assert hook.called is (relayed == 200)


@pytest.mark.parametrize(
    ("statuses", "relayed", "attempts"),
    [
        pytest.param((503, 502, 200), 200, 3, id="recovers-on-third-attempt"),
        pytest.param((500, 500, 500), 502, 3, id="gives-up-after-three"),
        pytest.param((404,), 502, 1, id="client-error-not-retried"),
    ],
)
@pytest.mark.asyncio
async def test_delivery_retries_only_server_errors(
    statuses: tuple[int, ...], relayed: int, attempts: int, respx_mock: respx.MockRouter
):
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(side_effect=[httpx.Response(status) for status in statuses])

    response: Final = await _notify(await _sealed_token(hash_token(_MASTER_KEY)))

    assert response.status_code == relayed
    assert hook.call_count == attempts


@pytest.mark.asyncio
async def test_webhook_that_now_resolves_to_a_private_address_is_not_called(respx_mock: respx.MockRouter):
    hook: Final = respx_mock.post("https://hooks.example.com/a2a").mock(return_value=httpx.Response(200))
    public: Final = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("1.1.1.1", 443))]
    private: Final = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.0.0.5", 443))]
    config: Final = {**_CLIENT_CONFIG, "url": "https://hooks.example.com/a2a"}

    with patch("litellm.litellm_core_utils.url_utils.socket.getaddrinfo", return_value=public):
        token: Final = await _sealed_token(hash_token(_MASTER_KEY), config=config)
    with patch("litellm.litellm_core_utils.url_utils.socket.getaddrinfo", return_value=private):
        response: Final = await _notify(token)

    assert response.status_code == 502
    assert not hook.called


@pytest.mark.parametrize(
    ("url", "detail"),
    [
        ("http://1.1.1.1/hook", "HTTPS"),
        ("https://192.168.1.100/hook", "blocked address"),
    ],
)
@pytest.mark.asyncio
async def test_sealing_refuses_a_webhook_that_is_not_public_https(url: str, detail: str):
    with pytest.raises(HTTPException) as refused:
        _ = await _sealed_token("key-hash", config={**_CLIENT_CONFIG, "url": url})

    assert refused.value.status_code == 400
    assert detail in str(refused.value.detail)


@pytest.mark.asyncio
async def test_sealing_needs_a_virtual_key():
    from a2a.compat.v0_3.types import PushNotificationConfig

    with pytest.raises(HTTPException) as refused:
        _ = await seal_push_config(
            PushNotificationConfig.model_validate(_CLIENT_CONFIG),
            context=PushContext(agent_id="agent-1", model="a2a_agent/Agent One", served_version="0.3"),
            key_hash=None,
            push_url=_PUSH_URL,
        )

    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_listing_shows_the_owner_its_webhook_and_hides_other_keys_tokens():
    mine: Final = await _sealed_token("my-key")
    theirs: Final = await _sealed_token("their-key")
    listed: Final = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": [
            {"taskId": "task-1", "pushNotificationConfig": {"id": "cfg-1", "url": _PUSH_URL, "token": mine}},
            {"taskId": "task-1", "pushNotificationConfig": {"id": "cfg-2", "url": _PUSH_URL, "token": theirs}},
        ],
    }

    restored: Final = restore_client_push_configs(listed, "my-key")

    assert restored["result"] == [
        {"taskId": "task-1", "pushNotificationConfig": {"id": "cfg-1", "url": _CLIENT_HOOK, "token": "client-token"}},
        {"taskId": "task-1", "pushNotificationConfig": {"id": "cfg-2", "url": _PUSH_URL}},
    ]


def _agent() -> MagicMock:
    agent: Final = MagicMock()
    agent.agent_id = "agent-1"
    agent.agent_name = "agent-1"
    agent.agent_card_params = {"url": _AGENT_URL, "name": "Agent One", "protocolVersion": "0.3"}
    agent.litellm_params = {}
    agent.static_headers = None
    agent.extra_headers = None
    agent.identity_managed = False
    return agent


async def _add_proxy_data(data: dict[str, object], **kwargs: object) -> dict[str, object]:
    return {**data, "proxy_server_request": {"url": "http://proxy.test", "method": "POST", "headers": {}, "body": {}}}


def _field(document: object, *path: str) -> object:
    if not path:
        return document
    mapping: Final = as_str_mapping(document)
    assert mapping is not None, document
    return _field(mapping[path[0]], *path[1:])


async def _invoke(method: str, params: Mapping[str, object]) -> object:
    from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

    request: Final = MagicMock()
    request.headers = {}
    request.base_url = "http://10.0.0.5:8080/"
    request.json = AsyncMock(return_value={"jsonrpc": "2.0", "id": "req-1", "method": method, "params": params})
    with ExitStack() as stack:
        stack.enter_context(patch("litellm.proxy.agent_endpoints.a2a_endpoints._get_agent", return_value=_agent()))
        stack.enter_context(
            patch(
                "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
                new=AsyncMock(return_value=True),
            )
        )
        stack.enter_context(
            patch(
                "litellm.proxy.common_request_processing.add_litellm_data_to_request",
                new=AsyncMock(side_effect=_add_proxy_data),
            )
        )
        stack.enter_context(patch("litellm.proxy.proxy_server.general_settings", dict[str, object]()))
        stack.enter_context(patch("litellm.proxy.proxy_server.proxy_config", MagicMock()))
        return await invoke_agent_a2a(
            agent_id="agent-1",
            request=request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token(_MASTER_KEY), user_id="u1"),
        )


def _assert_agent_got_the_proxy_route(forwarded: object) -> None:
    config: Final = as_str_mapping(forwarded)
    assert config is not None, forwarded
    assert {key: value for key, value in config.items() if key != "token"} == {"id": "cfg-1", "url": _PUSH_URL}
    token: Final = config["token"]
    assert isinstance(token, str)
    assert not any(secret in token for secret in ("1.1.1.1", "client-token", "client-secret"))


@pytest.mark.asyncio
async def test_set_gives_the_agent_the_proxy_route_and_shows_the_client_its_own_webhook(
    respx_mock: respx.MockRouter,
):
    def echo_config(request: httpx.Request) -> httpx.Response:
        sent: Final = _JSON_OBJECT.validate_json(request.content)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": sent["id"], "result": sent["params"]})

    upstream: Final = respx_mock.post(_AGENT_URL).mock(side_effect=echo_config)

    response: Final = await _invoke(
        "tasks/pushNotificationConfig/set", {"taskId": "task-1", "pushNotificationConfig": _CLIENT_CONFIG}
    )

    _assert_agent_got_the_proxy_route(
        _field(_JSON_OBJECT.validate_json(upstream.calls.last.request.content), "params", "pushNotificationConfig")
    )
    assert isinstance(response, JSONResponse)
    assert _field(_JSON_OBJECT.validate_json(bytes(response.body)), "result", "pushNotificationConfig") == {
        "id": "cfg-1",
        "url": _CLIENT_HOOK,
        "token": "client-token",
    }


@pytest.mark.asyncio
async def test_inline_push_config_on_message_send_reaches_the_agent_as_the_proxy_route(
    respx_mock: respx.MockRouter,
):
    card: Final = {
        "name": "Agent One",
        "description": "d",
        "url": _AGENT_URL,
        "version": "1",
        "protocolVersion": "0.3.0",
        "capabilities": {"pushNotifications": True},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }
    task: Final = {"id": "task-1", "contextId": "ctx-1", "kind": "task", "status": {"state": "submitted"}}
    _ = respx_mock.get(url__startswith=f"{_AGENT_URL}/.well-known/").mock(return_value=httpx.Response(200, json=card))
    upstream: Final = respx_mock.post(_AGENT_URL).mock(
        return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": "req-1", "result": task})
    )

    _ = await _invoke(
        "message/send",
        {
            "message": {
                "messageId": "m-1",
                "role": "user",
                "kind": "message",
                "parts": [{"kind": "text", "text": "hi"}],
            },
            "configuration": {"pushNotificationConfig": _CLIENT_CONFIG},
        },
    )

    _assert_agent_got_the_proxy_route(
        _field(
            _JSON_OBJECT.validate_json(upstream.calls.last.request.content),
            "params",
            "configuration",
            "pushNotificationConfig",
        )
    )


@pytest.mark.asyncio
async def test_list_through_the_proxy_shows_the_caller_its_own_webhook(respx_mock: respx.MockRouter):
    stored: Final = {"id": "cfg-1", "url": _PUSH_URL, "token": await _sealed_token(hash_token(_MASTER_KEY))}
    _ = respx_mock.post(_AGENT_URL).mock(
        return_value=httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": "req-1", "result": [{"taskId": "task-1", "pushNotificationConfig": stored}]},
        )
    )

    response: Final = await _invoke("tasks/pushNotificationConfig/list", {"id": "task-1"})

    assert isinstance(response, JSONResponse)
    assert response.status_code == 200, response.body
    assert _field(_JSON_OBJECT.validate_json(bytes(response.body)), "result") == [
        {"taskId": "task-1", "pushNotificationConfig": {"id": "cfg-1", "url": _CLIENT_HOOK, "token": "client-token"}}
    ]


@pytest.mark.asyncio
async def test_set_is_refused_without_a_configured_proxy_base_url(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.delenv("PROXY_BASE_URL")
    upstream: Final = respx_mock.post(_AGENT_URL).mock(return_value=httpx.Response(200, json={}))

    with pytest.raises(HTTPException) as refused:
        _ = await _invoke(
            "tasks/pushNotificationConfig/set", {"taskId": "task-1", "pushNotificationConfig": _CLIENT_CONFIG}
        )

    assert refused.value.status_code == 400
    assert "PROXY_BASE_URL" in str(refused.value.detail)
    assert not upstream.called


@pytest.mark.asyncio
async def test_oversized_notification_is_refused_before_the_relay_reads_it(respx_mock: respx.MockRouter):
    from litellm.proxy.middleware.request_size_limit_middleware import RequestSizeLimitMiddleware
    from litellm.proxy.proxy_server import (
        _ROUTE_MAX_REQUEST_SIZE_MB,  # pyright: ignore[reportPrivateUsage]  # the proxy's own route limits are the behavior under test
    )

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    app: Final = FastAPI()
    app.include_router(push_router)
    limited: Final = RequestSizeLimitMiddleware(
        app,
        get_max_request_size_mb=lambda: None,
        is_request_size_limit_enabled=lambda: False,
        route_max_request_size_mb=_ROUTE_MAX_REQUEST_SIZE_MB,
    )
    token: Final = await _sealed_token(hash_token(_MASTER_KEY))

    with patch("litellm.proxy.proxy_server.master_key", _MASTER_KEY):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=limited), base_url="http://proxy.test"
        ) as client:
            response: Final = await client.post(
                "/a2a/agent-1/push", content=b"x" * (11 * 1024 * 1024), headers={"X-A2A-Notification-Token": token}
            )

    assert response.status_code == 413
    assert not hook.called


class _MaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {"texts": [text.replace("123-45-6789", "[SSN]") for text in inputs.get("texts", [])]}


class _BlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise HTTPException(status_code=400, detail="blocked by guardrail")


_SSN_TASK: Final = {
    "id": "task-1",
    "contextId": "ctx-1",
    "kind": "task",
    "status": {
        "state": "completed",
        "message": {
            "messageId": "m-1",
            "role": "agent",
            "kind": "message",
            "parts": [{"kind": "text", "text": "SSN 123-45-6789"}],
        },
    },
}


@pytest.mark.parametrize(
    ("sealed_guardrails", "default_on", "delivered_text"),
    [
        pytest.param(("mask-ssn",), False, "SSN [SSN]", id="guardrail-of-the-registering-call"),
        pytest.param(None, True, "SSN [SSN]", id="global-guardrail"),
        pytest.param(None, False, "SSN 123-45-6789", id="guardrail-the-call-did-not-ask-for"),
    ],
)
@pytest.mark.asyncio
async def test_output_guardrails_of_the_registering_call_apply_to_the_notification(
    sealed_guardrails: tuple[str, ...] | None, default_on: bool, delivered_text: str, respx_mock: respx.MockRouter
):
    import json

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    guardrail: Final = _MaskingGuardrail(
        guardrail_name="mask-ssn", event_hook=GuardrailEventHooks.post_call, default_on=default_on
    )

    with patch.object(litellm, "callbacks", [guardrail]):
        response: Final = await _notify(
            await _sealed_token(hash_token(_MASTER_KEY), guardrails=sealed_guardrails), json.dumps(_SSN_TASK).encode()
        )

    assert response.status_code == 200, response.text
    delivered: Final = _JSON_OBJECT.validate_json(hook.calls.last.request.content)
    assert _field(delivered, "status", "message", "parts") == [{"kind": "text", "text": delivered_text}]


@pytest.mark.asyncio
async def test_blocking_guardrail_stops_the_notification(respx_mock: respx.MockRouter):
    import json

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    guardrail: Final = _BlockingGuardrail(
        guardrail_name="block-all", event_hook=GuardrailEventHooks.post_call, default_on=True
    )

    with patch.object(litellm, "callbacks", [guardrail]):
        response: Final = await _notify(await _sealed_token(hash_token(_MASTER_KEY)), json.dumps(_SSN_TASK).encode())

    assert response.status_code == 400, response.text
    assert not hook.called


@pytest.mark.asyncio
async def test_a_1_0_client_gets_the_guarded_notification_in_1_0(respx_mock: respx.MockRouter):
    import json

    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    guardrail: Final = _MaskingGuardrail(
        guardrail_name="mask-ssn", event_hook=GuardrailEventHooks.post_call, default_on=True
    )

    with patch.object(litellm, "callbacks", [guardrail]):
        response: Final = await _notify(
            await _sealed_token(hash_token(_MASTER_KEY), served_version="1.0"), json.dumps(_SSN_TASK).encode()
        )

    assert response.status_code == 200, response.text
    delivered: Final = _JSON_OBJECT.validate_json(hook.calls.last.request.content)
    assert _field(delivered, "task", "status", "message", "parts") == [{"text": "SSN [SSN]"}]


@pytest.mark.asyncio
async def test_a_notification_that_is_not_a_json_object_is_refused(respx_mock: respx.MockRouter):
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))

    response: Final = await _notify(await _sealed_token(hash_token(_MASTER_KEY)), b"[1, 2]")

    assert response.status_code == 400
    assert not hook.called


@pytest.mark.asyncio
async def test_guardrails_requested_on_set_apply_to_later_notifications(respx_mock: respx.MockRouter):
    import json

    upstream: Final = respx_mock.post(_AGENT_URL).mock(
        return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": "req-1", "result": {}})
    )
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    guardrail: Final = _MaskingGuardrail(
        guardrail_name="mask-ssn", event_hook=GuardrailEventHooks.post_call, default_on=False
    )
    _ = await _invoke(
        "tasks/pushNotificationConfig/set",
        {"taskId": "task-1", "pushNotificationConfig": _CLIENT_CONFIG, "guardrails": ["mask-ssn"]},
    )
    token: Final = _field(
        _JSON_OBJECT.validate_json(upstream.calls.last.request.content), "params", "pushNotificationConfig", "token"
    )
    assert isinstance(token, str)

    with patch.object(litellm, "callbacks", [guardrail]):
        response: Final = await _notify(token, json.dumps(_SSN_TASK).encode())

    assert response.status_code == 200, response.text
    delivered: Final = _JSON_OBJECT.validate_json(hook.calls.last.request.content)
    assert _field(delivered, "status", "message", "parts") == [{"kind": "text", "text": "SSN [SSN]"}]


@pytest.mark.asyncio
async def test_a_key_whose_owner_has_no_user_row_still_delivers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    from litellm.proxy.proxy_server import UserApiKeyCache

    _ = install_rust_auth_stores(monkeypatch)
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))
    key_hash: Final = hash_token("sk-external-owner")
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.virtual_key(key_hash), value=UserAPIKeyAuth(token=key_hash, user_id="external-user")
    )

    response: Final = await _notify(await _sealed_token(key_hash), cache=cache)

    assert response.status_code == 200, response.text
    assert hook.called


@pytest.mark.asyncio
async def test_notification_is_refused_once_the_registering_key_is_deleted(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    from litellm.proxy.proxy_server import UserApiKeyCache

    _ = install_rust_auth_stores(monkeypatch)
    hook: Final = respx_mock.post(_CLIENT_HOOK).mock(return_value=httpx.Response(200))

    response: Final = await _notify(await _sealed_token(hash_token("sk-deleted-key")), cache=UserApiKeyCache())

    assert response.status_code == 401, response.text
    assert not hook.called
