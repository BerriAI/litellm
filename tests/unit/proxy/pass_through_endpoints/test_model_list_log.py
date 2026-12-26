import asyncio
import json
import logging
import secrets
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Final

import httpx
import pytest
import respx
from fastapi import FastAPI

from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.auth.user_api_key_auth import is_model_allowed_for_key, user_api_key_auth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import router
from litellm.proxy.pass_through_endpoints.model_list_log import log_models_outside_list
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    InitPassThroughEndpointHelpers,
    _register_pass_through_endpoint,
)
from litellm.types.proxy.auth.user_api_key_auth import jwt_session_key

_BATCHES: Final = "/anthropic/v1/messages/batches"
_UPSTREAM: Final = "https://anthropic.example.com"


def _batch(*models: str) -> dict[str, object]:
    return {
        "requests": [{"custom_id": "c", "params": {"model": model, "messages": "private text"}} for model in models]
    }


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING and "names a model" in record.getMessage()
    ]


def _marked(caller: UserAPIKeyAuth, *markers: str) -> UserAPIKeyAuth:
    return caller.model_copy(update={marker: True for marker in markers})


async def _finish_background_tasks() -> None:
    for _ in range(100):
        await asyncio.sleep(0)


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, httpx_transport: None) -> Callable[[UserAPIKeyAuth], httpx.AsyncClient]:
    monkeypatch.setenv("ANTHROPIC_API_BASE", _UPSTREAM)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<API_KEY>")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "llm_router", None)

    def client(caller: UserAPIKeyAuth) -> httpx.AsyncClient:
        app: Final = FastAPI()
        app.include_router(router)
        app.dependency_overrides[user_api_key_auth] = lambda: caller
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")

    return client


@pytest.mark.parametrize(
    ("models", "logged"),
    [
        (["claude-a"], '["claude-b\\nx"]'),
        (["claude-a", "claude-b\nx"], None),
        ([], None),
    ],
    ids=["limited", "every-model-listed", "unlimited"],
)
async def test_a_batch_is_forwarded_whole_and_logs_only_models_outside_the_callers_list(
    proxy: Callable[[UserAPIKeyAuth], httpx.AsyncClient],
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    models: list[str],
    logged: str | None,
) -> None:
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/v1/messages/batches").respond(json={"id": "batch-1"})
    body: Final = _batch("claude-a", "claude-b\nx", "claude-b\nx")
    raw_key: Final = "sk-" + "x" * 20
    caller: Final = _marked(UserAPIKeyAuth(api_key=raw_key, key_alias="my-key", models=models), "via_virtual_key")

    async with proxy(caller) as client:
        response: Final = await client.post(_BATCHES, json=body)
    await _finish_background_tasks()

    assert (response.status_code, response.json()) == (200, {"id": "batch-1"})
    assert json.loads(upstream.calls.last.request.content) == body
    if logged is None:
        assert _warnings(caplog) == []
    else:
        (warning,) = _warnings(caplog)
        assert f"models={logged} " in warning
        assert '"my-key"' in warning
        assert f'key_hash="{hash_token(raw_key)}" ' in warning
        assert raw_key not in warning
        assert "private text" not in warning
        assert "\n" not in warning


async def test_an_operators_own_endpoint_on_a_provider_path_logs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path: Final = "/anthropic/own/messages/batches"
    endpoint: Final = {"id": "own-batches", "path": path, "target": f"{_UPSTREAM}/own", "auth": True}
    monkeypatch.setattr(proxy_server, "general_settings", {"pass_through_endpoints": [endpoint]})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    app: Final = FastAPI()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(models=["claude-a"])
    await _register_pass_through_endpoint(endpoint=endpoint, app=app, premium_user=False, visited_endpoints=set())
    upstream: Final = respx_mock.post(f"{_UPSTREAM}/own").respond(json={"id": "batch-1"})

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            response: Final = await client.post(path, json=_batch("claude-b"))
        await _finish_background_tasks()
    finally:
        InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id="own-batches")

    assert (response.status_code, upstream.called) == (200, True)
    assert _warnings(caplog) == []


async def test_a_failing_check_neither_raises_nor_warns(caplog: pytest.LogCaptureFixture) -> None:
    async def fails(_model: str) -> bool:
        raise RuntimeError("database down")

    log_models_outside_list(_BATCHES, _batch("a"), UserAPIKeyAuth(), fails)
    await _finish_background_tasks()

    assert _warnings(caplog) == []


@pytest.mark.parametrize("body", [None, [], "text", {}, {"requests": 1}])
async def test_a_body_that_names_no_model_is_not_checked(body: object) -> None:
    checked: Final = asyncio.Event()

    def check(_model: str) -> Awaitable[bool]:
        checked.set()
        return asyncio.sleep(0, result=False)

    log_models_outside_list(_BATCHES, body, UserAPIKeyAuth(), check)
    await _finish_background_tasks()

    assert not checked.is_set()


async def _denies(_model: str) -> bool:
    return False


async def _logged_key(caller: UserAPIKeyAuth, caplog: pytest.LogCaptureFixture) -> str:
    log_models_outside_list(_BATCHES, _batch("a"), caller, _denies)
    await _finish_background_tasks()
    (warning,) = _warnings(caplog)
    assert "\n" not in warning
    return warning.partition("key_hash=")[2].partition(" team_id=")[0]


@pytest.mark.parametrize(
    "markers",
    [("authenticated_by_custom_auth",), ("authenticated_by_custom_auth", "via_virtual_key"), ()],
    ids=["custom-auth", "custom-auth-returning-a-looked-up-key", "unknown-source"],
)
@pytest.mark.parametrize("shape", ["plain", "64-hex", "newline"])
async def test_a_credential_that_may_not_be_hashed_is_logged_as_its_hash(
    caplog: pytest.LogCaptureFixture, markers: tuple[str, ...], shape: str
) -> None:
    generated: Final = secrets.token_hex(32)
    credential: Final = {"plain": f"tenant {generated}", "64-hex": generated, "newline": f"a\n{generated}"}[shape]
    caller: Final = _marked(UserAPIKeyAuth(api_key=credential), *markers)

    assert await _logged_key(caller, caplog) == f'"{hash_token(credential)}"'
    assert generated not in caplog.text


@pytest.mark.parametrize("marker", ["via_virtual_key", "via_oauth2_introspection"])
async def test_a_key_the_proxy_already_hashed_is_logged_as_the_spend_logs_name_it(
    caplog: pytest.LogCaptureFixture, marker: str
) -> None:
    hashed: Final = hash_token(secrets.token_hex(32))
    assert await _logged_key(_marked(UserAPIKeyAuth(api_key=hashed), marker), caplog) == f'"{hashed}"'


async def test_a_jwt_caller_is_logged_on_one_line_by_its_session_key(caplog: pytest.LogCaptureFixture) -> None:
    caller: Final = UserAPIKeyAuth(user_id="user\nx", jwt_claims={"sub": "user"})
    assert await _logged_key(caller, caplog) == json.dumps(jwt_session_key("user\nx"))


async def test_a_caller_with_no_key_is_still_logged(caplog: pytest.LogCaptureFixture) -> None:
    assert await _logged_key(UserAPIKeyAuth(), caplog) == "null"


@pytest.mark.parametrize(
    ("route", "body", "listed"),
    [
        ("/watsonx/ml/v1/text/chat", {"model_id": "example/chat"}, "watsonx/example/chat"),
        ("/eu.assemblyai/v2/transcript", {"speech_models": ["example-speech"]}, "assemblyai/example-speech"),
        ("/openrouter/v1/messages", {"models": ["example/chat"]}, "openrouter/example/chat"),
        ("/openrouter/v1/messages", {"models": ["example/chat"]}, "example/chat"),
        ("/openrouter/v1/messages", {"models": ["example/chat"]}, "openrouter/*"),
    ],
)
async def test_a_model_listed_with_or_without_its_provider_is_not_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, route: str, body: object, listed: str
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    listing: Final = UserAPIKeyAuth(models=[listed])
    log_models_outside_list(
        route, body, listing, partial(is_model_allowed_for_key, user_api_key_dict=listing, llm_router=None)
    )
    await _finish_background_tasks()
    assert _warnings(caplog) == []

    other: Final = UserAPIKeyAuth(models=["other-provider/example/chat"])
    log_models_outside_list(
        route, body, other, partial(is_model_allowed_for_key, user_api_key_dict=other, llm_router=None)
    )
    await _finish_background_tasks()
    assert len(_warnings(caplog)) == 1
