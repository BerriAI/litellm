import asyncio
import base64
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params
from litellm.llms.chatgpt.login_owner import warn_about_shared_chatgpt_logins

_UPSTREAM: Final = "https://chatgpt.com/backend-api/codex/responses"
_CHAT_INPUT: Final = MappingProxyType({"messages": [{"role": "user", "content": "Hello"}]})
_RESPONSES_INPUT: Final = MappingProxyType({"input": "Hello"})
_MESSAGES_INPUT: Final = MappingProxyType({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})


def _client_token(account: str) -> str:
    claims: Final = json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account}}).encode()
    return f"header.{base64.urlsafe_b64encode(claims).rstrip(b'=').decode()}.signature"


def _login_file(path: Path, account: str) -> str:
    path.write_text(json.dumps({"access_token": f"token-{account}", "account_id": account, "expires_at": 4102444800}))
    return str(path)


@pytest.fixture
def stored_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr("time.time", lambda: 1700000000)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_AUTH_FILE", "default.json")
    _login_file(tmp_path / "default.json", "acct-default")
    return _login_file(tmp_path / "alice.json", "acct-alice")


def _router(stored_login: str, *, deployments: int = 1, **params: object) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "sub",
                "litellm_params": {
                    "model": "chatgpt/gpt-6.1-sol",
                    "chatgpt_auth_file": stored_login,
                    "chatgpt_owner_user_id": "alice",
                    **params,
                },
            }
            for _ in range(deployments)
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )


def _caller(user_id: str | None) -> Mapping[str, object]:
    return MappingProxyType({"secret_fields": {"raw_headers": {}, "authenticated_user_id": user_id}})


def _own_login(account: str) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "provider_specific_header": {
                "custom_llm_provider": "chatgpt",
                "extra_headers": {"Authorization": f"Bearer {_client_token(account)}"},
            }
        }
    )


def _answer(request: httpx.Request) -> httpx.Response:
    assert "chatgpt_owner_user_id" not in request.content.decode()
    message: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    response: Final = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-6.1-sol",
        "output": [message],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return httpx.Response(
        200,
        text=f"data: {json.dumps({'type': 'response.completed', 'response': response})}\n\n",
        headers={"content-type": "text/event-stream"},
    )


async def _call(router: litellm.Router, endpoint: str, **extra: object) -> None:
    match endpoint:
        case "chat":
            await router.acompletion(model="sub", **_CHAT_INPUT, **extra)
        case "responses":
            await router.aresponses(model="sub", **_RESPONSES_INPUT, **extra)
        case "messages":
            await router.aanthropic_messages(model="sub", **_MESSAGES_INPUT, **extra)
        case _:
            await asyncio.to_thread(router.completion, model="sub", **_CHAT_INPUT, **extra)


@pytest.mark.parametrize("endpoint", ["chat", "responses", "messages", "sync_chat"])
@pytest.mark.asyncio
async def test_the_owner_is_served_by_the_stored_login(stored_login: str, endpoint: str) -> None:
    with respx.mock as upstream:
        upstream.post(_UPSTREAM).mock(side_effect=_answer)
        await _call(_router(stored_login), endpoint, **_caller("alice"))
        assert [call.request.headers["ChatGPT-Account-Id"] for call in upstream.calls] == ["acct-alice"]


@pytest.mark.parametrize("endpoint", ["chat", "responses", "messages", "sync_chat"])
@pytest.mark.parametrize("caller", [_caller("bob"), _caller(None), _caller(""), MappingProxyType({})])
@pytest.mark.asyncio
async def test_anyone_else_is_refused_before_a_request_is_sent(
    stored_login: str, endpoint: str, caller: Mapping[str, object]
) -> None:
    with respx.mock as upstream:
        with pytest.raises(litellm.AuthenticationError, match="belongs to another LiteLLM user"):
            await _call(_router(stored_login), endpoint, **caller)
        assert len(upstream.calls) == 0


@pytest.mark.parametrize("endpoint", ["chat", "responses", "messages", "sync_chat"])
@pytest.mark.asyncio
async def test_another_user_can_still_send_their_own_login(stored_login: str, endpoint: str) -> None:
    with respx.mock as upstream:
        upstream.post(_UPSTREAM).mock(side_effect=_answer)
        await _call(_router(stored_login), endpoint, **_caller("bob"), **_own_login("acct-bob"))
        assert [call.request.headers["ChatGPT-Account-Id"] for call in upstream.calls] == ["acct-bob"]


@pytest.mark.asyncio
async def test_an_unrecognized_login_does_not_open_the_stored_one(stored_login: str) -> None:
    unrecognized: Final = {"custom_llm_provider": "chatgpt", "extra_headers": {"Authorization": "Bearer not-a-login"}}
    with respx.mock as upstream:
        with pytest.raises(litellm.AuthenticationError, match="belongs to another LiteLLM user"):
            await _call(_router(stored_login), "responses", **_caller("bob"), provider_specific_header=unrecognized)
        assert len(upstream.calls) == 0


@pytest.mark.parametrize(
    "login", [{"chatgpt_auth_file": None}, {"chatgpt_auth_file": None, "api_key": _client_token("acct-static")}]
)
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.asyncio
async def test_the_default_login_and_a_configured_token_have_the_same_owner_rule(
    stored_login: str, endpoint: str, login: Mapping[str, object]
) -> None:
    router: Final = _router(stored_login, **login)
    with respx.mock as upstream:
        upstream.post(_UPSTREAM).mock(side_effect=_answer)
        with pytest.raises(litellm.AuthenticationError, match="belongs to another LiteLLM user"):
            await _call(router, endpoint, **_caller("bob"))
        assert len(upstream.calls) == 0
        await _call(router, endpoint, **_caller("alice"))
        assert len(upstream.calls) == 1


@pytest.mark.asyncio
async def test_images_follow_the_same_owner_rule(stored_login: str) -> None:
    with respx.mock as upstream:
        with pytest.raises(litellm.AuthenticationError, match="belongs to another LiteLLM user"):
            await _router(stored_login, model="chatgpt/gpt-image-2").aimage_generation(
                model="sub", prompt="A square", **_caller("bob")
            )
        assert len(upstream.calls) == 0


@pytest.mark.asyncio
async def test_refusing_one_user_does_not_cool_the_model_down_for_its_owner(stored_login: str) -> None:
    router: Final = _router(stored_login, deployments=2)
    with respx.mock as upstream:
        upstream.post(_UPSTREAM).mock(side_effect=_answer)
        for _ in range(4):
            with pytest.raises(litellm.AuthenticationError):
                await _call(router, "responses", **_caller("bob"))
            await asyncio.sleep(0)
        await _call(router, "responses", **_caller("alice"))
        assert len(upstream.calls) == 1


def test_a_client_supplied_base_url_does_not_remove_the_owner() -> None:
    params: Final = get_dynamic_litellm_params(
        {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": "/a.json", "chatgpt_owner_user_id": "alice"},
        {"api_base": "https://example.com"},
    )
    assert params["chatgpt_owner_user_id"] == "alice"


@pytest.mark.parametrize(
    "params,warned",
    [
        ({}, True),
        ({"chatgpt_owner_user_id": "alice"}, False),
        ({"model": "openai/gpt-6.1-sol"}, False),
    ],
)
def test_a_stored_login_without_an_owner_is_warned_about_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, params: Mapping[str, object], warned: bool
) -> None:
    auth_file: Final = str(tmp_path / "auth.json")
    deployment: Final = {"litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": auth_file, **params}}
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        warn_about_shared_chatgpt_logins((deployment, deployment))
        warn_about_shared_chatgpt_logins((deployment,))
    assert sum(auth_file in record.getMessage() for record in caplog.records) == (1 if warned else 0)
