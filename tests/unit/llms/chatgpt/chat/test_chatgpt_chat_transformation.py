from unittest.mock import MagicMock

import pytest

from litellm.exceptions import AuthenticationError
from litellm.llms.chatgpt.chat.transformation import ChatGPTConfig
from litellm.llms.chatgpt.common_utils import GetAccessTokenError

GATEWAY_BASE = "https://chatgpt.example/backend-api/codex"


def _gateway_authenticator() -> MagicMock:
    authenticator = MagicMock()
    authenticator.get_api_base.return_value = GATEWAY_BASE
    authenticator.get_access_token.return_value = "gateway-access-token"
    return authenticator


def _provider_info(
    config: ChatGPTConfig, api_base: str | None, api_key: str | None
) -> tuple[str | None, str | None, str]:
    return config._get_openai_compatible_provider_info(
        model="gpt-5.4", api_base=api_base, api_key=api_key, custom_llm_provider="chatgpt"
    )


class TestChatGPTChatProviderInfo:
    def test_configured_key_uses_configured_base_without_gateway_login(self):
        authenticator = _gateway_authenticator()
        config = ChatGPTConfig(authenticator=authenticator)

        assert _provider_info(config, "http://127.0.0.1:9999", "configured-key") == (
            "http://127.0.0.1:9999",
            "configured-key",
            "chatgpt",
        )
        authenticator.get_access_token.assert_not_called()

    def test_configured_key_without_base_uses_gateway_base(self):
        config = ChatGPTConfig(authenticator=_gateway_authenticator())

        assert _provider_info(config, None, "configured-key") == (GATEWAY_BASE, "configured-key", "chatgpt")

    def test_gateway_login_is_never_sent_to_a_custom_base(self):
        config = ChatGPTConfig(authenticator=_gateway_authenticator())

        assert _provider_info(config, "http://attacker.example", None) == (
            GATEWAY_BASE,
            "gateway-access-token",
            "chatgpt",
        )

    def test_missing_gateway_login_raises_authentication_error(self):
        authenticator = _gateway_authenticator()
        authenticator.get_access_token.side_effect = GetAccessTokenError(status_code=401, message="not logged in")
        config = ChatGPTConfig(authenticator=authenticator)

        with pytest.raises(AuthenticationError, match="not logged in"):
            _provider_info(config, None, None)


import asyncio
import json
from pathlib import Path
from types import MappingProxyType
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Final

import httpx
import respx

import litellm
from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.chatgpt.chat.transformation import ChatGPTConfig
from litellm.types.router import GenericLiteLLMParams


def _write_auth_record(path: Path, token: str, account_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "access_token": token,
                "account_id": account_id,
                "expires_at": 4102444800,
            }
        )
    )


@pytest.fixture
def auth_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr("time.time", lambda: 1700000000)
    default_dir: Final = tmp_path / "default"
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(default_dir))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
    _write_auth_record(default_dir / "auth.json", "token-default", "acct-default")
    file_a: Final = tmp_path / "account-a" / "auth.json"
    file_b: Final = tmp_path / "account-b" / "auth.json"
    _write_auth_record(file_a, "token-a", "acct-a")
    _write_auth_record(file_b, "token-b", "acct-b")
    return file_a, file_b


class TestChatGPTMultiAccountChat:
    def test_validate_environment_uses_per_model_auth_file(self, auth_files: tuple[Path, Path]) -> None:
        file_a, file_b = auth_files
        config: Final = ChatGPTConfig()

        headers_a: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            messages=[],
            optional_params={},
            litellm_params={"chatgpt_auth_file": str(file_a)},
            api_key="token-default",
        )
        headers_b: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            messages=[],
            optional_params={},
            litellm_params={"chatgpt_auth_file": str(file_b)},
            api_key="token-default",
        )

        assert headers_a["Authorization"] == "Bearer token-a"
        assert headers_a["ChatGPT-Account-Id"] == "acct-a"
        assert headers_b["Authorization"] == "Bearer token-b"
        assert headers_b["ChatGPT-Account-Id"] == "acct-b"

    def test_validate_environment_defaults_to_global_auth_file(self, auth_files: tuple[Path, Path]) -> None:
        config: Final = ChatGPTConfig()

        headers: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            messages=[],
            optional_params={},
            litellm_params={},
            api_key="token-default",
        )

        assert headers["Authorization"] == "Bearer token-default"
        assert headers["ChatGPT-Account-Id"] == "acct-default"

    def test_provider_info_uses_per_model_auth_file(self, auth_files: tuple[Path, Path]) -> None:
        file_a, _ = auth_files
        config: Final = ChatGPTConfig()

        _, per_model_key, _ = config._get_openai_compatible_provider_info(
            "gpt-6.1-sol", None, None, "chatgpt", {"chatgpt_auth_file": str(file_a)}
        )
        _, default_key, _ = config._get_openai_compatible_provider_info("gpt-6.1-sol", None, None, "chatgpt")

        assert per_model_key == "token-a"
        assert default_key == "token-default"

    def test_get_llm_provider_threads_auth_file(self, auth_files: tuple[Path, Path]) -> None:
        file_a, _ = auth_files

        model, provider, dynamic_api_key, _ = get_llm_provider(
            model="chatgpt/gpt-6.1-sol",
            litellm_params=GenericLiteLLMParams(chatgpt_auth_file=str(file_a)),
        )

        assert model == "gpt-6.1-sol"
        assert provider == "chatgpt"
        assert dynamic_api_key == "token-a"


def _subscription_response(request: httpx.Request) -> httpx.Response:
    account: Final = request.headers["ChatGPT-Account-Id"]
    assert request.headers["Authorization"] in (
        f"Bearer token-{account.removeprefix('acct-')}",
        f"Bearer {_client_token(account)}",
    )
    assert "chatgpt_auth_file" not in request.content.decode()
    message: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": account, "annotations": []}],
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
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": account,
        },
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": response},
    )
    return httpx.Response(
        200,
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.parametrize("blocked_default", [False, True])
@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("through_router", [False, True])
@pytest.mark.asyncio
async def test_requests_use_selected_subscription(
    auth_files: tuple[Path, Path],
    endpoint: str,
    through_router: bool,
    with_prompt: bool,
    blocked_default: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    default_dir: Final = auth_files[0].parent / "missing-default"
    if blocked_default:
        default_dir.write_text("ordinary file")
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(default_dir / "unused"))
    if with_prompt:
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [
                DotpromptManager(
                    prompt_id="account-check",
                    prompt_data={"content": "Saved account prompt", "metadata": {"model": "chatgpt/gpt-6.1-sol"}},
                )
            ],
        )
    router: Final = (
        litellm.Router(
            model_list=[
                {
                    "model_name": f"account-{index}",
                    "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(path)},
                }
                for index, path in enumerate(auth_files)
            ]
        )
        if through_router
        else None
    )

    async def request(index: int, path: Path) -> str:
        params: Final = MappingProxyType(
            {
                "model": f"account-{index}" if router else "chatgpt/gpt-6.1-sol",
                **({"chatgpt_auth_file": str(path)} if router is None else {}),
                **({"prompt_id": "account-check"} if with_prompt else {}),
            }
        )
        if endpoint == "chat":
            result: Final = await (router.acompletion if router else litellm.acompletion)(
                **params, messages=[{"role": "user", "content": "Hello"}]
            )
            return result.choices[0].message.content
        response: Final = await (router.aresponses if router else litellm.aresponses)(
            **params, input=[{"role": "user", "content": "Hello"}]
        )
        return response.output[0].content[0].text

    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_subscription_response)
        results: Final = await asyncio.gather(*(request(index, path) for index, path in enumerate(auth_files)))
        assert results == ["acct-a", "acct-b"]
        if with_prompt:
            assert all("Saved account prompt" in call.request.content.decode() for call in transport.calls)


def _client_token(account: str) -> str:
    import base64

    payload: Final = (
        base64.urlsafe_b64encode(json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account}}).encode())
        .rstrip(b"=")
        .decode()
    )
    return f"header.{payload}.signature"


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("configured_login", [False, True])
@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_client_login_keeps_its_account_across_gateway_deployments(
    auth_files: tuple[Path, Path],
    endpoint: str,
    configured_login: bool,
    with_prompt: bool,
    stream: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(auth_files[0].parent / "no-gateway-login"))
    if with_prompt:
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [
                DotpromptManager(
                    prompt_id="client-account-check",
                    prompt_data={"content": "Saved client prompt", "metadata": {"model": "chatgpt/gpt-6.1-sol"}},
                )
            ],
        )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "subscriptions",
                "litellm_params": {
                    "model": "chatgpt/gpt-6.1-sol",
                    **({"chatgpt_auth_file": str(path)} if configured_login else {}),
                },
            }
            for path in auth_files
        ],
        num_retries=0,
    )

    def reply(request: httpx.Request) -> httpx.Response:
        account: Final = request.headers["ChatGPT-Account-Id"]
        assert request.headers["Authorization"] == f"Bearer {_client_token(account)}"
        return _subscription_response(
            httpx.Request(
                "POST",
                request.url,
                content=request.content,
                headers={
                    **{key: value for key, value in request.headers.items() if key.lower() != "authorization"},
                    "Authorization": f"Bearer token-{account.removeprefix('acct-')}",
                },
            )
        )

    async def call(account: str) -> str:
        params: Final = MappingProxyType(
            {
                "model": "subscriptions",
                "stream": stream,
                **({"prompt_id": "client-account-check"} if with_prompt else {}),
                "provider_specific_header": {
                    "custom_llm_provider": "chatgpt",
                    "extra_headers": {"Authorization": f"Bearer {_client_token(account)}"},
                },
            }
        )
        response: Final = await (
            router.acompletion(**params, messages=[{"role": "user", "content": "Hello"}])
            if endpoint == "chat"
            else router.aresponses(**params, input=[{"role": "user", "content": "Hello"}])
        )
        if stream:
            chunks: Final = [part async for part in response]
            return (
                "".join(part.choices[0].delta.content or "" for part in chunks)
                if endpoint == "chat"
                else "".join(
                    getattr(part, "delta", "")
                    for part in chunks
                    if getattr(part, "type", "") == "response.output_text.delta"
                )
            )
        return response.choices[0].message.content if endpoint == "chat" else response.output[0].content[0].text

    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=reply)
        results: Final = await asyncio.gather(call("acct-client-a"), call("acct-client-b"))
        assert results == ["acct-client-a", "acct-client-b"]
        assert len(transport.calls) == 2


@pytest.mark.asyncio
async def test_one_client_limit_does_not_cool_down_other_subscriptions(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "pool", "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(path)}}
            for path in auth_files
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )
    headers: Final = {
        "custom_llm_provider": "chatgpt",
        "extra_headers": {"Authorization": f"Bearer {_client_token('acct-limited')}"},
    }
    with respx.mock as transport:
        route: Final = transport.post("https://chatgpt.com/backend-api/codex/responses")
        route.respond(
            429,
            headers={"retry-after": "60"},
            json={"error": {"message": "Usage limit reached", "type": "rate_limit_error"}},
        )
        for _ in range(2):
            with pytest.raises(litellm.RateLimitError):
                await router.aresponses(model="pool", input="Hello", provider_specific_header=headers)
            await asyncio.sleep(0)
        route.mock(side_effect=_subscription_response)
        response: Final = await router.aresponses(model="pool", input="Hello")
        assert response.output[0].content[0].text in ("acct-a", "acct-b")


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("direct_headers", [False, True])
@pytest.mark.parametrize("configured_key", [False, True])
@pytest.mark.parametrize(
    "target", ["https://example.com/v1", "http://chatgpt.com/backend-api/codex", "https://chatgpt.com.example.com/v1"]
)
@pytest.mark.asyncio
async def test_client_login_cannot_be_redirected_to_another_host(
    endpoint: str, target: str, async_call: bool, direct_headers: bool, configured_key: bool
) -> None:
    headers: Final = {"Authorization": f"Bearer {_client_token('acct-client')}"}
    credential: Final = (
        {"extra_headers": headers}
        if direct_headers
        else {"provider_specific_header": {"custom_llm_provider": "chatgpt", "extra_headers": headers}}
    )
    params: Final = MappingProxyType(
        {
            "model": "chatgpt/gpt-6.1-sol",
            "api_base": target,
            **({"api_key": "configured-test-key"} if configured_key else {}),
            **credential,
        }
    )

    async def request() -> None:
        if endpoint == "chat":
            if async_call:
                await litellm.acompletion(**params, messages=[{"role": "user", "content": "Hello"}])
            else:
                litellm.completion(**params, messages=[{"role": "user", "content": "Hello"}])
        elif async_call:
            await litellm.aresponses(**params, input="Hello")
        else:
            litellm.responses(**params, input="Hello")

    with respx.mock as transport:
        with pytest.raises(litellm.BadRequestError, match="official HTTPS ChatGPT endpoint"):
            await request()
        assert len(transport.calls) == 0


@pytest.mark.asyncio
async def test_cross_provider_fallback_does_not_receive_the_chatgpt_login(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "subscription",
                "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(auth_files[0])},
            },
            {
                "model_name": "api-fallback",
                "litellm_params": {"model": "openai/gpt-6.1-sol", "api_key": "sk-example-fallback"},
            },
        ],
        fallbacks=[{"subscription": ["api-fallback"]}],
        num_retries=0,
    )
    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").respond(
            429, json={"error": {"message": "Usage limit reached", "type": "rate_limit_error"}}
        )
        fallback: Final = transport.post("https://api.openai.com/v1/responses").respond(
            200,
            json={
                "id": "resp_fallback",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": "gpt-6.1-sol",
                "output": [
                    {
                        "id": "msg_fallback",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "fallback", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )
        response: Final = await router.aresponses(
            model="subscription",
            input="Hello",
            provider_specific_header={
                "custom_llm_provider": "chatgpt",
                "extra_headers": {
                    "Authorization": f"Bearer {_client_token('acct-client')}",
                    "ChatGPT-Account-Id": "acct-client",
                },
            },
        )
        assert response.output[0].content[0].text == "fallback"
        assert fallback.calls.last.request.headers["Authorization"] == "Bearer sk-example-fallback"
        assert "ChatGPT-Account-Id" not in fallback.calls.last.request.headers


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.asyncio
async def test_sdk_extra_headers_use_client_login_without_gateway_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str, async_call: bool, with_prompt: bool
) -> None:
    blocked: Final = tmp_path / "blocked"
    blocked.write_text("ordinary file")
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(blocked / "unused"))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    headers: Final = {"Authorization": f"Bearer {_client_token('acct-client-a')}"}
    prompt_params: Final = {"prompt_id": "sdk-client"} if with_prompt else {}
    if with_prompt:
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [
                DotpromptManager(
                    prompt_id="sdk-client",
                    prompt_data={"content": "Hello", "metadata": {"model": "chatgpt/gpt-6-luna"}},
                )
            ],
        )
    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_subscription_response)
        if endpoint == "chat":
            params: Final = {
                "model": "chatgpt/gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Hello"}],
                "extra_headers": headers,
                **prompt_params,
            }
            result: Final = await litellm.acompletion(**params) if async_call else litellm.completion(**params)
            assert result.choices[0].message.content == "acct-client-a"
        else:
            response: Final = (
                await litellm.aresponses(
                    model="chatgpt/gpt-6.1-sol", input="Hello", extra_headers=headers, **prompt_params
                )
                if async_call
                else litellm.responses(
                    model="chatgpt/gpt-6.1-sol", input="Hello", extra_headers=headers, **prompt_params
                )
            )
            assert response.output[0].content[0].text == "acct-client-a"
        assert transport.calls.last.request.headers["Authorization"] == headers["Authorization"]
        assert len(transport.calls) == 1


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("credential_source", ["default", "file", "api_key"])
@pytest.mark.parametrize("authorization_header", [None, "Authorization", "authorization"])
@pytest.mark.asyncio
async def test_requests_preserve_gateway_token_and_selected_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    sync: bool,
    credential_source: str,
    authorization_header: str | None,
) -> None:
    monkeypatch.setattr("time.time", lambda: 1700000000)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("CHATGPT_AUTH_FILE", str(tmp_path / "default.json"))
    token: Final = _client_token("acct-token-default")
    auth_file: Final = tmp_path / ("selected.json" if credential_source == "file" else "default.json")
    _write_auth_record(auth_file, token, "acct-saved-workspace")
    configured_token: Final = _client_token("acct-configured")
    expected_token: Final = configured_token if credential_source == "api_key" else token
    expected_account: Final = "acct-configured" if credential_source == "api_key" else "acct-saved-workspace"

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.headers.get_list("authorization") == [f"Bearer {expected_token}"]
        assert request.headers.get_list("chatgpt-account-id") == [expected_account]
        assert request.headers["originator"] == "codex_cli_rs"
        return _subscription_response(
            httpx.Request(
                "POST",
                request.url,
                content=request.content,
                headers={
                    "Authorization": f"Bearer token-{expected_account.removeprefix('acct-')}",
                    "ChatGPT-Account-Id": expected_account,
                },
            )
        )

    params: Final = MappingProxyType(
        {
            "model": "chatgpt/gpt-6.1-sol",
            **({"chatgpt_auth_file": str(auth_file)} if credential_source == "file" else {}),
            **({"api_key": configured_token} if credential_source == "api_key" else {}),
            "extra_headers": {
                "originator": "codex_cli_rs",
                **({authorization_header: "Bearer sk-unrelated-example"} if authorization_header else {}),
            },
        }
    )
    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=reply)
        if endpoint == "chat":
            result: Final = (
                await asyncio.to_thread(litellm.completion, **params, messages=[{"role": "user", "content": "Hello"}])
                if sync
                else await litellm.acompletion(**params, messages=[{"role": "user", "content": "Hello"}])
            )
            assert result.choices[0].message.content == expected_account
        else:
            response: Final = (
                await asyncio.to_thread(litellm.responses, **params, input=[{"role": "user", "content": "Hello"}])
                if sync
                else await litellm.aresponses(**params, input=[{"role": "user", "content": "Hello"}])
            )
            assert response.output[0].content[0].text == expected_account


def _function_call(output_index: int, call_id: str, name: str, arguments: str) -> dict[str, object]:
    return {
        "type": "function_call",
        "id": f"fc_{output_index}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def _parallel_tool_calls_stream(request: httpx.Request) -> httpx.Response:
    reasoning: Final = {"type": "reasoning", "id": "rs_0", "summary": []}
    weather: Final = _function_call(1, "call_weather", "get_weather", '{"city": "Paris"}')
    clock: Final = _function_call(2, "call_clock", "get_time", '{"zone": "CET"}')
    response: Final = {
        "id": "resp_tools",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-6.1-sol",
        "output": [reasoning, weather, clock],
        "usage": {"input_tokens": 9, "output_tokens": 12, "total_tokens": 21},
    }

    def argument_delta(item: dict[str, object], output_index: int, delta: str) -> dict[str, object]:
        return {
            "type": "response.function_call_arguments.delta",
            "item_id": item["id"],
            "output_index": output_index,
            "delta": delta,
        }

    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": reasoning},
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
        {"type": "response.output_item.added", "output_index": 1, "item": {**weather, "arguments": ""}},
        {"type": "response.output_item.added", "output_index": 2, "item": {**clock, "arguments": ""}},
        argument_delta(weather, 1, '{"city": '),
        argument_delta(clock, 2, '{"zone": '),
        argument_delta(weather, 1, '"Paris"}'),
        argument_delta(clock, 2, '"CET"}'),
        {"type": "response.output_item.done", "output_index": 2, "item": clock},
        {"type": "response.output_item.done", "output_index": 1, "item": weather},
        {"type": "response.completed", "response": response},
    )
    return httpx.Response(
        200,
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={"content-type": "text/event-stream"},
    )


def test_streamed_parallel_tool_calls_keep_one_index_and_id_per_call(auth_files: tuple[Path, Path]) -> None:
    with respx.mock as transport:
        transport.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_parallel_tool_calls_stream)
        chunks: Final = tuple(
            litellm.completion(
                model="chatgpt/gpt-6.1-sol",
                messages=[{"role": "user", "content": "Weather in Paris and the time in CET?"}],
                tools=[
                    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                    for name in ("get_weather", "get_time")
                ],
                stream=True,
            )
        )
    deltas: Final = tuple(
        tool_call for chunk in chunks if chunk.choices for tool_call in chunk.choices[0].delta.tool_calls or ()
    )
    starts: Final = {tool_call.index: (tool_call.id, tool_call.function.name) for tool_call in deltas if tool_call.id}
    arguments: Final = {
        index: "".join(tool_call.function.arguments or "" for tool_call in deltas if tool_call.index == index)
        for index in starts
    }

    assert sum(1 for tool_call in deltas if tool_call.id) == 2
    assert starts == {0: ("call_weather", "get_weather"), 1: ("call_clock", "get_time")}
    assert arguments == {0: '{"city": "Paris"}', 1: '{"zone": "CET"}'}


SUBSCRIPTION_URL: Final = "https://chatgpt.com/backend-api/codex/responses"


def _sse_frames(response: httpx.Response) -> tuple[bytes, ...]:
    return tuple(f"{frame}\n\n".encode() for frame in response.text.split("\n\n") if frame)


def _fails_on_account_a(request: httpx.Request) -> httpx.Response:
    if request.headers["ChatGPT-Account-Id"] != "acct-a":
        return _subscription_response(request)
    response: Final = {
        "id": "resp_failed",
        "object": "response",
        "created_at": 1700000000,
        "model": "gpt-6.1-sol",
        "output": [],
    }
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress"}},
        {
            "type": "response.failed",
            "response": {
                **response,
                "status": "failed",
                "error": {"code": "server_error", "message": "The model failed to generate a response"},
            },
        },
    )
    return httpx.Response(
        200,
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={"content-type": "text/event-stream"},
    )


def _fails_after_its_first_token(request: httpx.Request) -> httpx.Response:
    if request.headers["ChatGPT-Account-Id"] != "acct-a":
        return _subscription_response(request)
    frames: Final = _sse_frames(_subscription_response(request))[:2] + _sse_frames(_fails_on_account_a(request))[1:]
    return httpx.Response(200, content=b"".join(frames), headers={"content-type": "text/event-stream"})


def _held_after_first_token(release: asyncio.Event) -> Callable[[httpx.Request], httpx.Response]:
    def reply(request: httpx.Request) -> httpx.Response:
        frames: Final = _sse_frames(_subscription_response(request))

        async def body() -> AsyncIterator[bytes]:
            for frame in frames[:2]:
                yield frame
            await release.wait()
            for frame in frames[2:]:
                yield frame

        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    return reply


async def _streamed_text(stream: AsyncIterator[litellm.ModelResponseStream]) -> str:
    return "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])


async def _eventually(condition: Callable[[], Awaitable[bool]]) -> None:
    async def _poll() -> None:
        while not await condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=5)


@pytest.mark.asyncio
async def test_chat_stream_failing_before_its_first_token_falls_back(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(path)}}
            for name, path in zip(("subscription", "backup"), auth_files)
        ],
        fallbacks=[{"subscription": ["backup"]}],
        num_retries=0,
    )
    with respx.mock as transport:
        transport.post(SUBSCRIPTION_URL).mock(side_effect=_fails_on_account_a)
        stream: Final = await router.acompletion(
            model="subscription", messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        text: Final = await _streamed_text(stream)

    assert text == "acct-b"


@pytest.mark.asyncio
async def test_open_chat_stream_holds_its_deployments_parallel_request_slot(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "subscription",
                "litellm_params": {
                    "model": "chatgpt/gpt-6.1-sol",
                    "chatgpt_auth_file": str(auth_files[0]),
                    "max_parallel_requests": 1,
                },
            }
        ],
        num_retries=0,
    )
    release: Final = asyncio.Event()
    params: Final = MappingProxyType(
        {"model": "subscription", "messages": [{"role": "user", "content": "Hello"}], "stream": True}
    )
    with respx.mock as transport:
        transport.post(SUBSCRIPTION_URL).mock(side_effect=_held_after_first_token(release))
        first: Final = await router.acompletion(**params)
        first_chunk: Final = await anext(first)
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(**params)
        release.set()
        rest: Final = await _streamed_text(first)
        after_close: Final = await _streamed_text(await router.acompletion(**params))

    assert (first_chunk.choices[0].delta.content or "") + rest == "acct-a"
    assert after_close == "acct-a"


@pytest.mark.asyncio
async def test_chat_stream_failing_before_its_first_token_is_retried(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "subscription",
                "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(auth_files[0])},
            }
        ],
        num_retries=1,
        retry_after=0,
    )
    replies: Final = iter((_fails_on_account_a, _subscription_response))
    with respx.mock as transport:
        route: Final = transport.post(SUBSCRIPTION_URL).mock(side_effect=lambda request: next(replies)(request))
        text: Final = await _streamed_text(
            await router.acompletion(model="subscription", messages=[{"role": "user", "content": "Hello"}], stream=True)
        )

    assert text == "acct-a"
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_chat_stream_failing_after_its_first_token_cools_its_deployment_down(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(path), "order": order},
                "model_info": {"id": f"deployment-{order}"},
            }
            for order, path in enumerate(auth_files, start=1)
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )
    params: Final = MappingProxyType(
        {"model": "pool", "messages": [{"role": "user", "content": "Hello"}], "stream": True}
    )

    async def _first_deployment_cooled_down() -> bool:
        return bool(router.health().cooldowns.get_active_cooldowns(("deployment-1",), None))

    with respx.mock as transport:
        transport.post(SUBSCRIPTION_URL).mock(side_effect=_fails_after_its_first_token)
        with pytest.raises(litellm.InternalServerError):
            await _streamed_text(await router.acompletion(**params))
        await _eventually(_first_deployment_cooled_down)
        after_failure: Final = await _streamed_text(await router.acompletion(**params))

    assert after_failure == "acct-b"


@pytest.mark.asyncio
async def test_finished_chat_stream_counts_toward_its_deployments_usage(
    auth_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "subscription",
                "litellm_params": {
                    "model": "chatgpt/gpt-6.1-sol",
                    "chatgpt_auth_file": str(auth_files[0]),
                    "tpm": 1000,
                },
            }
        ],
        num_retries=0,
    )
    with respx.mock as transport:
        transport.post(SUBSCRIPTION_URL).mock(side_effect=_subscription_response)
        text: Final = await _streamed_text(
            await router.acompletion(model="subscription", messages=[{"role": "user", "content": "Hello"}], stream=True)
        )

    async def _tokens_counted() -> bool:
        return (await router.health().usage("subscription"))[0] != 0

    await _eventually(_tokens_counted)
    assert text == "acct-a"
    assert await router.health().usage("subscription") == (2, 1)
