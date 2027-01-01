import asyncio
import json
import os
import shlex
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.claude_subscription import (
    MESSAGES_URL,
    ClaudeCodeSubscriptionClient,
    ClaudeSubscriptionMessagesConfig,
    subscription_billing_attribution,
    with_subscription_billing_attribution,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_BETA_HEADER, ANTHROPIC_OAUTH_TOKEN_PREFIX
from litellm.types.router import GenericLiteLLMParams, RouterRateLimitError

MODEL: Final = "claude-sonnet-5-5"
TOKEN: Final = ANTHROPIC_OAUTH_TOKEN_PREFIX + "subscription-test"
OTHER_TOKEN: Final = ANTHROPIC_OAUTH_TOKEN_PREFIX + "other-subscription-test"
FOREIGN_BASE: Final = "https://example.invalid"


@pytest.fixture
async def subscription_transport() -> AsyncIterator[tuple[respx.MockRouter, AsyncHTTPHandler]]:
    with respx.mock as transport:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport.handler)) as network:
            yield transport, AsyncHTTPHandler(client=network)


def message_response(text: str = "pong") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 2},
        },
    )


def test_subscription_completion_uses_oauth_without_api_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-api-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unrelated-auth-token")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", OTHER_TOKEN)
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        response: Final = litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
            extra_headers={"X-API-Key": "caller-api-key", "Authorization": f"Bearer {OTHER_TOKEN}"},
        )
        request: Final = upstream.calls.last.request
        assert response.choices[0].message.content == "pong"
        assert litellm.completion_cost(completion_response=response, custom_llm_provider="anthropic") == 0
        assert litellm.completion_cost(completion_response=response) == 0
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert "x-api-key" not in request.headers
        assert ANTHROPIC_OAUTH_BETA_HEADER in request.headers.get("anthropic-beta", "").split(",")
        body: Final = json.loads(request.content)
        assert body["system"] == [subscription_billing_attribution()]
        assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "ping"}]}]


def test_subscription_completion_leads_system_with_truthful_billing_attribution() -> None:
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            messages=[
                {"role": "system", "content": "Answer tersely"},
                {"role": "user", "content": "ping"},
            ],
        )
        system: Final = json.loads(upstream.calls.last.request.content)["system"]
        assert system[0] == subscription_billing_attribution()
        assert "cc_entrypoint=litellm" in system[0]["text"]
        assert system[1]["text"] == "Answer tersely"


def test_subscription_completion_keeps_caller_billing_attribution() -> None:
    caller_attribution: Final = "x-anthropic-billing-header: cc_version=1.0.0; cc_entrypoint=caller;"
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            messages=[
                {"role": "system", "content": caller_attribution},
                {"role": "user", "content": "ping"},
            ],
        )
        system: Final = json.loads(upstream.calls.last.request.content)["system"]
        assert [block["text"] for block in system] == [caller_attribution]


@pytest.mark.parametrize("token", (None, "", "api-key-is-not-a-subscription", TOKEN + " "))
def test_subscription_route_cannot_fall_back_to_api_key_environment(
    monkeypatch: pytest.MonkeyPatch, token: str | None
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", OTHER_TOKEN)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "existing-api-key")
    with respx.mock as transport, pytest.raises(litellm.AuthenticationError, match="setup-token"):
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=token,
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls


@pytest.mark.parametrize("model", ("claude-replicate", "ft:gpt-3.5-turbo", "ft:babbage-002"))
def test_subscription_auth_takes_precedence_over_model_name_routing(model: str) -> None:
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{model}",
            api_key=TOKEN,
            messages=[{"role": "user", "content": "ping"}],
        )
        assert upstream.calls.last.request.headers.get_list("authorization") == [f"Bearer {TOKEN}"]


def test_exhausted_subscriptions_never_retry_with_metered_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-api-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "subscriptions",
                "litellm_params": {
                    "anthropic_auth_type": "claude_subscription",
                    "model": f"anthropic/{MODEL}",
                    "api_key": key,
                    "order": order,
                },
            }
            for order, key in enumerate((TOKEN, OTHER_TOKEN), start=1)
        ],
        num_retries=1,
        allowed_fails=0,
        retry_after=0,
    )
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(
            return_value=httpx.Response(
                429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "Quota"}}
            )
        )
        with pytest.raises(RouterRateLimitError, match="All deployments for selected model are in cooldown"):
            router.completion(model="subscriptions", messages=[{"role": "user", "content": "ping"}])
        assert [c.request.headers["authorization"] for c in upstream.calls] == [
            f"Bearer {TOKEN}",
            f"Bearer {OTHER_TOKEN}",
        ]
        assert all("x-api-key" not in c.request.headers for c in upstream.calls)


def test_subscription_token_is_never_sent_to_a_custom_endpoint() -> None:
    with respx.mock as transport, pytest.raises(litellm.BadRequestError, match="only be sent"):
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            api_base="https://example.com/v1/messages",
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls


def subscription_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "subscriptions",
                "litellm_params": {
                    "anthropic_auth_type": "claude_subscription",
                    "model": f"anthropic/{MODEL}",
                    "api_key": TOKEN,
                    "order": 1,
                },
                "model_info": {"id": "subscription-one"},
            },
            {
                "model_name": "subscriptions",
                "litellm_params": {
                    "anthropic_auth_type": "claude_subscription",
                    "model": f"anthropic/{MODEL}",
                    "api_key": OTHER_TOKEN,
                    "order": 2,
                },
                "model_info": {"id": "subscription-two"},
            },
        ],
        num_retries=2,
        allowed_fails=0,
        cooldown_time=60,
        retry_after=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", (False, True))
@pytest.mark.parametrize("failure_status", (401, 429, 503))
async def test_router_fails_over_to_another_subscription_and_keeps_failed_account_in_cooldown(
    failure_status: int, async_mode: bool, subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    router: Final = subscription_router()

    def serve(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") == f"Bearer {TOKEN}":
            return httpx.Response(
                failure_status,
                json={"type": "error", "error": {"type": "rate_limit_error", "message": "Account unavailable"}},
            )
        assert request.headers["authorization"] == f"Bearer {OTHER_TOKEN}"
        return message_response()

    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(side_effect=serve)
    answer: Final = (
        await router.acompletion(model="subscriptions", client=client, messages=[{"role": "user", "content": "ping"}])
        if async_mode
        else router.completion(model="subscriptions", messages=[{"role": "user", "content": "ping"}])
    )
    assert answer.choices[0].message.content == "pong"
    assert upstream.calls[0].request.headers["authorization"] == f"Bearer {TOKEN}"
    assert upstream.calls[-1].request.headers["authorization"] == f"Bearer {OTHER_TOKEN}"
    again: Final = (
        await router.acompletion(
            model="subscriptions", client=client, messages=[{"role": "user", "content": "next turn"}]
        )
        if async_mode
        else router.completion(model="subscriptions", messages=[{"role": "user", "content": "next turn"}])
    )
    assert again.choices[0].message.content == "pong"
    assert upstream.calls[-1].request.headers["authorization"] == f"Bearer {OTHER_TOKEN}"
    assert sum(c.request.headers["authorization"] == f"Bearer {TOKEN}" for c in upstream.calls) == 1


@pytest.mark.asyncio
async def test_native_messages_accepts_the_same_subscription_credential(
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
) -> None:
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
    answer: Final = await litellm.anthropic.messages.acreate(
        anthropic_auth_type="claude_subscription",
        model=f"anthropic/{MODEL}",
        api_key=TOKEN,
        client=client,
        max_tokens=16,
        messages=[{"role": "user", "content": "ping"}],
    )
    assert answer["content"][0]["text"] == "pong"
    assert upstream.calls.last.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert "x-api-key" not in upstream.calls.last.request.headers


@pytest.mark.asyncio
async def test_native_messages_leads_system_with_truthful_billing_attribution(
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
) -> None:
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
    await litellm.anthropic.messages.acreate(
        anthropic_auth_type="claude_subscription",
        model=f"anthropic/{MODEL}",
        api_key=TOKEN,
        client=client,
        system="Answer tersely",
        max_tokens=16,
        messages=[{"role": "user", "content": "ping"}],
    )
    system: Final = json.loads(upstream.calls.last.request.content)["system"]
    assert system[0] == subscription_billing_attribution()
    assert system[1]["text"] == "Answer tersely"


def test_messages_config_attributes_requests_that_skip_the_public_dispatch() -> None:
    request: Final = ClaudeSubscriptionMessagesConfig().transform_anthropic_messages_request(
        model=MODEL,
        messages=[{"role": "user", "content": "ping"}],
        anthropic_messages_optional_request_params={"max_tokens": 16, "system": "Answer tersely"},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["system"] == [subscription_billing_attribution(), {"type": "text", "text": "Answer tersely"}]


@pytest.mark.parametrize("container", (list, tuple))
def test_billing_attribution_keeps_every_caller_system_block(
    container: type[list[object]] | type[tuple[object]],
) -> None:
    blocks: Final = (
        {"type": "text", "text": "Answer tersely", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Use English"},
    )
    assert with_subscription_billing_attribution(container(blocks)) == [subscription_billing_attribution(), *blocks]


@pytest.mark.parametrize("container", (list, tuple))
def test_billing_attribution_preserves_caller_attribution_in_every_block_container(
    container: type[list[object]] | type[tuple[object]],
) -> None:
    blocks: Final = (
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=1.0.0; cc_entrypoint=caller;"},
        {"type": "text", "text": "Answer tersely"},
    )
    assert with_subscription_billing_attribution(container(blocks)) == [*blocks]


def test_billing_attribution_leaves_malformed_system_for_the_provider_to_reject() -> None:
    malformed: Final = {"type": "text", "text": "Answer tersely"}
    assert with_subscription_billing_attribution(malformed) == malformed


@pytest.mark.asyncio
@pytest.mark.parametrize("base", ("https://example.com/v1", "https://api.anthropic.com.example.com"))
async def test_native_messages_rejects_non_anthropic_destinations(
    base: str, subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    transport, client = subscription_transport
    with pytest.raises(litellm.BadRequestError, match="only be sent"):
        await litellm.anthropic.messages.acreate(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            api_base=base,
            client=client,
            max_tokens=16,
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ("", "/", "/v1/", "/v1/messages/"))
async def test_native_messages_uses_the_official_path_and_only_the_configured_credential(
    suffix: str, monkeypatch: pytest.MonkeyPatch, subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.com")
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
    await litellm.anthropic.messages.acreate(
        anthropic_auth_type="claude_subscription",
        model=f"anthropic/{MODEL}",
        api_key=TOKEN,
        api_base="https://api.anthropic.com" + suffix,
        client=client,
        extra_headers={"X-API-Key": "caller", "Authorization": f"Bearer {OTHER_TOKEN}"},
        max_tokens=16,
        messages=[{"role": "user", "content": "ping"}],
    )
    request: Final = upstream.calls.last.request
    assert request.headers.get_list("authorization") == [f"Bearer {TOKEN}"]
    assert "x-api-key" not in request.headers
    assert ANTHROPIC_OAUTH_BETA_HEADER in request.headers.get("anthropic-beta", "").split(",")


def streaming_response(refusal: str | None = None) -> httpx.Response:
    message: Final = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [],
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    if refusal is None:
        updates = (
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "pong"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        )
    else:
        updates = (
            {
                "type": "message_delta",
                "delta": {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": refusal}},
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        )
    events: Final = ({"type": "message_start", "message": message}, *updates, {"type": "message_stop"})
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


@pytest.mark.asyncio
async def test_subscription_stream_emits_text_and_finish_reason(
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
) -> None:
    transport, client = subscription_transport
    transport.post(MESSAGES_URL).mock(return_value=streaming_response())
    stream: Final = await litellm.acompletion(
        anthropic_auth_type="claude_subscription",
        model=f"anthropic/{MODEL}",
        api_key=TOKEN,
        client=client,
        stream=True,
        messages=[{"role": "user", "content": "ping"}],
    )
    chunks: Final = tuple([chunk async for chunk in stream])
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "pong"
    assert any(chunk.choices and chunk.choices[0].finish_reason == "stop" for chunk in chunks)
    answer: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=[{"role": "user", "content": "ping"}])
    assert answer.usage.total_tokens == 12
    assert litellm.completion_cost(completion_response=answer) == 0


def test_subscription_tool_call_round_trip_preserves_history() -> None:
    upstream_message: Final = {
        "id": "msg_tool",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "tool_use", "id": "toolu_test", "name": "weather", "input": {"city": "Paris"}}],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(
            side_effect=(httpx.Response(200, json=upstream_message), message_response("sunny"))
        )
        answer: Final = litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            messages=[{"role": "user", "content": "Weather?"}],
            tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        )
        tool: Final = answer.choices[0].message.tool_calls[0]
        assert tool.function.name == "weather"
        assert json.loads(tool.function.arguments) == {"city": "Paris"}
        final: Final = litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            api_key=TOKEN,
            messages=[
                {"role": "user", "content": "Weather?"},
                answer.choices[0].message.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": tool.id, "content": "sunny"},
            ],
        )
        assert final.choices[0].message.content == "sunny"
        assert json.loads(upstream.calls.last.request.content)["messages"][-1]["content"] == [
            {"type": "tool_result", "tool_use_id": tool.id, "content": "sunny"}
        ]


def print_result(status: int) -> subprocess.CompletedProcess[bytes]:
    payload: Final = {
        "is_error": status != 200,
        "result": "pong" if status == 200 else "private provider detail",
        "api_error_status": status if status != 200 else None,
        "usage": {"input_tokens": 4, "output_tokens": 2, "cache_read_input_tokens": 9},
    }
    return subprocess.CompletedProcess(["claude"], int(status != 200), stdout=json.dumps(payload).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (401, 402, 403, 408, 429, 503, 529))
@pytest.mark.parametrize("async_mode", (False, True))
async def test_local_client_switches_credentials_and_isolates_logins(
    status: int, async_mode: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-api-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.org")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "ambient-login")
    client: Final = ClaudeCodeSubscriptionClient(tmp_path / "claude")
    router: Final = subscription_router()
    results: Final = (print_result(status), print_result(200), print_result(200))
    children: Final = tuple(
        AsyncMock(returncode=result.returncode, communicate=AsyncMock(return_value=(result.stdout, b"")))
        for result in results
    )
    logger: Final = CustomLogger()
    monkeypatch.setattr(litellm, "input_callback", [logger])
    with (
        patch.object(logger, "log_pre_api_call") as pre_call,
        patch("subprocess.run", side_effect=results) as sync_run,
        patch("asyncio.create_subprocess_exec", side_effect=children) as async_run,
    ):
        for content in ("--help", "second prompt"):
            answer: Final = (
                await router.acompletion(
                    model="subscriptions", client=client, messages=[{"role": "user", "content": content}]
                )
                if async_mode
                else router.completion(
                    model="subscriptions", client=client, messages=[{"role": "user", "content": content}]
                )
            )
            assert answer.choices[0].message.content == "pong"
            assert answer.usage.total_tokens == 15
            assert litellm.completion_cost(completion_response=answer, custom_llm_provider="anthropic") == 0
            assert litellm.completion_cost(completion_response=answer) == 0
    assert [call.kwargs["messages"][0]["content"] for call in pre_call.call_args_list] == [
        "--help",
        "--help",
        "second prompt",
    ]
    assert all(not call.kwargs["kwargs"].get("api_key") for call in pre_call.call_args_list)
    run: Final = async_run if async_mode else sync_run
    assert [call.kwargs["env"]["CLAUDE_CODE_OAUTH_TOKEN"] for call in run.call_args_list] == [
        TOKEN,
        OTHER_TOKEN,
        OTHER_TOKEN,
    ]
    inputs: Final = (
        [child.communicate.call_args.args[0] for child in children]
        if async_mode
        else [call.kwargs["input"] for call in run.call_args_list]
    )
    assert inputs == [b"--help", b"--help", b"second prompt"]
    for call in run.call_args_list:
        assert "ANTHROPIC_API_KEY" not in call.kwargs["env"]
        assert "ANTHROPIC_BASE_URL" not in call.kwargs["env"]
        assert not Path(call.kwargs["cwd"]).exists()
        command: Final = call.args if async_mode else call.args[0]
        assert not {TOKEN, OTHER_TOKEN, "--help", "second prompt"}.intersection(command)
        assert command[command.index("--tools") + 1] == ""


@pytest.mark.parametrize("status", (400, 401, 402, 408, 429, 503))
def test_local_client_does_not_echo_private_errors(status: int, tmp_path: Path) -> None:
    expected: Final = {
        400: litellm.BadRequestError,
        401: litellm.AuthenticationError,
        402: litellm.PaymentRequiredError,
        408: litellm.Timeout,
        429: litellm.RateLimitError,
        503: litellm.ServiceUnavailableError,
    }
    with patch("subprocess.run", return_value=print_result(status)), pytest.raises(expected[status]) as caught:
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            client=ClaudeCodeSubscriptionClient(tmp_path / "claude"),
            api_key=TOKEN,
            messages=[{"role": "user", "content": "hello"}],
        )
    assert "private provider detail" not in str(caught.value)
    assert TOKEN not in str(caught.value)


def test_local_client_rejects_unsupported_options_before_starting(tmp_path: Path) -> None:
    with patch("subprocess.run") as run, pytest.raises(litellm.BadRequestError, match="generation options"):
        litellm.completion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            client=ClaudeCodeSubscriptionClient(tmp_path / "claude"),
            api_key=TOKEN,
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=2,
        )
    run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="This fixture uses a POSIX executable")
@pytest.mark.parametrize("cancel", (True, False), ids=("cancelled", "timed-out"))
async def test_interrupted_subscription_request_reaps_claude_code(tmp_path: Path, cancel: bool) -> None:
    pid_file: Final = tmp_path / "started"
    executable: Final = tmp_path / "claude"
    executable.write_text(f"#!/bin/sh\necho $$ > {shlex.quote(str(pid_file))}\nexec sleep 8\n")
    executable.chmod(0o700)
    task: Final = asyncio.create_task(
        litellm.acompletion(
            anthropic_auth_type="claude_subscription",
            model=f"anthropic/{MODEL}",
            client=ClaudeCodeSubscriptionClient(executable),
            api_key=TOKEN,
            timeout=5.0 if cancel else 1.0,
            messages=[{"role": "user", "content": "hello"}],
        )
    )
    try:
        for _ in range(200):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            await asyncio.sleep(0.01)
        pid: Final = int(pid_file.read_text())
    finally:
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else litellm.Timeout):
            await task
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_removed_subscription_prefix_does_not_resolve_to_a_provider() -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.get_llm_provider(model=f"claude_subscription/{MODEL}")


def test_saved_subscription_credential_controls_anthropic_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.types.utils import CredentialItem

    credential: Final = CredentialItem(
        credential_name="personal",
        credential_values={"anthropic_auth_type": "claude_subscription", "api_key": TOKEN},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        response: Final = litellm.completion(
            model=f"anthropic/{MODEL}",
            litellm_credential_name="personal",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
        )
        assert upstream.calls.last.request.headers.get_list("authorization") == [f"Bearer {TOKEN}"]
        body: Final = json.loads(upstream.calls.last.request.content)
        assert body["system"] == [subscription_billing_attribution()]
        assert "anthropic_auth_type" not in body
        assert litellm.completion_cost(completion_response=response) == 0
        assert response._hidden_params["custom_llm_provider"] == "anthropic"


def test_api_key_and_subscription_keep_separate_auth_and_costs() -> None:
    with respx.mock as transport:
        upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
        for mode in ("claude_subscription", "api_key"):
            response: Final = litellm.completion(
                model=f"anthropic/{MODEL}",
                anthropic_auth_type=mode,
                api_key=TOKEN if mode == "claude_subscription" else "api-credential",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=16,
            )
            assert "anthropic_auth_type" not in json.loads(upstream.calls.last.request.content)
            assert (litellm.completion_cost(completion_response=response) == 0) == (mode == "claude_subscription")
        assert upstream.calls.last.request.headers["x-api-key"] == "api-credential"
        assert "authorization" not in upstream.calls.last.request.headers


@pytest.fixture
def saved_subscriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.types.utils import CredentialItem

    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-api-key")
    monkeypatch.setenv("CLAUDE_SUBSCRIPTION_PRIMARY", TOKEN)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name=name,
                credential_values={"anthropic_auth_type": "claude_subscription", "api_key": token, **extra},
                credential_info={"custom_llm_provider": "anthropic"},
            )
            for name, token, extra in [
                ("primary", "os.environ/CLAUDE_SUBSCRIPTION_PRIMARY", {}),
                ("secondary", OTHER_TOKEN, {}),
                ("malformed", "api-key", {}),
                ("foreign_base", TOKEN, {"api_base": FOREIGN_BASE}),
            ]
        ],
    )


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
async def test_named_credentials_select_different_accounts_on_failover(
    async_mode: bool, subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "named",
                "litellm_params": {"model": f"anthropic/{MODEL}", "litellm_credential_name": name, "order": order},
            }
            for order, name in enumerate(("primary", "secondary"), start=1)
        ],
        num_retries=2,
        allowed_fails=0,
        retry_after=0,
    )
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "Quota"}}),
            message_response(),
        ]
    )
    messages: Final = [{"role": "user", "content": "ping"}]
    if async_mode:
        result = await router.acompletion(model="named", messages=messages, client=client)
    else:
        result = router.completion(model="named", messages=messages)
    assert result.choices[0].message.content == "pong"
    assert [call.request.headers["authorization"] for call in upstream.calls] == [
        f"Bearer {TOKEN}",
        f"Bearer {OTHER_TOKEN}",
    ]
    assert all("x-api-key" not in call.request.headers for call in upstream.calls)
    assert litellm.completion_cost(completion_response=result) == 0


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.asyncio
async def test_native_messages_uses_saved_credential(
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
) -> None:
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
    await litellm.anthropic.messages.acreate(
        model=f"anthropic/{MODEL}",
        litellm_credential_name="primary",
        client=client,
        max_tokens=16,
        messages=[{"role": "user", "content": "ping"}],
        extra_headers={"Authorization": "caller"},
    )
    assert upstream.calls.last.request.headers.get_list("authorization") == [f"Bearer {TOKEN}"]
    assert "x-api-key" not in upstream.calls.last.request.headers
    assert "anthropic_auth_type" not in json.loads(upstream.calls.last.request.content)


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize("field", ["api_key", "api_base", "base_url"])
def test_router_rejects_client_overrides_of_saved_subscription(field: str) -> None:
    from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

    with pytest.raises(litellm.BadRequestError, match="overrides"):
        get_dynamic_litellm_params(
            {"model": f"anthropic/{MODEL}", "litellm_credential_name": "primary"}, {field: "override"}
        )


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize(
    "params",
    [
        {"litellm_credential_name": "primary", "anthropic_auth_type": "api_key"},
        {"litellm_credential_name": "unavailable"},
        {"anthropic_auth_type": "invalid"},
        {"anthropic_auth_type": "claude_subscription"},
        {"anthropic_auth_type": "claude_subscription", "api_key": "api-key"},
    ],
)
@pytest.mark.asyncio
async def test_invalid_subscription_config_never_uses_metered_environment(native: bool, params: dict[str, str]) -> None:
    call: Final = litellm.anthropic.messages.acreate if native else litellm.acompletion
    with respx.mock as transport, pytest.raises((litellm.BadRequestError, litellm.AuthenticationError)):
        await call(model=f"anthropic/{MODEL}", messages=[{"role": "user", "content": "ping"}], max_tokens=16, **params)
    assert not transport.calls


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failed: Final = asyncio.Event()
        self.failures: Final[list[tuple[object, object, object]]] = []
        self.model_ids: Final[list[object]] = []

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        logged: Final = kwargs.get("standard_logging_object")
        assert isinstance(logged, dict)
        self.failures.append((kwargs.get("call_type"), logged.get("custom_llm_provider"), logged.get("api_base")))
        self.model_ids.append(logged.get("model_id"))
        self.failed.set()


class _DeploymentHookRecorder(_FailureRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.deployment_calls: Final[list[object]] = []

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> None:
        self.deployment_calls.append(call_type)


_REFUSED_CONFIGS: Final = [
    (f"anthropic/{MODEL}", {"litellm_credential_name": "unavailable"}, litellm.BadRequestError, "credential is unavailable"),
    (
        f"anthropic/{MODEL}",
        {"litellm_credential_name": "unavailable", "anthropic_auth_type": "claude_subscription"},
        litellm.BadRequestError,
        "credential is unavailable",
    ),
    (f"anthropic/{MODEL}", {"litellm_credential_name": "malformed"}, litellm.AuthenticationError, "OAuth token"),
    (f"anthropic/{MODEL}", {"litellm_credential_name": "foreign_base"}, litellm.BadRequestError, "can only be sent to"),
    (
        f"anthropic/{MODEL}",
        {"anthropic_auth_type": "claude_subscription", "api_key": "api-key"},
        litellm.AuthenticationError,
        "OAuth token",
    ),
    (
        f"anthropic/{MODEL}",
        {"anthropic_auth_type": "claude_subscription", "api_key": TOKEN, "api_base": FOREIGN_BASE},
        litellm.BadRequestError,
        "can only be sent to",
    ),
    (f"anthropic/{MODEL}", {"anthropic_auth_type": "invalid"}, litellm.BadRequestError, "anthropic_auth_type"),
    (
        "openai/gpt-5.6",
        {"anthropic_auth_type": "claude_subscription", "api_key": TOKEN},
        litellm.BadRequestError,
        "anthropic_auth_type",
    ),
]


_ROUTABLE_REFUSED_CONFIGS: Final = [
    config for config in _REFUSED_CONFIGS if config[1].get("anthropic_auth_type") != "invalid"
]
_REFUSED_BEFORE_DEPLOYMENT_HOOKS: Final = [
    config for config in _REFUSED_CONFIGS if config[1].get("litellm_credential_name") != "unavailable"
]


def _logged_target(model: str, params: dict[str, str]) -> tuple[str, str]:
    saved_api_base: Final = FOREIGN_BASE if params.get("litellm_credential_name") == "foreign_base" else ""
    return model.split("/", 1)[0], params.get("api_base", saved_api_base)


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize(("model", "params", "error", "message"), _REFUSED_CONFIGS)
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.asyncio
async def test_native_messages_reports_a_refused_credential_to_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    params: dict[str, str],
    error: type[litellm.BadRequestError | litellm.AuthenticationError],
    message: str,
    cached: bool,
) -> None:
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-api-key")
    if cached:
        monkeypatch.setattr(litellm, "cache", Cache(type="local"))
        await litellm.anthropic.messages.acreate(
            model=model, max_tokens=16, messages=[{"role": "user", "content": "ping"}], mock_response="cached answer"
        )
        await asyncio.gather(*_PENDING_CACHE_WRITES)
    with respx.mock as transport, pytest.raises(error, match=message):
        await litellm.anthropic.messages.acreate(
            model=model,
            max_tokens=16,
            **params,
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls
    await asyncio.wait_for(recorder.failed.wait(), timeout=10)
    assert recorder.failures == [("anthropic_messages", *_logged_target(model, params))], (
        "the refused /v1/messages call never reached failure callbacks with its provider and api_base"
    )


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize(("model", "params", "error", "message"), _ROUTABLE_REFUSED_CONFIGS)
@pytest.mark.asyncio
async def test_routed_refusal_names_its_deployment_in_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    params: dict[str, str],
    error: type[litellm.BadRequestError | litellm.AuthenticationError],
    message: str,
) -> None:
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-api-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "refused",
                "litellm_params": {"model": model, **params},
                "model_info": {"id": "refused-deployment"},
            }
        ],
        num_retries=0,
    )
    with respx.mock as transport, pytest.raises(error, match=message):
        await router.aanthropic_messages(model="refused", max_tokens=16, messages=[{"role": "user", "content": "ping"}])
    assert not transport.calls
    await asyncio.wait_for(recorder.failed.wait(), timeout=10)
    assert recorder.model_ids == ["refused-deployment"], "the refused call's failure event lost its deployment"


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize(("model", "params", "error", "message"), _REFUSED_BEFORE_DEPLOYMENT_HOOKS)
@pytest.mark.asyncio
async def test_refused_credential_runs_no_deployment_hook(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    params: dict[str, str],
    error: type[litellm.BadRequestError | litellm.AuthenticationError],
    message: str,
) -> None:
    recorder: Final = _DeploymentHookRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-api-key")
    with respx.mock as transport, pytest.raises(error, match=message):
        await litellm.anthropic.messages.acreate(
            model=model,
            max_tokens=16,
            **params,
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls
    await asyncio.wait_for(recorder.failed.wait(), timeout=10)
    assert recorder.deployment_calls == [], "a deployment hook such as deployment affinity saw the refused call"


class _CredentialFixHook(CustomLogger):
    def __init__(self, fix: dict[str, str]) -> None:
        super().__init__()
        self.fix: Final = fix

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        return {**kwargs, **self.fix}


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize(
    ("params", "fix"),
    [
        ({"litellm_credential_name": "unavailable"}, {"litellm_credential_name": "secondary"}),
        (
            {"litellm_credential_name": "secondary", "anthropic_auth_type": "api_key"},
            {"anthropic_auth_type": "claude_subscription"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_deployment_hook_can_fix_a_saved_credential_the_request_cannot_use(
    monkeypatch: pytest.MonkeyPatch,
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
    params: dict[str, str],
    fix: dict[str, str],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_CredentialFixHook(fix)])
    transport, client = subscription_transport
    upstream: Final = transport.post(MESSAGES_URL).mock(return_value=message_response())
    await litellm.anthropic.messages.acreate(
        model=f"anthropic/{MODEL}",
        client=client,
        max_tokens=16,
        messages=[{"role": "user", "content": "ping"}],
        **params,
    )
    assert upstream.calls.last.request.headers.get_list("authorization") == [f"Bearer {OTHER_TOKEN}"]


@pytest.mark.usefixtures("saved_subscriptions")
@pytest.mark.parametrize(
    ("credential", "auth_type", "error"),
    [
        ("unavailable", {}, "credential is unavailable"),
        ("unavailable", {"anthropic_auth_type": "claude_subscription"}, "credential is unavailable"),
        ("primary", {"anthropic_auth_type": "api_key"}, "must match the named credential"),
    ],
)
@pytest.mark.parametrize("mock", [{}, {"mock_response": "mocked"}])
def test_sync_native_messages_refuses_an_unusable_saved_credential(
    credential: str, auth_type: dict[str, str], error: str, mock: dict[str, str]
) -> None:
    with respx.mock as transport, pytest.raises(litellm.BadRequestError, match=error):
        litellm.anthropic.messages.create(
            model=f"anthropic/{MODEL}",
            litellm_credential_name=credential,
            max_tokens=16,
            **auth_type,
            **mock,
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls


@pytest.mark.usefixtures("saved_subscriptions")
def test_router_pins_subscription_credential() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "pinned",
                "litellm_params": {"model": f"anthropic/{MODEL}", "litellm_credential_name": "primary"},
            }
        ],
        num_retries=0,
    )
    with respx.mock as transport, pytest.raises(litellm.BadRequestError, match="cannot be overridden"):
        router.completion(
            model="pinned",
            litellm_credential_name="secondary",
            messages=[{"role": "user", "content": "ping"}],
        )
    assert not transport.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_rates", "overage", "refusal", "priced"),
    [
        (False, False, None, False),
        (True, False, None, True),
        (False, True, None, True),
        (True, False, "general_harms", False),
        (True, False, "bio", True),
        (False, True, "general_harms", False),
        (False, True, "bio", True),
    ],
)
async def test_subscription_messages_stream_cost(
    subscription_transport: tuple[respx.MockRouter, AsyncHTTPHandler],
    monkeypatch: pytest.MonkeyPatch,
    api_rates: bool,
    overage: bool,
    refusal: str | None,
    priced: bool,
) -> None:
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    monkeypatch.setattr(litellm, "price_subscriptions_at_api_rates", api_rates)
    transport, client = subscription_transport
    response: Final = streaming_response(refusal)
    if overage:
        response.headers["anthropic-ratelimit-unified-overage-in-use"] = "true"
    transport.post(MESSAGES_URL).mock(return_value=response)
    stream: Final = await litellm.anthropic.messages.acreate(
        anthropic_auth_type="claude_subscription",
        model=f"anthropic/{MODEL}",
        api_key=TOKEN,
        client=client,
        max_tokens=16,
        stream=True,
        messages=[{"role": "user", "content": "ping"}],
    )
    body: Final = b"".join([chunk async for chunk in stream])
    delta: Final = next(
        event
        for line in body.splitlines()
        if line.startswith(b"data: ") and (event := json.loads(line[6:]))["type"] == "message_delta"
    )
    assert delta["usage"]["output_tokens"] == (0 if refusal else 2)
    if priced:
        assert delta["usage"]["cost"] > 0
    else:
        assert delta["usage"]["cost"] == 0
