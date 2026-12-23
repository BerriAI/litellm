from typing import Final

import pytest

import litellm
from litellm.llms.anthropic_google_cloud.messages.transformation import AnthropicGoogleCloudMessagesConfig
from tests.unit.llms.anthropic_google_cloud.gateway import (
    GOOGLE_TOKEN,
    INVOKE_BASE,
    MESSAGES_URL,
    MINTED_ASYNC_TOKEN,
    PROJECT,
    WORKSPACE,
    AsyncOnlyGoogleTokens,
    Gateway,
)

CLIENT_BETA: Final = "files-api-2025-04-14"


@pytest.fixture(autouse=True)
def first_party_key_in_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ANTHROPIC_API_KEY>")
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", raising=False)


@pytest.mark.asyncio
async def test_messages_go_to_the_workspace_with_the_google_token_and_the_client_beta() -> None:
    gateway: Final = Gateway()

    response: Final = await litellm.anthropic.messages.acreate(
        model="anthropic_google_cloud/claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        extra_headers={"anthropic-beta": CLIENT_BETA},
        client=gateway.async_client(),
    )

    (sent,) = gateway.sent
    assert response["content"][0]["text"] == "ok"
    assert sent.url == MESSAGES_URL
    assert sent.headers["authorization"] == f"Bearer {GOOGLE_TOKEN}"
    assert "x-api-key" not in sent.headers
    assert "anthropic-workspace-id" not in sent.headers
    assert CLIENT_BETA in sent.headers["anthropic-beta"].split(",")
    assert "workspace_id" not in sent.body


@pytest.mark.asyncio
async def test_async_auth_mints_the_google_token_off_the_blocking_path() -> None:
    config: Final = AnthropicGoogleCloudMessagesConfig(token_source=AsyncOnlyGoogleTokens(token=MINTED_ASYNC_TOKEN))

    headers, invoke_base = await config.avalidate_anthropic_messages_environment(
        headers={"x-api-key": "<CLIENT_ANTHROPIC_API_KEY>"},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={"workspace_id": WORKSPACE},
        api_key=None,
    )

    assert {name.lower(): value for name, value in headers.items() if name.lower() in ("authorization", "x-api-key")} == {
        "authorization": f"Bearer {MINTED_ASYNC_TOKEN}"
    }
    assert invoke_base == INVOKE_BASE.replace(PROJECT, "project-of-the-credentials")


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "/v1", "/v1/messages/"], ids=["invoke", "versioned", "full-route"])
@pytest.mark.parametrize("query", ["", "?tenant=qa"], ids=["without-query", "with-query"])
async def test_messages_go_to_the_base_url_env_without_a_workspace(
    monkeypatch: pytest.MonkeyPatch, suffix: str, query: str
) -> None:
    api_base: Final = f"https://claude-proxy.internal.example/invoke{suffix}{query}"
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", api_base)
    gateway: Final = Gateway()

    await litellm.anthropic.messages.acreate(
        model="anthropic_google_cloud/claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        api_key=GOOGLE_TOKEN,
        client=gateway.async_client(),
    )

    (sent,) = gateway.sent
    assert sent.url == f"https://claude-proxy.internal.example/invoke/v1/messages{query}"


@pytest.mark.asyncio
async def test_the_base_url_env_alone_mints_a_token_when_nothing_names_a_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", INVOKE_BASE)
    config: Final = AnthropicGoogleCloudMessagesConfig(
        token_source=AsyncOnlyGoogleTokens(token=MINTED_ASYNC_TOKEN, credentials_project=None)
    )

    headers, invoke_base = await config.avalidate_anthropic_messages_environment(
        headers={},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert {name.lower(): value for name, value in headers.items()}["authorization"] == f"Bearer {MINTED_ASYNC_TOKEN}"
    assert invoke_base == INVOKE_BASE


@pytest.mark.asyncio
async def test_the_advisor_tool_reaches_google_as_sent() -> None:
    advisor: Final = {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-5-5", "max_uses": 1}
    gateway: Final = Gateway()

    await litellm.anthropic.messages.acreate(
        model="anthropic_google_cloud/claude-haiku-5-5",
        messages=[{"role": "user", "content": "Is 17 prime?"}],
        max_tokens=64,
        tools=[advisor],
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        client=gateway.async_client(),
    )

    (sent,) = gateway.sent
    assert sent.body["tools"] == [advisor]
