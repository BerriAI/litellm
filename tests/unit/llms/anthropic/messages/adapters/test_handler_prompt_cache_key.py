import json
import os
import sys
from typing import Final

import pytest
import respx

import litellm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../..")))

from litellm.llms.anthropic.messages.adapters.handler import (
    LiteLLMMessagesToCompletionTransformationHandler,
)
from litellm.llms.anthropic.messages.utils import MessagesKeyHashStamp, messages_key_hash_stamp
from litellm.types.utils import DeploymentExtraBody

MESSAGES = [{"role": "user", "content": "hello"}]
CLAUDE_CODE_USER_ID = json.dumps({"device_id": "d" * 64, "account_uuid": "", "session_id": "session-abc"})


def _prepare(model: str, extra_kwargs: dict[str, object], thinking: dict[str, object] | None = None):
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=MESSAGES,
        model=model,
        metadata={"user_id": CLAUDE_CODE_USER_ID},
        thinking=thinking,
        extra_kwargs=extra_kwargs,
    )
    return completion_kwargs


def test_prepare_completion_kwargs_derives_prompt_cache_key_for_openai_provider():
    completion_kwargs = _prepare("openai/gpt-5.6-luna", {"custom_llm_provider": "openai"})
    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert completion_kwargs["prompt_cache_key"] == "session-abc"


def test_prepare_completion_kwargs_prefers_explicit_prompt_cache_key_over_derived():
    completion_kwargs = _prepare(
        "openai/gpt-5.6-luna",
        {"custom_llm_provider": "openai", "prompt_cache_key": "explicit-key"},
    )
    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert completion_kwargs["prompt_cache_key"] == "explicit-key"


@pytest.mark.parametrize(
    "model, extra_kwargs",
    [
        ("gemini/gemini-2.5-pro", {"custom_llm_provider": "gemini"}),
        ("groq/openai/gpt-oss-120b", {"custom_llm_provider": "groq"}),
        ("openai/gpt-5.6-luna", {}),
    ],
)
def test_prepare_completion_kwargs_skips_prompt_cache_key_without_provider_support(
    model: str, extra_kwargs: dict[str, object]
):
    completion_kwargs = _prepare(model, extra_kwargs)
    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in completion_kwargs


def test_prepare_completion_kwargs_skips_prompt_cache_key_for_chained_litellm_proxy():
    completion_kwargs = _prepare("litellm_proxy/xai", {"custom_llm_provider": "litellm_proxy"})
    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in completion_kwargs


@pytest.mark.parametrize("custom_llm_provider", ["openai", "custom_openai"])
def test_prepare_completion_kwargs_skips_prompt_cache_key_for_openai_shape_at_groq(custom_llm_provider: str):
    completion_kwargs = _prepare(
        f"{custom_llm_provider}/openai/gpt-oss-120b",
        {"custom_llm_provider": custom_llm_provider, "api_base": "https://api.groq.com/openai/v1"},
    )
    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in completion_kwargs


@pytest.mark.parametrize("api_base", ["https://api.openai.com/v1", "https://openrouter.ai/api/v1"])
def test_prepare_completion_kwargs_keeps_prompt_cache_key_for_custom_openai_at_other_hosts(api_base: str):
    completion_kwargs = _prepare(
        "custom_openai/gpt-5.6-luna",
        {"custom_llm_provider": "custom_openai", "api_base": api_base},
    )
    assert completion_kwargs["prompt_cache_key"] == "session-abc"


def test_prepare_completion_kwargs_keeps_prompt_cache_key_when_groq_is_reached_through_responses():
    completion_kwargs = _prepare(
        "openai/gpt-oss-120b",
        {"custom_llm_provider": "openai", "api_base": "https://api.groq.com/openai/v1"},
        thinking={"type": "enabled", "budget_tokens": 1024},
    )
    assert completion_kwargs["model"] == "openai/responses/gpt-oss-120b"
    assert completion_kwargs["prompt_cache_key"] == "session-abc"


def test_prepare_completion_kwargs_keeps_prompt_cache_key_through_responses_reroute():
    completion_kwargs = _prepare(
        "openai/gpt-5.6-luna",
        {"custom_llm_provider": "openai"},
        thinking={"type": "enabled", "budget_tokens": 1024},
    )
    assert completion_kwargs["model"] == "openai/responses/gpt-5.6-luna"
    assert completion_kwargs["prompt_cache_key"] == "session-abc"


@pytest.mark.parametrize(
    ("api_base", "azure_api_base_env", "derives_key"),
    [
        (None, None, True),
        ("https://api.mistral.ai/v1", None, True),
        ("https://my-resource.openai.azure.com/openai/v1", None, False),
        (None, "https://my-resource.services.ai.azure.com/openai", False),
    ],
)
def test_prepare_completion_kwargs_derives_prompt_cache_key_only_for_a_mistral_hosted_endpoint(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, azure_api_base_env: str | None, derives_key: bool
) -> None:
    if azure_api_base_env is None:
        monkeypatch.delenv("MISTRAL_AZURE_API_BASE", raising=False)
    else:
        monkeypatch.setenv("MISTRAL_AZURE_API_BASE", azure_api_base_env)

    completion_kwargs: Final = _prepare(
        "mistral/mistral-small-latest", {"custom_llm_provider": "mistral", "api_base": api_base}
    )

    assert completion_kwargs["user"] == CLAUDE_CODE_USER_ID
    assert ("prompt_cache_key" in completion_kwargs) is derives_key


@pytest.mark.parametrize(
    ("codestral_api_base_env", "derives_key"),
    [(None, True), ("https://my-resource.services.ai.azure.com/openai/v1", False)],
)
def test_prepare_completion_kwargs_derives_prompt_cache_key_for_codestral_only_on_its_mistral_host(
    monkeypatch: pytest.MonkeyPatch, codestral_api_base_env: str | None, derives_key: bool
) -> None:
    monkeypatch.delenv("MISTRAL_AZURE_API_BASE", raising=False)
    if codestral_api_base_env is None:
        monkeypatch.delenv("CODESTRAL_API_BASE", raising=False)
    else:
        monkeypatch.setenv("CODESTRAL_API_BASE", codestral_api_base_env)

    completion_kwargs: Final = _prepare("codestral/codestral-latest", {"custom_llm_provider": "codestral"})

    assert ("prompt_cache_key" in completion_kwargs) is derives_key


def test_prepare_completion_kwargs_derives_no_prompt_cache_key_mistral_cannot_take_from_a_non_ascii_session() -> None:
    non_ascii_user_id: Final = json.dumps({"device_id": "d" * 64, "account_uuid": "", "session_id": "sitzung-ü"})

    mistral_kwargs: Final = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=MESSAGES,
        model="mistral/mistral-small-latest",
        metadata={"user_id": non_ascii_user_id},
        thinking=None,
        extra_kwargs={"custom_llm_provider": "mistral"},
    )[0]
    openai_kwargs: Final = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=MESSAGES,
        model="openai/gpt-5.6-luna",
        metadata={"user_id": non_ascii_user_id},
        thinking=None,
        extra_kwargs={"custom_llm_provider": "openai"},
    )[0]

    assert "prompt_cache_key" not in mistral_kwargs
    assert openai_kwargs["prompt_cache_key"] == "sitzung-ü"


@respx.mock
async def test_the_key_hash_stamp_keeps_the_extra_body_the_deployment_configures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx.post("https://gateway.internal/v1/chat/completions").respond(
        200,
        json={
            "id": "chatcmpl-stamp",
            "object": "chat.completion",
            "created": 0,
            "model": "configured-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )

    with messages_key_hash_stamp(MessagesKeyHashStamp("authenticated-id", None)):
        await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
            max_tokens=16,
            messages=MESSAGES,
            model="custom_openai/served-model",
            api_base="https://gateway.internal/v1",
            api_key="<API_KEY>",
            extra_body=DeploymentExtraBody({"model": "configured-model", "user": "deployment-user"}),
        )

    assert json.loads(upstream.calls.last.request.content) == {
        "model": "configured-model",
        "messages": MESSAGES,
        "max_tokens": 16,
        "user": "authenticated-id",
    }


@respx.mock
async def test_the_converse_claude_key_hash_stamp_keeps_the_extra_body_the_deployment_configures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    converse: Final = respx.post(url__regex=r"/converse$").respond(
        200,
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        },
    )

    with messages_key_hash_stamp(MessagesKeyHashStamp("authenticated-id", None)):
        await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
            max_tokens=16,
            messages=MESSAGES,
            model="bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            custom_llm_provider="bedrock",
            aws_access_key_id="qa-access",
            aws_secret_access_key="qa-secret",
            aws_region_name="us-west-2",
            extra_body=DeploymentExtraBody({"model": "configured-model", "top_k": 3}),
        )

    assert json.loads(converse.calls.last.request.content)["additionalModelRequestFields"] == {
        "metadata": {"user_id": "authenticated-id"},
        "top_k": 3,
    }
