import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.types.utils import CredentialItem

GROQ_BASE: Final = "https://api.groq.com/openai/v1"

COMPLETION: Final = MappingProxyType(
    {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)


@pytest.mark.parametrize(
    ("deployment", "caller", "expected_bearer"),
    [
        (
            MappingProxyType({"model": "gpt-5.4-mini", "api_key": "deployment-openai-key"}),
            MappingProxyType({"api_base": GROQ_BASE}),
            "env-groq-key",
        ),
        (
            MappingProxyType({"model": "gpt-5.4-mini", "api_key": "deployment-openai-key"}),
            MappingProxyType({"base_url": GROQ_BASE}),
            "env-groq-key",
        ),
        (
            MappingProxyType({"model": "gpt-5.4-mini", "api_key": "deployment-openai-key"}),
            MappingProxyType({"api_base": GROQ_BASE, "api_key": "caller-groq-key"}),
            "caller-groq-key",
        ),
        (
            MappingProxyType({"model": "allam-2-7b", "api_base": GROQ_BASE, "api_key": "deployment-groq-key"}),
            MappingProxyType({"api_base": GROQ_BASE}),
            "deployment-groq-key",
        ),
    ],
    ids=[
        "api-base-keeps-the-deployment-key-off-another-provider",
        "base-url-keeps-the-deployment-key-off-another-provider",
        "caller-key-wins",
        "same-provider-keeps-the-deployment-key",
    ],
)
def test_caller_endpoint_on_a_known_provider_host_gets_only_a_key_meant_for_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, str],
    caller: Mapping[str, str],
    expected_bearer: str,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "env-groq-key")
    router: Final = Router(model_list=[{"model_name": "chat", "litellm_params": dict(deployment)}])
    with respx.mock(assert_all_called=True) as mock:
        route: Final = mock.post(f"{GROQ_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=dict(COMPLETION))
        )
        router.completion(model="chat", messages=[{"role": "user", "content": "hi"}], **caller)

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == f"Bearer {expected_bearer}"


@pytest.mark.parametrize(
    ("deployment", "credential_values", "expected_bearer"),
    [
        (
            MappingProxyType({"model": "gpt-5.4-mini", "litellm_credential_name": "stored"}),
            MappingProxyType({"api_key": "credential-openai-key"}),
            "env-groq-key",
        ),
        (
            MappingProxyType({"model": "gpt-5.4-mini", "litellm_credential_name": "stored"}),
            MappingProxyType({"api_key": "credential-openai-key", "api_base": "https://api.openai.com/v1"}),
            "env-groq-key",
        ),
        (
            MappingProxyType({"model": "allam-2-7b", "api_base": GROQ_BASE, "litellm_credential_name": "stored"}),
            MappingProxyType({"api_key": "credential-groq-key"}),
            "credential-groq-key",
        ),
    ],
    ids=[
        "api-base-uses-the-endpoint-providers-env-key-over-a-named-credential",
        "api-base-uses-the-endpoint-providers-env-key-over-a-named-credential-with-its-own-base",
        "same-provider-keeps-the-named-credential-key",
    ],
)
def test_caller_endpoint_on_a_known_provider_host_with_a_named_credential(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, str],
    credential_values: Mapping[str, str],
    expected_bearer: str,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "env-groq-key")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="stored", credential_values=dict(credential_values), credential_info={})],
    )
    router: Final = Router(model_list=[{"model_name": "chat", "litellm_params": dict(deployment)}])
    with respx.mock(assert_all_called=True) as mock:
        route: Final = mock.post(f"{GROQ_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=dict(COMPLETION))
        )
        router.completion(model="chat", messages=[{"role": "user", "content": "hi"}], api_base=GROQ_BASE)

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == f"Bearer {expected_bearer}"


RESPONSE: Final = MappingProxyType(
    {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "test-model",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
)


@pytest.mark.parametrize(
    ("deployment", "credential_values"),
    [
        (MappingProxyType({"model": "gpt-5.4-mini", "api_key": "deployment-openai-key"}), None),
        (
            MappingProxyType({"model": "gpt-5.4-mini", "litellm_credential_name": "stored"}),
            MappingProxyType({"api_key": "deployment-openai-key"}),
        ),
    ],
    ids=["inline-key", "named-credential"],
)
@pytest.mark.asyncio
async def test_responses_with_a_caller_api_base_keeps_the_deployments_provider_and_key(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, str],
    credential_values: Mapping[str, str] | None,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    monkeypatch.setenv("GROQ_API_KEY", "env-groq-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        []
        if credential_values is None
        else [CredentialItem(credential_name="stored", credential_values=dict(credential_values), credential_info={})],
    )
    router: Final = Router(model_list=[{"model_name": "chat", "litellm_params": dict(deployment)}])
    with respx.mock(assert_all_called=True) as mock:
        route: Final = mock.post(f"{GROQ_BASE}/responses").mock(return_value=httpx.Response(200, json=dict(RESPONSE)))
        await router.aresponses(model="chat", input="hi", api_base=GROQ_BASE)

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer deployment-openai-key"


def test_a_caller_endpoint_never_starts_a_chatgpt_login_for_a_deployment_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
    router: Final = Router(
        model_list=[{"model_name": "chat", "litellm_params": {"model": "chatgpt/gpt-5.4", "api_key": "relay-key"}}]
    )
    with respx.mock(assert_all_called=False) as mock:
        any_request: Final = mock.route().mock(return_value=httpx.Response(500))
        response: Final = router.completion(
            model="chat", messages=[{"role": "user", "content": "hi"}], api_base=GROQ_BASE, mock_response="hi"
        )

    assert response.choices[0].message.content == "hi"
    assert any_request.call_count == 0


MISTRAL_BASE: Final = "https://api.mistral.ai/v1"
DEEPINFRA_BASE: Final = "https://api.deepinfra.com/v1/openai"


def _embed(router: Router, base: str) -> object:
    return router.embedding(model="m", input="hi", api_base=base)


def _rerank(router: Router, base: str) -> object:
    return asyncio.run(router.arerank(model="m", query="q", documents=["a"], api_base=base))


def _image(router: Router, base: str) -> object:
    return router.image_generation(model="m", prompt="hi", api_base=base)


def _chat_as_openai(router: Router, base: str) -> object:
    return router.completion(
        model="m", messages=[{"role": "user", "content": "hi"}], api_base=base, custom_llm_provider="openai"
    )


def _sync_responses(router: Router, base: str) -> object:
    return router.responses(model="m", input="hi", api_base=base)


@pytest.mark.parametrize(
    ("model", "call", "base", "expected_bearer"),
    [
        ("text-embedding-3-small", _embed, MISTRAL_BASE, "env-mistral-key"),
        ("rerank-english-v3.0", _rerank, DEEPINFRA_BASE, "env-deepinfra-key"),
        ("gpt-image-1", _image, GROQ_BASE, "deployment-key"),
        ("gpt-5.4-mini", _chat_as_openai, GROQ_BASE, "deployment-key"),
        ("gpt-5.4-mini", _sync_responses, GROQ_BASE, "deployment-key"),
    ],
    ids=[
        "embedding-uses-the-endpoint-providers-env-key",
        "rerank-uses-the-endpoint-providers-env-key",
        "image-keeps-the-deployments-key",
        "a-named-provider-keeps-the-deployments-key",
        "sync-responses-keeps-the-deployments-key",
    ],
)
def test_each_call_type_with_a_caller_api_base_sends_the_key_its_provider_resolves(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    call: Callable[[Router, str], object],
    base: str,
    expected_bearer: str,
) -> None:
    for name, value in (
        ("OPENAI_API_KEY", "env-openai-key"),
        ("GROQ_API_KEY", "env-groq-key"),
        ("MISTRAL_API_KEY", "env-mistral-key"),
        ("DEEPINFRA_API_KEY", "env-deepinfra-key"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[{"model_name": "m", "litellm_params": {"model": model, "api_key": "deployment-key"}}],
        num_retries=0,
    )
    with respx.mock(assert_all_called=True) as mock:
        upstream: Final = mock.route().mock(return_value=httpx.Response(401, json={"error": {"message": "no"}}))
        with pytest.raises(litellm.AuthenticationError):
            call(router, base)

    assert {request.request.headers["authorization"] for request in upstream.calls} == {f"Bearer {expected_bearer}"}
