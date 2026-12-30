from collections.abc import Mapping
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
