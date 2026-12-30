from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

from litellm import Router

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
