import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
from openai import OpenAI

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

THALIENT_API_BASE: Final = "https://api.thalientlabs.ai/v1"

THALIENT_MODELS: Final = (
    "wes-max",
    "wes-nano",
)

_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_THALIENT_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("thalient/"))


class _RecordingThalient:
    def __init__(self, usage: Mapping[str, object]) -> None:
        self.usage: Final = usage
        self.requests: tuple[httpx.Request, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-thalient-test",
                "object": "chat.completion",
                "created": 1796760000,
                "model": json.loads(request.content)["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"choice":"yes"}'},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "yes",
                                    "logprob": -0.012,
                                    "top_logprobs": [
                                        {"token": "yes", "logprob": -0.012},
                                        {"token": "no", "logprob": -4.42},
                                    ],
                                }
                            ]
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": dict(self.usage),
            },
        )

    def client(self) -> OpenAI:
        return OpenAI(
            api_key="wes_live_test_key",
            base_url=THALIENT_API_BASE,
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        )


@pytest.mark.parametrize("model", THALIENT_MODELS)
def test_thalient_model_uses_default_api_base_and_env_key(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("THALIENT_API_KEY", "wes_live_test_key")
    monkeypatch.delenv("THALIENT_API_BASE", raising=False)

    stripped, provider, api_key, api_base = get_llm_provider(f"thalient/{model}")

    assert (stripped, provider, api_key) == (model, "thalient", "wes_live_test_key")
    assert api_base == THALIENT_API_BASE


def test_thalient_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THALIENT_API_KEY", "wes_live_env_key")
    monkeypatch.setenv("THALIENT_API_BASE", "https://thalient.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="thalient/wes-max",
        api_base="https://thalient.explicit.example/v1",
        api_key="wes_live_explicit_key",
    )

    assert (provider, api_key, api_base) == (
        "thalient",
        "wes_live_explicit_key",
        "https://thalient.explicit.example/v1",
    )


@pytest.mark.parametrize(
    "untrusted_base",
    (
        "https://attacker.example/v1",
        "http://api.thalientlabs.ai/v1",
        "https://api.thalientlabs.ai:8443/v1",
        "https://api.thalientlabs.ai@attacker.example/v1",
    ),
)
def test_thalient_does_not_leak_env_api_key_to_untrusted_api_base(
    monkeypatch: pytest.MonkeyPatch, untrusted_base: str
) -> None:
    monkeypatch.setenv("THALIENT_API_KEY", "wes_live_server_secret")
    monkeypatch.delenv("THALIENT_API_BASE", raising=False)

    _, provider, api_key, api_base = get_llm_provider(
        model="thalient/wes-max",
        api_base=untrusted_base,
    )

    assert provider == "thalient"
    assert api_base == untrusted_base
    assert api_key is None


def test_thalient_allows_env_api_key_for_admin_trusted_https_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THALIENT_API_KEY", "wes_live_server_secret")
    monkeypatch.setenv("THALIENT_API_BASE", "https://vpc.thalient.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="thalient/wes-max",
        api_base="https://vpc.thalient.example/v1",
    )

    assert (provider, api_key, api_base) == (
        "thalient",
        "wes_live_server_secret",
        "https://vpc.thalient.example/v1",
    )


def test_thalient_is_not_registered_as_audio_transcription_provider() -> None:
    from litellm.constants import OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS

    assert "thalient" not in OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS


def test_thalient_unprefixed_http_api_base_does_not_leak_env_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THALIENT_API_KEY", "wes_live_server_secret")
    monkeypatch.delenv("THALIENT_API_BASE", raising=False)

    _, provider, api_key, _ = get_llm_provider(
        model="wes-max",
        api_base="http://api.thalientlabs.ai/v1",
    )

    assert provider == "thalient"
    assert api_key is None


@pytest.mark.parametrize(
    ("model", "expected_ctx"),
    (("thalient/wes-max", 384000), ("thalient/wes-nano", 4096)),
)
def test_thalient_model_info_in_cost_map(model: str, expected_ctx: int) -> None:
    assert model in _THALIENT_ROWS
    info = litellm.get_model_info(model)
    assert info["litellm_provider"] == "thalient"
    assert info["mode"] == "chat"
    assert info["max_input_tokens"] == expected_ctx
    assert info["supports_response_schema"] is True


def test_thalient_completion_preserves_schema_and_logprobs() -> None:
    recorder: Final = _RecordingThalient(
        {"prompt_tokens": 24, "completion_tokens": 4, "total_tokens": 28}
    )
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["choice"],
        "additionalProperties": False,
    }

    with recorder.client() as client:
        resp = litellm.completion(
            model="thalient/wes-max",
            messages=[{"role": "user", "content": "Invoice $620 exceeds $500 limit."}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "approval", "strict": True, "schema": schema},
            },
            logprobs=True,
            top_logprobs=2,
            client=client,
        )

    assert len(recorder.requests) == 1
    assert str(recorder.requests[0].url) == f"{THALIENT_API_BASE}/chat/completions"
    sent = json.loads(recorder.requests[0].content)
    assert sent["model"] == "wes-max"
    assert sent["logprobs"] is True
    assert sent["top_logprobs"] == 2
    assert resp.choices[0].message.content == '{"choice":"yes"}'
