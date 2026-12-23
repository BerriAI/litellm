import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_API_BASE: Final = "https://api.tensorgrid.space/v1"
_MODEL: Final = "tensorgrid/deepseek-v4-pro"
_COMPLETION: Final = {
    "id": "chatcmpl_tensorgrid",
    "object": "chat.completion",
    "created": 1_797_000_000,
    "model": "deepseek-v4-pro",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_STREAM: Final = (
    "".join(
        f"data: {json.dumps({'id': 'c', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'deepseek-v4-pro', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n"
        for delta, finish in (({"role": "assistant", "content": "Hel"}, None), ({"content": "lo"}, None), ({}, "stop"))
    )
    + "data: [DONE]\n\n"
)
_ROWS: Final = json.loads((Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text())


def test_tensorgrid_uses_its_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TENSORGRID_API_KEY", "env-key")
    monkeypatch.delenv("TENSORGRID_API_BASE", raising=False)

    assert get_llm_provider(model=_MODEL) == ("deepseek-v4-pro", "tensorgrid", "env-key", _API_BASE)


def test_tensorgrid_explicit_credentials_win_over_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TENSORGRID_API_KEY", "env-key")
    monkeypatch.setenv("TENSORGRID_API_BASE", "https://env.example/v1")

    assert get_llm_provider(model=_MODEL)[2:] == ("env-key", "https://env.example/v1")
    assert get_llm_provider(model=_MODEL, api_base="https://own.example/v1", api_key="own-key")[2:] == (
        "own-key",
        "https://own.example/v1",
    )


def test_tensorgrid_model_ids_with_a_slash_keep_their_vendor_part():
    assert get_llm_provider(model="tensorgrid/openai/whisper-large-v3-turbo")[0] == "openai/whisper-large-v3-turbo"


def test_tensorgrid_chat_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "Hi"}], max_tokens=16, api_key="test-key"
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.calls.last.request.headers["authorization"] == "Bearer test-key"
    assert (body["model"], body["messages"]) == ("deepseek-v4-pro", [{"role": "user", "content": "Hi"}])
    assert response.choices[0].message.content == "Hello"


def test_tensorgrid_streaming():
    with respx.mock() as upstream:
        upstream.post(f"{_API_BASE}/chat/completions").respond(
            200, text=_STREAM, headers={"content-type": "text/event-stream"}
        )
        chunks: Final = list(
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "Hi"}], stream=True, api_key="k")
        )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Hello"


def test_tensorgrid_out_of_credit_is_a_permission_error_not_a_server_error():
    with respx.mock() as upstream:
        upstream.post(f"{_API_BASE}/chat/completions").respond(
            403, json={"error": {"message": "Insufficient credit", "type": "insufficient_quota"}}
        )
        with pytest.raises(litellm.PermissionDeniedError) as error:
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "Hi"}], api_key="k", num_retries=0)

    assert error.value.status_code == 403


@pytest.mark.usefixtures("local_model_cost_map")
def test_tensorgrid_cost_bills_cached_tokens_at_the_cached_rate():
    row: Final = _ROWS[_MODEL]
    with respx.mock() as upstream:
        upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_COMPLETION)
        response: Final = litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "Hi"}], api_key="k")

    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
