import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://ai.hips.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL_ID: Final = "deepseek-v4.1-flash"
_MODEL: Final = f"hips/{_MODEL_ID}"
_KEY: Final = "-".join(("hips", "unit", "test"))
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_hips",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _MODEL_ID,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from HIPS", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_HIPS_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("hips/"))
_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}


def test_hips_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)
    monkeypatch.delenv("HIPS_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_MODEL)

    assert (model, provider, api_key, api_base) == (_MODEL_ID, "hips", _KEY, _DEFAULT_API_BASE)


@pytest.mark.parametrize(
    ("explicit_api_base", "expected_api_base"),
    ((None, "https://hips.env.example/v1"), ("https://hips.explicit.example/v1", "https://hips.explicit.example/v1")),
)
def test_hips_api_base_prefers_the_explicit_value_then_env(
    monkeypatch: pytest.MonkeyPatch, explicit_api_base: str | None, expected_api_base: str
) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)
    monkeypatch.setenv("HIPS_API_BASE", "https://hips.env.example/v1")

    _, provider, _, api_base = get_llm_provider(model=_MODEL, api_base=explicit_api_base)

    assert (provider, api_base) == ("hips", expected_api_base)


def test_hips_api_base_routes_an_unprefixed_model_to_hips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)

    model, provider, api_key, _ = get_llm_provider(model=_MODEL_ID, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_MODEL_ID, "hips", _KEY)


def test_hips_chat_completion_sends_tools_and_reasoning_effort() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            tools=[_TOOL],
            tool_choice="auto",
            api_key=_KEY,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert body == {
        "model": _MODEL_ID,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
        "reasoning_effort": "high",
        "tools": [_TOOL],
        "tool_choice": "auto",
    }
    assert response.choices[0].message.content == "Hello from HIPS"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.parametrize(
    "refused",
    (
        {"modalities": ["text"]},
        {"prediction": {"type": "content", "content": "Hello"}},
        {"web_search_options": {}},
        {"prompt_cache_retention": "24h"},
        {"n": 2},
        {"store": True},
        {"service_tier": "flex"},
    ),
    ids=lambda refused: next(iter(refused)),
)
def test_hips_refuses_or_drops_what_the_api_does_not_accept(refused: Mapping[str, object]) -> None:
    messages: Final = [{"role": "user", "content": "Say hello"}]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.UnsupportedParamsError):
            litellm.completion(model=_MODEL, messages=messages, api_key=_KEY, **refused)
        assert route.call_count == 0

        litellm.completion(model=_MODEL, messages=messages, api_key=_KEY, drop_params=True, **refused)

    assert set(json.loads(route.calls.last.request.content)) == {"model", "messages"}


@pytest.mark.usefixtures("local_model_cost_map")
def test_hips_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key=_KEY
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_hips_responses_request_is_bridged_to_chat_completions() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_MODEL, input="Say hello", api_key=_KEY)

    body: Final = json.loads(route.calls.last.request.content)
    assert body == {"model": _MODEL_ID, "messages": [{"role": "user", "content": "Say hello"}]}
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from HIPS"


@pytest.mark.asyncio
async def test_hips_anthropic_messages_request_is_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MODEL, messages=[{"role": "user", "content": "Say hello"}], max_tokens=32, api_key=_KEY
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body == {"model": _MODEL_ID, "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 32}
    assert any(block.get("text") == "Hello from HIPS" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_hips_models_are_listed_for_the_provider_and_its_wildcard() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _MODEL in _HIPS_ROWS
    assert set(litellm.models_by_provider["hips"]) == _HIPS_ROWS
    assert set(get_known_models_from_wildcard("hips/*")) == _HIPS_ROWS


@pytest.fixture
def hips_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPS_API_KEY", _KEY)
    monkeypatch.delenv("HIPS_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-that-must-not-reach-hips")


def _png() -> io.BytesIO:
    image: Final = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    image.name = "a.png"
    return image


@pytest.mark.usefixtures("local_model_cost_map", "hips_env")
def test_hips_embedding_goes_to_the_embeddings_route_and_is_priced_per_token() -> None:
    model: Final = "hips/qwen3-embedding-8b"
    reply: Final = {
        "object": "list",
        "model": "qwen3-embedding-8b",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
        "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/embeddings").respond(200, json=reply)
        response: Final = litellm.embedding(model=model, input=["a"], dimensions=256)

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert (body["model"], body["input"], body["dimensions"]) == ("qwen3-embedding-8b", ["a"], 256)
    assert response._hidden_params["response_cost"] == pytest.approx(
        1000 * _COST_MAP_ROWS[model]["input_cost_per_token"]
    )


@pytest.mark.usefixtures("local_model_cost_map", "hips_env")
def test_hips_image_generation_is_priced_per_image() -> None:
    model: Final = "hips/flux-2-pro"
    reply: Final = {"created": 1, "data": [{"b64_json": "aGk="}, {"b64_json": "aGk="}]}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/images/generations").respond(200, json=reply)
        response: Final = litellm.image_generation(model=model, prompt="p", n=2, size="1024x1024")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert json.loads(request.content) == {"model": "flux-2-pro", "prompt": "p", "n": 2, "size": "1024x1024"}
    assert response._hidden_params["response_cost"] == pytest.approx(2 * _COST_MAP_ROWS[model]["output_cost_per_image"])


@pytest.mark.usefixtures("local_model_cost_map", "hips_env")
def test_hips_image_edit_sends_a_multipart_form_and_is_priced_per_image() -> None:
    model: Final = "hips/fibo-edit"
    reply: Final = {"created": 1, "data": [{"b64_json": "aGk="}]}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/images/edits").respond(200, json=reply)
        response: Final = litellm.image_edit(model=model, image=_png(), prompt="p")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="model"\r\n\r\nfibo-edit' in request.content
    assert b'name="prompt"\r\n\r\np' in request.content
    assert response._hidden_params["response_cost"] == pytest.approx(_COST_MAP_ROWS[model]["output_cost_per_image"])


@pytest.mark.usefixtures("hips_env")
def test_hips_image_edit_refuses_or_drops_quality() -> None:
    reply: Final = {"created": 1, "data": [{"b64_json": "aGk="}]}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/images/edits").respond(200, json=reply)
        with pytest.raises(litellm.UnsupportedParamsError):
            litellm.image_edit(model="hips/fibo-edit", image=_png(), prompt="p", quality="high")
        assert route.call_count == 0

        litellm.image_edit(model="hips/fibo-edit", image=_png(), prompt="p", quality="high", drop_params=True)

    assert b'name="quality"' not in route.calls.last.request.content


@pytest.mark.usefixtures("local_model_cost_map", "hips_env")
def test_hips_speech_is_priced_per_character() -> None:
    model: Final = "hips/kokoro-82m"
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/audio/speech").respond(
            200, content=b"ID3", headers={"content-type": "audio/mpeg"}
        )
        response: Final = litellm.speech(model=model, input="hello", voice="af_heart")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert json.loads(request.content) == {"model": "kokoro-82m", "input": "hello", "voice": "af_heart"}
    assert response._hidden_params["response_cost"] == pytest.approx(
        5 * _COST_MAP_ROWS[model]["input_cost_per_character"]
    )


@pytest.mark.usefixtures("local_model_cost_map", "hips_env")
def test_hips_transcription_is_priced_by_the_seconds_hips_bills() -> None:
    model: Final = "hips/whisper-large-v3"
    audio: Final = io.BytesIO(b"RIFF")
    audio.name = "a.wav"
    reply: Final = {"text": "hi", "usage": {"type": "duration", "seconds": 60}}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/audio/transcriptions").respond(200, json=reply)
        response: Final = litellm.transcription(model=model, file=audio)

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert b'name="model"\r\n\r\nwhisper-large-v3' in request.content
    assert response.text == "hi"
    assert response._hidden_params["response_cost"] == pytest.approx(
        60 * _COST_MAP_ROWS[model]["input_cost_per_second"]
    )
