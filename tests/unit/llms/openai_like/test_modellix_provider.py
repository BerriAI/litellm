"""Modellix public model catalog and Chat Completions compatibility."""

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
)

_TEST_KEY: Final = "<MODELLIX_API_KEY>"
_CHAT_URL: Final = "https://llm.modellix.ai/v1/chat/completions"
_MODEL: Final = "moonshot/kimi-k3.1-pro"
_MESSAGES: Final = [{"role": "user", "content": "Look up the greeting"}]
_REASONING_EFFORTS: Final = (
    ("moonshot/kimi-k3.1-pro", "low"),
    ("moonshot/kimi-k3.1-pro", "high"),
    ("moonshot/kimi-k3.1-pro", "max"),
    ("moonshot/kimi-k3", "low"),
    ("moonshot/kimi-k3", "high"),
    ("moonshot/kimi-k3", "max"),
    ("deepseek/deepseek-v4.1-flash", "none"),
    ("deepseek/deepseek-v4.1-flash", "low"),
    ("deepseek/deepseek-v4.1-flash", "high"),
    ("deepseek/deepseek-v4.1-flash", "max"),
)


@pytest.fixture(autouse=True)
def modellix_catalog(local_model_cost_map: None) -> Iterator[None]:
    """Read the model cards from this checkout, even with an older native wheel."""
    previous: Final = litellm.model_cost
    assert isinstance(install_model_cost_map(GetModelCostMap.read_local_model_cost_map_bytes()), ModelCostMapReloaded)
    yield
    litellm.install_known_models(previous)


@pytest.mark.parametrize(
    "model", [_MODEL, "~moonshot/kimi-latest", "zai/glm-4.7-flash", "deepseek/deepseek-v4.1-flash"]
)
def test_modellix_completion_sends_the_full_gateway_model_id(monkeypatch: pytest.MonkeyPatch, model: str):
    monkeypatch.setenv("MODELLIX_API_KEY", _TEST_KEY)
    tools: Final = [
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
    ]
    tool_call: Final = {"id": "call_lookup", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    assert "tools" in (litellm.get_supported_openai_params(model=f"modellix/{model}") or [])

    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200,
            json={
                "id": "chatcmpl-modellix",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "usage": {
                    "prompt_tokens": 250,
                    "completion_tokens": 10,
                    "total_tokens": 260,
                    "prompt_tokens_details": {"cached_tokens": 120, "cache_write_tokens": 30},
                },
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )
        response: Final = litellm.completion(model=f"modellix/{model}", messages=_MESSAGES, tools=tools, max_tokens=30)

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_TEST_KEY}"
    assert body["model"] == model
    assert body["max_tokens"] == 30
    assert body["tools"] == tools
    assert response.choices[0].message.tool_calls[0].function.name == "lookup"
    rates: Final = litellm.model_cost[f"modellix/{model}"]
    expected_cost: Final = (
        100 * rates["input_cost_per_token"]
        + 120 * rates["cache_read_input_token_cost"]
        + 30 * rates["cache_creation_input_token_cost"]
        + 10 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected_cost)


def test_modellix_lists_bundled_models_and_their_capabilities(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELLIX_API_KEY", _TEST_KEY)
    expected: Final = {key for key in litellm.model_cost if key.startswith("modellix/")}
    assert f"modellix/{_MODEL}" in expected
    assert set(litellm.get_valid_models(custom_llm_provider="modellix")) == expected
    assert expected <= set(litellm.get_valid_models())
    assert litellm.supports_video_input("modellix/~zai/glm-latest")
    assert litellm.supports_vision("modellix/~zai/glm-latest")
    for model, card in litellm.model_cost.items():
        if model not in expected:
            continue
        assert litellm.supports_video_input(model) == bool(card.get("supports_video_input"))
        assert litellm.utils.supports_none_reasoning_effort(model) == bool(card.get("supports_none_reasoning_effort"))


@pytest.mark.parametrize("model", [_MODEL, "moonshot/kimi-k3", "~moonshot/kimi-latest"])
def test_modellix_kimi_accepts_only_its_fixed_sampling_values(model: str):
    def sampling(temperature: float, top_p: float, drop: bool = False):
        return litellm.utils.get_optional_params(
            model=model, custom_llm_provider="modellix", temperature=temperature, top_p=top_p, drop_params=drop
        )

    fixed: Final = sampling(1.0, 0.95)
    assert fixed["temperature"] == 1.0
    assert fixed["top_p"] == 0.95
    with pytest.raises(litellm.UnsupportedParamsError):
        sampling(0.42, 0.8)
    dropped: Final = sampling(0.42, 0.95, True)
    assert "temperature" not in dropped
    assert dropped["top_p"] == 0.95
    with pytest.raises(litellm.UnsupportedParamsError):
        sampling(1.0, 0.8)
    dropped_top_p: Final = sampling(1.0, 0.8, True)
    assert "top_p" not in dropped_top_p
    assert dropped_top_p["temperature"] == 1.0


@pytest.mark.parametrize("model", ["deepseek/deepseek-v4.1-flash", "moonshot/future-chat-model"])
def test_modellix_other_models_keep_sampling_options(model: str):
    params: Final = litellm.utils.get_optional_params(
        model=model, custom_llm_provider="modellix", temperature=0.42, top_p=0.8
    )
    assert params["temperature"] == 0.42
    assert params["top_p"] == 0.8


@pytest.mark.parametrize(
    "model", ["moonshot/kimi-k2.7", "openai/gpt-6.2-sol", "google/gemini-4-neon", "~anthropic/claude-fable-latest"]
)
def test_modellix_models_without_sampling_reject_even_kimi_defaults(model: str):
    params: Final = {"model": model, "custom_llm_provider": "modellix", "temperature": 1.0, "top_p": 0.95}
    assert {"temperature", "top_p"}.isdisjoint(litellm.get_supported_openai_params(model=f"modellix/{model}") or [])
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.utils.get_optional_params(**params)
    assert {"temperature", "top_p"}.isdisjoint(litellm.utils.get_optional_params(**params, drop_params=True))


def test_modellix_effort_requires_a_level_the_catalog_declares():
    assert "reasoning_effort" not in (litellm.get_supported_openai_params(model="modellix/qwen/qwen3.7-plus") or [])
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.utils.get_optional_params(
            model="openai/gpt-6.2-sol", custom_llm_provider="modellix", reasoning_effort="none"
        )


def _chat_reply(model: str, usage: Mapping[str, object] | None = None) -> Mapping[str, object]:
    return {
        "id": "chatcmpl-modellix",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok", "reasoning_content": "reasoned"},
                "finish_reason": "stop",
            }
        ],
        **({"usage": usage} if usage is not None else {}),
    }


@contextmanager
def _chat_route(monkeypatch: pytest.MonkeyPatch, model: str) -> Iterator[respx.Route]:
    monkeypatch.setenv("MODELLIX_API_KEY", _TEST_KEY)
    with respx.mock() as upstream:
        yield upstream.post(_CHAT_URL).respond(200, json=_chat_reply(model))


@pytest.mark.parametrize(
    ("model", "limits", "sent"),
    [
        ("~zai/glm-latest", {"max_completion_tokens": 8}, {"max_tokens": 8}),
        ("zai/glm-4.7-flash", {"max_tokens": 6, "max_completion_tokens": 8}, {"max_tokens": 6}),
        ("deepseek/deepseek-v4.1-flash", {"max_completion_tokens": 8}, {"max_completion_tokens": 8}),
    ],
)
def test_modellix_forwards_the_documented_output_limit(
    monkeypatch: pytest.MonkeyPatch, model: str, limits: Mapping[str, int], sent: Mapping[str, int]
):
    with _chat_route(monkeypatch, model) as route:
        litellm.completion(model=f"modellix/{model}", messages=_MESSAGES, **limits)
    body: Final = json.loads(route.calls.last.request.content)
    assert {k: v for k, v in body.items() if k in {"max_tokens", "max_completion_tokens"}} == sent


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "lookup"}}])
def test_modellix_respects_the_models_forced_tool_choice_support(choice: str | Mapping[str, object]):
    def tool_choice(model: str, value: str | Mapping[str, object], drop: bool = False):
        return litellm.utils.get_optional_params(
            model=model, custom_llm_provider="modellix", tool_choice=value, drop_params=drop
        )

    model: Final = "~anthropic/claude-fable-latest"
    assert litellm.utils.supports_tool_choice(model=model, custom_llm_provider="modellix")
    assert tool_choice(model, "auto")["tool_choice"] == "auto"
    assert tool_choice(model, "none")["tool_choice"] == "none"
    with pytest.raises(litellm.UnsupportedParamsError):
        tool_choice(model, choice)
    assert "tool_choice" not in tool_choice(model, choice, drop=True)
    assert tool_choice("openai/gpt-6.2-sol", choice)["tool_choice"] == choice


@pytest.mark.parametrize(
    "model", ["openai/gpt-5.6-sol", "openai/gpt-5.6-luna", "openai/gpt-6.2-astra", "~openai/gpt-astra-latest"]
)
def test_modellix_advertises_and_forwards_required_tool_choice(model: str, monkeypatch: pytest.MonkeyPatch):
    route_model: Final = f"modellix/{model}"
    assert litellm.utils.supports_tool_choice(route_model)
    tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    with _chat_route(monkeypatch, model) as route:
        litellm.completion(model=route_model, messages=_MESSAGES, tools=[tool], tool_choice="required")
    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == model
    assert body["tool_choice"] == "required"


@pytest.mark.parametrize(
    ("model", "options"),
    [
        ("anthropic/claude-haiku-4.5", {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
        ("~anthropic/claude-haiku-latest", {"thinking": {"type": "adaptive"}}),
        ("zai/glm-4.7-flash", {"thinking": {"type": "disabled"}}),
        ("qwen/qwen4-max", {"extra_body": {"thinking_budget": 4096}}),
        ("qwen/qwen3.7-plus", {"extra_body": {"enable_thinking": False}}),
    ],
)
def test_modellix_sends_documented_thinking_controls(
    monkeypatch: pytest.MonkeyPatch, model: str, options: Mapping[str, Mapping[str, object]]
):
    with _chat_route(monkeypatch, model) as route:
        litellm.completion(model=f"modellix/{model}", messages=_MESSAGES, **options)
    body: Final = json.loads(route.calls.last.request.content)
    sent: Final = options.get("extra_body", options)
    assert {key: body[key] for key in sent} == sent


def test_modellix_toggle_only_model_declares_no_effort_levels():
    assert litellm.get_model_info("modellix/zai/glm-4.7-flash")["reasoning_effort_levels"] == []


@pytest.mark.asyncio
async def test_modellix_forwards_pdf_and_video_file_ids_on_both_chat_clients(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "google/gemini-3.7-flash"
    parts: Final = [
        {"type": "file", "file": {"file_id": "https://assets.example.test/guide.pdf"}},
        {"type": "file", "file": {"file_id": "https://assets.example.test/demo.mp4", "format": "video/mp4"}},
    ]
    pdf: Final = "data:application/pdf;base64,JVBERg=="
    inline: Final = {"type": "file", "file": {"file_id": pdf}}
    messages: Final = [{"role": "user", "content": [*parts, inline]}]
    with _chat_route(monkeypatch, model) as route:
        litellm.completion(model=f"modellix/{model}", messages=messages)
        await litellm.acompletion(model=f"modellix/{model}", messages=messages)
    converted: Final = {"type": "file", "file": {"file_data": pdf, "filename": "my_file.pdf"}}
    expected: Final = [{"role": "user", "content": [*parts, converted]}]
    assert [json.loads(call.request.content)["messages"] for call in route.calls] == [expected, expected]
    assert inline["file"] == {"file_id": pdf}


@pytest.mark.parametrize(
    ("model", "explicit"), [("~anthropic/claude-haiku-latest", True), ("deepseek/deepseek-v4.1-flash", False)]
)
def test_modellix_only_preserves_cache_control_for_models_with_explicit_caching(
    monkeypatch: pytest.MonkeyPatch, model: str, explicit: bool
):
    text_part: Final = {"type": "text", "text": "Use this reference"}
    marked: Final = {**text_part, "cache_control": {"type": "ephemeral"}}
    with _chat_route(monkeypatch, model) as route:
        response: Final = litellm.completion(
            model=f"modellix/{model}", messages=[{"role": "user", "content": [marked]}]
        )
    assert json.loads(route.calls.last.request.content)["messages"][0]["content"] == [marked if explicit else text_part]
    assert response.choices[0].message.reasoning_content == "reasoned"


def _cached_usage(prompt: int) -> Mapping[str, object]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": 7,
        "total_tokens": prompt + 7,
        "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 500},
    }


def _expected_cached_cost(model: str, prompt: int, threshold: int) -> float:
    row: Final = litellm.model_cost[f"modellix/{model}"]
    suffix: Final = f"_above_{threshold // 1000}k_tokens" if prompt > threshold else ""
    return (
        (prompt - 1500) * row[f"input_cost_per_token{suffix}"]
        + 1000 * row[f"cache_read_input_token_cost{suffix}"]
        + 500 * row[f"cache_creation_input_token_cost{suffix}"]
        + 7 * row[f"output_cost_per_token{suffix}"]
    )


@pytest.mark.parametrize(
    ("model", "threshold"),
    [
        ("~anthropic/claude-haiku-latest", 100_000),
        ("~xai/grok-latest", 200_000),
        ("~openai/gpt-sol-latest", 272_000),
    ],
)
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_modellix_bills_all_four_components_only_above_the_context_threshold(
    monkeypatch: pytest.MonkeyPatch, model: str, threshold: int, delta: int
):
    monkeypatch.setenv("MODELLIX_API_KEY", _TEST_KEY)
    prompt: Final = threshold + delta
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(200, json=_chat_reply(model, _cached_usage(prompt)))
        response: Final = litellm.completion(model=f"modellix/{model}", messages=_MESSAGES)
    expected: Final = _expected_cached_cost(model, prompt, threshold)
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_modellix_stream_preserves_reasoning_and_bills_cached_usage(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELLIX_API_KEY", _TEST_KEY)
    model: Final = "anthropic/claude-haiku-5.5"
    header: Final = {"id": "chatcmpl-modellix", "object": "chat.completion.chunk", "created": 1, "model": model}
    prompt: Final = 100_001
    frames: Final = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": "Thinking"}}]},
        {"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": _cached_usage(prompt)},
    ]
    events: Final = "".join(f"data: {json.dumps({**header, **frame})}\n\n" for frame in frames) + "data: [DONE]\n\n"
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(200, text=events, headers={"content-type": "text/event-stream"})
        stream: Final = litellm.completion(
            model=f"modellix/{model}", messages=_MESSAGES, stream=True, stream_options={"include_usage": True}
        )
        response: Final = litellm.stream_chunk_builder(chunks=list(stream), messages=_MESSAGES)
    assert response.choices[0].message.content == "Hello"
    assert response.choices[0].message.reasoning_content == "Thinking"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        _expected_cached_cost(model, prompt, 100_000)
    )


def test_modellix_reads_sampling_restrictions_from_the_current_catalog():
    model: Final = "moonshot/future-chat-model"
    original: Final = GetModelCostMap.read_local_model_cost_map_bytes()
    catalog: Final = json.loads(original)
    updated: Final = {**catalog, f"modellix/{model}": catalog[f"modellix/{_MODEL}"]}
    try:
        assert isinstance(install_model_cost_map(json.dumps(updated).encode()), ModelCostMapReloaded)
        with pytest.raises(litellm.UnsupportedParamsError):
            litellm.utils.get_optional_params(model=model, custom_llm_provider="modellix", top_p=0.8)
    finally:
        install_model_cost_map(original)


@pytest.mark.parametrize(("model", "reasoning_effort"), _REASONING_EFFORTS)
def test_modellix_completion_sends_the_caller_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, model: str, reasoning_effort: str
):
    assert "reasoning_effort" in (litellm.get_supported_openai_params(model=f"modellix/{model}") or [])

    with _chat_route(monkeypatch, model) as route:
        litellm.completion(model=f"modellix/{model}", messages=_MESSAGES, reasoning_effort=reasoning_effort)

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_TEST_KEY}"
    assert body["model"] == model
    assert body["reasoning_effort"] == reasoning_effort


def test_modellix_requires_its_own_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODELLIX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "<OPENAI_API_KEY>")
    assert litellm.validate_environment(f"modellix/{_MODEL}") == {
        "keys_in_environment": False,
        "missing_keys": ["MODELLIX_API_KEY"],
    }

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, json={})
        with pytest.raises(litellm.AuthenticationError, match="MODELLIX_API_KEY"):
            litellm.completion(model=f"modellix/{_MODEL}", messages=_MESSAGES)

    assert not route.called


@pytest.mark.parametrize(("model", "expected"), [("sarvam/sarvam-105b", "max"), ("sarvam-105b", "high")])
def test_modellix_catalog_does_not_change_sarvam_effort_lookup(model: str, expected: str):
    options: Final = litellm.utils.get_optional_params(
        model=model, custom_llm_provider="sarvam", reasoning_effort="max"
    )
    assert options["reasoning_effort"] == expected


@pytest.mark.parametrize("model", ["xai/grok-4.7", "~xai/grok-latest"])
@pytest.mark.parametrize(
    "option", [{"tool_choice": "required"}, {"web_search_options": {"search_context_size": "low"}}]
)
def test_modellix_grok_does_not_inherit_native_only_features(model: str, option: Mapping[str, object]):
    for supports in (
        litellm.utils.supports_tool_choice,
        litellm.utils.supports_response_schema,
        litellm.utils.supports_web_search,
    ):
        assert not supports(model=model, custom_llm_provider="modellix")
    params: Final = litellm.get_supported_openai_params(model=f"modellix/{model}") or []
    assert not {"tool_choice", "web_search_options"}.intersection(params)
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.utils.get_optional_params(model=model, custom_llm_provider="modellix", **option)
    kept: Final = litellm.utils.get_optional_params(
        model=model, custom_llm_provider="modellix", drop_params=True, **option
    )
    assert not option.keys() & kept.keys()


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            {"file_data": "data:application/pdf;base64,JVBERg=="},
            {"file_data": "data:application/pdf;base64,JVBERg==", "filename": "my_file.pdf"},
        ),
        (
            {"file_data": "data:application/pdf;base64,JVBERg==", "filename": "report.pdf"},
            {"file_data": "data:application/pdf;base64,JVBERg==", "filename": "report.pdf"},
        ),
        (
            {"file_url": "https://example.org/a.mp4?q=1"},
            {"file_id": "https://example.org/a.mp4?q=1", "format": "video/mp4"},
        ),
        (
            {"file_url": "https://example.org/clip.MOV?q=1"},
            {"file_id": "https://example.org/clip.MOV?q=1", "format": "video/quicktime"},
        ),
        (
            {"file_url": "https://example.org/clip.webm"},
            {"file_id": "https://example.org/clip.webm", "format": "video/webm"},
        ),
        ({"file_data": "data:video/mp4;base64,AAAA"}, {"file_id": "data:video/mp4;base64,AAAA", "format": "video/mp4"}),
        ({"file_url": "https://example.org/a.pdf"}, {"file_id": "https://example.org/a.pdf"}),
    ],
)
def test_modellix_responses_files(
    monkeypatch: pytest.MonkeyPatch, part: Mapping[str, str], expected: Mapping[str, str]
):
    model: Final = "google/gemini-3.7-flash"
    with _chat_route(monkeypatch, model) as route:
        litellm.responses(
            model=f"modellix/{model}", input=[{"role": "user", "content": [{"type": "input_file", **part}]}]
        )
    assert json.loads(route.calls.last.request.content)["messages"][0]["content"][0]["file"] == expected
