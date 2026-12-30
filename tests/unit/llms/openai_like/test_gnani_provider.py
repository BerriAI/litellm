import gzip
import json
import re
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

_MANGO_REPLY: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1,
    "model": "evon-v3.5",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "mango"}}],
}


def test_evon_chat_uses_gnani_credentials_and_returns_tool_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    function: Final = {"name": "get_time", "parameters": {"type": "object"}}
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "evon-v3.5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-time",
                                    "type": "function",
                                    "function": {"name": "get_time", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
        )
    )
    result: Final = litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "What time is it?"}],
        tools=[{"type": "function", "function": function}],
        reasoning_effort="none",
    )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer gnani-test-value"
    assert json.loads(request.content) == {
        "model": "evon-v3.5",
        "messages": [{"role": "user", "content": "What time is it?"}],
        "tools": [{"type": "function", "function": function}],
        "reasoning_effort": "none",
    }
    assert isinstance(result, litellm.ModelResponse)
    calls: Final = result.choices[0].message.tool_calls
    assert calls and calls[0].type == "function" and calls[0].function.name == "get_time"


@pytest.mark.parametrize(
    ("configured_base", "expected_url"),
    [
        ("https://gnani.example.test", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/chat/completions", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/chat/completions/", "https://gnani.example.test/v1/chat/completions"),
        ("https://gateway.example.test/gnani/chat/completions", "https://gateway.example.test/gnani/chat/completions"),
    ],
)
@pytest.mark.parametrize("from_env", [True, False])
@pytest.mark.parametrize("base_llm_http_handler", [True, False])
def test_evon_chat_calls_the_configured_gnani_url(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    configured_base: str,
    expected_url: str,
    from_env: bool,
    base_llm_http_handler: bool,
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(base_llm_http_handler).lower())
    if from_env:
        monkeypatch.setenv("GNANI_API_BASE", configured_base)
    else:
        monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post(expected_url).respond(json=_MANGO_REPLY)
    result: Final = litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Reply only with mango."}],
        api_base=None if from_env else configured_base,
    )
    assert route.called
    assert isinstance(result, litellm.ModelResponse)
    assert result.choices[0].message.content == "mango"


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        (None, "https://api.vachana.ai/v1/chat/completions"),
        ("https://gnani.example.test/v1/", "https://gnani.example.test/v1/chat/completions"),
        ("https://gnani.example.test/v1/chat/completions", "https://gnani.example.test/v1/chat/completions"),
        ("https://gateway.example.test/gnani/chat/completions", "https://gateway.example.test/gnani/chat/completions"),
    ],
)
def test_evon_chat_url_from_the_provider_config_carries_the_v1_path(api_base: str | None, expected_url: str) -> None:
    provider: Final = JSONProviderRegistry.get("gnani")
    assert provider is not None
    url: Final = create_config_class(provider)().get_complete_url(
        api_base=api_base, api_key=None, model="gnani/evon-v3.5", optional_params={}, litellm_params={}
    )
    assert url == expected_url


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("audio", {"voice": "alloy", "format": "wav"}),
        ("modalities", ["text", "audio"]),
        ("modalities", "text"),
    ],
)
def test_evon_chat_drops_settings_gnani_rejects_only_when_drop_params_is_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, param: str, value: dict[str, str] | list[str] | str
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    messages: Final = [{"role": "user", "content": "Reply only with mango."}]
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(model="gnani/evon-v3.5", messages=messages, **{param: value})
    assert not route.called
    litellm.completion(model="gnani/evon-v3.5", messages=messages, drop_params=True, temperature=0.2, **{param: value})
    assert json.loads(route.calls.last.request.content) == {
        "model": "evon-v3.5",
        "messages": messages,
        "temperature": 0.2,
    }


def test_evon_chat_modalities_error_names_the_list_gnani_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape('only accepts modalities=["text"]')):
        litellm.completion(
            model="gnani/evon-v3.5", messages=[{"role": "user", "content": "Reply only with mango."}], modalities="text"
        )


def test_evon_chat_forwards_the_text_only_modality_gnani_accepts(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.completion(
        model="gnani/evon-v3.5", messages=[{"role": "user", "content": "Reply only with mango."}], modalities=["text"]
    )
    assert json.loads(route.calls.last.request.content)["modalities"] == ["text"]


@pytest.mark.parametrize("function_tools", [[], [{"type": "function", "function": {"name": "get_time"}}]])
def test_evon_chat_sends_web_search_options_as_gnani_web_search_tool(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, function_tools: list[dict[str, object]]
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.completion(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Weather in Mumbai?"}],
        web_search_options={"search_context_size": "low"},
        **({"tools": function_tools} if function_tools else {}),
    )
    body: Final = json.loads(route.calls.last.request.content)
    assert "web_search_options" not in body
    assert body["tools"] == [*function_tools, {"type": "web_search"}]


def test_evon_responses_web_search_tool_reaches_gnani_web_search(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.responses(model="gnani/evon-v3.5", input="Weather in Mumbai?", tools=[{"type": "web_search"}])
    assert json.loads(route.calls.last.request.content)["tools"] == [{"type": "web_search"}]


def test_evon_anthropic_web_search_tool_reaches_gnani_web_search(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.anthropic.messages.create(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Weather in Mumbai?"}],
        max_tokens=64,
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
    )
    assert json.loads(route.calls.last.request.content)["tools"] == [{"type": "web_search"}]


_FORECAST_URL: Final = "https://weather.example/mumbai"
_RADAR_URL: Final = "https://radar.example/mumbai"
_SEARCH_ANSWER: Final = f"Mumbai is 33°C [1]({_FORECAST_URL}). Rain is unlikely [2], and [1]({_FORECAST_URL}) agrees [4]."
_SEARCH_REPLY: Final = {
    **_MANGO_REPLY,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": _SEARCH_ANSWER,
                "web_search": {
                    "queries": ["Mumbai weather"],
                    "sources": [
                        {"id": 1, "title": "Forecast", "url": _FORECAST_URL, "snippet": "33°C"},
                        {"id": 2, "title": "Radar", "url": _RADAR_URL, "snippet": "dry"},
                        {"id": 3, "title": "Uncited", "url": "https://uncited.example", "snippet": "n/a"},
                        {"id": 4, "title": "No link", "snippet": "n/a"},
                    ],
                    "remaining_today": 9,
                },
            },
        }
    ],
}
_CITED: Final = [
    (_FORECAST_URL, "Forecast", f"[1]({_FORECAST_URL})"),
    (_RADAR_URL, "Radar", "[2]"),
    (_FORECAST_URL, "Forecast", f"[1]({_FORECAST_URL})"),
]


@pytest.mark.parametrize("gzipped", [True, False])
@pytest.mark.parametrize("base_llm_http_handler", [True, False])
def test_evon_chat_returns_each_cited_web_search_source_as_a_url_citation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, base_llm_http_handler: bool, gzipped: bool
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(base_llm_http_handler).lower())
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(
        content=gzip.compress(json.dumps(_SEARCH_REPLY).encode()) if gzipped else json.dumps(_SEARCH_REPLY).encode(),
        headers={"content-type": "application/json", **({"content-encoding": "gzip"} if gzipped else {})},
    )
    message: Final = litellm.completion(
        model="gnani/evon-v3.5", messages=[{"role": "user", "content": "Weather in Mumbai?"}], web_search_options={}
    ).choices[0].message
    citations: Final = [annotation["url_citation"] for annotation in message.annotations]
    assert [
        (citation["url"], citation["title"], message.content[citation["start_index"] : citation["end_index"]])
        for citation in citations
    ] == _CITED


@pytest.mark.parametrize("base_llm_http_handler", [True, False])
def test_evon_responses_returns_each_cited_web_search_source_as_a_url_citation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, base_llm_http_handler: bool
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(base_llm_http_handler).lower())
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_SEARCH_REPLY)
    response: Final = litellm.responses(
        model="gnani/evon-v3.5", input="Weather in Mumbai?", tools=[{"type": "web_search"}]
    )
    text: Final = next(item for item in response.output if item.type == "message").content[0]
    assert [
        (annotation.url, annotation.title, text.text[annotation.start_index : annotation.end_index])
        for annotation in text.annotations
    ] == _CITED


_GET_TIME: Final = {"type": "function", "function": {"name": "get_time"}}


@pytest.mark.parametrize(
    ("tools", "tool_choice"),
    [
        ([_GET_TIME], "required"),
        ([_GET_TIME], {"type": "function", "function": {"name": "get_time"}}),
        ([{"type": "function", "function": {"name": "search"}}], "auto"),
    ],
)
def test_evon_chat_web_search_that_conflicts_with_the_tools_is_dropped_only_when_drop_params_is_set(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[dict[str, object]],
    tool_choice: str | dict[str, object],
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    request: Final = {
        "model": "gnani/evon-v3.5",
        "messages": [{"role": "user", "content": "What time is it in Mumbai?"}],
        "tools": tools,
        "tool_choice": tool_choice,
        "web_search_options": {},
    }
    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        litellm.completion(**request)
    assert not route.called
    litellm.completion(**request, drop_params=True)
    body: Final = json.loads(route.calls.last.request.content)
    assert (body["tools"], body["tool_choice"]) == (tools, tool_choice)


@pytest.mark.parametrize("tool_choice", [{"type": "tool", "name": "web_search"}, {"type": "any"}])
def test_evon_anthropic_forced_web_search_reaches_gnani_as_its_web_search_tool(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tool_choice: dict[str, str]
) -> None:
    monkeypatch.setenv("GNANI_API_KEY", "gnani-test-value")
    monkeypatch.delenv("GNANI_API_BASE", raising=False)
    route: Final = respx_mock.post("https://api.vachana.ai/v1/chat/completions").respond(json=_MANGO_REPLY)
    litellm.anthropic.messages.create(
        model="gnani/evon-v3.5",
        messages=[{"role": "user", "content": "Weather in Mumbai?"}],
        max_tokens=64,
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
        tool_choice=tool_choice,
    )
    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == [{"type": "web_search"}]
    assert "tool_choice" not in body
