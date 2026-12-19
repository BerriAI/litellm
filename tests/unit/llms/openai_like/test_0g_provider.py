import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm._version import version as litellm_version
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.proxy.public_endpoints import router

_DEFAULT_API_BASE: Final = "https://router-api.0g.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_MESSAGES_MODEL: Final = "0g/claude-haiku-5.5"
_CHAT_ONLY_MODEL: Final = "0g/gemini-3.6-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_0g",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from 0G", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_0G_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("0g/"))


def test_0g_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "0g-test-key")
    monkeypatch.delenv("ZG_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="0g/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "glm-5.3-flash"
    assert provider == "0g"
    assert api_key == "0g-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_0g_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "0g-env-key")
    monkeypatch.setenv("ZG_API_BASE", "https://0g.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="0g/glm-5.3-flash",
        custom_llm_provider=None,
        api_base="https://0g.internal.example/v1",
        api_key="0g-explicit-key",
    )

    assert provider == "0g"
    assert api_key == "0g-explicit-key"
    assert api_base == "https://0g.internal.example/v1"


def test_0g_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "0g-env-key")
    monkeypatch.setenv("ZG_API_BASE", "https://0g.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="0g/glm-5.3-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "0g"
    assert api_base == "https://0g.env.example/v1"


def test_0g_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZG_API_KEY", "0g-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="glm-5.3-flash",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "glm-5.3-flash"
    assert provider == "0g"
    assert api_key == "0g-env-key"
    assert api_base == _DEFAULT_API_BASE


def test_0g_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("0g/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("0g/a-model-not-in-the-cost-map") is True


def test_0g_add_model_form_defaults_resolve_to_a_priced_0g_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ZG_API_BASE", raising=False)
    app: Final = FastAPI()
    app.include_router(router)
    providers: Final = TestClient(app).get("/public/providers/fields").json()

    zerog: Final = next(provider for provider in providers if provider["litellm_provider"] == "0g")
    fields: Final = {field["key"]: field for field in zerog["credential_fields"]}
    placeholder: Final = zerog["default_model_placeholder"]
    _, provider, _, api_base = get_llm_provider(model=placeholder)

    assert provider == "0g"
    assert api_base == fields["api_base"]["placeholder"]
    assert _COST_MAP_ROWS[placeholder]["litellm_provider"] == "0g"
    assert fields["api_key"]["required"] is True
    assert fields["api_key"]["field_type"] == "password"


@pytest.mark.parametrize("reasoning_effort", ["low", "high"])
def test_0g_chat_completion_request(reasoning_effort: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LITELLM_USER_AGENT", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="0g/glm-5.3-flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="0g-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer 0g-test-key"
    assert request.headers["user-agent"].startswith(f"litellm/{litellm_version} Python/")
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from 0G"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_0g_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="0g/glm-5.3-flash",
            input="Say hello",
            api_key="0g-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer 0g-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from 0G"


@pytest.mark.asyncio
async def test_0g_anthropic_messages_for_a_chat_only_model_are_bridged_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_ONLY_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="0g-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer 0g-test-key"
    assert body["model"] == _CHAT_ONLY_MODEL.removeprefix("0g/")
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from 0G" for block in response["content"])


def _message(trace: Mapping[str, object] | None, usage: Mapping[str, object]) -> dict[str, object]:
    return {
        "id": "msg_0g",
        "type": "message",
        "role": "assistant",
        "model": _MESSAGES_MODEL.removeprefix("0g/"),
        "content": [{"type": "text", "text": "Hello from 0G"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
        **({"x_0g_trace": trace} if trace is not None else {}),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    (_MESSAGES_MODEL, "0g/claude-sonnet-9.1-preview", "0g/glm-5.3-flash"),
    ids=("listed_claude", "claude_released_after_the_json", "listed_non_claude"),
)
async def test_0g_anthropic_messages_for_a_claude_model_reach_0g_messages_with_their_cache_hints(
    monkeypatch: pytest.MonkeyPatch, model: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    system: Final = [{"type": "text", "text": "A long shared context", "cache_control": {"type": "ephemeral"}}]
    usage: Final = {"input_tokens": 12, "output_tokens": 17, "cache_read_input_tokens": 4096}
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(200, json=_message(None, usage))
        response: Final = await litellm.anthropic.messages.acreate(
            model=model,
            system=system,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="0g-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer 0g-test-key"
    assert body["model"] == model.removeprefix("0g/")
    assert body["system"] == system
    assert response["usage"]["cache_read_input_tokens"] == 4096


async def _sent_and_received(
    stream: bool, **request: object
) -> tuple[httpx.Request, Mapping[str, object] | tuple[Mapping[str, object], ...]]:
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).mock(return_value=_messages_reply(None, stream))
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MESSAGES_MODEL, max_tokens=32, stream=stream, api_key="0g-test-key", **request
        )
        received: Final = b"".join([part async for part in response]) if stream else b""
    events: Final = tuple(json.loads(line[6:]) for line in received.splitlines() if line.startswith(b"data: "))
    return route.calls.last.request, events if stream else response


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
@pytest.mark.parametrize(
    ("global_drop_params", "request_drop_params", "sent_thinking"),
    [
        pytest.param(False, None, {"type": "adaptive", "display": "updates"}, id="without_drop_params"),
        pytest.param(False, False, {"type": "adaptive", "display": "updates"}, id="request_turns_drop_params_off"),
        pytest.param(False, True, {"type": "adaptive"}, id="request_drop_params"),
        pytest.param(True, None, {"type": "adaptive"}, id="global_drop_params"),
    ],
)
async def test_0g_claude_code_default_request_drops_display_updates_only_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    global_drop_params: bool,
    request_drop_params: bool | None,
    sent_thinking: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)

    request, _ = await _sent_and_received(
        stream,
        messages=[{"role": "user", "content": "Say hello"}],
        thinking={"type": "adaptive", "display": "updates"},
        context_management={"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        extra_headers={
            "anthropic-beta": "claude-code-20250219,context-management-2025-06-27,thinking-display-updates-2026-08-18"
        },
        **({} if request_drop_params is None else {"drop_params": request_drop_params}),
    )

    body: Final = json.loads(request.content)
    assert "context_management" not in body
    assert body["thinking"] == sent_thinking
    assert request.headers["anthropic-beta"] == "claude-code-20250219"


def _tool_turn(tool_use_id: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": "read", "input": {}}]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": f"{tool_use_id} " + "x" * 200}],
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
async def test_0g_context_management_edits_run_in_the_gateway_and_are_reported_back(
    monkeypatch: pytest.MonkeyPatch, stream: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())

    request, received = await _sent_and_received(
        stream,
        messages=[{"role": "user", "content": "Read both files"}, *_tool_turn("toolu_old"), *_tool_turn("toolu_new")],
        tools=[{"name": "read", "description": "Read a file", "input_schema": {"type": "object"}}],
        context_management={
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "tool_uses", "value": 1},
                    "keep": {"type": "tool_uses", "value": 1},
                }
            ]
        },
    )

    body: Final = json.loads(request.content)
    results: Final = {
        block["tool_use_id"]: block["content"]
        for message in body["messages"][1:]
        for block in message["content"]
        if block["type"] == "tool_result"
    }
    reported: Final = (
        next(event for event in received if event["type"] == "message_delta")
        if isinstance(received, tuple)
        else received
    )
    assert "context_management" not in body
    assert results["toolu_old"] == "[Cleared by context management]"
    assert results["toolu_new"].startswith("toolu_new ")
    assert [(edit["type"], edit["cleared_tool_uses"]) for edit in reported["context_management"]["applied_edits"]] == [
        ("clear_tool_uses_20250919", 1)
    ]


_MISSING_KEY_CALLS: Final = {
    "chat": lambda: litellm.completion(model="0g/glm-5.3-flash", messages=[{"role": "user", "content": "hi"}]),
    "text_completion": lambda: litellm.text_completion(model="0g/glm-5.3-flash", prompt="hi"),
    "responses": lambda: litellm.responses(model="0g/glm-5.3-flash", input="hi"),
}


@pytest.mark.parametrize("openai_key", [None, "openai-key-not-for-0g"])
@pytest.mark.parametrize("call", list(_MISSING_KEY_CALLS))
def test_0g_missing_key_never_falls_back_to_openai_key(
    call: str, openai_key: str | None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ZG_API_KEY", raising=False)
    monkeypatch.setenv("OG_API_KEY", "old-name-not-read")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    if openai_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", openai_key)

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route(host="router-api.0g.ai").respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError) as excinfo:
            _MISSING_KEY_CALLS[call]()

    assert route.call_count == 0
    assert "ZG_API_KEY" in str(excinfo.value)
    assert "0G_API_KEY" not in str(excinfo.value)


def test_0g_keyless_messages_call_never_sends_the_openai_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ZG_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-not-for-0g")
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())

    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "missing API key"}}
        )
        with pytest.raises(litellm.AuthenticationError):
            asyncio.run(
                litellm.anthropic.messages.acreate(
                    model=_MESSAGES_MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=8
                )
            )

    sent: Final = route.calls.last.request.headers
    assert "openai-key-not-for-0g" not in " ".join(sent.values())
    assert "authorization" not in sent
    assert "x-api-key" not in sent


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_chat_cost_uses_the_cost_map_row():
    row: Final = _COST_MAP_ROWS["0g/glm-5.3-flash"]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="0g/glm-5.3-flash", messages=[{"role": "user", "content": "Say hello"}], api_key="0g-test-key"
        )

    expected: Final = 4 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert expected > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_chat_cost_bills_cache_writes_at_the_cache_write_rate():
    row: Final = _COST_MAP_ROWS["0g/claude-opus-5.5"]
    completion: Final = {
        **_CHAT_COMPLETION,
        "model": "claude-opus-5.5",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "cache_creation_input_tokens": 4,
        },
    }
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=completion)
        response: Final = litellm.completion(
            model="0g/claude-opus-5.5", messages=[{"role": "user", "content": "Say hello"}], api_key="0g-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_creation_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_creation_input_token_cost"] > row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def _cost_of_0g_usage(model: str, prompt: int, cached: int, written: int) -> float:
    usage: Final = {
        "prompt_tokens": prompt,
        "completion_tokens": 10,
        "total_tokens": prompt + 10,
        "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written, "cache_creation_tokens": written},
    }
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json={**_CHAT_COMPLETION, "model": model.removeprefix("0g/"), "usage": usage}
        )
        response: Final = litellm.completion(
            model=model, messages=[{"role": "user", "content": "Say hello"}], api_key="0g-test-key"
        )
    return litellm.completion_cost(completion_response=response)


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_cached_prompt_tokens_cost_the_cache_read_rate():
    row: Final = _COST_MAP_ROWS["0g/deepseek-v4-flash"]
    # 0G lists a cached_prompt price for deepseek-v4-flash at https://router-api.0g.ai/v1/providers (2026-12-16)
    expected: Final = (
        200 * row["input_cost_per_token"]
        + 800 * row["cache_read_input_token_cost"]
        + 10 * row["output_cost_per_token"]
    )

    assert _cost_of_0g_usage("0g/deepseek-v4-flash", prompt=1000, cached=800, written=0) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_long_prompt_bills_every_token_kind_at_its_tier():
    row: Final = _COST_MAP_ROWS["0g/gpt-6-luna"]
    # 0G lists gpt-6-luna's tiered_pricing and cache_write at https://router-api.0g.ai/v1/providers (2026-12-16)
    tier: Final = row["tiered_pricing"][-1]
    prompt: Final = tier["range"][0] + 100_000
    expected: Final = (
        (prompt - 250_000) * tier["input_cost_per_token"]
        + 200_000 * tier["cache_read_input_token_cost"]
        + 50_000 * tier["cache_creation_input_token_cost"]
        + 10 * tier["output_cost_per_token"]
    )

    assert len(row["tiered_pricing"]) > 1
    assert _cost_of_0g_usage("0g/gpt-6-luna", prompt=prompt, cached=200_000, written=50_000) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", sorted(name for name in _0G_ROWS if "supports_reasoning" not in _COST_MAP_ROWS[name])[:3])
def test_0g_row_without_a_reasoning_flag_still_sends_reasoning_effort(model: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort="high",
            api_key="0g-test-key",
        )

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "high"


_TOOLS: Final = (
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}},
)


def _sent_with_tools(model: str, **request: object) -> Mapping[str, object]:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            tools=list(_TOOLS),
            tool_choice="auto",
            api_key="0g-test-key",
            **request,
        )
    return json.loads(route.calls.last.request.content)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["0g/gemini-3.1-pro-preview", "0g/glm-5.3-flash"])
def test_0g_row_sends_tools(model: str):
    body: Final = _sent_with_tools(model)

    assert body["tools"] == list(_TOOLS)
    assert body["tool_choice"] == "auto"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["0g/glm-5", "0g/gpt-6-luna"])
def test_0g_model_without_tools_drops_them_under_drop_params_and_refuses_them_otherwise(model: str):
    body: Final = _sent_with_tools(model, drop_params=True)

    assert "tools" not in body
    assert "tool_choice" not in body
    with pytest.raises(litellm.UnsupportedParamsError):
        _sent_with_tools(model)


@pytest.mark.usefixtures("local_model_cost_map")
def test_0g_wildcard_lists_every_0g_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _0G_ROWS
    assert set(get_known_models_from_wildcard("0g/*")) == _0G_ROWS


class _CostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: list[float | None] = []  # mutable-ok: test probe accumulates logged costs

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook signature
        self.costs.append(kwargs.get("response_cost"))


async def _logged_cost(recorder: _CostRecorder, calls: int) -> float | None:
    for _ in range(100):
        if len(recorder.costs) >= calls:
            return recorder.costs[-1]
        await asyncio.sleep(0.05)
    raise AssertionError("success callback never ran")


def _trace(total_cost_usd_micro: object) -> dict[str, object]:
    return {
        "request_id": "req_0g",
        "provider_identity": "anonymous1",
        "billing": {
            "currency": "usd",
            "input_cost": "4",
            "output_cost": "120",
            "total_cost": total_cost_usd_micro,
            "total_cost_usd_micro": total_cost_usd_micro,
        },
    }


def _traced(trace: Mapping[str, object] | None) -> Mapping[str, object]:
    return {"x_0g_trace": trace} if trace is not None else {}


def _sse(*events: Mapping[str, object]) -> httpx.Response:
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def _chat_reply(trace: Mapping[str, object] | None, stream: bool) -> httpx.Response:
    if not stream:
        return httpx.Response(200, json={**_CHAT_COMPLETION, **_traced(trace)})
    chunk: Final = {"id": "chatcmpl_0g", "object": "chat.completion.chunk", "created": 1_790_000_000, "model": "m"}
    return _sse(
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello from 0G"}}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": _CHAT_COMPLETION["usage"], **_traced(trace)},
    )


def _messages_reply(trace: Mapping[str, object] | None, stream: bool) -> httpx.Response:
    usage: Final = {"input_tokens": 12, "output_tokens": 17}
    if not stream:
        return httpx.Response(200, json=_message(trace, usage))
    started: Final = {**_message(None, {**usage, "output_tokens": 0}), "content": [], "stop_reason": None}
    text_block: Final = {"type": "text", "text": ""}
    events: Final = (
        ("message_start", {"type": "message_start", "message": started}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": text_block}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage, **_traced(trace)},
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    body: Final = "".join(f"event: {name}\ndata: {json.dumps(event)}\n\n" for name, event in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


async def _spend(recorder: _CostRecorder, path: str, stream: bool, trace: Mapping[str, object] | None) -> float | None:
    calls: Final = len(recorder.costs) + 1
    with respx.mock() as upstream:
        if path == "messages":
            upstream.post(_MESSAGES_URL).mock(return_value=_messages_reply(trace, stream))
        else:
            upstream.post(_CHAT_COMPLETIONS_URL).mock(return_value=_chat_reply(trace, stream))
        if path == "chat":
            chat: Final = await litellm.acompletion(
                model="0g/glm-5.3-flash", messages=[{"role": "user", "content": "hi"}], stream=stream, api_key="k"
            )
            if stream:
                _ = [chunk async for chunk in chat]
        elif path == "text_completion":
            completion: Final = await litellm.atext_completion(
                model="0g/glm-5.3-flash", prompt="hi", stream=stream, api_key="k"
            )
            if stream:
                _ = [chunk async for chunk in completion]
        elif path == "responses":
            reply: Final = await litellm.aresponses(model="0g/glm-5.3-flash", input="hi", stream=stream, api_key="k")
            if stream:
                _ = [event async for event in reply]
        else:
            message: Final = await litellm.anthropic.messages.acreate(
                model=_MESSAGES_MODEL if path == "messages" else _CHAT_ONLY_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=32,
                stream=stream,
                api_key="k",
            )
            if stream:
                _ = [part async for part in message]
    return await _logged_cost(recorder, calls)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
@pytest.mark.parametrize("path", ("chat", "text_completion", "responses", "messages_through_chat", "messages"))
async def test_0g_spend_is_the_charge_0g_reports_for_the_provider_that_served_it(
    monkeypatch: pytest.MonkeyPatch, path: str, stream: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    row_price: Final = await _spend(recorder, path, stream, trace=None)
    assert row_price is not None and row_price > 0
    charge_micro: Final = round(row_price * 1_000_000) + 250

    assert await _spend(recorder, path, stream, trace=_trace(str(charge_micro))) == pytest.approx(
        charge_micro / 1_000_000
    )


class _SyncAndAsyncCostRecorder(_CostRecorder):
    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook signature
        self.costs.append(kwargs.get("response_cost"))


def _streamed_chat_reply(shape: str, trace: Mapping[str, object]) -> httpx.Response:
    if shape == "joined":
        return _chat_reply(trace, stream=True)
    chunk: Final = {"id": "chatcmpl_0g", "object": "chat.completion.chunk", "created": 1_790_000_000, "model": "m"}
    return _sse(
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello from 0G"}}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": _CHAT_COMPLETION["usage"]},
        {**chunk, "choices": [], **_traced(trace)},
    )


async def _received_chunks(kind: str, mode: str, include_usage: bool) -> tuple[object, ...]:
    request: Final = {
        "model": "0g/glm-5.3-flash",
        "stream": True,
        "api_key": "k",
        **({"stream_options": {"include_usage": True}} if include_usage else {}),
    }
    if kind == "chat":
        chat_request: Final = {**request, "messages": [{"role": "user", "content": "hi"}]}
        if mode == "sync":
            return tuple(litellm.completion(**chat_request))
        return tuple([chunk async for chunk in await litellm.acompletion(**chat_request)])
    text_request: Final = {**request, "prompt": "hi"}
    if mode == "sync":
        return tuple(litellm.text_completion(**text_request))
    return tuple([chunk async for chunk in await litellm.atext_completion(**text_request)])


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("include_usage", (False, True), ids=("plain", "include_usage"))
@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("kind", ("chat", "text_completion"))
@pytest.mark.parametrize("shape", ("joined", "split"))
async def test_0g_streamed_spend_is_the_charge_0g_reports_in_its_own_trailing_chunk(
    monkeypatch: pytest.MonkeyPatch, shape: str, kind: str, mode: str, include_usage: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _SyncAndAsyncCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).mock(return_value=_streamed_chat_reply(shape, _trace("777")))
        received: Final = await _received_chunks(kind, mode, include_usage)

    assert await _logged_cost(recorder, 1) == pytest.approx(777 / 1_000_000)
    if not include_usage:
        assert [chunk for chunk in received if not chunk.choices or getattr(chunk, "usage", None) is not None] == []


async def _returned(path: str) -> object:
    if path == "chat":
        return await litellm.acompletion(
            model="0g/glm-5.3-flash", messages=[{"role": "user", "content": "hi"}], api_key="k"
        )
    if path == "text_completion":
        return await litellm.atext_completion(model="0g/glm-5.3-flash", prompt="hi", api_key="k")
    return await litellm.aresponses(model="0g/glm-5.3-flash", input="hi", api_key="k")


async def _returned_cost(path: str, trace: Mapping[str, object] | None) -> float:
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).mock(return_value=_chat_reply(trace, stream=False))
        returned: Final = await _returned(path)
    return litellm.completion_cost(completion_response=returned)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("path", ("chat", "text_completion", "responses"))
async def test_0g_returned_response_is_priced_at_the_charge_0g_reports(monkeypatch: pytest.MonkeyPatch, path: str):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    row_price: Final = await _returned_cost(path, trace=None)
    assert row_price > 0
    charge_micro: Final = round(row_price * 1_000_000) + 250

    assert await _returned_cost(path, trace=_trace(str(charge_micro))) == pytest.approx(charge_micro / 1_000_000)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("total_cost_usd_micro", ("not-a-number", "-40", "nan", "inf", True, None))
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
@pytest.mark.parametrize("path", ("chat", "text_completion", "messages"))
async def test_0g_unusable_charge_falls_back_to_the_cost_map_row(
    monkeypatch: pytest.MonkeyPatch, path: str, stream: bool, total_cost_usd_micro: object
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    row_price: Final = await _spend(recorder, path, stream, trace=None)

    assert await _spend(recorder, path, stream, trace=_trace(total_cost_usd_micro)) == pytest.approx(row_price)


_EMBEDDING_MODEL: Final = "0g/qwen3-embedding-8b"
_EMBEDDING: Final = {
    "object": "list",
    "model": "qwen3-embedding-8b",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}


async def _embedding_cost(mode: str, trace: Mapping[str, object] | None) -> float:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/embeddings").respond(200, json={**_EMBEDDING, **_traced(trace)})
        returned: Final = (
            litellm.embedding(model=_EMBEDDING_MODEL, input="hi", api_key="k")
            if mode == "sync"
            else await litellm.aembedding(model=_EMBEDDING_MODEL, input="hi", api_key="k")
        )
    assert route.call_count == 1
    return litellm.completion_cost(completion_response=returned)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_0g_embedding_is_priced_at_the_charge_0g_reports(monkeypatch: pytest.MonkeyPatch, mode: str):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())

    assert await _embedding_cost(mode, trace=None) == pytest.approx(
        3 * _COST_MAP_ROWS[_EMBEDDING_MODEL]["input_cost_per_token"]
    )
    assert await _embedding_cost(mode, trace=_trace("1")) == pytest.approx(1 / 1_000_000)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_0g_image_generation_is_priced_at_the_charge_0g_reports(monkeypatch: pytest.MonkeyPatch, mode: str):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    body: Final = {"created": 1_790_000_000, "data": [{"b64_json": "aGk="}], **_traced(_trace("8800"))}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/images/generations").respond(200, json=body)
        returned: Final = (
            litellm.image_generation(model="0g/z-image-turbo", prompt="a cat", api_key="k")
            if mode == "sync"
            else await litellm.aimage_generation(model="0g/z-image-turbo", prompt="a cat", api_key="k")
        )

    assert route.call_count == 1
    assert returned._hidden_params["response_cost"] == pytest.approx(8800 / 1_000_000)


async def _spend_on(recorder: _CostRecorder, surface: str, trace: Mapping[str, object]) -> float | None:
    if not surface.endswith(("embedding", "image", "image_generation")):
        return await _spend(recorder, surface.removesuffix("_stream"), surface.endswith("_stream"), trace)
    calls: Final = len(recorder.costs) + 1
    with respx.mock() as upstream:
        if surface.endswith("embedding"):
            upstream.post(f"{_DEFAULT_API_BASE}/embeddings").respond(200, json={**_EMBEDDING, **_traced(trace)})
            _ = (
                litellm.embedding(model=_EMBEDDING_MODEL, input="hi", api_key="k")
                if surface == "embedding"
                else await litellm.aembedding(model=_EMBEDDING_MODEL, input="hi", api_key="k")
            )
        else:
            image: Final = {"created": 1_790_000_000, "data": [{"b64_json": "aGk="}], **_traced(trace)}
            upstream.post(f"{_DEFAULT_API_BASE}/images/generations").respond(200, json=image)
            _ = (
                litellm.image_generation(model="0g/z-image-turbo", prompt="a cat", api_key="k")
                if surface == "image"
                else await litellm.aimage_generation(model="0g/z-image-turbo", prompt="a cat", api_key="k")
            )
    return await _logged_cost(recorder, calls)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("setting", "value", "factor"),
    (("cost_margin_config", {"0g": 0.2}, 1.2), ("cost_discount_config", {"0g": 0.1}, 0.9)),
    ids=("margin", "discount"),
)
@pytest.mark.parametrize(
    "surface",
    (
        "chat",
        "chat_stream",
        "text_completion",
        "responses_stream",
        "messages_through_chat",
        "messages",
        "messages_stream",
        "embedding",
        "aembedding",
        "image",
        "aimage_generation",
    ),
)
async def test_0g_charge_takes_the_operator_discount_and_margin_on_every_surface(
    monkeypatch: pytest.MonkeyPatch, surface: str, setting: str, value: Mapping[str, float], factor: float
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, setting, value)
    recorder: Final = _SyncAndAsyncCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    assert await _spend_on(recorder, surface, _trace("8800")) == pytest.approx(8800 / 1_000_000 * factor)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
async def test_0g_speech_and_transcription_spend_comes_from_their_rows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    transcript: Final = {"text": "hi", "usage": {"type": "duration", "seconds": 3}}
    with respx.mock() as upstream:
        upstream.post(f"{_DEFAULT_API_BASE}/audio/speech").respond(200, content=b"ID3audio")
        upstream.post(f"{_DEFAULT_API_BASE}/audio/transcriptions").respond(200, json=transcript)
        _ = await litellm.aspeech(model="0g/eleven_flash_v2_5", input="hello", voice="v", api_key="k")
        speech_cost: Final = await _logged_cost(recorder, 1)
        _ = await litellm.atranscription(model="0g/whisper-large-v3", file=("a.mp3", b"ID3audio"), api_key="k")
        transcription_cost: Final = await _logged_cost(recorder, 2)

    assert speech_cost == pytest.approx(5 * _COST_MAP_ROWS["0g/eleven_flash_v2_5"]["input_cost_per_character"])
    assert transcription_cost == pytest.approx(3 * _COST_MAP_ROWS["0g/whisper-large-v3"]["input_cost_per_second"])
