import asyncio
import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, model_cost_inputs
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://api.bineric.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_bineric",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "claude-sonnet-5.5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Bineric"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}
_MODELS_WITH_A_CACHED_INPUT_PRICE: Final = (
    "bineric/gpt-4o",
    "bineric/gpt-5",
    "bineric/gpt-5-mini",
    "bineric/gpt-5.1",
    "bineric/gpt-5.4",
    "bineric/gpt-5.5",
    "bineric/gpt-5.6-luna",
    "bineric/gpt-5.6-sol",
    "bineric/gpt-5.6-terra",
)
_LONG_CONTEXT_THRESHOLDS: Final = (
    ("bineric/claude-haiku-5.5", 100_000),
    ("bineric/gpt-5.4", 272_000),
    ("bineric/gpt-5.5", 272_000),
    ("bineric/gpt-5.6-luna", 272_000),
    ("bineric/gpt-5.6-sol", 272_000),
    ("bineric/gpt-5.6-terra", 272_000),
)
BINERIC_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("bineric/")))
BINERIC_CHAT_MODELS: Final = tuple(name for name in BINERIC_MODELS if litellm.model_cost[name]["mode"] == "chat")
BINERIC_REASONING_CHAT_MODELS: Final = tuple(
    name for name in BINERIC_CHAT_MODELS if litellm.model_cost[name].get("supports_reasoning") is True
)
BINERIC_NON_REASONING_CHAT_MODELS: Final = tuple(
    name for name in BINERIC_CHAT_MODELS if litellm.model_cost[name].get("supports_reasoning") is False
)
BINERIC_CLAUDE_MODELS: Final = tuple(name for name in BINERIC_CHAT_MODELS if name.startswith("bineric/claude-"))
BINERIC_VERBOSITY_MODELS: Final = tuple(
    name for name in BINERIC_CHAT_MODELS if litellm.model_cost[name].get("bineric_supports_verbosity") is True
)


def test_bineric_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINERIC_API_KEY", "bineric-test-key")
    monkeypatch.delenv("BINERIC_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="bineric/claude-sonnet-5.5",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "claude-sonnet-5.5"
    assert provider == "bineric"
    assert api_key == "bineric-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_bineric_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINERIC_API_KEY", "bineric-env-key")
    monkeypatch.setenv("BINERIC_API_BASE", "https://bineric.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="bineric/claude-sonnet-5.5",
        custom_llm_provider=None,
        api_base="https://bineric.internal.example/v1",
        api_key="bineric-explicit-key",
    )

    assert provider == "bineric"
    assert api_key == "bineric-explicit-key"
    assert api_base == "https://bineric.internal.example/v1"


def test_bineric_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINERIC_API_KEY", "bineric-env-key")
    monkeypatch.setenv("BINERIC_API_BASE", "https://bineric.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="bineric/claude-sonnet-5.5",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "bineric"
    assert api_base == "https://bineric.env.example/v1"


def test_bare_openai_model_on_bineric_api_base_keeps_openai_params():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json={**_CHAT_COMPLETION, "model": "gpt-5-mini"}
        )
        litellm.completion(
            model="gpt-5-mini",
            api_base=_DEFAULT_API_BASE,
            messages=[{"role": "user", "content": "Say hello"}],
            verbosity="low",
            api_key="bineric-test-key",
        )

    assert json.loads(route.calls.last.request.content)["verbosity"] == "low"


@pytest.mark.parametrize("model", BINERIC_CHAT_MODELS)
def test_bineric_model_cost_and_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import supports_vision

    entry: Final = litellm.model_cost[model]
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=10_000,
        completion_tokens=10_000,
        custom_llm_provider="bineric",
    )
    model_info: Final = litellm.get_model_info(model)
    supported_params: Final = litellm.get_supported_openai_params(
        model=model.removeprefix("bineric/"), custom_llm_provider="bineric"
    )

    assert entry["input_cost_per_token"] > 0
    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 10_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 10_000)
    assert model_info["max_tokens"] == entry.get("max_output_tokens")
    assert model_info["max_input_tokens"] == entry.get("max_input_tokens")
    assert model_info["litellm_provider"] == "bineric"
    assert ("tools" in supported_params) is entry.get("supports_function_calling", False)
    assert supports_vision(model) is entry.get("supports_vision", False)


def _sent_chat_body(model: str, **params: object) -> Mapping[str, object]:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="bineric-test-key",
            **params,
        )
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize("model", (*BINERIC_REASONING_CHAT_MODELS, "bineric/gpt-6.1-sol"))
def test_bineric_forwards_reasoning_effort_to_reasoning_models(model: str):
    assert _sent_chat_body(model, reasoning_effort="low")["reasoning_effort"] == "low"


@pytest.mark.parametrize("model", (*BINERIC_VERBOSITY_MODELS, "bineric/gpt-6.1-sol"))
def test_bineric_forwards_verbosity_to_flagged_rows_and_unlisted_gpt_5_and_later_names(model: str):
    assert _sent_chat_body(model, verbosity="low")["verbosity"] == "low"


@pytest.mark.parametrize(
    ("model", "flagged", "forwarded"),
    (("bineric/gpt-4o", True, True), ("bineric/gpt-5.5", False, False)),
    ids=("flag_set_on_a_non_gpt_row", "flag_cleared_on_a_gpt_row"),
)
def test_bineric_verbosity_follows_a_cost_map_that_changes_the_flag(model: str, flagged: bool, forwarded: bool):
    document: Final = json.loads(GetModelCostMap.read_local_model_cost_map_text())
    changed: Final = {**document, model: {**document[model], "bineric_supports_verbosity": flagged}}
    model_cost_inputs.install(json.dumps(changed).encode())

    assert ("verbosity" in _sent_chat_body(model, drop_params=True, verbosity="low")) is forwarded


def test_bineric_forwards_verbosity_to_an_unlisted_gpt_name_a_router_deployment_registered():
    model: Final = "bineric/gpt-6.7-router-registered"
    litellm.Router(model_list=[{"model_name": "luna", "litellm_params": {"model": model, "api_key": "bineric-test-key"}}])

    assert model in litellm.model_cost
    assert _sent_chat_body(model, verbosity="low")["verbosity"] == "low"


@pytest.mark.parametrize(
    ("model", "param"),
    (
        *((model, "reasoning_effort") for model in BINERIC_NON_REASONING_CHAT_MODELS),
        ("bineric/gpt-4o", "verbosity"),
        ("bineric/claude-haiku-5.5", "verbosity"),
    ),
)
def test_bineric_drops_a_param_the_model_cannot_use_under_drop_params_and_rejects_it_otherwise(model: str, param: str):
    assert param not in _sent_chat_body(model, drop_params=True, **{param: "low"})
    with pytest.raises(litellm.UnsupportedParamsError):
        _sent_chat_body(model, **{param: "low"})


def test_bineric_claude_opus_5_reasons_like_the_same_model_on_anthropic():
    assert litellm.supports_reasoning("bineric/claude-opus-5") is litellm.supports_reasoning("anthropic/claude-opus-5")


@pytest.mark.usefixtures("local_model_cost_map")
def test_bineric_wildcard_expands_to_every_bineric_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    expanded: Final = set(get_known_models_from_wildcard("bineric/*"))

    assert {"bineric/claude-sonnet-5.5", "bineric/zuse-27b"} <= expanded
    assert expanded == set(BINERIC_MODELS)


def test_bineric_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="bineric/claude-sonnet-5.5",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="bineric-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer bineric-test-key"
    assert body["model"] == "claude-sonnet-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from Bineric"


def _complete_with_an_unpriced_model(usage_extra: Mapping[str, float]) -> tuple[respx.Route, litellm.ModelResponse]:
    completion: Final = {
        **_CHAT_COMPLETION,
        "model": "unpriced-transcriber",
        "usage": {**_CHAT_COMPLETION["usage"], **usage_extra},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=completion)
        response: Final = litellm.completion(
            model="bineric/unpriced-transcriber",
            messages=[{"role": "user", "content": "Transcribe this"}],
            api_key="bineric-test-key",
        )
    return route, response


def test_bineric_per_request_model_bills_the_cost_bineric_reports():
    route, response = _complete_with_an_unpriced_model({"cost": 0.18})

    assert json.loads(route.calls.last.request.content)["model"] == "unpriced-transcriber"
    assert response._hidden_params["response_cost"] == pytest.approx(0.18)


def test_bineric_per_request_model_without_a_cost_row_or_reported_cost_still_routes():
    route, response = _complete_with_an_unpriced_model({})

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == "unpriced-transcriber"
    assert response._hidden_params["response_cost"] is None


def test_bineric_forwards_tools_for_a_model_without_a_cost_row():
    weather_tool: Final = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(
            200, json={**_CHAT_COMPLETION, "model": "model-without-a-cost-row"}
        )
        litellm.completion(
            model="bineric/model-without-a-cost-row",
            messages=[{"role": "user", "content": "Weather in Oslo?"}],
            tools=[weather_tool],
            api_key="bineric-test-key",
        )

    assert json.loads(route.calls.last.request.content)["tools"] == [weather_tool]


def _embed(usage_extra: Mapping[str, float]) -> tuple[respx.Route, litellm.EmbeddingResponse]:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/embeddings").respond(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 5, "total_tokens": 5, **usage_extra},
            },
        )
        response: Final = litellm.embedding(
            model="bineric/text-embedding-3-small",
            input=["The quick brown fox"],
            api_key="bineric-test-key",
        )
    return route, response


def test_bineric_embeddings_reach_bineric():
    route, response = _embed({})

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer bineric-test-key"
    assert json.loads(request.content) == {"model": "text-embedding-3-small", "input": ["The quick brown fox"]}
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize(
    ("setting", "adjustment", "factor"),
    (("cost_margin_config", {}, 1.0), ("cost_margin_config", {"bineric": 1.0}, 2.0)),
    ids=("as_reported", "margin"),
)
def test_bineric_embeddings_bill_the_cost_bineric_reports(
    monkeypatch: pytest.MonkeyPatch, setting: str, adjustment: Mapping[str, float], factor: float
):
    monkeypatch.setattr(litellm, setting, dict(adjustment))

    _, response = _embed({"cost": 2.2e-07})

    assert litellm.completion_cost(completion_response=response, model="bineric/text-embedding-3-small") == (
        pytest.approx(2.2e-07 * factor)
    )


def test_bineric_embeddings_without_a_reported_cost_bill_the_cost_row_price():
    _, response = _embed({})

    row_price: Final = litellm.model_cost["bineric/text-embedding-3-small"]["input_cost_per_token"]
    assert row_price > 0
    assert litellm.completion_cost(completion_response=response, model="bineric/text-embedding-3-small") == (
        pytest.approx(5 * row_price)
    )


@pytest.mark.parametrize(
    "model", tuple(name for name in BINERIC_MODELS if litellm.model_cost[name]["mode"] == "decisions")
)
def test_bineric_decision_models_do_not_take_tools(model: str):
    assert litellm.supports_function_calling(model) is False


def _anthropic_message(model: str, usage: Mapping[str, float]) -> Mapping[str, object]:
    return {
        "id": "msg_bineric",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "391"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(usage),
    }


class _ResponseCostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()
        self.response_cost: float | None = None
        self.logged_usage: Mapping[str, object] = {}

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.response_cost = kwargs.get("response_cost")
        logged_response: Final = kwargs["standard_logging_object"]["response"]
        self.logged_usage = logged_response.get("usage") or {} if isinstance(logged_response, Mapping) else {}
        self.logged.set()


@pytest.mark.asyncio
async def test_bineric_anthropic_messages_reach_bineric_natively_with_thinking(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    thinking: Final = {"type": "adaptive"}
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200, json=_anthropic_message("claude-sonnet-5.5", {"input_tokens": 12, "output_tokens": 3})
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model="bineric/claude-sonnet-5.5",
            messages=[{"role": "user", "content": "What is 17*23?"}],
            max_tokens=2048,
            thinking=thinking,
            api_key="bineric-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "claude-sonnet-5.5"
    assert body["thinking"] == thinking
    assert response["content"][0]["text"] == "391"


@pytest.mark.asyncio
async def test_bineric_anthropic_messages_bill_the_cost_bineric_reports(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _ResponseCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as upstream:
        upstream.post(_MESSAGES_URL).respond(
            200,
            json=_anthropic_message(
                "model-without-a-cost-row", {"input_tokens": 5, "output_tokens": 14, "cost": 0.0123}
            ),
        )
        await litellm.anthropic.messages.acreate(
            model="bineric/model-without-a-cost-row",
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=64,
            api_key="bineric-test-key",
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)

    assert recorder.response_cost == pytest.approx(0.0123)


def _anthropic_message_stream(model: str, final_usage: Mapping[str, float]) -> bytes:
    events: Final = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {**_anthropic_message(model, {"input_tokens": 5, "output_tokens": 1}), "content": []},
            },
        ),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": dict(final_usage)},
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


async def _logged_messages_cost(monkeypatch: pytest.MonkeyPatch, stream: bool) -> float | None:
    return (await _logged_messages_call(monkeypatch, stream)).response_cost


async def _logged_messages_call(monkeypatch: pytest.MonkeyPatch, stream: bool) -> _ResponseCostRecorder:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    recorder: Final = _ResponseCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    usage: Final = {"input_tokens": 5, "output_tokens": 14, "cost": 0.0123}
    reply: Final = (
        httpx.Response(
            200,
            content=_anthropic_message_stream("claude-haiku-5.5", usage),
            headers={"content-type": "text/event-stream"},
        )
        if stream
        else httpx.Response(200, json=_anthropic_message("claude-haiku-5.5", usage))
    )
    with respx.mock() as upstream:
        upstream.post(_MESSAGES_URL).mock(return_value=reply)
        response: Final = await litellm.anthropic.messages.acreate(
            model="bineric/claude-haiku-5.5",
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=64,
            stream=stream,
            api_key="bineric-test-key",
        )
        if stream:
            _ = [chunk async for chunk in response]
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    return recorder


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("sync", "stream"))
@pytest.mark.parametrize(
    ("setting", "adjustment", "factor"),
    (
        ("cost_margin_config", {"bineric": 1.0}, 2.0),
        ("cost_discount_config", {"bineric": 0.5}, 0.5),
    ),
    ids=("margin", "discount"),
)
async def test_bineric_anthropic_messages_reported_cost_takes_the_configured_margin_and_discount(
    monkeypatch: pytest.MonkeyPatch, stream: bool, setting: str, adjustment: Mapping[str, float], factor: float
):
    monkeypatch.setattr(litellm, setting, dict(adjustment))

    assert await _logged_messages_cost(monkeypatch, stream) == pytest.approx(0.0123 * factor)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("sync", "stream"))
async def test_bineric_anthropic_messages_logged_usage_never_shows_a_cost_other_than_the_bill(
    monkeypatch: pytest.MonkeyPatch, stream: bool
):
    monkeypatch.setattr(litellm, "cost_margin_config", {"bineric": 1.0})

    recorder: Final = await _logged_messages_call(monkeypatch, stream)

    assert recorder.response_cost == pytest.approx(0.0246)
    assert recorder.logged_usage.get("cost") in (None, pytest.approx(0.0246))


def _prompt_cost(model: str, prompt_tokens: int, cached_tokens: int) -> float:
    from litellm.cost_calculator import cost_per_token

    return cost_per_token(
        model=model,
        custom_llm_provider="bineric",
        usage_object=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
        ),
    )[0]


@pytest.mark.parametrize("model", _MODELS_WITH_A_CACHED_INPUT_PRICE)
def test_bineric_cached_prompt_tokens_bill_below_the_uncached_price(model: str):
    assert _prompt_cost(model, prompt_tokens=4_638, cached_tokens=4_352) < _prompt_cost(
        model, prompt_tokens=4_638, cached_tokens=0
    )


def _cache_write_prompt_cost(model: str, prompt_tokens: int, written_tokens: int) -> float:
    from litellm.cost_calculator import cost_per_token

    return cost_per_token(
        model=model,
        custom_llm_provider="bineric",
        usage_object=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            cache_creation_input_tokens=written_tokens,
        ),
    )[0]


@pytest.mark.parametrize("model", BINERIC_CLAUDE_MODELS)
def test_bineric_claude_prompt_cache_reads_bill_below_and_writes_above_the_uncached_price(model: str):
    uncached: Final = _prompt_cost(model, prompt_tokens=4_638, cached_tokens=0)

    assert _prompt_cost(model, prompt_tokens=4_638, cached_tokens=4_352) < uncached
    assert _cache_write_prompt_cost(model, prompt_tokens=4_638, written_tokens=4_352) > uncached


@pytest.mark.parametrize(("model", "threshold"), _LONG_CONTEXT_THRESHOLDS)
def test_bineric_prompts_past_the_long_context_threshold_bill_a_higher_rate(model: str, threshold: int):
    short_rate: Final = _prompt_cost(model, prompt_tokens=threshold, cached_tokens=0) / threshold
    long_rate: Final = _prompt_cost(model, prompt_tokens=threshold + 1_000, cached_tokens=0) / (threshold + 1_000)

    assert long_rate > short_rate
