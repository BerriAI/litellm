import json
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai_like.json_loader import JSONProviderRegistry, SimpleProviderConfig
from litellm.types.utils import Usage

GLM: Final = "z-ai/glm-5.3-flash"
DEEPSEEK: Final = "deepseek/deepseek-v4.1-flash"
DEEPSEEK_1214: Final = "deepseek/deepseek-v4.1-flash-1214"
PARETO_MODELS: Final = tuple(sorted(f"pareto/{model}" for model in (GLM, DEEPSEEK, DEEPSEEK_1214)))
ALIASES: Final = MappingProxyType({model.split("/")[-1]: model for model in (GLM, DEEPSEEK, DEEPSEEK_1214)})
PACKAGE_ROOT: Final = Path(litellm.__file__).parent
ENV_KEY: Final = "<PARETO_API_KEY>"
CLIENT_KEY: Final = "<CLIENT_API_KEY>"
REQUEST_KEY: Final = "<API_KEY>"
CHAT_COMPLETION: Final = {
    "id": "chatcmpl-pareto",
    "object": "chat.completion",
    "created": 1,
    "model": GLM,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}
RESPONSE: Final = {
    "id": "resp_pareto",
    "object": "response",
    "created_at": 1,
    "model": GLM,
    "status": "completed",
    "output": [
        {
            "id": "msg_pareto",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
}
PEAK: Final = datetime(2026, 11, 4, 2, tzinfo=timezone.utc)
OFF_PEAK: Final = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
SATURDAY: Final = datetime(2026, 11, 7, 2, tzinfo=timezone.utc)


@pytest.fixture
def pareto() -> SimpleProviderConfig:
    config: Final = JSONProviderRegistry.get("pareto")
    assert config is not None
    return config


def test_prefixed_model_resolves_to_pareto_and_keeps_the_vendor_namespace(
    pareto: SimpleProviderConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PARETO_API_BASE", raising=False)

    model, provider, _, api_base = get_llm_provider(model=f"pareto/{GLM}")

    assert provider == litellm.LlmProviders.PARETO.value
    assert model == GLM
    assert api_base == pareto.base_url


def test_api_key_and_base_are_read_from_pareto_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("PARETO_API_KEY", ENV_KEY)
    monkeypatch.setenv("PARETO_API_BASE", "https://pareto.internal.example/v1")

    _, provider, api_key, api_base = get_llm_provider(model=f"pareto/{GLM}")

    assert provider == "pareto"
    assert api_key == ENV_KEY
    assert api_base == "https://pareto.internal.example/v1"


def test_default_api_base_autodetects_pareto(pareto: SimpleProviderConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARETO_API_KEY", ENV_KEY)

    model, provider, api_key, _ = get_llm_provider(model=GLM, api_base=pareto.base_url)

    assert provider == "pareto"
    assert model == GLM
    assert api_key == ENV_KEY


def test_missing_pareto_key_is_rejected_before_the_openai_key_fallback(
    pareto: SimpleProviderConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PARETO_API_KEY", raising=False)
    monkeypatch.delenv("PARETO_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/chat/completions").respond(json=CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="PARETO_API_KEY"):
            litellm.completion(model=f"pareto/{GLM}", messages=[{"role": "user", "content": "hello"}])

    assert route.call_count == 0


def test_completion_uses_an_authenticated_client_without_pareto_env(
    pareto: SimpleProviderConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openai import OpenAI

    monkeypatch.delenv("PARETO_API_KEY", raising=False)
    monkeypatch.delenv("PARETO_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    with OpenAI(api_key=CLIENT_KEY, base_url=pareto.base_url) as client, respx.mock() as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/chat/completions").respond(json=CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"pareto/{GLM}", messages=[{"role": "user", "content": "hello"}], client=client
        )

    assert route.calls.last.request.headers["authorization"] == f"Bearer {CLIENT_KEY}"
    assert response.choices[0].message.content == "hi"


@respx.mock
def test_completion_posts_to_pareto_chat_completions_with_bearer_key(
    pareto: SimpleProviderConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PARETO_API_BASE", raising=False)
    monkeypatch.setenv("PARETO_API_KEY", ENV_KEY)
    route: Final = respx.post(f"{pareto.base_url}/chat/completions").respond(json=CHAT_COMPLETION)

    response: Final = litellm.completion(
        model=f"pareto/{GLM}",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
    )

    assert route.call_count == 1
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {ENV_KEY}"
    assert body["model"] == GLM
    assert body["tools"][0]["function"]["name"] == "noop"
    assert response.choices[0].message.content == "hi"
    assert response.usage.total_tokens == 6


def test_responses_request_goes_to_pareto_responses_untranslated(pareto: SimpleProviderConfig) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/responses").respond(json=RESPONSE)
        response: Final = litellm.responses(
            model=f"pareto/{GLM}", input="hello", prompt_cache_key="session-1", api_key=REQUEST_KEY
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {REQUEST_KEY}"
    assert body["model"] == GLM
    assert body["input"] == "hello"
    assert body["prompt_cache_key"] == "session-1"
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "hi"


@pytest.mark.asyncio
async def test_anthropic_messages_keep_their_thinking_signatures_on_pareto_messages(
    pareto: SimpleProviderConfig,
) -> None:
    earlier_thinking: Final = {"type": "thinking", "thinking": "", "signature": "pareto.earlier"}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/messages").respond(
            json={
                "id": "msg_pareto",
                "type": "message",
                "role": "assistant",
                "model": GLM,
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "pareto.reply"},
                    {"type": "text", "text": "hi"},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            }
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"pareto/{GLM}",
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [earlier_thinking, {"type": "text", "text": "hi"}]},
                {"role": "user", "content": "again"},
            ],
            thinking={"type": "enabled", "budget_tokens": 1024, "display": "omitted"},
            max_tokens=2048,
            api_key=REQUEST_KEY,
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {REQUEST_KEY}"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == GLM
    assert body["messages"][1]["content"][0] == earlier_thinking
    assert body["thinking"]["display"] == "omitted"
    assert response["content"][0]["signature"] == "pareto.reply"


@pytest.mark.parametrize(("param", "rejected", "accepted"), [("n", 2, 1), ("store", True, False)])
def test_a_chat_value_pareto_rejects_answers_400_or_drops_under_drop_params(
    pareto: SimpleProviderConfig, param: str, rejected: object, accepted: object
) -> None:
    messages: Final = [{"role": "user", "content": "hello"}]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/chat/completions").respond(json=CHAT_COMPLETION)
        with pytest.raises(litellm.UnsupportedParamsError) as rejection:
            litellm.completion(model=f"pareto/{GLM}", messages=messages, api_key=REQUEST_KEY, **{param: rejected})
        assert route.call_count == 0

        litellm.completion(
            model=f"pareto/{GLM}", messages=messages, drop_params=True, api_key=REQUEST_KEY, **{param: rejected}
        )
        dropped: Final = json.loads(route.calls.last.request.content)

        litellm.completion(model=f"pareto/{GLM}", messages=messages, api_key=REQUEST_KEY, **{param: accepted})
        kept: Final = json.loads(route.calls.last.request.content)

    assert rejection.value.status_code == 400
    assert param not in dropped
    assert kept[param] == accepted


@pytest.mark.parametrize(
    ("param", "rejected", "accepted"),
    [
        ("store", True, False),
        ("background", True, False),
        ("previous_response_id", "resp_1", None),
        ("prompt", {"id": "pmpt_1"}, None),
    ],
)
def test_a_responses_value_pareto_rejects_answers_400_or_drops_under_drop_params(
    pareto: SimpleProviderConfig, param: str, rejected: object, accepted: object
) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{pareto.base_url}/responses").respond(json=RESPONSE)
        with pytest.raises(litellm.UnsupportedParamsError) as rejection:
            litellm.responses(model=f"pareto/{GLM}", input="hello", api_key=REQUEST_KEY, **{param: rejected})
        assert route.call_count == 0

        litellm.responses(
            model=f"pareto/{GLM}", input="hello", drop_params=True, api_key=REQUEST_KEY, **{param: rejected}
        )
        dropped: Final = json.loads(route.calls.last.request.content)

        litellm.responses(
            model=f"pareto/{GLM}",
            input="hello",
            api_key=REQUEST_KEY,
            **({} if accepted is None else {param: accepted}),
        )
        kept: Final = json.loads(route.calls.last.request.content)

    assert rejection.value.status_code == 400
    assert param not in dropped
    assert kept.get(param) == accepted


@pytest.mark.usefixtures("local_model_cost_map")
def test_pareto_models_lists_every_priced_model() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("pareto/*")) == {
        *PARETO_MODELS,
        *(f"pareto/{alias}" for alias in ALIASES),
    }


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(("alias", "full_id"), ALIASES.items())
def test_pareto_short_model_name_is_billed_like_the_full_model_id(alias: str, full_id: str) -> None:
    alias_cost: Final = litellm.cost_per_token(model=f"pareto/{alias}", prompt_tokens=1_000, completion_tokens=1_000)
    full_cost: Final = litellm.cost_per_token(model=f"pareto/{full_id}", prompt_tokens=1_000, completion_tokens=1_000)

    assert alias_cost == full_cost
    assert all(cost > 0 for cost in full_cost)


def test_pareto_is_available_in_add_model_form() -> None:
    fields_path: Final = PACKAGE_ROOT / "proxy" / "public_endpoints" / "provider_create_fields.json"
    entry: Final = next(
        provider for provider in json.loads(fields_path.read_text()) if provider["litellm_provider"] == "pareto"
    )

    assert entry["provider_display_name"] == "Pareto Inference"
    assert entry["default_model_placeholder"] in PARETO_MODELS
    assert {field["key"]: field["required"] for field in entry["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "deepseek", [DEEPSEEK, DEEPSEEK_1214, *(alias for alias in ALIASES if alias.startswith("deepseek"))]
)
@pytest.mark.parametrize(("when", "off_peak"), [(PEAK, False), (OFF_PEAK, True), (SATURDAY, True)])
def test_deepseek_bills_the_off_peak_rate_outside_peak_hours(deepseek: str, when: datetime, off_peak: bool) -> None:
    from litellm.cost.shared.token_cost import generic_cost_per_token

    entry: Final = litellm.model_cost[f"pareto/{ALIASES.get(deepseek, deepseek)}"]
    rates: Final = entry["off_peak_pricing"] if off_peak else entry

    prompt_cost, completion_cost = generic_cost_per_token(
        model=deepseek,
        usage=Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000),
        custom_llm_provider="pareto",
        current_time=when,
    )

    assert prompt_cost == pytest.approx(rates["input_cost_per_token"] * 1_000_000)
    assert completion_cost == pytest.approx(rates["output_cost_per_token"] * 1_000_000)
    assert entry["off_peak_pricing"]["input_cost_per_token"] < entry["input_cost_per_token"]
