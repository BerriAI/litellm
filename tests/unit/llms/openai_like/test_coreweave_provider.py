import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import LlmProviders

_MODEL: Final = "zai-org/GLM-5.3-Flash"
_ROUTE: Final = f"coreweave/{_MODEL}"
_BASE: Final = "https://api.inference.wandb.ai/v1"


def test_shared_endpoint_keeps_coreweave_and_wandb_credentials_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGE_API_KEY", "forge")
    monkeypatch.setenv("COREWEAVE_API_KEY", "fallback")
    monkeypatch.setenv("WANDB_API_KEY", "wandb")
    monkeypatch.delenv("COREWEAVE_API_BASE", raising=False)
    monkeypatch.delenv("WANDB_API_BASE", raising=False)

    assert get_llm_provider(model=_ROUTE) == (_MODEL, "coreweave", "forge", _BASE)
    assert get_llm_provider(model=f"wandb/{_MODEL}") == (_MODEL, "wandb", "wandb", _BASE)
    assert get_llm_provider(model=_MODEL, api_base=_BASE) == (_MODEL, "wandb", "wandb", _BASE)


def test_wandb_credentials_alone_do_not_enable_coreweave(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FORGE_API_KEY", raising=False)
    monkeypatch.delenv("COREWEAVE_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "wandb")

    assert litellm.validate_environment(_ROUTE) == {"keys_in_environment": False, "missing_keys": ["FORGE_API_KEY"]}
    with pytest.raises(litellm.AuthenticationError, match="FORGE_API_KEY"):
        litellm.completion(model=_ROUTE, messages=[{"role": "user", "content": "Hi"}])


def test_coreweave_accepts_fallback_credentials_and_explicit_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FORGE_API_KEY", raising=False)
    monkeypatch.setenv("COREWEAVE_API_KEY", "fallback")
    monkeypatch.setenv("COREWEAVE_API_BASE", "https://env.example/v1")

    assert litellm.validate_environment(_ROUTE) == {"keys_in_environment": True, "missing_keys": []}
    assert get_llm_provider(model=_ROUTE) == (_MODEL, "coreweave", "fallback", "https://env.example/v1")
    assert get_llm_provider(model=_ROUTE, api_key="explicit", api_base="https://custom.example/v1") == (
        _MODEL,
        "coreweave",
        "explicit",
        "https://custom.example/v1",
    )


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "model",
    [
        _ROUTE,
        "coreweave/Qwen/Qwen4-35B-A3B",
        "wandb/Qwen/Qwen4-35B-A3B",
        "coreweave/thinkingmachines/Inkling-2-Small",
    ],
)
def test_chat_preserves_model_namespace_and_bills_cached_input(respx_mock: respx.MockRouter, model: str) -> None:
    model_id: Final = model.split("/", 1)[1]
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(
        json={
            "id": "chatcmpl_test",
            "object": "chat.completion",
            "created": 1,
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        }
    )
    response: Final = litellm.completion(
        model=model, messages=[{"role": "user", "content": "Hi"}], api_key="explicit", max_completion_tokens=64
    )

    request: Final = route.calls.last.request
    assert json.loads(request.content) == {
        "model": model_id,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 64,
    }
    assert request.headers["authorization"].split() == ["Bearer", "explicit"]
    row: Final = litellm.model_cost[model]
    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 2 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("drop_params", [False, True])
def test_coreweave_inkling_2_small_forwards_reasoning_effort(respx_mock: respx.MockRouter, drop_params: bool) -> None:
    model_id: Final = "thinkingmachines/Inkling-2-Small"
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(
        json=litellm.ModelResponse(model=model_id).model_dump()
    )
    litellm.completion(
        model=f"coreweave/{model_id}",
        api_key="explicit",
        messages=[{"role": "user", "content": "Hi"}],
        reasoning_effort="low",
        drop_params=drop_params,
    )
    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "low"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["coreweave/thinkingmachines/Inkling-2-Small", _ROUTE])
@pytest.mark.parametrize("effort", ["default", {"effort": "low"}])
def test_coreweave_drops_reasoning_effort_values_it_rejects_only_when_drop_params_is_set(
    respx_mock: respx.MockRouter, model: str, effort: str | dict[str, str]
) -> None:
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(
        json=litellm.ModelResponse(model=model).model_dump()
    )
    messages: Final = [{"role": "user", "content": "Hi"}]
    with pytest.raises(litellm.UnsupportedParamsError, match="reasoning_effort"):
        litellm.completion(model=model, api_key="explicit", messages=messages, **{"reasoning_effort": effort})
    assert not route.called
    litellm.completion(
        model=model, api_key="explicit", messages=messages, drop_params=True, **{"reasoning_effort": effort}
    )
    assert "reasoning_effort" not in json.loads(route.calls.last.request.content)


_INKLING_REPLY: Final = {
    "id": "chatcmpl_test",
    "object": "chat.completion",
    "created": 1,
    "model": "thinkingmachines/Inkling-2-Small",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(("effort", "sent"), [("max", "max"), ("default", None)])
def test_coreweave_inkling_2_small_sends_the_messages_effort_coreweave_accepts(
    respx_mock: respx.MockRouter, effort: str, sent: str | None
) -> None:
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(json=_INKLING_REPLY)
    litellm.anthropic.messages.create(
        model="coreweave/thinkingmachines/Inkling-2-Small",
        api_key="explicit",
        max_tokens=64,
        messages=[{"role": "user", "content": "Hi"}],
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        drop_params=True,
    )
    assert json.loads(route.calls.last.request.content).get("reasoning_effort") == sent


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("drop_params", [False, True])
def test_unlisted_coreweave_adapter_keeps_tools(respx_mock: respx.MockRouter, drop_params: bool) -> None:
    adapter: Final = "wandb-artifact:///team/project/adapter:v0"
    messages: Final = [{"role": "user", "content": "Call ping."}]
    tools: Final = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(
        json=litellm.ModelResponse(model=adapter).model_dump()
    )
    litellm.completion(
        model=f"coreweave/{adapter}",
        api_key="explicit",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        drop_params=drop_params,
    )
    assert json.loads(route.calls.last.request.content) == {
        "model": adapter,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }


@pytest.mark.parametrize("provider", [LlmProviders.COREWEAVE, LlmProviders.WANDB])
def test_live_catalog_uses_the_route_credentials_and_preserves_the_publisher(
    provider: LlmProviders, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("FORGE_API_KEY", "coreweave")
    monkeypatch.setenv("WANDB_API_KEY", "wandb")
    monkeypatch.delenv("COREWEAVE_API_BASE", raising=False)
    monkeypatch.delenv("WANDB_API_BASE", raising=False)
    route: Final = respx_mock.get(f"{_BASE}/models").respond(json={"data": [{"id": "publisher/new"}]})

    models: Final = litellm.get_valid_models(custom_llm_provider=provider, check_provider_endpoint=True)

    assert models == [f"{provider.value}/publisher/new"]
    assert route.calls.last.request.headers["authorization"].split() == ["Bearer", provider.value]


@pytest.mark.parametrize("provider", [LlmProviders.COREWEAVE, LlmProviders.WANDB])
@pytest.mark.parametrize(
    ("unset_api_base", "token_env"), [({}, "QA_TOKEN_NO_API_BASE"), ({"api_base": ""}, "QA_TOKEN_EMPTY_API_BASE")]
)
def test_live_catalog_sends_an_admin_oidc_key_to_the_default_endpoint(
    provider: LlmProviders,
    unset_api_base: dict[str, str],
    token_env: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import admin_api_key_secret_reference

    monkeypatch.setenv(token_env, "from-oidc-env")
    monkeypatch.delenv("COREWEAVE_API_BASE", raising=False)
    monkeypatch.delenv("WANDB_API_BASE", raising=False)
    wildcard: Final = f"{provider.value}/*"
    params: Final = LiteLLM_Params(
        **admin_api_key_secret_reference({"model": wildcard, "api_key": f"oidc/env/{token_env}", **unset_api_base}),
        check_provider_endpoint=True,
    )
    route: Final = respx_mock.get(f"{_BASE}/models").respond(json={"data": [{"id": "publisher/new"}]})

    assert get_known_models_from_wildcard(wildcard, params) == [f"{provider.value}/publisher/new"]
    assert route.calls.last.request.headers["authorization"].split() == ["Bearer", "from-oidc-env"]


def test_coreweave_wildcard_discovers_only_models_at_the_configured_endpoint(respx_mock: respx.MockRouter) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    params: Final = LiteLLM_Params(
        model="coreweave/*", api_base="https://custom.example/v1", api_key="explicit", check_provider_endpoint=True
    )
    route: Final = respx_mock.get("https://custom.example/v1/models").respond(json={"data": [{"id": "publisher/new"}]})

    assert get_known_models_from_wildcard("coreweave/*", params) == ["coreweave/publisher/new"]
    assert route.calls.last.request.headers["authorization"].split() == ["Bearer", "explicit"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_coreweave_keeps_the_bundled_catalog_without_a_key(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("FORGE_API_KEY", raising=False)
    monkeypatch.delenv("COREWEAVE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("WANDB_API_KEY", "unrelated")

    models: Final = litellm.get_valid_models(custom_llm_provider="coreweave", check_provider_endpoint=True)

    assert models == litellm.get_valid_models(custom_llm_provider="coreweave", check_provider_endpoint=False)
    assert _ROUTE in models
    assert not respx_mock.calls


@pytest.mark.usefixtures("local_model_cost_map")
def test_coreweave_wildcard_lists_prefixed_models() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    models: Final = get_known_models_from_wildcard("coreweave/*")
    assert _ROUTE in models
    assert set(models) == litellm.coreweave_models


@pytest.mark.usefixtures("local_model_cost_map")
def test_coreweave_excludes_text_only_models_from_image_routing() -> None:
    from litellm.utils import is_vision_explicitly_disabled

    for model in litellm.coreweave_models:
        assert litellm.supports_vision(model) or is_vision_explicitly_disabled(model), model


@pytest.mark.usefixtures("local_model_cost_map")
def test_coreweave_output_limits_leave_room_for_the_prompt() -> None:
    for model in litellm.coreweave_models:
        info: Final = litellm.get_model_info(model)
        output: Final = litellm.get_max_tokens(model)
        assert output == info["max_output_tokens"]
        assert info["max_input_tokens"] is not None
        assert output is None or output < info["max_input_tokens"], model


@pytest.mark.usefixtures("local_model_cost_map")
def test_wandb_uses_its_own_output_limit_or_none_when_unspecified() -> None:
    for model, row in litellm.model_cost.items():
        if model.startswith("wandb/"):
            assert litellm.get_max_tokens(model) == row.get("max_output_tokens"), model


@pytest.mark.usefixtures("local_model_cost_map")
def test_shared_models_have_the_same_prices_context_windows_and_retirement_dates_under_either_prefix() -> None:
    fields: Final = (
        "input_cost_per_token",
        "cache_read_input_token_cost",
        "output_cost_per_token",
        "max_input_tokens",
        "deprecation_date",
    )
    for route in litellm.coreweave_models:
        wandb: Final = route.replace("coreweave/", "wandb/", 1)
        if wandb in litellm.model_cost:
            assert {key: litellm.model_cost[route].get(key) for key in fields} == {
                key: litellm.model_cost[wandb].get(key) for key in fields
            }, route
