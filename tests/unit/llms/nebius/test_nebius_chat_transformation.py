"""
Unit tests for Nebius Token Factory configuration.

These tests validate the NebiusConfig class which extends OpenAIGPTConfig.
Nebius Token Factory is an OpenAI-compatible provider with minor customizations.
"""

import json
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.model_retirement import is_hidden_as_retired, is_past_deprecation_date
from litellm import completion
from litellm.litellm_core_utils.reasoning_effort_strength import REASONING_EFFORT_STRENGTH_ORDER
from litellm.llms.nebius.chat.transformation import NebiusConfig


class TestNebiusConfig:
    """Test class for Nebius Token Factory functionality"""

    def test_default_api_base(self):
        """Test that default API base is used when none is provided"""
        config = NebiusConfig()
        headers = {}
        api_key = "fake-nebius-key"

        # Call validate_environment without specifying api_base
        result = config.validate_environment(
            headers=headers,
            model="nebius/Qwen/Qwen3-4B",
            messages=[{"role": "user", "content": "Hey"}],
            optional_params={},
            litellm_params={},
            api_key=api_key,
            api_base=None,  # Not providing api_base
        )

        # Verify headers are still set correctly
        assert result["Authorization"] == f"Bearer {api_key}"
        assert result["Content-Type"] == "application/json"

        assert NebiusConfig.get_api_base() == "https://api.tokenfactory.nebius.com/v1"

    @pytest.mark.respx()
    def test_nebius_completion_mock(self, respx_mock):
        """
        Mock test for a Nebius completion sent to an explicit legacy api_base.
        This test mocks the actual HTTP request to test the integration properly.
        """

        litellm.disable_aiohttp_transport = True  # since this uses respx, we need to set use_aiohttp_transport to False

        # Set up environment variables for the test
        api_key = "fake-nebius-key"
        api_base = "https://api.studio.nebius.ai/v1"
        model = "nebius/Qwen/Qwen3-4B"
        model_name = "Qwen3-4B"  # The actual model name without provider prefix

        # Mock the HTTP request to the legacy Nebius host
        respx_mock.post(f"{api_base}/chat/completions").respond(
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '```python\nprint("Hey from LiteLLM!")\n```\n\nThis simple Python code prints a greeting message from LiteLLM.',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 12,
                    "total_tokens": 21,
                },
            },
            status_code=200,
        )

        # Make the actual API call through LiteLLM
        response = completion(
            model=model,
            messages=[{"role": "user", "content": "write code for saying hey from LiteLLM"}],
            api_key=api_key,
            api_base=api_base,
        )

        # Verify response structure
        assert response is not None
        assert hasattr(response, "choices")
        assert len(response.choices) > 0
        assert hasattr(response.choices[0], "message")
        assert hasattr(response.choices[0].message, "content")
        assert response.choices[0].message.content is not None

        # Check for specific content in the response
        assert "```python" in response.choices[0].message.content
        assert "Hey from LiteLLM" in response.choices[0].message.content


TOKEN_FACTORY_CHAT_URL: Final = "https://api.tokenfactory.nebius.com/v1/chat/completions"


def _chat_response(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-nebius",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


def _sent_body(model: str, **params: object) -> Mapping[str, object]:
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response(model))
        litellm.completion(
            model=f"nebius/{model}",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            api_key="nebius-test-key",
            **params,
        )
    return json.loads(route.calls.last.request.content)


def _catalog_rows() -> Mapping[str, Mapping[str, object]]:
    return {
        key.removeprefix("nebius/"): row
        for key, row in GetModelCostMap.loaded_model_cost_map().items()
        if row.get("litellm_provider") == "nebius"
    }


def _models_declaring_reasoning_levels() -> tuple[str, ...]:
    return tuple(model for model, row in _catalog_rows().items() if row.get("reasoning_effort_levels"))


def _first_model(*, reasoning: bool, declares_none: bool | None = None) -> str:
    return next(
        model
        for model, row in _catalog_rows().items()
        if row.get("mode") == "chat"
        and bool(row.get("supports_reasoning")) is reasoning
        and (declares_none is None or ("none" in (row.get("reasoning_effort_levels") or ())) is declares_none)
        and (declares_none is None or row.get("reasoning_effort_levels"))
    )


def test_nebius_chat_goes_to_token_factory_with_bearer_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_BASE", raising=False)
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-env-key")
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response("moonshotai/Kimi-K3"))
        litellm.completion(model="nebius/moonshotai/Kimi-K3", messages=[{"role": "user", "content": "Hi"}])

    assert route.calls.last.request.headers["Authorization"] == "Bearer nebius-env-key"
    assert json.loads(route.calls.last.request.content)["model"] == "moonshotai/Kimi-K3"


def test_nebius_api_base_env_overrides_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_BASE", "https://nebius-gateway.example.com/v1")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://nebius-gateway.example.com/v1/chat/completions").respond(
            200, json=_chat_response("moonshotai/Kimi-K3")
        )
        litellm.completion(
            model="nebius/moonshotai/Kimi-K3", messages=[{"role": "user", "content": "Hi"}], api_key="nebius-test-key"
        )

    assert route.called


def test_nebius_embedding_goes_to_token_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_BASE", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.tokenfactory.nebius.com/v1/embeddings").respond(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "Qwen/Qwen3-Embedding-8B",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )
        litellm.embedding(model="nebius/Qwen/Qwen3-Embedding-8B", input=["hello"], api_key="nebius-test-key")

    assert route.calls.last.request.headers["Authorization"] == "Bearer nebius-test-key"


@pytest.mark.parametrize("api_base", ["https://api.tokenfactory.nebius.com/v1", "https://api.studio.nebius.ai/v1"])
def test_a_nebius_api_base_selects_the_nebius_provider(monkeypatch: pytest.MonkeyPatch, api_base: str) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-env-key")
    model, provider, api_key, resolved_base = litellm.get_llm_provider(model="moonshotai/Kimi-K3", api_base=api_base)

    assert (model, provider, api_key, resolved_base) == ("moonshotai/Kimi-K3", "nebius", "nebius-env-key", api_base)


def test_a_nebius_api_base_keeps_the_callers_key_over_the_server_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-env-key")
    _, provider, api_key, _ = litellm.get_llm_provider(
        model="moonshotai/Kimi-K3", api_base="https://api.tokenfactory.nebius.com/v1", api_key="callers-own-key"
    )

    assert (provider, api_key) == ("nebius", "callers-own-key")


def test_a_plain_http_nebius_api_base_gets_no_server_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-env-key")
    _, provider, api_key, _ = litellm.get_llm_provider(
        model="moonshotai/Kimi-K3", api_base="http://api.tokenfactory.nebius.com/v1"
    )

    assert (provider, api_key) == (None, None)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", _models_declaring_reasoning_levels())
@pytest.mark.parametrize("effort", REASONING_EFFORT_STRENGTH_ORDER)
def test_nebius_sends_only_a_declared_reasoning_effort_at_least_as_strong(model: str, effort: str) -> None:
    declared: Final = _catalog_rows()[model]["reasoning_effort_levels"]
    assert isinstance(declared, list)
    ranked: Final = [level for level in declared if level in REASONING_EFFORT_STRENGTH_ORDER]
    strongest: Final = max(REASONING_EFFORT_STRENGTH_ORDER.index(level) for level in ranked)
    sent: Final = _sent_body(model, reasoning_effort=effort)["reasoning_effort"]

    assert sent in declared
    assert effort not in declared or sent == effort
    assert REASONING_EFFORT_STRENGTH_ORDER.index(sent) >= min(REASONING_EFFORT_STRENGTH_ORDER.index(effort), strongest)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", _models_declaring_reasoning_levels())
@pytest.mark.parametrize("effort", REASONING_EFFORT_STRENGTH_ORDER)
def test_nebius_sends_an_object_reasoning_effort_as_the_string_level_it_would_send_for_that_effort(
    model: str, effort: str
) -> None:
    sent: Final = _sent_body(model, reasoning_effort={"effort": effort, "summary": "auto"})["reasoning_effort"]

    assert sent == _sent_body(model, reasoning_effort=effort)["reasoning_effort"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_drops_a_reasoning_effort_with_no_effort_level_when_drop_params_is_on() -> None:
    model: Final = _models_declaring_reasoning_levels()[0]

    assert "reasoning_effort" not in _sent_body(model, reasoning_effort={"summary": "auto"}, drop_params=True)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", _models_declaring_reasoning_levels())
@pytest.mark.parametrize("effort", REASONING_EFFORT_STRENGTH_ORDER)
def test_a_nebius_prefixed_model_name_rounds_reasoning_effort_like_the_bare_name(model: str, effort: str) -> None:
    def mapped(name: str) -> dict[str, object]:
        return litellm.NebiusConfig().map_openai_params({"reasoning_effort": effort}, {}, name, drop_params=False)

    assert mapped(f"nebius/{model}") == mapped(model)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["acme/unlisted-reasoner", *_models_declaring_reasoning_levels()[:1]])
def test_nebius_drops_an_unrecognized_reasoning_effort_when_drop_params_is_on(model: str) -> None:
    assert "reasoning_effort" not in _sent_body(model, reasoning_effort="bogus", drop_params=True)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("effort", ["none", *REASONING_EFFORT_STRENGTH_ORDER])
def test_nebius_forwards_reasoning_effort_unchanged_for_a_model_the_catalog_does_not_describe(effort: str) -> None:
    assert _sent_body("acme/unlisted-reasoner", reasoning_effort=effort)["reasoning_effort"] == effort


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("none", None),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "high"),
    ],
)
@pytest.mark.parametrize("per_call", [True, False])
def test_nebius_sends_an_undescribed_model_only_levels_every_chat_model_accepts_when_drop_params_is_on(
    monkeypatch: pytest.MonkeyPatch, effort: str, expected: str | None, per_call: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", not per_call)
    params: Final = {"drop_params": True} if per_call else {}

    assert _sent_body("acme/unlisted-reasoner", reasoning_effort=effort, **params).get("reasoning_effort") == expected


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("effort", ["none", *REASONING_EFFORT_STRENGTH_ORDER])
def test_drop_params_leaves_reasoning_effort_alone_for_a_catalog_model_that_declares_no_levels(effort: str) -> None:
    model: Final = next(
        name
        for name, row in _catalog_rows().items()
        if row.get("supports_reasoning") and "reasoning_effort_levels" not in row
    )

    assert _sent_body(model, reasoning_effort=effort, drop_params=True)["reasoning_effort"] == effort


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("effort", ["none", "max"])
def test_an_undescribed_nebius_model_keeps_the_levels_its_deployment_declares_when_drop_params_is_on(
    effort: str,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "unlisted",
                "litellm_params": {
                    "model": "nebius/acme/unlisted-reasoner",
                    "api_key": "nebius-test-key",
                    "drop_params": True,
                },
                "model_info": {"reasoning_effort_levels": ["none", "high", "max"]},
            }
        ]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response("acme/unlisted-reasoner"))
        router.completion(model="unlisted", messages=[{"role": "user", "content": "Hi"}], reasoning_effort=effort)

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == effort


@pytest.mark.usefixtures("local_model_cost_map")
def test_allowed_openai_params_sends_an_undescribed_nebius_model_the_level_as_asked_when_drop_params_is_on() -> None:
    sent: Final = _sent_body(
        "acme/unlisted-reasoner",
        reasoning_effort="max",
        drop_params=True,
        allowed_openai_params=["reasoning_effort"],
    )

    assert sent["reasoning_effort"] == "max"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", _models_declaring_reasoning_levels())
@pytest.mark.parametrize("effort", REASONING_EFFORT_STRENGTH_ORDER)
def test_nebius_rounds_reasoning_effort_down_when_the_operator_asks(
    monkeypatch: pytest.MonkeyPatch, model: str, effort: str
) -> None:
    monkeypatch.setattr(litellm, "reasoning_effort_rounding", "down")
    declared: Final = _catalog_rows()[model]["reasoning_effort_levels"]
    assert isinstance(declared, list)
    weakest: Final = min(
        REASONING_EFFORT_STRENGTH_ORDER.index(level) for level in declared if level in REASONING_EFFORT_STRENGTH_ORDER
    )
    sent: Final = _sent_body(model, reasoning_effort=effort)["reasoning_effort"]

    assert sent in declared
    assert effort not in declared or sent == effort
    assert REASONING_EFFORT_STRENGTH_ORDER.index(sent) <= max(REASONING_EFFORT_STRENGTH_ORDER.index(effort), weakest)


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_rounds_reasoning_effort_the_way_each_deployment_configured() -> None:
    model: Final = next(
        m
        for m in _models_declaring_reasoning_levels()
        if "xhigh" not in _catalog_rows()[m]["reasoning_effort_levels"]
        and {"high", "max"} <= set(_catalog_rows()[m]["reasoning_effort_levels"])
    )
    deployment: Final = {"model": f"nebius/{model}", "api_key": "nebius-test-key"}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "rounds-down",
                "litellm_params": deployment,
                "model_info": {"id": "rounds-down", "reasoning_effort_rounding": "down"},
            },
            {
                "model_name": "rounds-by-default",
                "litellm_params": deployment,
                "model_info": {"id": "rounds-by-default"},
            },
        ]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response(model))
        for model_name in ("rounds-down", "rounds-by-default"):
            router.completion(model=model_name, messages=[{"role": "user", "content": "Hi"}], reasoning_effort="xhigh")

    assert [json.loads(call.request.content)["reasoning_effort"] for call in route.calls] == ["high", "max"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_rounds_onto_the_levels_register_model_declares() -> None:
    litellm.register_model(
        {
            "nebius/acme/registered-reasoner": {
                "litellm_provider": "nebius",
                "mode": "chat",
                "supports_reasoning": True,
                "reasoning_effort_levels": ["low", "high"],
            }
        }
    )

    assert _sent_body("acme/registered-reasoner", reasoning_effort="medium")["reasoning_effort"] == "high"


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_sends_no_reasoning_effort_for_the_provider_default() -> None:
    assert "reasoning_effort" not in _sent_body(_first_model(reasoning=True), reasoning_effort="default")


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("reasoning", [True, False])
def test_a_nebius_prefixed_model_name_reports_the_same_reasoning_effort_support(reasoning: bool) -> None:
    model: Final = _first_model(reasoning=reasoning)
    supported: Final = litellm.get_supported_openai_params(model=f"nebius/{model}")

    assert supported is not None
    assert ("reasoning_effort" in supported) is reasoning


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_refuses_reasoning_effort_for_a_catalog_model_without_reasoning() -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        _sent_body(_first_model(reasoning=False), reasoning_effort="high")


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("per_call", "global_drop_params", "expected"),
    [
        pytest.param({"drop_params": True}, False, None, id="per_call"),
        pytest.param({}, True, None, id="global"),
        pytest.param({"drop_params": False}, False, "none", id="off"),
    ],
)
def test_nebius_drops_reasoning_off_only_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, per_call: dict[str, bool], global_drop_params: bool, expected: str | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    model: Final = _first_model(reasoning=True, declares_none=False)

    assert _sent_body(model, reasoning_effort="none", **per_call).get("reasoning_effort") == expected


@pytest.mark.usefixtures("local_model_cost_map")
def test_a_sibling_deployments_declared_levels_leave_the_nebius_request_alone() -> None:
    model: Final = next(
        m for m in _models_declaring_reasoning_levels() if "medium" in _catalog_rows()[m]["reasoning_effort_levels"]
    )
    deployment: Final = {"model": f"nebius/{model}", "api_key": "nebius-test-key"}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "declared",
                "litellm_params": deployment,
                "model_info": {"reasoning_effort_levels": ["high"]},
            },
            {"model_name": "sibling", "litellm_params": deployment},
        ]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response(model))
        router.completion(model="sibling", messages=[{"role": "user", "content": "Hi"}], reasoning_effort="medium")

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "medium"


@pytest.mark.usefixtures("local_model_cost_map")
def test_a_sibling_deployment_marked_non_reasoning_leaves_the_nebius_request_alone() -> None:
    model: Final = _first_model(reasoning=True)
    deployment: Final = {"model": f"nebius/{model}", "api_key": "nebius-test-key"}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "marked", "litellm_params": deployment, "model_info": {"supports_reasoning": False}},
            {"model_name": "sibling", "litellm_params": deployment},
        ]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response(model))
        router.completion(model="sibling", messages=[{"role": "user", "content": "Hi"}], reasoning_effort="high")

    assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "high"


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_responses_reasoning_effort_reaches_the_chat_bridge_rounded() -> None:
    model: Final = next(
        m for m in _models_declaring_reasoning_levels() if "xhigh" not in _catalog_rows()[m]["reasoning_effort_levels"]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(TOKEN_FACTORY_CHAT_URL).respond(200, json=_chat_response(model))
        litellm.responses(
            model=f"nebius/{model}", input="What is 2+2?", reasoning={"effort": "xhigh"}, api_key="nebius-test-key"
        )

    assert (
        json.loads(route.calls.last.request.content)["reasoning_effort"]
        in _catalog_rows()[model]["reasoning_effort_levels"]
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_lists_every_live_catalog_model() -> None:
    live: Final = {f"nebius/{model}" for model, row in _catalog_rows().items() if not is_hidden_as_retired(row)}

    assert live <= set(litellm.get_valid_models(custom_llm_provider="nebius"))


@pytest.mark.usefixtures("local_model_cost_map")
def test_nebius_hides_catalog_models_past_their_deprecation_date() -> None:
    retired: Final = {f"nebius/{model}" for model, row in _catalog_rows().items() if is_past_deprecation_date(row)}

    assert retired
    assert retired.isdisjoint(litellm.get_valid_models(custom_llm_provider="nebius"))


def test_nebius_lists_models_from_the_token_factory_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_BASE", raising=False)
    with respx.mock() as upstream:
        route: Final = upstream.get("https://api.tokenfactory.nebius.com/v1/models").mock(
            return_value=httpx.Response(
                200, json={"object": "list", "data": [{"id": "moonshotai/Kimi-K3"}, {"id": "acme/new-model"}]}
            )
        )
        models: Final = litellm.get_valid_models(
            check_provider_endpoint=True, custom_llm_provider="nebius", api_key="nebius-listing-key"
        )

    assert models == ["nebius/moonshotai/Kimi-K3", "nebius/acme/new-model"]
    assert route.calls.last.request.headers["Authorization"] == "Bearer nebius-listing-key"
