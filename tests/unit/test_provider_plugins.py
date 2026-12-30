import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.provider_plugins import load_provider_plugin, register_provider_plugin


def _install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entries: str) -> None:
    metadata: Final = tmp_path / "test_provider-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: test-provider\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text(entries)
    monkeypatch.syspath_prepend(str(tmp_path))


def test_installed_plugin_routes_only_after_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [])
    monkeypatch.setattr(litellm, "provider_list", litellm.provider_list.copy())
    monkeypatch.setattr(litellm, "_custom_providers", [])
    (tmp_path / "sample_provider.py").write_text(
        "from litellm import CustomLLM, ModelResponse\n"
        "class Handler(CustomLLM):\n"
        "    def completion(self, model, messages, **kwargs):\n"
        "        return ModelResponse(model=model, choices=[{'message': {'role': 'assistant', "
        "'content': messages[-1]['content'].upper()}}])\n"
        "handler = Handler()\n"
    )
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\nsampleplugin = sample_provider:handler\n")
    assert "sampleplugin" not in litellm.provider_list
    register_provider_plugin("sampleplugin", "test-provider")
    with pytest.raises(ValueError, match="already registered"):
        register_provider_plugin("sampleplugin", "test-provider")
    result: Final = litellm.completion(model="sampleplugin/example", messages=[{"role": "user", "content": "hello"}])
    assert isinstance(result, litellm.ModelResponse)
    assert result.choices[0].message.content == "HELLO"


@pytest.mark.parametrize(
    ("provider", "entries", "error"),
    (
        ("openai", "[litellm.providers.v1]\nopenai = missing:handler", "built into"),
        ("other", "[litellm.providers.v2]\nother = missing:handler", "found 0"),
        ("other", "[litellm.providers.v1]\nother = a:b\nother = c:d", "found 2"),
        ("other/path", "", "Invalid provider"),
    ),
)
def test_rejects_invalid_plugins_before_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, entries: str, error: str
) -> None:
    _install(tmp_path, monkeypatch, entries)
    with pytest.raises(ValueError, match=error):
        load_provider_plugin(provider, "test-provider")


def test_rejects_class_instead_of_handler_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\nother = litellm:CustomLLM")
    with pytest.raises(TypeError, match="CustomLLM instance"):
        load_provider_plugin("other", "test-provider")


def test_does_not_fall_back_to_another_distribution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\nsampleplugin = missing:handler")
    with pytest.raises(ValueError, match="Install 'uninstalled-test-provider'"):
        register_provider_plugin("sampleplugin", "uninstalled-test-provider")
    with pytest.raises(ValueError, match="installed distribution name"):
        register_provider_plugin("sampleplugin", "../test-provider")
    assert all(item["provider"] != "sampleplugin" for item in litellm.custom_provider_map)


def test_gateway_loads_installed_and_dotted_providers_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import _load_provider_map

    (tmp_path / "gateway_example.py").write_text(
        "from litellm import CustomLLM\nplugin = CustomLLM()\nlegacy = CustomLLM()\n"
    )
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\npackaged = gateway_example:plugin\n")

    providers: Final = _load_provider_map(
        [
            {"provider": "packaged", "custom_handler": "plugin:test-provider"},
            {"provider": "existing", "custom_handler": "gateway_example.legacy"},
        ],
        None,
    )

    module: Final = sys.modules["gateway_example"]
    assert {item["provider"]: item["custom_handler"] for item in providers} == {
        "packaged": module.plugin,
        "existing": module.legacy,
    }


@pytest.mark.parametrize("plugin_first", [True, False])
def test_gateway_rejects_duplicate_prefix_before_import(plugin_first: bool) -> None:
    from litellm.proxy.proxy_server import _load_provider_map

    plugin: Final = {"provider": "overlap", "custom_handler": "plugin:missing-package"}
    dotted: Final = {"provider": "overlap", "custom_handler": "missing_package.handler"}
    with pytest.raises(ValueError, match="Duplicate plugin provider 'overlap'"):
        _load_provider_map((plugin, dotted) if plugin_first else (dotted, plugin), None)


@pytest.mark.asyncio
async def test_enabled_plugin_exposes_models_and_prices_token_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.management_endpoints.model_management_endpoints import get_provider_plugins
    from litellm.proxy.proxy_server import _load_provider_map

    (tmp_path / "priced_provider.py").write_text(
        "from litellm import CustomLLM\n"
        "handler = CustomLLM()\n"
        "handler.litellm_provider_metadata = {"
        "'display_name': 'Example Cloud', 'logo': 'data:image/png;base64,AA==', "
        "'api_key_required': True, 'models': {'chat': {'input_cost_per_token': 0.001, 'output_cost_per_token': 0.002}}}\n"
    )
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\npricedexample = priced_provider:handler\n")
    providers: Final = _load_provider_map(
        [{"provider": "pricedexample", "custom_handler": "plugin:test-provider"}], None
    )
    monkeypatch.setattr(litellm, "custom_provider_map", list(providers))
    (entry,) = await get_provider_plugins()
    assert entry.provider_display_name == "Example Cloud"
    assert entry.logo == "data:image/png;base64,AA=="
    assert entry.models == ("pricedexample/chat",)
    assert entry.credential_fields[0].required
    assert litellm.completion_cost(
        model="pricedexample/chat", prompt="test", completion="test", custom_llm_provider="pricedexample"
    ) == pytest.approx(0.003)


@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
async def test_plugin_decisions_config_serves_systemone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, use_async: bool
) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [])
    monkeypatch.setattr(litellm, "provider_list", litellm.provider_list.copy())
    monkeypatch.setattr(litellm, "_custom_providers", [])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    (tmp_path / "decider_provider.py").write_text(
        "from litellm import CustomLLM\n"
        "from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig\n"
        "class Config(BaseDecisionsConfig):\n"
        "    def get_default_api_base(self):\n"
        "        return 'https://decider.example/v1'\n"
        "class Handler(CustomLLM):\n"
        "    def decisions_config(self, model):\n"
        "        return Config() if model == 'decider-1' else None\n"
        "handler = Handler()\n"
    )
    _install(tmp_path, monkeypatch, "[litellm.providers.v1]\ndeciderplugin = decider_provider:handler\n")
    register_provider_plugin("deciderplugin", "test-provider")
    route: Final = respx_mock.post("https://decider.example/v1/systemone").respond(
        json={
            "model": "decider-1",
            "answers": {"is_refund": {"type": "noul", "noul": 0.93}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )
    questions: Final = {"is_refund": {"type": "noul", "instructions": "Is this a refund request?"}}
    state: Final = "Customer asked for a refund"

    result: Final = (
        await litellm.asystemone(model="deciderplugin/decider-1", state=state, questions=questions, api_key="<API_KEY>")
        if use_async
        else litellm.systemone(model="deciderplugin/decider-1", state=state, questions=questions, api_key="<API_KEY>")
    )

    assert result.answers["is_refund"].model_dump(mode="json") == {"type": "noul", "noul": 0.93}
    assert route.calls.last.request.headers["Authorization"] == "Bearer <API_KEY>"
    assert json.loads(route.calls.last.request.content) == {
        "model": "decider-1",
        "state": state,
        "questions": questions,
    }
    with pytest.raises(litellm.BadRequestError, match="Unknown Decisions provider 'deciderplugin'"):
        litellm.systemone(model="deciderplugin/chat-only", state=state, questions=questions)


def test_router_keeps_plugin_deployment_that_serves_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
    from litellm.router_rust.steps.precall import cannot_serve_route

    class Config(BaseDecisionsConfig):
        pass

    class Decider(litellm.CustomLLM):
        def decisions_config(self, model: str) -> BaseDecisionsConfig | None:
            return Config()

    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [
            {"provider": "deciderplugin", "custom_handler": Decider(), "is_plugin": True},
            {"provider": "chatplugin", "custom_handler": litellm.CustomLLM(), "is_plugin": True},
        ],
    )
    monkeypatch.setattr(litellm, "_custom_providers", ["deciderplugin", "chatplugin"])

    assert [
        cannot_serve_route({"litellm_params": {"model": f"{provider}/decider-1"}}, "group", "adecisions")
        for provider in ("deciderplugin", "chatplugin")
    ] == [False, True]


def test_plugin_decisions_config_gets_the_model_without_its_provider_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.decisions.call import get_decisions_provider_config, validate_router_connection
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig

    class Config(BaseDecisionsConfig):
        def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
            raise ValueError("deciderplugin refuses a custom api_base")

    class Decider(litellm.CustomLLM):
        def decisions_config(self, model: str) -> BaseDecisionsConfig | None:
            return Config() if model in ("decider-1", "deciderplugin/native") else None

    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "deciderplugin", "custom_handler": Decider(), "is_plugin": True}]
    )
    monkeypatch.setattr(litellm, "_custom_providers", ["deciderplugin"])

    with pytest.raises(litellm.BadRequestError, match="deciderplugin refuses a custom api_base"):
        validate_router_connection(
            "deciderplugin/decider-1", "deciderplugin", {"api_base": "https://decider.example/v1"}
        )
    assert get_decisions_provider_config("deciderplugin/native", "deciderplugin").__class__ is Config


async def test_a_plugins_own_health_question_and_input_limits_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, DecisionsInputLimits
    from litellm.router_strategy.complexity_router.config import JevClassifierConfig
    from litellm.router_strategy.complexity_router.jev_classifier import jev_input_targets

    score: Final = {"type": "score", "instructions": "How well?", "criteria": ["bad", "good"]}

    class Config(BaseDecisionsConfig):
        health_check_questions = {"quality": score}

        def get_input_limits(
            self, model: str, custom_llm_provider: str, headers: Mapping[str, str]
        ) -> DecisionsInputLimits:
            return DecisionsInputLimits(max_request_tokens=900, max_question_tokens=700)

    class Decider(litellm.CustomLLM):
        def decisions_config(self, model: str) -> BaseDecisionsConfig | None:
            return Config()

    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "deciderplugin", "custom_handler": Decider(), "is_plugin": True}]
    )
    monkeypatch.setattr(litellm, "_custom_providers", ["deciderplugin"])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    params: Final = {
        "model": "deciderplugin/decider-1",
        "api_base": "https://decider.example",
        "api_key": "<API_KEY>",
    }
    router: Final = litellm.Router(model_list=[{"model_name": "classifier", "litellm_params": params}])

    (target,) = jev_input_targets(
        router._core_ctx, JevClassifierConfig.model_validate({"deployment_name": "classifier"})
    )
    assert target.max_tokens == 700

    with respx.mock() as upstream:
        sent: Final = upstream.post("https://decider.example/v1/systemone").respond(
            json={
                "model": "decider-1",
                "answers": {"quality": {"type": "score", "score": 1.0, "legend": {}, "probabilities": {}}},
            }
        )
        _ = await litellm.ahealth_check(params, mode="decisions")
    assert json.loads(sent.calls.last.request.content)["questions"] == {"quality": score}
