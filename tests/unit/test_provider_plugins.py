import sys
from pathlib import Path
from typing import Final

import pytest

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
