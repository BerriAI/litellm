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
