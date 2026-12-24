"""Tests for litellm.proxy.read_model_list (Rust AI gateway config bridge)."""

from pathlib import Path

import pytest

from litellm.proxy.read_model_list import read_model_list


def test_read_model_list_resolves_os_environ(monkeypatch, tmp_path):
    """`os.environ/` markers in the model_list are resolved via ProxyConfig."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-resolved-123")
    config = tmp_path / "config.yaml"
    config.write_text(
        "model_list:\n"
        "  - model_name: gpt-realtime\n"
        "    litellm_params:\n"
        "      model: openai/gpt-realtime\n"
        "      api_key: os.environ/OPENAI_API_KEY\n"
    )

    model_list = read_model_list(str(config))

    assert len(model_list) == 1
    params = model_list[0]["litellm_params"]
    assert model_list[0]["model_name"] == "gpt-realtime"
    assert params["model"] == "openai/gpt-realtime"
    assert params["api_key"] == "sk-resolved-123"


def test_read_model_list_missing_key_returns_empty(tmp_path):
    """A config without a model_list yields an empty list, not an error."""
    config = tmp_path / "config.yaml"
    config.write_text("general_settings: {}\n")

    assert read_model_list(str(config)) == []


def test_read_model_list_resolves_a_variable_the_config_files_environment_variables_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LUNA_GATEWAY_KEY", "unset")
    monkeypatch.delenv("LUNA_GATEWAY_KEY")
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text(
        "environment_variables:\n"
        "  LUNA_GATEWAY_KEY: sk-from-the-config-file\n"
        "model_list:\n"
        "  - model_name: luna-gateway\n"
        "    litellm_params:\n"
        "      model: openai/gpt-6-luna\n"
        "      api_key: os.environ/LUNA_GATEWAY_KEY\n"
    )

    model_list = read_model_list(str(config))

    assert model_list[0]["litellm_params"]["api_key"] == "sk-from-the-config-file"
