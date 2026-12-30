import os
from pathlib import Path
from typing import Final
import traceback
from unittest import mock
import pytest

from dotenv import load_dotenv

import litellm.proxy
import litellm.proxy.proxy_server

load_dotenv()
import io

# this file is to test litellm/proxy

import asyncio
import logging

import yaml

import litellm
from litellm.proxy.proxy_server import ProxyConfig
from tests._master_key import MASTER_KEY

INVALID_FILES = ["config_with_missing_include.yaml"]


@pytest.mark.asyncio
async def test_basic_reading_configs_from_files():
    """
    Test that the config is read correctly from the files in the example_config_yaml folder
    """
    proxy_config_instance = ProxyConfig()
    current_path = os.path.dirname(os.path.abspath(__file__))
    example_config_yaml_path = os.path.join(current_path, "example_config_yaml")

    # get all the files from example_config_yaml
    files = [f for f in os.listdir(example_config_yaml_path) if f.endswith((".yaml", ".yml"))]
    print(files)

    for file in files:
        if file in INVALID_FILES:  # these are intentionally invalid files
            continue
        print("reading file=", file)
        config_path = os.path.join(example_config_yaml_path, file)
        config = await proxy_config_instance.get_config(config_file_path=config_path)
        print(config)


@pytest.mark.asyncio
async def test_read_config_from_bad_file_path():
    """
    Raise an exception if the file path is not valid
    """
    proxy_config_instance = ProxyConfig()
    config_path = "non-existent-file.yaml"
    with pytest.raises(Exception, match="Config file not found"):
        config = await proxy_config_instance.get_config(config_file_path=config_path)


@pytest.mark.asyncio
async def test_read_config_file_with_os_environ_vars():
    """
    Ensures os.environ variables are read correctly from config.yaml
    Following vars are set as os.environ variables in the config.yaml file
    - DEFAULT_USER_ROLE
    - AWS_ACCESS_KEY_ID
    - AWS_SECRET_ACCESS_KEY
    - AZURE_GPT_4O
    - FIREWORKS
    """

    _env_vars_for_testing = {
        "DEFAULT_USER_ROLE": "admin",
        "AWS_ACCESS_KEY_ID": "1234567890",
        "AWS_SECRET_ACCESS_KEY": "1234567890",
        "AZURE_GPT_4O": "1234567890",
        "FIREWORKS": "1234567890",
    }

    _old_env_vars = {}
    for key, value in _env_vars_for_testing.items():
        if key in os.environ:
            _old_env_vars[key] = os.environ.get(key)
        os.environ[key] = value

    # Read config
    proxy_config_instance = ProxyConfig()
    current_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_path, "example_config_yaml", "config_with_env_vars.yaml")
    config = await proxy_config_instance.get_config(config_file_path=config_path)
    print(config)

    # Add assertions
    assert config["litellm_settings"]["default_internal_user_params"]["user_role"] == "admin"
    assert config["litellm_settings"]["s3_callback_params"]["s3_aws_access_key_id"] == "1234567890"
    assert config["litellm_settings"]["s3_callback_params"]["s3_aws_secret_access_key"] == "1234567890"

    for model in config["model_list"]:
        if "azure" in model["litellm_params"]["model"]:
            assert model["litellm_params"]["api_key"] == "1234567890"
        elif "fireworks" in model["litellm_params"]["model"]:
            assert model["litellm_params"]["api_key"] == "1234567890"

    # cleanup
    for key, value in _env_vars_for_testing.items():
        if key in _old_env_vars:
            os.environ[key] = _old_env_vars[key]
        else:
            del os.environ[key]


@pytest.mark.asyncio
async def test_basic_include_directive():
    """
    Test that the include directive correctly loads and merges configs
    """
    proxy_config_instance = ProxyConfig()
    current_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_path, "example_config_yaml", "config_with_include.yaml")

    config = await proxy_config_instance.get_config(config_file_path=config_path)

    # Verify the included model list was merged
    assert len(config["model_list"]) > 0
    assert any(model["model_name"] == "included-model" for model in config["model_list"])

    # Verify original config settings remain
    assert config["litellm_settings"]["callbacks"] == ["prometheus"]


@pytest.mark.asyncio
async def test_missing_include_file():
    """
    Test that a missing included file raises FileNotFoundError
    """
    proxy_config_instance = ProxyConfig()
    current_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_path, "example_config_yaml", "config_with_missing_include.yaml")

    with pytest.raises(FileNotFoundError):
        await proxy_config_instance.get_config(config_file_path=config_path)


@pytest.mark.asyncio
async def test_multiple_includes():
    """
    Test that multiple files in the include list are all processed correctly
    """
    proxy_config_instance = ProxyConfig()
    current_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_path, "example_config_yaml", "config_with_multiple_includes.yaml")

    config = await proxy_config_instance.get_config(config_file_path=config_path)

    # Verify models from both included files are present
    assert len(config["model_list"]) == 2
    assert any(model["model_name"] == "included-model-1" for model in config["model_list"])
    assert any(model["model_name"] == "included-model-2" for model in config["model_list"])

    # Verify original config settings remain
    assert config["litellm_settings"]["callbacks"] == ["prometheus"]


def test_add_callbacks_from_db_config():
    """Test that callbacks are added correctly and duplicates are prevented"""
    # Setup
    from litellm.integrations.langfuse.langfuse_prompt_management import (
        LangfusePromptManagement,
    )

    proxy_config = ProxyConfig()

    # Test Case 1: Add new callbacks
    config_data = {
        "litellm_settings": {
            "success_callback": ["langfuse", "custom_callback_api"],
            "failure_callback": ["langfuse"],
        }
    }

    proxy_config._add_callbacks_from_db_config(config_data)

    # 1 instance of LangfusePromptManagement should exist in litellm.success_callback
    num_langfuse_instances = sum(
        isinstance(callback, LangfusePromptManagement) for callback in litellm.success_callback
    )
    assert num_langfuse_instances == 1
    assert len(litellm.success_callback) == 2
    assert len(litellm.failure_callback) == 1

    # Test Case 2: Try adding duplicate callbacks
    proxy_config._add_callbacks_from_db_config(config_data)

    # Verify no duplicates were added
    assert len(litellm.success_callback) == 2
    assert len(litellm.failure_callback) == 1


def test_add_callbacks_invalid_input():
    """Test handling of invalid input for callbacks"""
    proxy_config = ProxyConfig()

    # Test Case 1: Invalid callback format
    config_data = {
        "litellm_settings": {
            "success_callback": "invalid_string_format",  # Should be a list
            "failure_callback": 123,  # Should be a list
        }
    }

    proxy_config._add_callbacks_from_db_config(config_data)

    # Verify no callbacks were added with invalid input
    assert len(litellm.success_callback) == 0
    assert len(litellm.failure_callback) == 0

    # Test Case 2: Missing litellm_settings
    config_data = {}
    proxy_config._add_callbacks_from_db_config(config_data)

    # Verify no callbacks were added
    assert len(litellm.success_callback) == 0
    assert len(litellm.failure_callback) == 0


@pytest.mark.asyncio
async def test_json_logs_calls_turn_on_json():
    """
    Test that json_logs: true in litellm_settings calls litellm.turn_on_json()

    This is a regression test for the bug where json_logs in config file
    would only set the attribute but not actually enable JSON logging.
    See: https://github.com/BerriAI/litellm/issues/XXXX
    """
    import tempfile

    import yaml

    # Create a temporary config file with json_logs: true
    config_content = {
        "model_list": [
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4", "api_key": "test-key"},
            }
        ],
        "litellm_settings": {"json_logs": True},
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as temp_file:
        yaml.dump(config_content, temp_file)
        temp_file_path = temp_file.name

    try:
        proxy_config = ProxyConfig()

        # Mock _turn_on_json to track if it gets called
        with mock.patch("litellm.turn_on_json") as mock_turn_on_json:
            await proxy_config.load_config(
                router=None,
                config_file_path=temp_file_path,
            )

            # Verify _turn_on_json was called
            mock_turn_on_json.assert_called_once()

        # Also verify the attribute was set
        assert litellm.json_logs is True

    finally:
        # Cleanup
        os.unlink(temp_file_path)
        litellm.json_logs = False


class TestYamlStorePromptsDbOverride:
    @pytest.mark.asyncio
    async def test_yaml_value_takes_precedence_over_db(self):
        proxy_config = ProxyConfig()
        proxy_config.settings.load_yaml({"store_prompts_in_spend_logs": False})

        with mock.patch("litellm.proxy.proxy_server.general_settings", proxy_config.settings):
            await proxy_config._update_general_settings(
                db_general_settings={"store_prompts_in_spend_logs": True},
            )

            from litellm.proxy import proxy_server

            assert proxy_server.general_settings["store_prompts_in_spend_logs"] is False
            assert proxy_server.general_settings.source("store_prompts_in_spend_logs") == "config"

    @pytest.mark.asyncio
    async def test_db_value_used_when_yaml_does_not_set_key(self):
        proxy_config = ProxyConfig()
        proxy_config.settings.load_yaml({"master_key": "sk-test"})

        with mock.patch("litellm.proxy.proxy_server.general_settings", proxy_config.settings):
            await proxy_config._update_general_settings(
                db_general_settings={"store_prompts_in_spend_logs": True},
            )

            from litellm.proxy import proxy_server

            assert proxy_server.general_settings["store_prompts_in_spend_logs"] is True
            assert proxy_server.general_settings.source("store_prompts_in_spend_logs") == "db"

    @pytest.mark.asyncio
    async def test_admin_ui_change_works_when_yaml_omits_key(self):
        proxy_config = ProxyConfig()
        proxy_config.settings.load_yaml({"master_key": "sk-test"})

        with mock.patch("litellm.proxy.proxy_server.general_settings", proxy_config.settings):
            await proxy_config._update_general_settings(
                db_general_settings={"store_prompts_in_spend_logs": True},
            )
            await proxy_config._update_general_settings(
                db_general_settings={"store_prompts_in_spend_logs": False},
            )

            from litellm.proxy import proxy_server

            assert proxy_server.general_settings["store_prompts_in_spend_logs"] is False
            assert proxy_server.general_settings.source("store_prompts_in_spend_logs") == "db"

    def test_proxy_config_settings_start_unset(self):
        proxy_config = ProxyConfig()

        assert proxy_config.settings.source("store_prompts_in_spend_logs") == "unset"


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled", [["prompt"], "prompts", ["prompts", "tools"]])
async def test_load_config_rejects_unknown_mcp_disabled_capability(tmp_path: Path, disabled: object) -> None:
    import yaml
    from pydantic import ValidationError

    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"general_settings": {"mcp_disabled_capabilities": disabled}}))

    with pytest.raises(ValidationError):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("no_log_mode", ["Redact", "redacted", True])
async def test_load_config_rejects_an_unknown_no_log_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_log_mode: object
) -> None:
    from pydantic import ValidationError

    monkeypatch.setattr(litellm, "no_log_mode", "skip")
    config_path: Final = tmp_path / "config.yaml"
    _ = config_path.write_text(yaml.safe_dump({"litellm_settings": {"no_log_mode": no_log_mode}}))

    with pytest.raises(ValidationError, match="Input should be 'skip' or 'redact'"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_path))
    assert litellm.no_log_mode == "skip"


@pytest.mark.asyncio
@pytest.mark.parametrize("no_log_mode", ["skip", "redact"])
async def test_load_config_sets_a_known_no_log_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_log_mode: str
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", "skip")
    config_path: Final = tmp_path / "config.yaml"
    _ = config_path.write_text(yaml.safe_dump({"litellm_settings": {"no_log_mode": no_log_mode}}))

    _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_path))

    assert litellm.no_log_mode == no_log_mode


@pytest.mark.asyncio
async def test_proxy_config_model_fallbacks_never_becomes_the_sdk_global_fallback_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_fallbacks", None)
    config_file: Final = tmp_path / "config.yaml"
    _ = config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [{"model_name": "gpt-5.4-nano", "litellm_params": {"model": "openai/gpt-5.4-nano"}}],
                "litellm_settings": {"model_fallbacks": ["anthropic/claude-haiku-5-5"]},
            }
        )
    )

    _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert litellm.model_fallbacks is None


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [[], None, {}])
async def test_get_config_keeps_the_general_settings_a_config_sets_over_an_empty_included_section(
    tmp_path: Path, empty: object
) -> None:
    general_settings: Final = {"master_key": MASTER_KEY, "allowed_ips": ["10.9.9.9"]}
    (tmp_path / "shared.yaml").write_text(yaml.safe_dump({"general_settings": empty}))
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"model_list": [], "include": ["shared.yaml"], "general_settings": general_settings})
    )

    config: Final = await ProxyConfig().get_config(config_file_path=str(config_path))

    assert config["general_settings"] == general_settings


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", ["callbacks", [{"callbacks": ["prometheus"]}]])
async def test_get_config_keeps_a_set_litellm_settings_that_is_not_a_mapping(
    tmp_path: Path, settings: object
) -> None:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"model_list": [], "litellm_settings": settings}))

    config: Final = await ProxyConfig().get_config(config_file_path=str(config_path))

    assert config["litellm_settings"] == settings


@pytest.mark.asyncio
async def test_load_config_with_mcp_servers_boots_when_litellm_settings_is_empty(tmp_path: Path) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "litellm_settings": [],
                "mcp_servers": {"empty_settings_server": {"url": "http://127.0.0.1:9/mcp", "transport": "http"}},
            }
        )
    )
    loaded_before: Final = dict(global_mcp_server_manager.config_mcp_servers)

    try:
        await ProxyConfig().load_config(router=None, config_file_path=str(config_path))
        loaded: Final = {server.name for server in global_mcp_server_manager.config_mcp_servers.values()}
    finally:
        global_mcp_server_manager.config_mcp_servers.clear()
        global_mcp_server_manager.config_mcp_servers.update(loaded_before)

    assert "empty_settings_server" in loaded
