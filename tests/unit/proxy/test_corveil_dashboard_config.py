import json
from pathlib import Path

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import AllCallbacks


def _corveil_config() -> dict:
    path = Path(litellm.__file__).parent / "integrations" / "callback_configs.json"
    return next(config for config in json.loads(path.read_text()) if config["id"] == "corveil")


def test_corveil_is_offered_in_the_ui_callback_registry() -> None:
    entry = AllCallbacks().corveil

    assert entry.litellm_callback_name == "corveil"
    assert entry.ui_callback_name == "Corveil"


def test_the_dashboard_dropdown_asks_for_a_secret_key_and_an_optional_url() -> None:
    entry = _corveil_config()

    assert entry["displayName"] == "Corveil"
    assert entry["dynamic_params"]["CORVEIL_API_KEY"]["type"] == "password"
    assert entry["dynamic_params"]["CORVEIL_API_KEY"]["required"] is True
    assert entry["dynamic_params"]["CORVEIL_URL"]["required"] is False


def test_the_dropdown_fields_are_the_env_vars_the_logger_reads() -> None:
    assert tuple(_corveil_config()["dynamic_params"]) == tuple(CustomLogger.get_callback_env_vars("corveil"))


def test_the_dropdown_logo_asset_exists() -> None:
    logo = _corveil_config()["logo"]
    asset = Path(litellm.__file__).parent / "ui" / "litellm-dashboard" / "public" / "assets" / "logos" / logo

    assert asset.is_file()
