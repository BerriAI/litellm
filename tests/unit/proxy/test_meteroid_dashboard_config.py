from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger


class DashboardField(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    required: bool


class DashboardCallbackConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    displayName: str
    logo: str
    supports_key_team_logging: bool
    dynamic_params: Mapping[str, DashboardField]


def _meteroid_config() -> DashboardCallbackConfig:
    path: Final = Path(litellm.__file__).parent / "integrations" / "callback_configs.json"
    configs: Final = TypeAdapter(tuple[DashboardCallbackConfig, ...]).validate_json(path.read_text())
    return next(config for config in configs if config.id == "meteroid")


def test_meteroid_appears_in_the_dashboard_callback_dropdown_with_only_the_key_required():
    entry: Final = _meteroid_config()

    assert entry.displayName == "Meteroid"
    assert entry.dynamic_params["METEROID_API_KEY"].type == "password"
    assert [name for name, field in entry.dynamic_params.items() if field.required] == ["METEROID_API_KEY"]


def test_the_dropdown_logo_asset_exists():
    repo_root: Final = Path(litellm.__file__).parent.parent
    asset: Final = (
        repo_root / "litellm" / "ui" / "litellm-dashboard" / "public" / "assets" / "logos" / _meteroid_config().logo
    )

    assert asset.is_file()


def test_the_dropdown_fields_are_the_env_vars_the_logger_reads():
    assert tuple(_meteroid_config().dynamic_params) == tuple(CustomLogger.get_callback_env_vars("meteroid"))
