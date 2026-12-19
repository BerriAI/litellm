from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog

LOGO_PREFIX: Final = "/ui/assets/logos/"
LOGO_DIRECTORY: Final = Path(litellm.__file__).parent / "ui/litellm-dashboard/public/assets/logos"
HOSTED: Final = tuple(
    preset for preset in load_mcp_catalog()["servers"] if preset.get("url") and not preset.get("self_hosted")
)


def test_every_hosted_preset_can_be_installed_by_name() -> None:
    assert all(preset["url"].startswith("https://") and preset["auth_type"] for preset in HOSTED)
    assert {preset["transport"] for preset in HOSTED} == {"http"}
    keys: Final = tuple(preset["url"].rstrip("/") for preset in HOSTED)
    assert len(set(keys)) == len(keys), "two presets point at one endpoint"
    for preset in HOSTED:
        if "oauth_client" in preset:
            assert preset["auth_type"] == "oauth2", preset["name"]
            assert preset["oauth_client"]["vendor"], preset["name"]
            assert preset["oauth_client"]["setup_url"].startswith("https://"), preset["name"]


def test_microsoft_presets_ask_for_a_refresh_token() -> None:
    scopes: Final = {
        preset["name"]: preset["oauth_client"]["scopes"]
        for preset in HOSTED
        if "oauth_client" in preset and preset["oauth_client"]["vendor"] == "microsoft"
    }
    assert scopes and all("offline_access" in requested for requested in scopes.values()), scopes


@pytest.mark.parametrize("preset", HOSTED, ids=lambda preset: preset["name"])
def test_every_bundled_logo_exists(preset: dict[str, str]) -> None:
    icon: Final = preset.get("icon_url")
    assert icon is None or (LOGO_DIRECTORY / icon.removeprefix(LOGO_PREFIX)).is_file()
