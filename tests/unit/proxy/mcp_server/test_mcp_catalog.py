from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest

import litellm
from litellm.proxy.mcp_server.mcp_catalog import _read_catalog
from litellm.proxy.mcp_server.oauth_utils import build_upstream_authorize_url

LOGO_PREFIX: Final = "/ui/assets/logos/"
LOGO_DIRECTORY: Final = Path(litellm.__file__).parent / "ui/litellm-dashboard/public/assets/logos"
HOSTED: Final = tuple(
    preset for preset in _read_catalog(True)["servers"] if preset.get("url") and not preset.get("self_hosted")
)


@pytest.fixture(autouse=True)
def _catalog_switch_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_CATALOG", "true")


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


@pytest.mark.parametrize(("query", "access"), [("", "offline"), ("?token_access_type=online", "online")])
def test_dropbox_sign_in_asks_for_a_refresh_token(query: str, access: str) -> None:
    url: Final = build_upstream_authorize_url(f"https://www.dropbox.com/oauth2/authorize{query}", {"client_id": "app"})
    assert parse_qs(urlsplit(url).query) == {"token_access_type": [access], "client_id": ["app"]}


@pytest.mark.parametrize("preset", HOSTED, ids=lambda preset: preset["name"])
def test_every_bundled_logo_exists(preset: dict[str, str]) -> None:
    icon: Final = preset.get("icon_url")
    assert icon is None or (LOGO_DIRECTORY / icon.removeprefix(LOGO_PREFIX)).is_file()
