from pathlib import Path
from typing import Final, cast
from urllib.parse import parse_qs, urlsplit

import pytest

import litellm
from litellm.proxy.mcp_server.mcp_catalog import CatalogPreset, _read_catalog, mcp_url_key, one_click_refusal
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
    keys: Final = tuple(mcp_url_key(preset["url"]) for preset in HOSTED)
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


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ("https://mcp.notion.com/mcp", "https://MCP.Notion.com/mcp/", True),
        ("https://mcp.notion.com/mcp", "https://mcp.notion.com:443/mcp", True),
        ("https://mcp.notion.com/mcp", "https://mcp.notion.com:8443/mcp", False),
        ("https://mcp.notion.com/mcp", "https://mcp.notion.com/sse", False),
        ("https://aws.example/mcp?oauth=initialize", "https://aws.example/mcp", False),
    ],
)
def test_url_key_ignores_only_spelling(left: str, right: str, same: bool) -> None:
    assert (mcp_url_key(left) == mcp_url_key(right)) is same


@pytest.mark.parametrize("url", [None, "", "https://[broken", "https://mcp.notion.com:port/mcp"])
def test_an_unusable_url_has_no_key(url: str | None) -> None:
    assert mcp_url_key(url) is None


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, None),
        ({"url": ""}, "needs a URL"),
        ({"self_hosted": True}, "needs a URL"),
        ({"transport": "sse"}, "uses sse"),
        ({"localhost_only": True}, "on localhost"),
    ],
)
def test_only_a_vendor_hosted_http_server_is_added_by_name(changes: dict[str, object], reason: str | None) -> None:
    preset: Final = cast(CatalogPreset, {"url": "https://mcp.example.com/mcp", "transport": "http", **changes})
    refusal: Final = one_click_refusal(preset)
    assert refusal is None if reason is None else reason in refusal

