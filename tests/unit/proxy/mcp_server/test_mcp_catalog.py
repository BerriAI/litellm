from pathlib import Path
from typing import Final, cast
from urllib.parse import parse_qs, urlsplit

import pytest

import litellm
from litellm.proxy.mcp_server.mcp_catalog import (
    CatalogPreset,
    auth_method_for_new_client,
    awaits_client_registration,
    load_mcp_catalog,
    mcp_url_key,
    missing_client_detail,
    one_click_refusal,
)
from litellm.proxy.mcp_server.oauth_utils import build_upstream_authorize_url
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer

GITHUB_URL: Final = "https://api.githubcopilot.com/mcp/"
NOTION_URL: Final = "https://mcp.notion.com/mcp"
SSO: Final = "https://sso.example"
LOGO_PREFIX: Final = "/ui/assets/logos/"
LOGO_DIRECTORY: Final = Path(litellm.__file__).parent / "ui/litellm-dashboard/public/assets/logos"
HOSTED: Final = tuple(
    preset for preset in load_mcp_catalog()["servers"] if preset.get("url") and not preset.get("self_hosted")
)


def _server(**overrides: object) -> MCPServer:
    return MCPServer.model_validate(
        {
            "server_id": "id-1",
            "name": "github",
            "server_name": "github",
            "url": GITHUB_URL,
            "transport": "http",
            "auth_type": MCPAuth.oauth2,
            "oauth2_flow": "authorization_code",
            **overrides,
        }
    )


@pytest.mark.parametrize(
    ("changes", "public_url", "waiting"),
    [
        ({}, "https://gateway.example", True),
        ({"client_id": "app"}, "https://gateway.example", False),
        ({}, None, False),
        ({"oauth2_flow": "client_credentials"}, "https://gateway.example", False),
        ({"auth_type": MCPAuth.api_key}, "https://gateway.example", False),
        ({"configured_authorization_url": f"{SSO}/authorize"}, "https://gateway.example", False),
        ({"configured_token_url": f"{SSO}/token"}, "https://gateway.example", False),
        ({"configured_registration_url": f"{SSO}/register"}, "https://gateway.example", False),
        ({"client_id_metadata_document_supported": True}, "https://gateway.example", False),
        ({"url": "https://mcp.example.com/mcp"}, "https://gateway.example", False),
        ({"url": GITHUB_URL}, "https://gateway.example", False),
    ],
    ids=[
        "waiting",
        "has_a_client",
        "no_public_url",
        "client_credentials",
        "not_oauth",
        "own_authorization_url",
        "own_token_url",
        "own_registration_url",
        "reads_our_metadata",
        "outside_the_catalog",
        "admin_supplies_the_client",
    ],
)
def test_a_server_awaits_registration_only_when_an_admin_can_register_it(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object], public_url: str | None, waiting: bool
) -> None:
    if public_url is None:
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("PROXY_BASE_URL", public_url)

    assert awaits_client_registration(_server(**{"url": NOTION_URL, **changes})) is waiting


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


@pytest.mark.parametrize(
    ("overrides", "entry"),
    [
        ({}, "github"),
        ({"url": "https://API.githubcopilot.com/mcp"}, "github"),
        ({"client_id": "customer-app"}, None),
        (
            {
                "auth_profiles": (
                    {
                        "id": "build",
                        "auth_type": "oauth2",
                        "oauth2_flow": "client_credentials",
                        "client_id": "customer-app",
                    },
                )
            },
            "github",
        ),
        ({"url": "https://mcp.notion.com/mcp"}, None),
        ({"url": "https://github.internal.example/mcp"}, None),
        ({"url": "https://[broken"}, None),
        ({"url": None}, None),
        ({"auth_type": MCPAuth.bearer_token, "oauth2_flow": None}, None),
        ({"oauth2_flow": "client_credentials"}, None),
        ({"delegate_auth_to_upstream": True}, None),
        ({"configured_authorization_url": "https://broker.example/authorize"}, None),
        ({"configured_token_url": "https://broker.example/token"}, None),
        ({"configured_registration_url": "https://broker.example/register"}, None),
        ({"registration_url": "https://github.com/partners-only/register"}, "github"),
        ({"issuer": "https://broker.example", "issuer_is_anchored": True}, None),
        ({"issuer": "https://github.com/login/oauth"}, "github"),
    ],
)
def test_a_client_is_missing_only_when_the_gateway_has_no_way_to_sign_users_in(
    overrides: dict[str, object], entry: str | None
) -> None:
    detail: Final = missing_client_detail(_server(**overrides))
    assert (detail and detail["catalog_name"]) == entry


def test_a_row_outside_the_registry_has_no_missing_client() -> None:
    assert missing_client_detail(None) is None


ZOOM_URL: Final = next(preset["url"] for preset in HOSTED if preset["name"] == "zoom")


@pytest.mark.parametrize(
    ("overrides", "submitted", "method"),
    [
        ({"url": ZOOM_URL}, {"client_id": "app", "client_secret": "<SECRET>"}, "client_secret_basic"),
        ({"url": ZOOM_URL}, {"client_id": "app"}, None),
        ({"url": ZOOM_URL}, {"client_id": "app", "client_secret": ""}, None),
        ({"url": ZOOM_URL, "client_secret": "<SECRET>"}, {"client_id": "app"}, "client_secret_basic"),
        ({"url": ZOOM_URL, "client_secret": "<SECRET>"}, {"client_id": "app", "client_secret": ""}, None),
        ({"url": ZOOM_URL, "client_secret": "<SECRET>"}, {"client_id": "app", "client_secret": None}, None),
        ({"url": ZOOM_URL}, {"client_id": "app", "token_endpoint_auth_method": "client_secret_post"}, None),
        ({"url": ZOOM_URL, "token_endpoint_auth_method": "client_secret_post"}, {"client_id": "app"}, None),
        ({"url": ZOOM_URL, "client_id": "saved"}, {"client_id": "app"}, None),
        ({"url": ZOOM_URL}, {"scopes": ["read"]}, None),
        ({}, {"client_id": "app"}, None),
    ],
)
def test_a_new_client_gets_the_auth_method_its_entry_asks_for(
    overrides: dict[str, object], submitted: dict[str, object], method: str | None
) -> None:
    assert auth_method_for_new_client(_server(**overrides), submitted) == method
