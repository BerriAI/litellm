import os
import uuid
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy.discovery_endpoints.ui_discovery_endpoints import router
from litellm.types.proxy.control_plane_endpoints import WorkerRegistryEntry


def test_ui_discovery_endpoints_with_defaults():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/"
        assert data["proxy_base_url"] is None
        assert data["auto_redirect_to_sso"] is False
        assert data["admin_ui_disabled"] is False
        assert data["sso_configured"] is False


def test_ui_discovery_endpoints_with_custom_server_root_path():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/litellm"
        assert data["proxy_base_url"] is None
        assert data["auto_redirect_to_sso"] is False
        assert data["sso_configured"] is False


def test_ui_discovery_endpoints_with_proxy_base_url_when_set():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch(
            "litellm.proxy.utils.get_proxy_base_url",
            return_value="https://proxy.example.com",
        ),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response = client.get("/litellm/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/"
        assert data["proxy_base_url"] == "https://proxy.example.com"
        assert data["auto_redirect_to_sso"] is False
        assert data["sso_configured"] is False


@pytest.mark.parametrize(
    ("gateway_url", "expected_gateway_url"),
    [
        ("https://gw.example.com/", "https://gw.example.com"),
        ("https://us.example.com,https://eu.example.com", None),
        ("https://us.example.com, https://eu.example.com", None),
        ("https://us.example.com/v1,HTTPS://eu.example.com/v1", None),
        ("https://us.example.com,eu.example.com", None),
        ("  https://us.example.com,eu.example.com", None),
        ("us.example.com,eu.example.com", None),
        ("https://us.example.com,", None),
        ("  ", None),
        (None, None),
    ],
)
def test_ui_discovery_endpoints_normalizes_gateway_base_url(
    monkeypatch: pytest.MonkeyPatch,
    gateway_url: str | None,
    expected_gateway_url: str | None,
) -> None:
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)
    client: Final[TestClient] = TestClient(app)

    if gateway_url is None:
        monkeypatch.delenv("LITELLM_GATEWAY_URL", raising=False)
    else:
        monkeypatch.setenv("LITELLM_GATEWAY_URL", gateway_url)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value="https://proxy.example.com"),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response: Final = client.get("/.well-known/litellm-ui-config")

    assert response.status_code == 200
    assert response.json()["proxy_base_url"] == "https://proxy.example.com"
    assert response.json()["gateway_base_url"] == expected_gateway_url


@pytest.mark.parametrize("path", ["/a,b", "/v1,eu/v1"])
def test_gateway_url_with_a_comma_in_its_path_is_served_without_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, path: str
) -> None:
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)
    client: Final[TestClient] = TestClient(app)
    gateway_url: Final = f"https://{uuid.uuid4().hex}.example.com{path}"
    monkeypatch.setenv("LITELLM_GATEWAY_URL", gateway_url)

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        response: Final = client.get("/.well-known/litellm-ui-config")

    assert response.json()["gateway_base_url"] == gateway_url
    assert "LITELLM_GATEWAY_URL" not in caplog.text


def test_comma_joined_gateway_url_logs_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)
    client: Final[TestClient] = TestClient(app)

    monkeypatch.setenv("LITELLM_GATEWAY_URL", "https://gw.example.com")
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        client.get("/.well-known/litellm-ui-config")
        assert "LITELLM_GATEWAY_URL" not in caplog.text

        monkeypatch.setenv("LITELLM_GATEWAY_URL", f"https://{uuid.uuid4().hex}.example.com,https://eu.example.com")
        client.get("/.well-known/litellm-ui-config")

    assert "Ignoring LITELLM_GATEWAY_URL" in caplog.text


def test_comma_joined_gateway_url_is_ignored_on_every_request_but_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)
    client: Final[TestClient] = TestClient(app)
    monkeypatch.setenv("LITELLM_GATEWAY_URL", f"https://{uuid.uuid4().hex}.example.com,https://eu.example.com")

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        responses: Final = tuple(
            client.get(path)
            for path in (
                "/.well-known/litellm-ui-config",
                "/litellm/.well-known/litellm-ui-config",
                "/.well-known/litellm-ui-config",
            )
        )

    assert [response.json()["gateway_base_url"] for response in responses] == [None, None, None]
    assert sum("Ignoring LITELLM_GATEWAY_URL" in record.getMessage() for record in caplog.records) == 1


def test_ui_discovery_endpoints_with_sso_configured_and_auto_redirect_enabled():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"),
        patch(
            "litellm.proxy.utils.get_proxy_base_url",
            return_value="https://proxy.example.com",
        ),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch.dict(
            os.environ,
            {"AUTO_REDIRECT_UI_LOGIN_TO_SSO": "true", "DISABLE_ADMIN_UI": "false"},
            clear=False,
        ),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/litellm"
        assert data["proxy_base_url"] == "https://proxy.example.com"
        assert data["auto_redirect_to_sso"] is True
        assert data["sso_configured"] is True


def test_ui_discovery_endpoints_with_sso_configured_and_auto_redirect_not_set_defaults_to_false():
    """When SSO is configured but AUTO_REDIRECT_UI_LOGIN_TO_SSO is not set, defaults to False."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"),
        patch(
            "litellm.proxy.utils.get_proxy_base_url",
            return_value="https://proxy.example.com",
        ),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        # Ensure AUTO_REDIRECT_UI_LOGIN_TO_SSO is not set (simulate default)
        os.environ.pop("AUTO_REDIRECT_UI_LOGIN_TO_SSO", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/litellm"
        assert data["proxy_base_url"] == "https://proxy.example.com"
        assert data["auto_redirect_to_sso"] is False
        assert data["sso_configured"] is True


def test_ui_discovery_endpoints_with_sso_configured_but_auto_redirect_disabled():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"),
        patch(
            "litellm.proxy.utils.get_proxy_base_url",
            return_value="https://proxy.example.com",
        ),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch.dict(
            os.environ,
            {"AUTO_REDIRECT_UI_LOGIN_TO_SSO": "false", "DISABLE_ADMIN_UI": "false"},
            clear=False,
        ),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/litellm"
        assert data["proxy_base_url"] == "https://proxy.example.com"
        assert data["auto_redirect_to_sso"] is False
        assert data["sso_configured"] is True


def test_ui_discovery_endpoints_with_sso_not_configured_but_auto_redirect_enabled():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(
            os.environ,
            {"AUTO_REDIRECT_UI_LOGIN_TO_SSO": "true", "DISABLE_ADMIN_UI": "false"},
            clear=False,
        ),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/"
        assert data["proxy_base_url"] is None
        assert data["auto_redirect_to_sso"] is False
        assert data["sso_configured"] is False


def test_ui_discovery_endpoints_both_routes_return_same_data():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"),
        patch(
            "litellm.proxy.utils.get_proxy_base_url",
            return_value="https://proxy.example.com",
        ),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch.dict(
            os.environ,
            {"AUTO_REDIRECT_UI_LOGIN_TO_SSO": "true", "DISABLE_ADMIN_UI": "false"},
            clear=False,
        ),
    ):
        response1 = client.get("/.well-known/litellm-ui-config")
        response2 = client.get("/litellm/.well-known/litellm-ui-config")

        assert response1.status_code == 200
        assert response2.status_code == 200
        assert response1.json() == response2.json()


def test_ui_discovery_endpoints_with_auto_redirect_via_general_settings():
    """When auto_redirect_ui_login_to_sso is set in general_settings (config.yaml), it should be honored."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"auto_redirect_ui_login_to_sso": True},
        ),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        os.environ.pop("AUTO_REDIRECT_UI_LOGIN_TO_SSO", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["auto_redirect_to_sso"] is True
        assert data["sso_configured"] is True


def test_ui_discovery_endpoints_with_auto_redirect_env_var_overrides_general_settings():
    """Env var and general_settings should both work — either being true enables the feature."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=True),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"auto_redirect_ui_login_to_sso": False},
        ),
        patch.dict(
            os.environ,
            {"AUTO_REDIRECT_UI_LOGIN_TO_SSO": "true", "DISABLE_ADMIN_UI": "false"},
            clear=False,
        ),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["auto_redirect_to_sso"] is True


def test_ui_discovery_endpoints_with_admin_ui_disabled():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "true"}, clear=False),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["server_root_path"] == "/"
        assert data["proxy_base_url"] is None
        assert data["auto_redirect_to_sso"] is False
        assert data["admin_ui_disabled"] is True
        assert data["sso_configured"] is False


def test_ui_discovery_endpoints_is_control_plane_true_when_workers_configured():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    mock_config = MagicMock()
    mock_config.worker_registry = [
        WorkerRegistryEntry(worker_id="team-a", name="Team A", url="https://worker-1:4001"),
    ]

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch("litellm.proxy.proxy_server.proxy_config", mock_config),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["is_control_plane"] is True
        assert len(data["workers"]) == 1
        assert data["workers"][0]["worker_id"] == "team-a"
        assert data["workers"][0]["name"] == "Team A"
        assert data["workers"][0]["url"] == "https://worker-1:4001"


def test_ui_discovery_endpoints_hide_default_credentials_hint_default_false():
    """Default credentials hint is shown by default (flag false)."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        os.environ.pop("LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT", None)
        os.environ.pop("UI_PASSWORD", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["hide_default_credentials_hint"] is False


def test_ui_discovery_endpoints_hide_default_credentials_hint_when_ui_password_set():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with patch.dict(os.environ, {"UI_PASSWORD": "s3cret-pass", "DISABLE_ADMIN_UI": "false"}, clear=False):
        os.environ.pop("LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        assert response.json()["hide_default_credentials_hint"] is True


@pytest.mark.parametrize(
    "env_overrides",
    [
        pytest.param({"UI_USERNAME": "opsadmin"}, id="username_only_keeps_master_key_password"),
        pytest.param({"UI_PASSWORD": ""}, id="empty_password_is_not_set"),
    ],
)
def test_ui_discovery_endpoints_keeps_default_credentials_hint_without_real_ui_password(env_overrides):
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false", **env_overrides}, clear=False):
        os.environ.pop("LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT", None)
        if "UI_PASSWORD" not in env_overrides:
            os.environ.pop("UI_PASSWORD", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        assert response.json()["hide_default_credentials_hint"] is False


def test_ui_discovery_endpoints_hide_default_credentials_hint_via_env_var():
    """LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT=true hides the login-page credentials card."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch.dict(
            os.environ,
            {
                "LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT": "true",
                "DISABLE_ADMIN_UI": "false",
            },
            clear=False,
        ),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["hide_default_credentials_hint"] is True


def test_ui_discovery_endpoints_hide_default_credentials_hint_via_general_settings():
    """general_settings.hide_default_credentials_hint=true also hides the card."""
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"hide_default_credentials_hint": True},
        ),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        os.environ.pop("LITELLM_HIDE_DEFAULT_CREDENTIALS_HINT", None)

        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["hide_default_credentials_hint"] is True


def test_ui_discovery_endpoints_is_control_plane_false_when_no_workers():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    mock_config = MagicMock()
    mock_config.worker_registry = []

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
        patch("litellm.proxy.proxy_server.proxy_config", mock_config),
        patch.dict(os.environ, {"DISABLE_ADMIN_UI": "false"}, clear=False),
    ):
        response = client.get("/.well-known/litellm-ui-config")

        assert response.status_code == 200
        data = response.json()
        assert data["is_control_plane"] is False
        assert data["workers"] == []


@pytest.mark.parametrize(("flag", "expected"), [(None, False), ("false", False), ("true", True)])
def test_ui_config_tells_the_dashboard_whether_stdio_mcp_servers_are_enabled(monkeypatch, flag, expected):
    if flag is None:
        monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
    else:
        monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", flag)
    app = FastAPI()
    app.include_router(router)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
    ):
        response = TestClient(app).get("/.well-known/litellm-ui-config")

    assert response.status_code == 200
    assert response.json()["mcp_stdio_enabled"] is expected


@pytest.mark.parametrize(("flag", "expected"), [(None, False), ("false", False), ("true", True), ("TRUE", True)])
def test_ui_config_tells_the_dashboard_whether_to_use_si_terminology(
    monkeypatch: pytest.MonkeyPatch, flag: str | None, expected: bool
) -> None:
    if flag is None:
        monkeypatch.delenv("LITELLM_UI_USE_SI_TERMINOLOGY", raising=False)
    else:
        monkeypatch.setenv("LITELLM_UI_USE_SI_TERMINOLOGY", flag)
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
    ):
        response: Final = TestClient(app).get("/.well-known/litellm-ui-config")

    assert response.status_code == 200
    assert response.json()["use_si_terminology"] is expected


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, False),
        ({"claude_code_marketplace_auth_required": False}, False),
        ({"claude_code_marketplace_auth_required": True}, True),
        ({"claude_code_marketplace_auth_required": "true"}, True),
        ({"claude_code_marketplace_auth_required": "maybe"}, True),
    ],
)
def test_ui_config_reports_whether_the_marketplace_requires_a_key_as_the_marketplace_reads_it(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, object], expected: bool
) -> None:
    import litellm.proxy.proxy_server

    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", settings)
    app: Final[FastAPI] = FastAPI()
    app.include_router(router)

    with (
        patch("litellm.proxy.utils.get_server_root_path", return_value="/"),
        patch("litellm.proxy.utils.get_proxy_base_url", return_value=None),
        patch("litellm.proxy.auth.auth_utils.has_user_setup_sso", return_value=False),
    ):
        response: Final = TestClient(app).get("/.well-known/litellm-ui-config")

    assert response.status_code == 200
    assert response.json()["claude_code_marketplace_auth_required"] is expected
