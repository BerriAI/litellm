import base64
import socket
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Request, Response

import litellm
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.vertex_ai_endpoints import langfuse_endpoints
from litellm.proxy.vertex_ai_endpoints.langfuse_endpoints import (
    _build_langfuse_proxy_target,
    _get_langfuse_proxy_credentials,
    langfuse_proxy_route,
)

_TEAM_KEYS: Final = {"langfuse_public_key": "team-public", "langfuse_secret_key": "team-secret"}


def test_dynamic_langfuse_host_requires_dynamic_credentials(monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "global-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "global-secret")

    with pytest.raises(HTTPException) as exc:
        _get_langfuse_proxy_credentials(
            dynamic_host_supplied=True,
            dynamic_langfuse_public_key=None,
            dynamic_langfuse_secret_key=None,
        )

    assert exc.value.status_code == 400


def test_global_langfuse_host_can_use_env_credentials(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "global-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "global-secret")

    public_key, secret_key = _get_langfuse_proxy_credentials(
        dynamic_host_supplied=False,
        dynamic_langfuse_public_key=None,
        dynamic_langfuse_secret_key=None,
    )

    assert public_key == "global-public"
    assert secret_key == "global-secret"


@pytest.mark.parametrize(
    "endpoint",
    [
        "../api/public/projects",
        "%2e%2e/api/public/projects",
        "%252e%252e%252fapi/public/projects",
        "api\\public\\projects",
        "%2f%2fattacker.example/api",
    ],
)
def test_langfuse_proxy_target_rejects_traversal_paths(endpoint):
    with pytest.raises(HTTPException) as exc:
        _build_langfuse_proxy_target(
            endpoint=endpoint,
            base_target_url="https://cloud.langfuse.com",
            dynamic_host_supplied=False,
        )

    assert exc.value.status_code == 400


def test_dynamic_langfuse_proxy_target_rejects_internal_host(monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)

    with pytest.raises(HTTPException) as exc:
        _build_langfuse_proxy_target(
            endpoint="api/public/projects",
            base_target_url="http://127.0.0.1:3000",
            dynamic_host_supplied=True,
        )

    assert exc.value.status_code == 400


def test_dynamic_langfuse_proxy_target_preserves_host_header_for_http(monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)

    def fake_getaddrinfo(host, port, proto):
        assert host == "langfuse.example"
        assert port == 80
        assert proto == socket.IPPROTO_TCP
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("8.8.8.8", 80),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    target_url, headers = _build_langfuse_proxy_target(
        endpoint="api/public/projects",
        base_target_url="http://langfuse.example",
        dynamic_host_supplied=True,
    )

    assert target_url == "http://8.8.8.8/api/public/projects"
    assert headers["Host"] == "langfuse.example"


def _langfuse_request() -> Request:
    credentials: Final = base64.b64encode(b"any-public:proxy-virtual-key").decode()
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/langfuse/api/public/v2/observations",
            "headers": [(b"authorization", f"Basic {credentials}".encode())],
            "query_string": b"",
        }
    )


async def _langfuse_upstream_authorization(monkeypatch, team_metadata: dict[str, object]) -> str:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "operator-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "operator-secret")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    auth: Final = UserAPIKeyAuth(team_id="team-legacy", team_metadata=team_metadata)
    monkeypatch.setattr(langfuse_endpoints, "user_api_key_auth", AsyncMock(return_value=auth))
    pass_through: Final = MagicMock(return_value=AsyncMock(return_value="upstream-answer"))
    monkeypatch.setattr(langfuse_endpoints, "create_pass_through_route", pass_through)

    answer: Final = await langfuse_proxy_route(
        endpoint="api/public/v2/observations", request=_langfuse_request(), fastapi_response=Response()
    )

    assert answer == "upstream-answer"
    authorization: Final = pass_through.call_args.kwargs["custom_headers"]["Authorization"]
    return base64.b64decode(authorization.removeprefix("Basic ")).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback_settings",
    [
        pytest.param({"callback_vars": {**_TEAM_KEYS, "langfuse_host": None}}, id="null-host"),
        pytest.param({"callback_vars": {**_TEAM_KEYS, "not_a_callback_var": "x"}}, id="unknown-var"),
        pytest.param({"callback_vars": "langfuse"}, id="vars-not-an-object"),
        pytest.param("langfuse", id="settings-not-an-object"),
    ],
)
async def test_langfuse_route_refuses_a_team_whose_callback_settings_were_ignored(monkeypatch, callback_settings):
    with pytest.raises(HTTPException) as exc:
        await _langfuse_upstream_authorization(monkeypatch, {"callback_settings": callback_settings})

    assert exc.value.status_code == 400
    assert "operator" not in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_metadata", "expected_credentials"),
    [
        pytest.param({"callback_settings": {"callback_vars": _TEAM_KEYS}}, "team-public:team-secret", id="team-keys"),
        pytest.param(
            {"callback_settings": {"success_callback": [7], "callback_vars": _TEAM_KEYS}},
            "team-public:team-secret",
            id="bad-callback-name-keeps-team-keys",
        ),
        pytest.param(
            {"callback_settings": {"callback_vars": {**_TEAM_KEYS, "gcs_bucket_name": "os.environ/GCS_BUCKET"}}},
            "team-public:team-secret",
            id="env-reference-gcs-var-keeps-team-keys",
        ),
        pytest.param(
            {"callback_settings": {"callback_vars": {**_TEAM_KEYS, "posthog_api_url": "os.environ/POSTHOG_URL"}}},
            "team-public:team-secret",
            id="env-reference-posthog-var-keeps-team-keys",
        ),
        pytest.param(
            {"callback_settings": {"callback_vars": {**_TEAM_KEYS, "turn_off_message_logging": "os.environ/REDACT"}}},
            "team-public:team-secret",
            id="env-reference-redaction-flag-keeps-team-keys",
        ),
        pytest.param({}, "operator-public:operator-secret", id="no-team-settings"),
        pytest.param({"callback_settings": None}, "operator-public:operator-secret", id="null-team-settings"),
    ],
)
async def test_langfuse_route_uses_the_team_keys_it_kept_or_the_operator_keys_without_team_settings(
    monkeypatch, team_metadata, expected_credentials
):
    assert await _langfuse_upstream_authorization(monkeypatch, team_metadata) == expected_credentials


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback_settings",
    [
        pytest.param({"callback_vars": {**_TEAM_KEYS, "not_a_callback_var": "x"}}, id="unknown-var"),
        pytest.param("langfuse", id="settings-not-an-object"),
    ],
)
async def test_langfuse_route_uses_the_config_team_keys_when_the_stored_team_settings_were_ignored(
    monkeypatch, callback_settings
):
    from litellm.proxy import proxy_server

    config: Final = proxy_server.ProxyConfig()
    config.config = {
        "litellm_settings": {
            "default_team_settings": [
                {
                    "team_id": "team-legacy",
                    "success_callback": ["langfuse"],
                    "langfuse_public_key": "config-public",
                    "langfuse_secret_key": "config-secret",
                }
            ]
        }
    }
    monkeypatch.setattr(proxy_server, "proxy_config", config)

    assert (
        await _langfuse_upstream_authorization(monkeypatch, {"callback_settings": callback_settings})
        == "config-public:config-secret"
    )


@pytest.mark.asyncio
async def test_langfuse_route_refuses_a_config_team_without_langfuse_keys_whose_stored_settings_were_ignored(
    monkeypatch,
):
    from litellm.proxy import proxy_server

    config: Final = proxy_server.ProxyConfig()
    config.config = {
        "litellm_settings": {"default_team_settings": [{"team_id": "team-legacy", "success_callback": ["langsmith"]}]}
    }
    monkeypatch.setattr(proxy_server, "proxy_config", config)

    with pytest.raises(HTTPException) as exc:
        await _langfuse_upstream_authorization(
            monkeypatch, {"callback_settings": {"callback_vars": {**_TEAM_KEYS, "not_a_callback_var": "x"}}}
        )

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_langfuse_route_refuses_a_config_team_whose_settings_were_ignored(monkeypatch):
    from litellm.proxy import proxy_server

    config: Final = proxy_server.ProxyConfig()
    config.config = {
        "litellm_settings": {
            "default_team_settings": [
                {
                    "team_id": "team-legacy",
                    "success_callback": ["langfuse"],
                    "langfuse_public_key": "config-public",
                    "langfuse_secret_key": "config-secret",
                    "langfuse_hosst": "http://team-langfuse.example",
                }
            ]
        }
    }
    monkeypatch.setattr(proxy_server, "proxy_config", config)

    with pytest.raises(HTTPException) as exc:
        await _langfuse_upstream_authorization(monkeypatch, {})

    assert exc.value.status_code == 400


def _request_with_authorization(authorization: str | None) -> Request:
    headers: Final = [] if authorization is None else [(b"authorization", authorization.encode())]
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/langfuse/api/public/projects",
            "headers": headers,
            "query_string": b"",
        }
    )


_UNUSABLE_BASIC_CREDENTIALS: Final = (
    pytest.param(None, id="no-header"),
    pytest.param("Basic ", id="empty-credentials"),
    pytest.param("Basic not-base64!", id="not-base64"),
    pytest.param("Basic //4=", id="not-utf8"),
    pytest.param("Basic " + base64.b64encode(b"no-separator").decode(), id="no-colon"),
    pytest.param("Bearer proxy-virtual-key", id="bearer-scheme"),
)


async def _langfuse_route_error_code(authorization: str | None) -> str:
    with pytest.raises(ProxyException) as exc:
        await langfuse_proxy_route(
            endpoint="api/public/projects",
            request=_request_with_authorization(authorization),
            fastapi_response=Response(),
        )
    return str(exc.value.code)


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", _UNUSABLE_BASIC_CREDENTIALS)
async def test_langfuse_route_rejects_unusable_basic_credentials_as_unauthenticated(monkeypatch, authorization):
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "proxy-master-key")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)

    assert await _langfuse_route_error_code(authorization) == "401"


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", _UNUSABLE_BASIC_CREDENTIALS)
async def test_langfuse_route_rejects_unusable_basic_credentials_when_the_proxy_accepts_any_key(
    monkeypatch, authorization
):
    monkeypatch.setattr(langfuse_endpoints, "user_api_key_auth", AsyncMock(return_value=UserAPIKeyAuth()))

    assert await _langfuse_route_error_code(authorization) == "401"


@pytest.mark.asyncio
async def test_langfuse_route_still_authenticates_the_secret_when_text_follows_a_second_colon(monkeypatch):
    authenticate: Final = AsyncMock(side_effect=HTTPException(status_code=401))
    monkeypatch.setattr(langfuse_endpoints, "user_api_key_auth", authenticate)
    credentials: Final = base64.b64encode(b"any-public:virtual-key:extra").decode()

    with pytest.raises(HTTPException):
        await langfuse_proxy_route(
            endpoint="api/public/projects",
            request=_request_with_authorization(f"Basic {credentials}"),
            fastapi_response=Response(),
        )

    assert authenticate.call_args.kwargs["api_key"] == "Bearer virtual-key"
