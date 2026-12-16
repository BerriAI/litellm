"""Regression tests for UI-registered embed plugins.

Covers three bugs:
1. `general_settings.plugins` was not a field on ConfigGeneralSettings, so the
   admin UI's POST /config/field/update with field_name="plugins" was rejected
   with "Invalid field=plugins passed in."
2. The in-memory plugin registry only refreshed at startup, so a plugin added
   via the UI did not appear in /api/plugins until a restart.
3. Plugins persisted to DB general_settings were not loaded on startup (the
   registry only initialised from the YAML config), so UI-added plugins vanished
   after a restart.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import time
from typing import Final, NoReturn
from unittest.mock import MagicMock

import _hashlib
import pytest
import respx
from cryptography.fernet import Fernet
from starlette.requests import Request

import litellm
from litellm.proxy._types import (
    ConfigGeneralSettings,
    LitellmUserRoles,
    PluginConfig,
    UserAPIKeyAuth,
)
from litellm.proxy.plugin_routes import (
    issue_plugin_session_claim,
    list_plugins,
    register_plugins_from_config,
    verify_plugin_session_claim,
)


def _admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)


def _non_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-user", user_role=LitellmUserRoles.INTERNAL_USER)


def test_plugins_is_a_valid_general_setting() -> None:
    """The config-update endpoint gates on this exact membership check."""
    assert "plugins" in ConfigGeneralSettings.model_fields


def test_config_general_settings_parses_plugin_list() -> None:
    """A list of plugin dicts (what the UI sends) coerces into PluginConfig."""
    settings = ConfigGeneralSettings.model_validate(
        {
            "plugins": [
                {
                    "name": "chat-ui",
                    "display_name": "Chat UI",
                    "url": "http://localhost:3300",
                },
                {
                    "name": "agent-builder",
                    "url": "http://127.0.0.1:4010",
                    "plugin_key": "sk-secret",
                },
            ]
        }
    )
    plugins = settings.plugins
    assert plugins is not None
    assert [p.name for p in plugins] == ["chat-ui", "agent-builder"]
    assert isinstance(plugins[0], PluginConfig)
    assert plugins[1].display_name is None
    assert plugins[1].plugin_key == "sk-secret"


def test_registered_plugins_appear_in_list_without_restart() -> None:
    """register_plugins_from_config makes UI-added plugins visible immediately,
    and replaces (not merges) so removed plugins disappear."""
    register_plugins_from_config(
        {
            "plugins": [
                {
                    "name": "chat-ui",
                    "display_name": "Chat UI",
                    "url": "http://localhost:3300",
                }
            ]
        }
    )
    names = [p["name"] for p in asyncio.run(list_plugins(user_api_key_dict=_admin()))]
    assert names == ["chat-ui"]

    register_plugins_from_config(
        {
            "plugins": [
                {
                    "name": "chat-ui",
                    "display_name": "Chat UI",
                    "url": "http://localhost:3300",
                },
                {
                    "name": "agent-builder",
                    "display_name": "Agent Builder",
                    "url": "http://127.0.0.1:4010",
                },
            ]
        }
    )
    names = sorted(
        p["name"] for p in asyncio.run(list_plugins(user_api_key_dict=_admin()))
    )
    assert names == ["agent-builder", "chat-ui"]

    # Removing a plugin from config drops it from the live list.
    register_plugins_from_config({})
    assert asyncio.run(list_plugins(user_api_key_dict=_admin())) == []


def test_plugin_key_is_never_returned_to_the_browser() -> None:
    """plugin_key is a credential the UI never needs; /api/plugins must omit it
    for every caller, admin included, so it never lands in browser state."""
    register_plugins_from_config(
        {
            "plugins": [
                {
                    "name": "p",
                    "display_name": "P",
                    "url": "http://localhost:9",
                    "plugin_key": "sk-secret",
                }
            ]
        }
    )

    admin_entry = asyncio.run(list_plugins(user_api_key_dict=_admin()))[0]
    user_entry = asyncio.run(list_plugins(user_api_key_dict=_non_admin()))[0]

    assert "plugin_key" not in admin_entry
    assert "plugin_key" not in user_entry
    assert admin_entry["url"] == "http://localhost:9"

    register_plugins_from_config({})


def test_db_persisted_plugins_load_on_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyConfig

    register_plugins_from_config({})
    monkeypatch.setattr(proxy_server, "general_settings", {})

    asyncio.run(
        ProxyConfig()._update_general_settings(
            {
                "plugins": [
                    {
                        "name": "db-plugin",
                        "display_name": "DB Plugin",
                        "url": "http://localhost:5000",
                    }
                ]
            }
        )
    )

    names = [p["name"] for p in asyncio.run(list_plugins(user_api_key_dict=_admin()))]
    assert names == ["db-plugin"]

    register_plugins_from_config({})


def test_safe_response_headers_sandbox_and_strips_wire_headers() -> None:
    """Proxied plugin responses must be inert and shed wire/cookie headers."""
    from litellm.proxy.plugin_routes import _safe_response_headers

    out = _safe_response_headers(
        {
            "content-type": "text/html",
            "content-encoding": "gzip",
            "content-length": "123",
            "set-cookie": "session=abc",
            "content-security-policy": "default-src *",
        }
    )

    assert out["content-security-policy"] == "sandbox"
    assert out["x-content-type-options"] == "nosniff"
    assert out["content-type"] == "text/html"
    for stripped in ("content-encoding", "content-length", "set-cookie"):
        assert stripped not in out


def test_litellm_credential_header_names_covers_every_auth_header() -> None:
    """The canonical strip set must list every header user_api_key_auth accepts
    as a litellm key, so a new auth header can't silently start leaking."""
    from litellm.proxy._types import SpecialHeaders

    assert SpecialHeaders.litellm_credential_header_names() == {
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "ocp-apim-subscription-key",
        "x-litellm-api-key",
    }


def test_every_litellm_auth_header_is_stripped_before_forwarding() -> None:
    """A plugin must never receive any header that authenticates against litellm,
    only the hop-by-hop set and benign headers are forwarded."""
    from litellm.proxy.plugin_routes import _request_strip_headers

    strip = _request_strip_headers()
    incoming = {
        "Authorization": "Bearer sk-litellm",
        "API-Key": "sk-litellm",
        "X-Api-Key": "sk-litellm",
        "X-Goog-Api-Key": "sk-litellm",
        "Ocp-Apim-Subscription-Key": "sk-litellm",
        "X-Litellm-Api-Key": "sk-litellm",
        "Cookie": "litellm_session=abc",
        "Accept": "application/json",
        "X-Trace-Id": "t-1",
    }
    forwarded = {k: v for k, v in incoming.items() if k.lower() not in strip}

    assert forwarded == {"Accept": "application/json", "X-Trace-Id": "t-1"}


def test_configured_custom_key_header_is_stripped() -> None:
    """A custom general_settings.litellm_key_header_name must also be stripped,
    read live so config changes are honoured without a restart."""
    from litellm.proxy import proxy_server
    from litellm.proxy.plugin_routes import _request_strip_headers

    original = getattr(proxy_server, "general_settings", None)
    proxy_server.general_settings = {"litellm_key_header_name": "X-My-Tenant-Key"}
    try:
        assert "x-my-tenant-key" in _request_strip_headers()
    finally:
        proxy_server.general_settings = original


def _plugin_proxy_request(headers: dict[str, str]) -> Request:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b'{"q": 1}', "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/plugin-proxy/p/items",
            "query_string": b"page=2",
            "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
        },
        receive,
    )


@pytest.mark.parametrize(
    ("user_id", "expected_identity_headers"),
    [
        ("admin-1", {"x-litellm-user-id": "admin-1", "x-litellm-user-role": "proxy_admin"}),
        (None, {"x-litellm-user-role": "proxy_admin"}),
        ("", {"x-litellm-user-role": "proxy_admin"}),
    ],
)
def test_plugin_proxy_forwards_caller_identity_and_replaces_the_caller_credential(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    user_id: str | None,
    expected_identity_headers: dict[str, str],
) -> None:
    from litellm.proxy.plugin_routes import plugin_proxy

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    register_plugins_from_config(
        {"plugins": [{"name": "p", "url": "http://plugin.example", "plugin_key": "sk-plugin"}]}
    )
    upstream = respx_mock.post("http://plugin.example/items?page=2").respond(text="plugin says hi")

    response = asyncio.run(
        plugin_proxy(
            "p",
            "items",
            _plugin_proxy_request({"Authorization": "Bearer sk-caller", "X-Trace-Id": "t-1"}),
            UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN, user_id=user_id),
        )
    )
    register_plugins_from_config({})
    litellm.in_memory_llm_clients_cache.flush_cache()

    forwarded = upstream.calls[0].request
    assert response.status_code == 200
    assert response.body == b"plugin says hi"
    assert forwarded.content == b'{"q": 1}'
    assert forwarded.headers["authorization"] == "Bearer sk-plugin"
    assert forwarded.headers["x-trace-id"] == "t-1"
    assert {
        name: value for name, value in forwarded.headers.items() if name.startswith("x-litellm-user-")
    } == expected_identity_headers


@pytest.mark.parametrize(
    "otel_v2, setting, copied",
    [("true", "true", False), ("true", "false", True), ("false", "true", True)],
    ids=["ignoring", "honouring", "otel-v1"],
)
def test_plugin_proxy_copies_the_callers_trace_context_only_while_the_proxy_honours_its_propagation(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    otel_v2: str,
    setting: str,
    copied: bool,
) -> None:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.proxy.plugin_routes import plugin_proxy

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_OTEL_V2", otel_v2)
    monkeypatch.setenv("OTEL_IGNORE_CONTEXT_PROPAGATION", setting)
    is_otel_v2_enabled.cache_clear()
    litellm.in_memory_llm_clients_cache.flush_cache()
    register_plugins_from_config({"plugins": [{"name": "p", "url": "http://plugin.example"}]})
    upstream: Final = respx_mock.post("http://plugin.example/items?page=2").respond(text="plugin says hi")
    trace_context: Final = {
        "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
        "tracestate": "vendor=caller",
        "baggage": "tenant=caller",
    }

    try:
        response: Final = asyncio.run(
            plugin_proxy(
                "p",
                "items",
                _plugin_proxy_request({**trace_context, "X-Trace-Id": "t-1"}),
                UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
            )
        )
    finally:
        register_plugins_from_config({})
        litellm.in_memory_llm_clients_cache.flush_cache()
        is_otel_v2_enabled.cache_clear()

    forwarded: Final = upstream.calls[0].request
    assert response.status_code == 200
    assert forwarded.headers["x-trace-id"] == "t-1"
    assert {name: forwarded.headers[name] for name in trace_context if name in forwarded.headers} == (
        trace_context if copied else {}
    )


def test_plugin_proxy_sends_the_proxy_trace_in_place_of_a_caller_trace_it_ignores(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.proxy.plugin_routes import plugin_proxy

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("OTEL_IGNORE_CONTEXT_PROPAGATION", "true")
    is_otel_v2_enabled.cache_clear()
    litellm.in_memory_llm_clients_cache.flush_cache()
    register_plugins_from_config({"plugins": [{"name": "p", "url": "http://plugin.example"}]})
    upstream: Final = respx_mock.post("http://plugin.example/items?page=2").respond(text="plugin says hi")
    request_span: Final = TracerProvider().get_tracer("plugin-proxy-test").start_span("POST /plugin-proxy")
    caller_trace: Final = {
        "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
        "tracestate": "vendor=caller",
        "baggage": "tenant=caller",
    }

    try:
        with trace.use_span(request_span, end_on_exit=True):
            response: Final = asyncio.run(
                plugin_proxy(
                    "p",
                    "items",
                    _plugin_proxy_request(caller_trace),
                    UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
                )
            )
    finally:
        register_plugins_from_config({})
        litellm.in_memory_llm_clients_cache.flush_cache()
        is_otel_v2_enabled.cache_clear()

    proxy: Final = request_span.get_span_context()
    forwarded: Final = upstream.calls[0].request
    assert response.status_code == 200
    assert {name: forwarded.headers[name] for name in caller_trace if name in forwarded.headers} == {
        "traceparent": f"00-{proxy.trace_id:032x}-{proxy.span_id:016x}-{proxy.trace_flags:02x}"
    }


def test_plugin_proxy_refuses_non_admin_callers_without_contacting_the_plugin(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.proxy.plugin_routes import plugin_proxy

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    register_plugins_from_config({"plugins": [{"name": "p", "url": "http://plugin.example"}]})
    upstream = respx_mock.post("http://plugin.example/items?page=2").respond(text="plugin says hi")

    response = asyncio.run(
        plugin_proxy(
            "p",
            "items",
            _plugin_proxy_request({"Authorization": "Bearer sk-caller"}),
            UserAPIKeyAuth(api_key="sk-user", user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-1"),
        )
    )
    register_plugins_from_config({})

    assert response.status_code == 403
    assert response.body == b"Plugin proxy access requires proxy_admin role."
    assert not upstream.called


def test_plugin_session_claim_opens_under_the_documented_hmac_plugin_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt")
    plugin_key: Final = base64.urlsafe_b64encode(hmac.new(b"sk-salt", b"chat-ui", hashlib.sha256).digest())

    claim: Final[dict[str, object]] = json.loads(
        Fernet(plugin_key).decrypt(issue_plugin_session_claim("chat-ui", "user-1", "proxy_admin"))
    )

    assert (claim["plugin"], claim["user_id"], claim["user_role"]) == ("chat-ui", "user-1", "proxy_admin")


@pytest.mark.skipif(
    not hasattr(_hashlib, "__file__"), reason="this Python links OpenSSL statically, out of ctypes reach"
)
@pytest.mark.usefixtures("fips_mode")
def test_fips_mode_plugin_session_claim_opens_under_the_kbkdf_key_without_os_urandom_or_hmac_new(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    salt_key: Final = "sk-" + bytes(range(32)).hex()

    def outside_the_fips_provider(*_: object) -> NoReturn:
        raise AssertionError("fips_mode must not draw on os.urandom or hmac.new")

    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    monkeypatch.setattr(os, "urandom", outside_the_fips_provider)
    monkeypatch.setattr(hmac, "new", outside_the_fips_provider)
    monkeypatch.setattr(time, "time", lambda: 1_800_000_000.0)
    fixed_input: Final = (
        (1).to_bytes(4, "big") + b"litellm-plugin:session-claim:" + b"\x00" + b"chat-ui" + (256).to_bytes(4, "big")
    )
    plugin_key: Final = base64.urlsafe_b64encode(hmac.digest(salt_key.encode(), fixed_input, "sha256"))
    token: Final = issue_plugin_session_claim("chat-ui", "user-1", "proxy_admin")

    claim: Final[dict[str, object]] = json.loads(Fernet(plugin_key).decrypt(token))

    assert (claim["plugin"], claim["user_id"], claim["user_role"]) == ("chat-ui", "user-1", "proxy_admin")
    assert verify_plugin_session_claim("chat-ui", token) == claim


@pytest.mark.usefixtures("fips_mode")
def test_fips_mode_refuses_a_plugin_session_claim_under_a_salt_key_under_112_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt")

    with pytest.raises(ValueError, match=r"LITELLM_SALT_KEY must be set and at least 112 bits \(14 bytes\)"):
        issue_plugin_session_claim("chat-ui", "user-1", "proxy_admin")
