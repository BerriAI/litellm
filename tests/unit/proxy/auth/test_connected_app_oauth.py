import pytest
from starlette.datastructures import FormData

from litellm.proxy import proxy_server
from litellm.proxy.auth.connected_app_oauth import (
    InvalidRequest,
    _form_spec,
    advertised_capability,
    capability,
    initialize_local_qualification,
)


@pytest.mark.asyncio
async def test_connected_discovery_stays_unadvertised_when_enabled_before_release(monkeypatch):
    monkeypatch.delenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    assert await advertised_capability() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["gateway.example", "localhost.example", "127.0.0.2"])
async def test_connected_local_qualification_refuses_non_loopback_startup(monkeypatch, host):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", f"https://{host}:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    with pytest.raises(RuntimeError, match="requires an HTTPS loopback PROXY_BASE_URL"):
        await initialize_local_qualification("startup-digest")
    assert await advertised_capability() is None


def test_connected_pairing_does_not_mark_qualification_without_startup_opt_in(monkeypatch):
    issuer = "https://localhost:45443"
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    assert "qualification" not in capability(issuer, "gateway")


@pytest.mark.asyncio
async def test_connected_local_qualification_cannot_enable_the_feature(monkeypatch):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", "https://localhost:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": False})
    await initialize_local_qualification(None)
    assert await advertised_capability() is None


@pytest.mark.asyncio
async def test_connected_local_qualification_requires_startup_fingerprint(monkeypatch):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", "https://localhost:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    with pytest.raises(RuntimeError, match="requires a fingerprinted startup configuration"):
        await initialize_local_qualification(None)
    assert await advertised_capability() is None


@pytest.mark.parametrize("invalid_field", [("scope", "identity:read"), ("resource", "https://other.example")])
def test_connected_refresh_rejects_scope_override_and_duplicate_resource(invalid_field):
    fields = [
        ("grant_type", "refresh_token"),
        ("resource", "https://gateway.example"),
        ("refresh_token", "llmca_rt_" + "A" * 43),
        ("client_id", "llmca_client_" + "A" * 43),
        ("client_assertion", "assertion"),
        ("client_assertion_type", "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"),
    ]
    assert _form_spec(FormData(fields), "token") == dict(fields)
    with pytest.raises(InvalidRequest):
        _form_spec(FormData([*fields, invalid_field]), "token")
