import pytest
from starlette.datastructures import FormData

from litellm.proxy.auth.connected_app_oauth import InvalidRequest, _form_spec, advertised_capability
from litellm.proxy.proxy_server import general_settings


@pytest.mark.asyncio
async def test_connected_discovery_stays_unadvertised_when_enabled_before_release(monkeypatch):
    monkeypatch.setitem(general_settings, "enable_connected_apps", True)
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
