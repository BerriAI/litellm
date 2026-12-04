import base64
from unittest.mock import Mock

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from litellm.proxy import proxy_server
from litellm.proxy._types import ConfigGeneralSettings, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.connected_apps import PublicJwk


def _coordinate(value: int) -> str:
    return base64.urlsafe_b64encode(value.to_bytes(32, "big")).decode().rstrip("=")


def test_enrollment_checks_the_point_and_thumbprint() -> None:
    point = ec.derive_private_key(1, ec.SECP256R1()).public_key().public_numbers()
    key = PublicJwk(kty="EC", crv="P-256", x=_coordinate(point.x), y=_coordinate(point.y))
    jkt = "xx0BcA-wMohw8atYDJOe6peGModklG2wRHBlXHMvl0M"
    enrolled = key.enrolled_key(jkt)
    assert enrolled.jkt == jkt
    with pytest.raises(ValueError, match="thumbprint"):
        key.enrolled_key("A" * 43)
    with pytest.raises(ValueError, match="Point is not on the curve"):
        PublicJwk(kty="EC", crv="P-256", x="A" * 43, y="A" * 43).enrolled_key(jkt)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings,role,expected",
    [
        pytest.param({}, None, 404, id="unset"),
        pytest.param({"enable_connected_apps": False}, None, 404, id="disabled"),
        pytest.param({"enable_connected_apps": True}, LitellmUserRoles.INTERNAL_USER, 403, id="non-admin"),
        pytest.param({"enable_connected_apps": True}, LitellmUserRoles.PROXY_ADMIN, 503, id="storage-unavailable"),
    ],
)
async def test_admin_routes_require_feature_role_and_storage(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, bool],
    role: LitellmUserRoles | None,
    expected: int,
) -> None:
    assert ConfigGeneralSettings().enable_connected_apps is False
    auth = Mock(return_value=UserAPIKeyAuth(user_role=role))

    async def authenticate() -> UserAPIKeyAuth:
        return auth()

    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, authenticate)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="https://proxy.test"
    ) as client:
        response = await client.post("/connected_apps/clients/" + "llmca_client_" + "A" * 43 + "/disable")
    assert response.status_code == expected
    assert auth.call_count == (0 if expected == 404 else 1)
