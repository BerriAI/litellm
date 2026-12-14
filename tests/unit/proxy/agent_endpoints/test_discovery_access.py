from typing import Final
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks

INVENTORY: Final = "/v1/agents/discovery/inventory"


@pytest.mark.parametrize("scope,expected", [("llm_api_routes", False), ("management_routes", True)])
def test_inventory_requires_management_scope(scope: str, expected: bool) -> None:
    key: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=[scope])
    assert RouteChecks.key_allowed_routes_grant(INVENTORY, key) is expected
    assert RouteChecks.key_allowed_routes_grant("/v1/agents", key)


@pytest.mark.asyncio
async def test_disabled_admin_ui_blocks_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_endpoints.endpoints import agent_discovery_inventory

    monkeypatch.setenv("DISABLE_ADMIN_UI", "true")
    monkeypatch.setenv("DISCOVERY_UI_SOURCE", "example")
    monkeypatch.setenv("DISCOVERY_VIEW_TOKEN", "example")
    monkeypatch.setenv("DISCOVERY_SERVICE_URL", "https://inventory.invalid")
    key: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    request: Final = Mock(spec=Request)
    request.state.inventory_transport = None
    with pytest.raises(HTTPException) as result:
        await agent_discovery_inventory(request, key, 0)
    assert result.value.status_code == 404
