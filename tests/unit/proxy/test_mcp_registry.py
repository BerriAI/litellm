from typing import Final

import pytest

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints import mcp_management_endpoints as mgmt_endpoints


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["ukiyo", "UKIYO", "GPU"])
async def test_discover_ukiyo_returns_stdio_setup_for_gpu_rentals(query: str) -> None:
    result: Final = await mgmt_endpoints.discover_mcp_servers(
        query=query,
        category="Cloud",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )
    matches: Final = [server for server in result["servers"] if server["name"] == "ukiyo"]
    assert len(matches) == 1
    server: Final = matches[0]
    assert server["transport"] == "stdio"
    assert server["command"]
    assert server["args"]
    assert server["env_vars"] == [
        {"name": "UKIYO_API_TOKEN", "description": "Scoped Ukiyo account token", "secret": True}
    ]
    assert "Cloud" in result["categories"]
