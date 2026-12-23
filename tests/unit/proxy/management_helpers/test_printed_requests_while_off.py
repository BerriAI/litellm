"""While the switch is off, key requests and server rows print as they did without the account fields."""

from typing import Final

import pytest

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest


def test_a_key_request_prints_its_account_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_ENABLE_MCP_AUTH_PROFILE_ADMIN", raising=False)
    request: Final = GenerateKeyRequest.model_validate({"object_permission": {"mcp_auth_profiles": {"srv": "Reader"}}})
    assert "mcp_auth_profiles={'srv': 'Reader'})" in repr(request)


def test_a_server_row_prints_no_account_field() -> None:
    printed: Final = repr(LiteLLM_MCPServerTable(server_id="srv", transport="http"))
    assert "additional_auth" not in printed and "broken_assignments" not in printed
