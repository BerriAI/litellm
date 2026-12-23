from typing import Final

import pytest

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import UpdateMCPServerRequest
from litellm.proxy.management.roles.permissions import NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.proxy.mcp_server.role_write_rules import edit_needs, fields_need

LIMITS: Final = Permission.MCP_SERVER_LIMITS_UPDATE
METADATA: Final = Permission.MCP_SERVER_METADATA_UPDATE

# Written by hand from the design. None: the endpoint overwrites it, so it asks for nothing. "admin": no role.
ASKS: Final = {
    "server_id": None,
    "rpm": LIMITS,
    "max_concurrent_requests": LIMITS,
    "description": METADATA,
    "tool_name_to_description": METADATA,
    **dict.fromkeys(
        """server_name alias transport auth_type credentials url spec_path mcp_access_groups allowed_tools
        tool_name_to_display_name extra_headers static_headers env_vars instructions command args env issuer
        authorization_url token_url registration_url oauth2_flow token_exchange_endpoint audience subject_token_type
        token_exchange_profile allow_all_keys available_on_public_internet delegate_auth_to_upstream
        oauth_passthrough dcr_bridge per_server_oauth_discovery oauth_identity_binding forward_client_meta is_byok
        byok_description byok_api_key_help_url source_url timeout events preserve_explicit_oauth_settings
        additional_auth""".split(),
        "admin",
    ),
}


def _server(**info: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(server_id="s", transport="http", mcp_info=info or None)


def test_every_field_of_an_update_is_placed() -> None:
    assert set(ASKS) | {"mcp_info"} == set(UpdateMCPServerRequest.model_fields)


@pytest.mark.parametrize("field, asks", sorted(ASKS.items()), ids=sorted(ASKS))
def test_what_each_field_asks_for(field: str, asks: Permission | str | None) -> None:
    expected: Final = NeedsProxyAdmin() if asks in ("admin", None) else NeedsPermissions(frozenset({asks}))
    assert edit_needs(frozenset({field}), stored=_server(), merged=_server()) == expected
    by_name: Final = fields_need(frozenset({"server_id", field}))
    assert by_name == (None if asks is None else expected)


@pytest.mark.parametrize(
    "before, after, needs",
    [
        ({}, {"description": "d"}, {METADATA}),
        ({"logo_url": "a"}, {"logo_url": "b"}, {METADATA}),
        ({"server_name": "a"}, {}, {METADATA}),
        (
            {"description": "a", "mcp_server_cost_info": {"x": 1}},
            {"description": "b", "mcp_server_cost_info": {"x": 1}},
            {METADATA},
        ),
        ({"description": "a", "added": None}, {"description": "b"}, None),
        ({}, {"description": None}, {METADATA}),
        ({"mcp_server_cost_info": None}, {}, None),
        ({"mcp_server_cost_info": 0}, {"mcp_server_cost_info": False}, None),
        (
            {"description": "a", "mcp_server_cost_info": {"x": 1.0, "y": [{"z": 2.0}]}},
            {"description": "b", "mcp_server_cost_info": {"x": 1, "y": [{"z": 2}]}},
            {METADATA},
        ),
        (
            {"description": "a", "mcp_server_cost_info": {"x": [1]}},
            {"description": "b", "mcp_server_cost_info": {"x": [True]}},
            None,
        ),
        ({"mcp_server_cost_info": {"x": 1}}, {"mcp_server_cost_info": {"x": 2}}, None),
        ({}, {"tool_allowlist_enforced": False}, None),
        ({"description": "a"}, {"description": "a"}, None),
    ],
)
def test_an_info_key_counts_only_when_the_save_changes_it(
    before: dict[str, object], after: dict[str, object], needs: set[Permission] | None
) -> None:
    expected: Final = NeedsProxyAdmin() if needs is None else NeedsPermissions(frozenset(needs))
    assert (
        edit_needs(frozenset({"server_id", "mcp_info"}), stored=_server(**before), merged=_server(**after)) == expected
    )


def test_both_permissions_are_needed_for_fields_of_both() -> None:
    assert edit_needs(frozenset({"rpm", "description"}), stored=_server(), merged=_server()) == NeedsPermissions(
        frozenset({LIMITS, METADATA})
    )
