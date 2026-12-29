from datetime import datetime, timezone
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.proxy.mcp_server.role_write_rules import add_needs, edit_needs
from litellm.proxy.mcp_server.role_writes import prepare_role_edit

LIMITS: Final = Permission.MCP_SERVER_LIMITS_UPDATE
METADATA: Final = Permission.MCP_SERVER_METADATA_UPDATE
CONNECTION: Final = Permission.MCP_SERVER_CONNECTION_UPDATE

# Written by hand from the design. None: the endpoint overwrites it, so it asks for nothing. "admin": no role.
ASKS: Final = {
    "server_id": None,
    "rpm": LIMITS,
    "max_concurrent_requests": LIMITS,
    "description": METADATA,
    "tool_name_to_description": METADATA,
    **dict.fromkeys(
        """allowed_tools instructions timeout forward_client_meta events byok_description byok_api_key_help_url
        source_url""".split(),
        CONNECTION,
    ),
    **dict.fromkeys(
        """server_name alias transport auth_type credentials url spec_path mcp_access_groups
        tool_name_to_display_name extra_headers static_headers env_vars command args env issuer authorization_url
        token_url registration_url oauth2_flow token_exchange_endpoint audience subject_token_type
        token_exchange_profile allow_all_keys available_on_public_internet delegate_auth_to_upstream
        oauth_passthrough dcr_bridge per_server_oauth_discovery oauth_identity_binding is_byok
        preserve_explicit_oauth_settings
        auth_profiles accepted_issuers accepted_audiences accepted_scopes required_scopes scopes_jwt_field""".split(),
        "admin",
    ),
}


def _server(**info: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable(server_id="s", transport="http", mcp_info=info or None)


class _SavedServer:
    """One saved remote server, as ``prepare_role_edit`` reads it."""

    def __init__(self) -> None:
        self.writer_db: Final = self
        self.litellm_mcpservertable: Final = self
        self.row: Final = LiteLLM_MCPServerTable(
            server_id="s",
            transport="http",
            approval_status="active",
            updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    async def find_unique(self, **_: object) -> LiteLLM_MCPServerTable:
        return self.row

    async def query_raw(self, query: str, *args: object) -> list[object]:
        return []  # it has no accounts


async def _edit_refusal(field: str, held: frozenset[Permission]) -> int | None:
    """The status an edit naming ``field`` is refused with, for someone holding ``held``."""
    caller: Final = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(held)
    server: Final = _SavedServer()

    async def read(_: LiteLLM_MCPServerTable) -> dict[str, object]:
        return {}

    sent: Final = UpdateMCPServerRequest(server_id="s")
    try:
        edit: Final = await prepare_role_edit(server, sent, frozenset({"server_id", field}), caller, read)
        assert edit is not None
        edit.check(server.row, server.row)
    except HTTPException as refused:
        return refused.status_code
    return None


def test_every_field_of_an_update_is_placed() -> None:
    assert set(ASKS) | {"mcp_info"} == set(UpdateMCPServerRequest.model_fields)


@pytest.mark.parametrize("field, asks", sorted(ASKS.items()), ids=sorted(ASKS))
async def test_what_each_field_asks_for(field: str, asks: Permission | str | None) -> None:
    every_one: Final = frozenset(Permission)
    if asks == "admin":
        assert await _edit_refusal(field, every_one) == 403
        return
    # The id names the server, so it asks for no permission of its own.
    assert await _edit_refusal(field, frozenset({asks or LIMITS})) is None
    if asks is not None:
        assert await _edit_refusal(field, every_one - {asks}) == 403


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
        ({}, {"tool_allowlist_enforced": False}, {CONNECTION}),
        ({"protocol_version": "auto"}, {"protocol_version": "2025-06-18"}, {CONNECTION}),
        ({"description": "a"}, {"description": "a"}, set()),
    ],
)
def test_an_info_key_counts_only_when_the_save_changes_it(
    before: dict[str, object], after: dict[str, object], needs: set[Permission] | None
) -> None:
    by_keys: Final = NeedsPermissions(frozenset(needs)) if needs else None
    expected: Final = NeedsProxyAdmin() if needs is None else by_keys
    assert (
        edit_needs(frozenset({"server_id", "mcp_info"}), stored=_server(**before), merged=_server(**after)) == expected
    )


@pytest.mark.parametrize("fields", [("allowed_tools",), ("server_id", "timeout")], ids=str)
def test_a_server_that_became_the_gateways_own_is_not_saved_by_a_role(fields: tuple[str, ...]) -> None:
    now: Final = LiteLLM_MCPServerTable(server_id="s", transport="stdio", command="python")

    assert edit_needs(frozenset(fields), stored=now, merged=now) == NeedsProxyAdmin()
    assert edit_needs(frozenset({"rpm"}), stored=now, merged=now) is None


def _new(**fields: object) -> NewMCPServerRequest:
    return NewMCPServerRequest.model_validate(
        {"server_name": "new", "transport": "http", "url": "https://example.com/mcp", **fields}
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"spec_path": "/etc/spec.json"},
        {"auth_type": "aws_sigv4"},
        {
            "auth_type": "oauth2",
            "credentials": {"client_id": "i", "client_secret": "s"},
            "token_url": "https://a.example.com/t",
        },
        {"extra_headers": ["X-Tenant"]},
        {"delegate_auth_to_upstream": True},
        {"auth_type": "true_passthrough"},
        {"auth_type": "oauth_delegate"},
        {"tool_name_to_display_name": {"search": "other"}},
        {"static_headers": {" Host ": "other.example.com"}},
        {"auth_type": "api_key", "credentials": {"auth_value": "v", "upstream_token_header": "host"}},
        {"mcp_access_groups": ["team"]},
        {"allow_all_keys": True},
        {"oauth_passthrough": True},
        {"mcp_info": {"mcp_server_cost_info": {"default_cost_per_query": 1}}},
        {"mcp_info": {"display_name": {"not": "text"}}},
        {"auth_type": "oauth2", "credentials": {"token_exchange_endpoint": "https://id.example.com/token"}},
        {"auth_type": "oauth2", "credentials": {"token_exchange_profile": "rfc8693"}},
    ],
    ids=str,
)
def test_what_no_role_may_add(fields: dict[str, object]) -> None:
    assert add_needs(_new(**fields)) == NeedsProxyAdmin()


def test_the_title_a_catalog_import_gives_needs_no_more() -> None:
    assert add_needs(_new(mcp_info={"display_name": "Linear"})) == NeedsPermissions(
        frozenset({Permission.MCP_SERVER_CREATE})
    )


def test_adding_a_plain_remote_server_takes_only_the_create_permission() -> None:
    sent: Final = _new(
        auth_type="bearer_token",
        credentials={"auth_value": "v"},
        static_headers={"X-A": "1"},
        rpm=3,
        mcp_info={"description": "d", "mcp_server_cost_info": None},
    )

    assert add_needs(sent) == NeedsPermissions(frozenset({Permission.MCP_SERVER_CREATE}))


@pytest.mark.parametrize(
    "fields",
    [
        {"accepted_audiences": ["billing-api"]},
        {"accepted_issuers": [{"issuer": "https://idp.example.com"}]},
        {"accepted_scopes": ["billing"]},
        {"required_scopes": ["billing"]},
        {"scopes_jwt_field": "scp"},
    ],
    ids=str,
)
def test_only_a_token_check_with_a_value_is_more_than_a_role_may_add(fields: dict[str, object]) -> None:
    create_only: Final = NeedsPermissions(frozenset({Permission.MCP_SERVER_CREATE}))
    ((name, _),) = fields.items()
    empty: Final = None if name == "scopes_jwt_field" else []

    assert add_needs(_new(**fields)) == NeedsProxyAdmin()
    assert add_needs(_new(**{name: empty})) == create_only
