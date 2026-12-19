from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy._types import AdminNewMCPServerRequest, NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.management.roles.authorize import NeedsPermissions, NeedsProxyAdmin
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_write_rules import (
    EDIT_PERMISSION,
    INFO_PERMISSION,
    PROXY_ADMIN_ONLY,
    SERVER_MANAGED,
    add_needs,
    edit_needs,
    gateway_only,
)

KEY_HEADER: Final = "X-Company-Key"
REQUEST_FIELDS: Final = AdminNewMCPServerRequest.model_fields.keys() | UpdateMCPServerRequest.model_fields.keys()
LIMITS: Final = frozenset({Permission.MCP_SERVER_LIMITS_UPDATE})
METADATA: Final = frozenset({Permission.MCP_SERVER_METADATA_UPDATE})
CONNECTION: Final = frozenset({Permission.MCP_SERVER_CONNECTION_UPDATE})
CREATE: Final = frozenset({Permission.MCP_SERVER_CREATE})
ADMIN: Final = NeedsProxyAdmin()


def _server(**fields: object) -> NewMCPServerRequest:
    remote: Final = {"server_name": "srv", "transport": "http", "url": "https://mcp.example.com/mcp"}
    return AdminNewMCPServerRequest.model_construct(**{**AdminNewMCPServerRequest(**remote).__dict__, **fields})


def _edit(*fields: str, info: frozenset[str] = frozenset(), **servers: NewMCPServerRequest) -> object:
    sides: Final = {"stored": _server(), "merged": _server(), **servers}
    return edit_needs(frozenset(fields), info, key_header=KEY_HEADER, **sides)


def test_every_field_of_a_server_request_is_decided_once() -> None:
    groups: Final = (EDIT_PERMISSION.keys(), SERVER_MANAGED, PROXY_ADMIN_ONLY, {"mcp_info"})
    assert REQUEST_FIELDS - frozenset().union(*groups) == set()
    assert sum(len(group) for group in groups) == len(frozenset().union(*groups))


@pytest.mark.parametrize(
    "fields, needed",
    [
        (("rpm", "max_concurrent_requests"), LIMITS),
        (("description", "tool_name_to_description"), METADATA),
        (("tool_name_to_display_name",), CONNECTION),
        (("url",), CONNECTION),
        (("rpm", "url", "description"), LIMITS | CONNECTION | METADATA),
        (("rpm", *SERVER_MANAGED), LIMITS),
    ],
)
def test_an_edit_needs_the_permission_of_every_field_it_names(
    fields: tuple[str, ...], needed: frozenset[Permission]
) -> None:
    assert _edit(*fields) == NeedsPermissions(needed)


@given(st.frozensets(st.sampled_from(sorted(EDIT_PERMISSION)), min_size=1), st.sampled_from(sorted(PROXY_ADMIN_ONLY)))
def test_one_field_only_an_admin_may_set_refuses_the_whole_edit(allowed: frozenset[str], reserved: str) -> None:
    assert _edit(*allowed, reserved) == ADMIN


@pytest.mark.parametrize("fields", [(), ("server_id",), ("a_field_from_a_newer_release", "rpm")])
def test_an_edit_that_names_nothing_known_needs_an_admin(fields: tuple[str, ...]) -> None:
    assert _edit(*fields) == ADMIN


def test_an_edit_may_name_every_field_a_role_can_change() -> None:
    every: Final = NeedsPermissions(LIMITS | METADATA | CONNECTION)
    assert _edit(*EDIT_PERMISSION, "mcp_info", info=frozenset(INFO_PERMISSION)) == every
    added: Final = add_needs(
        _server(), frozenset(INFO_PERMISSION), permission=Permission.MCP_SERVER_CREATE, key_header=KEY_HEADER
    )
    assert added == NeedsPermissions(CREATE)


def test_the_tool_allowlist_switch_changes_who_can_call_what() -> None:
    assert _edit("mcp_info", info=frozenset({"tool_allowlist_enforced"})) == NeedsPermissions(CONNECTION)


def test_info_is_decided_key_by_key() -> None:
    assert _edit("mcp_info", info=frozenset({"description", "logo_url"})) == NeedsPermissions(METADATA)
    assert _edit("mcp_info", info=frozenset({"protocol_version"})) == NeedsPermissions(CONNECTION)
    for key in ("mcp_server_cost_info", "is_public", "unheard_of"):
        assert key not in INFO_PERMISSION
        assert _edit("mcp_info", info=frozenset({"description", key})) == ADMIN


GATEWAY_POWER: Final = [
    {"transport": "stdio"},
    {"transport": None},
    {"command": "python"},
    {"args": ["-c"]},
    {"env": {"NAME": "value"}},
    {"spec_path": "https://example.com/openapi.json"},
    {"oauth_identity_binding": {"claim": "sub"}},
    {"auth_type": "aws_sigv4"},
    {"auth_type": "oauth2_token_exchange"},
    {"auth_type": "oauth2_id_jag"},
    {"auth_type": "an_auth_type_from_a_newer_release"},
    {"token_exchange_endpoint": "https://id.example.com/token"},
    {"subject_token_type": "urn:ietf:params:oauth:token-type:jwt"},
    {"credentials": {"token_exchange_endpoint": "https://id.example.com/token"}},
    {"credentials": {"subject_token_type": "urn:ietf:params:oauth:token-type:jwt"}},
    {"credentials": {"token_exchange_profile": ""}},
    {"extra_headers": ["Authorization"]},
    {"extra_headers": ["X-Trace", " x-litellm-api-key "]},
    {"extra_headers": ["cookie"]},
    {"extra_headers": ["x-company-key"]},
]


@pytest.mark.parametrize("fields", GATEWAY_POWER, ids=str)
def test_a_server_with_the_gateways_own_power_is_managed_only_by_an_admin(fields: dict[str, object]) -> None:
    server: Final = _server(**fields)
    assert gateway_only(server, KEY_HEADER)
    assert add_needs(server, frozenset(), permission=Permission.MCP_SERVER_CREATE, key_header=KEY_HEADER) == ADMIN
    assert _edit("url", stored=server) == ADMIN
    assert _edit("url", merged=server) == ADMIN
    assert _edit("rpm", stored=server, merged=server) == NeedsPermissions(LIMITS)


@pytest.mark.parametrize("auth_type", [None, "none", "api_key", "bearer_token", "basic", "authorization", "oauth2"])
def test_a_plain_remote_server_needs_only_the_permission_to_add_it(auth_type: str | None) -> None:
    server: Final = _server(auth_type=auth_type, extra_headers=["X-Trace"])
    assert add_needs(
        server, frozenset({"description"}), permission=Permission.MCP_SERVER_CREATE, key_header=KEY_HEADER
    ) == NeedsPermissions(CREATE)


@pytest.mark.parametrize(
    "fields",
    [
        {"mcp_access_groups": ["everyone"]},
        {"allow_all_keys": True},
        {"delegate_auth_to_upstream": True},
        {"oauth_passthrough": True},
        {"auth_type": "true_passthrough"},
        {"auth_type": "oauth_delegate"},
        {"tool_name_to_display_name": {"add": "payments-refund"}},
    ],
    ids=str,
)
def test_adding_a_server_people_can_use_at_once_also_needs_the_connection_permission(fields: dict[str, object]) -> None:
    needs: Final = add_needs(
        _server(**fields), frozenset(), permission=Permission.MCP_SERVER_CREATE, key_header=KEY_HEADER
    )
    assert needs == NeedsPermissions(CONNECTION | CREATE)


def test_a_new_server_that_sets_its_own_price_needs_an_admin() -> None:
    info: Final = frozenset({"mcp_server_cost_info"})
    assert add_needs(_server(), info, permission=Permission.MCP_SERVER_CREATE, key_header=KEY_HEADER) == ADMIN
