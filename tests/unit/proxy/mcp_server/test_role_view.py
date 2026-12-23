import functools
import re
from typing import Final
from urllib.parse import quote

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_view import (
    CONFIG,
    HIDDEN,
    NEVER,
    info_for_role,
    names_hidden_value,
    server_for_role,
    server_shown,
    servers_shown,
    upstream_reason,
)

READ: Final = frozenset({Permission.MCP_SERVER_READ})
READ_CONFIG: Final = READ | {Permission.MCP_SERVER_CONFIG_READ}
SECRET: Final = st.text("abcdefghijklmnopqrstuvwxyz0123456789+/=%", min_size=12, max_size=40).map("zq".__add__)


def _server(secret: str = "zq-secret-value", **fields: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable.model_validate(
        {
            "server_id": "server",
            "server_name": "srv",
            "transport": "http",
            "description": "searches things",
            "url": f"https://user:{quote(secret, safe='')}@mcp.example.com:8443/{quote(secret, safe='')}?key={quote(secret, safe='')}",
            "token_url": f"https://id.example.com/{quote(secret, safe='')}",
            "credentials": {"auth_value": secret},
            "static_headers": {"X-Token": secret},
            "env": {"TOKEN": secret},
            "args": ["--token", secret],
            "env_vars": [{"name": "TOKEN", "value": secret, "scope": "global"}],
            "extra_headers": ["X-Trace"],
            "mcp_info": {"description": "d", "private_note": secret},
            "health_check_error": f"Bearer {secret} was refused",
            "rpm": 60,
            **fields,
        }
    )


# Written by hand from the design: who is shown each field of a stored server.
_SEEN_WITH_READ: Final = frozenset(
    """server_id is_config server_name alias description transport auth_type instructions created_at created_by
    updated_at updated_by teams mcp_access_groups allowed_tools tool_name_to_display_name tool_name_to_description
    status last_health_check oauth2_flow allow_all_keys available_on_public_internet delegate_auth_to_upstream
    oauth_passthrough dcr_bridge per_server_oauth_discovery forward_client_meta is_byok byok_description
    byok_api_key_help_url has_user_credential connected_app_reachable source_url timeout max_concurrent_requests
    rpm events approval_status submitted_by submitted_at reviewed_at review_notes""".split()
)
_SEEN_WITH_CONFIG_READ: Final = frozenset(
    """url spec_path issuer authorization_url token_url registration_url token_exchange_endpoint extra_headers
    audience subject_token_type token_exchange_profile static_headers env_vars""".split()
)
_SEEN_IN_OUR_FORM: Final = frozenset({"mcp_info", "health_check_error"})
_NEVER_SEEN: Final = frozenset(
    """credentials command args env pinned_tools oauth_identity_binding needs_oauth_client
    additional_auth broken_assignments""".split()
)


def test_every_field_of_a_server_is_placed_in_one_group() -> None:
    groups: Final = (_SEEN_WITH_READ, _SEEN_WITH_CONFIG_READ, _SEEN_IN_OUR_FORM, _NEVER_SEEN)
    assert LiteLLM_MCPServerTable.model_fields.keys() ^ frozenset().union(*groups) == set()
    assert sum(map(len, groups)) == len(frozenset().union(*groups))
    assert (CONFIG, NEVER) == (_SEEN_WITH_CONFIG_READ, _NEVER_SEEN)


_FILLED: Final = {
    "server_id": "server",
    "is_config": True,
    "needs_oauth_client": "github",
    "server_name": "srv",
    "alias": "al",
    "description": "d",
    "url": "https://host.example.com/path",
    "spec_path": "https://host.example.com/spec.json",
    "transport": "http",
    "auth_type": "oauth2",
    "credentials": {"auth_value": "c"},
    "instructions": "i",
    "created_at": "2026-01-01T00:00:00Z",
    "created_by": "a",
    "updated_at": "2026-01-02T00:00:00Z",
    "updated_by": "b",
    "teams": [{"team_id": "t"}],
    "mcp_access_groups": ["g"],
    "allowed_tools": ["x"],
    "tool_name_to_display_name": {"x": "X"},
    "tool_name_to_description": {"x": "does x"},
    "pinned_tools": {"x": {"description": "p", "input_schema": {}}},
    "extra_headers": ["X-Trace"],
    "mcp_info": {"description": "d"},
    "static_headers": {"X-Token": "s"},
    "env_vars": [{"name": "TOKEN", "value": "v", "scope": "global"}],
    "status": "healthy",
    "last_health_check": "2026-01-03T00:00:00Z",
    "health_check_error": "raw",
    "command": "run",
    "args": ["a"],
    "env": {"K": "v"},
    "issuer": "https://id.example.com/i",
    "authorization_url": "https://id.example.com/a",
    "token_url": "https://id.example.com/t",
    "registration_url": "https://id.example.com/r",
    "oauth2_flow": "authorization_code",
    "token_exchange_endpoint": "https://id.example.com/x",
    "audience": "aud",
    "subject_token_type": "stt",
    "token_exchange_profile": "okta",
    "allow_all_keys": True,
    "available_on_public_internet": False,
    "delegate_auth_to_upstream": True,
    "oauth_passthrough": True,
    "dcr_bridge": True,
    "per_server_oauth_discovery": True,
    "oauth_identity_binding": {"issuer": "https://id.example.com", "audiences": ["a"]},
    "forward_client_meta": True,
    "is_byok": True,
    "byok_description": ["y"],
    "byok_api_key_help_url": "https://help.example.com",
    "has_user_credential": True,
    "connected_app_reachable": True,
    "source_url": "https://github.com/o/r",
    "timeout": 3.0,
    "max_concurrent_requests": 2,
    "rpm": 60,
    "events": {"enabled": True},
    "approval_status": "pending_review",
    "submitted_by": "s",
    "submitted_at": "2026-01-04T00:00:00Z",
    "reviewed_at": "2026-01-05T00:00:00Z",
    "review_notes": "n",
}


@pytest.mark.parametrize(
    "held, shown",
    [(READ, _SEEN_WITH_READ), (READ_CONFIG, _SEEN_WITH_READ | _SEEN_WITH_CONFIG_READ)],
    ids=["read", "read-and-config"],
)
def test_a_role_shows_exactly_the_fields_of_its_permissions(held: frozenset[Permission], shown: frozenset[str]) -> None:
    server: Final = LiteLLM_MCPServerTable.model_validate(_FILLED)
    assert server.model_dump().keys() == _FILLED.keys()
    view: Final = server_for_role(server, held).model_dump()
    empty: Final = LiteLLM_MCPServerTable(server_id="server", transport="http").model_dump()
    changed: Final = {name for name, value in view.items() if value != empty[name]} | {"server_id", "transport"}
    assert changed == shown | {"mcp_info"}


@settings(deadline=None)
@given(secret=SECRET, held=st.sampled_from([frozenset(), READ, READ_CONFIG, frozenset(Permission)]))
def test_no_permission_shows_a_stored_secret(secret: str, held: frozenset[Permission]) -> None:
    shown: Final = server_for_role(_server(secret), held).model_dump_json()
    assert secret not in shown
    assert quote(secret, safe="") not in shown


def test_the_config_view_shows_hosts_and_names() -> None:
    plain, config = (server_for_role(_server(), held) for held in (READ, READ_CONFIG))
    assert not (plain.url or plain.token_url or plain.static_headers or plain.extra_headers or plain.env_vars)
    assert (config.url, config.token_url) == ("https://mcp.example.com:8443", "https://id.example.com")
    assert (config.static_headers, config.extra_headers) == ({"X-Token": HIDDEN}, ["X-Trace"])
    assert config.env_vars is not None
    assert [(each.name, each.value) for each in config.env_vars] == [("TOKEN", HIDDEN)]
    for view in (plain, config):
        assert (view.description, view.rpm, view.mcp_info) == ("searches things", 60, {"description": "d"})
        assert not (view.credentials or view.env or view.args or view.command)
        assert view.health_check_error is None


@pytest.mark.parametrize(
    "address, shown",
    [
        (None, None),
        ("", ""),
        ("https://u:p@host.example.com/a?b=c", "https://host.example.com"),
        ("https://u:p@[2001:db8::1]:8443/a", "https://[2001:db8::1]:8443"),
        ("http://[2001:db8::1]/a", "http://[2001:db8::1]"),
        ("/etc/openapi.json", HIDDEN),
        ("https://host.example.com:notaport/a", HIDDEN),
        ("//host.example.com/zq-secret-value", HIDDEN),
        ("mailto:zq-secret-value", HIDDEN),
        ("https://zq/secret@host.example.com/a", HIDDEN),
        ("https://zq?secret@host.example.com/a", HIDDEN),
        ("https://zq#secret@host.example.com/a", HIDDEN),
        ("https://host.example.com\\zq-secret-value", HIDDEN),
        ("https://b\u00fccher.example/a", "https://b\u00fccher.example"),
    ],
)
def test_an_address_is_shown_as_its_host(address: str | None, shown: str | None) -> None:
    assert server_for_role(_server(url=address), READ_CONFIG).url == shown


def test_an_edit_made_from_a_view_is_caught_by_its_placeholder() -> None:
    shown: Final = server_for_role(_server(), READ_CONFIG).model_dump()
    assert names_hidden_value([shown["static_headers"]])
    assert names_hidden_value([shown["env_vars"]])
    assert names_hidden_value([server_for_role(_server(), READ_CONFIG).env_vars])
    assert names_hidden_value(["plain", {"X-Token": "new"}, ["a"], None, 3]) is False
    deep: Final = functools.reduce(lambda inner, _: [inner], range(5000), HIDDEN)
    assert names_hidden_value([deep])


def test_a_role_fills_what_today_hides_and_replaces_nothing_it_shows() -> None:
    today: Final = LiteLLM_MCPServerTable(server_id="server", transport="http", url="https://mcp.example.com/mcp")
    both: Final = server_shown(_server(), READ_CONFIG, today=today)
    assert (both.url, both.description, both.rpm) == ("https://mcp.example.com/mcp", "searches things", 60)
    blank: Final = today.model_copy(update={"description": ""})
    assert server_shown(_server(), READ, today=blank).description == "searches things"
    reduced: Final = today.model_copy(update={"mcp_info": {"is_public": False, "description": "today"}})
    role: Final = _server(mcp_info={"description": "role", "logo_url": "https://example.com/a.png"})
    assert server_shown(role, READ, today=reduced).mcp_info == {
        "is_public": False,
        "description": "today",
        "logo_url": "https://example.com/a.png",
    }


@pytest.mark.parametrize("held", [frozenset(), frozenset(Permission) - {Permission.MCP_SERVER_READ}])
def test_without_server_read_the_caller_keeps_todays_view_untouched(held: frozenset[Permission]) -> None:
    today: Final = LiteLLM_MCPServerTable(server_id="server", transport="http", health_check_error="raw words")
    assert server_shown(_server(), held, today=today) is today
    assert today.health_check_error == "raw words"


def test_without_server_read_and_no_view_only_the_identity_is_shown() -> None:
    shown: Final = server_shown(_server(approval_status="rejected"), frozenset())
    assert shown == LiteLLM_MCPServerTable(server_id="server", transport="http", approval_status="rejected")


@pytest.mark.parametrize("joined", [False, True], ids=["role-alone", "role-and-today"])
def test_a_role_holder_reads_a_reason_in_place_of_the_upstreams_words(joined: bool) -> None:
    server: Final = _server(health_check_error="upstream returned HTTP 401 for key zq-secret")
    today: Final = server.model_copy(update={"health_check_error": "Bearer zq-secret was refused"})
    shown: Final = server_shown(server, READ, today=today if joined else None)
    assert shown.health_check_error == (
        "Something went wrong with this server. A proxy admin can see the details."
        if joined
        else "The server answered with HTTP status 401."
    )


def test_the_list_keeps_everything_seen_today_and_adds_every_other_server() -> None:
    mine: Final = LiteLLM_MCPServerTable(server_id="server", transport="http", url="https://mine.example.com/mcp")
    gone: Final = LiteLLM_MCPServerTable(server_id="builtin", transport="http")
    other: Final = _server(server_id="other")
    shown: Final = {each.server_id: each for each in servers_shown([mine, gone], [_server(), other], READ)}
    assert shown.keys() == {"server", "builtin", "other"}
    assert (shown["server"].url, shown["server"].rpm) == ("https://mine.example.com/mcp", 60)
    assert shown["builtin"] == gone
    assert shown["other"] == server_shown(other, READ)


def test_the_tools_listing_gets_only_the_info_a_role_may_see() -> None:
    assert info_for_role(_server()) == {"description": "d"}
    assert info_for_role(_server(mcp_info=None)) == {}


_URL: Final = "https://mcp.example.com/mcp/zq-path-secret"


@pytest.mark.parametrize(
    "address",
    [
        _URL,
        "mcp.example.com/mcp/zq-path-secret",
        "https://elsewhere.example.org",
    ],
)
@pytest.mark.parametrize("held", [READ, READ_CONFIG])
def test_an_address_saved_as_a_name_is_never_shown(address: str, held: frozenset[Permission]) -> None:
    server: Final = _server(url=_URL, server_name="weather", mcp_info={"server_name": address})

    assert info_for_role(server) == {"server_name": "weather"}
    assert server_shown(server, held).mcp_info == {"server_name": "weather"}


def test_an_address_stored_without_a_scheme_is_not_shown_as_a_name() -> None:
    address: Final = "mcp.example.com/mcp/zq-path-secret"

    assert info_for_role(_server(url=address, server_name="weather", mcp_info={"server_name": address})) == {
        "server_name": "weather"
    }


@pytest.mark.parametrize("name", ["weather", "Weather tools", "weather.v2", "monday.com", "CI/CD", "docs_search"])
def test_a_name_that_is_not_an_address_is_kept(name: str) -> None:
    assert info_for_role(_server(url=_URL, mcp_info={"server_name": name})) == {"server_name": name}


@pytest.mark.parametrize(
    "server_name, alias, shown",
    [(_URL, "weather", "weather"), (None, _URL, "server"), (_URL, "mcp.example.com/mcp/zq-path-secret", "server")],
)
def test_a_name_falls_back_past_every_address(server_name: str | None, alias: str, shown: str) -> None:
    server: Final = _server(url=_URL, server_name=server_name, alias=alias, mcp_info={"server_name": _URL})

    view: Final = server_shown(server, READ_CONFIG)

    assert (view.mcp_info, view.url) == ({"server_name": shown}, "https://mcp.example.com")
    assert "zq-path-secret" not in str((view.server_name, view.alias))


def test_a_role_holders_own_view_does_not_bring_the_address_back() -> None:
    server: Final = _server(url=_URL, server_name="weather", mcp_info={"server_name": _URL})
    today: Final = server.model_copy(update={"url": None, "static_headers": None, "credentials": None})

    assert server_shown(server, READ, today=today).mcp_info["server_name"] == "weather"
    assert "zq-path-secret" not in str(servers_shown([today], [], READ)[0].mcp_info)


_STATUS_LINE: Final = "The server answered with HTTP status {}."
_TIMED_OUT: Final = "The server did not answer in time."
_UNREACHABLE: Final = "The server could not be reached."
_CANCELLED: Final = "The check was cancelled."
_ERROR: Final = "Something went wrong with this server. A proxy admin can see the details."
_MORE: Final = " for url 'https://mcp.example.com/mcp'\nFor more information check: https://developer.mozilla.org/"


@pytest.mark.parametrize(
    "said, reason",
    [
        (None, None),
        ("", None),
        ("Client error '401 Unauthorized'" + _MORE, _STATUS_LINE.format(401)),
        ("Server error '503 Service Unavailable'" + _MORE, _STATUS_LINE.format(503)),
        ("Failed to connect to MCP server: it returned HTTP 404.", _STATUS_LINE.format(404)),
        ("OpenAPI specification request failed (HTTP 500)", _STATUS_LINE.format(500)),
        ("upstream returned HTTP 429", _STATUS_LINE.format(429)),
        ("Upstream MCP server 'returned 500' returned 403", _STATUS_LINE.format(403)),
        ("Health check timed out after 10.0 seconds", _TIMED_OUT),
        ("Reachability check timed out after 10.0 seconds", _TIMED_OUT),
        ("OpenAPI specification check timed out after 10.0 seconds", _TIMED_OUT),
        ("Failed to connect to MCP server: the connection timed out.", _TIMED_OUT),
        ("Failed to connect to MCP server: no valid MCP response received from the server within 30s.", _TIMED_OUT),
        ("Timed out listing tools after 30 seconds. The server is slow.", _TIMED_OUT),
        ("Request 'initialize' timed out", _TIMED_OUT),
        ("Request 'tools/list' timed out", _TIMED_OUT),
        ("timed out", _TIMED_OUT),
        ("[Errno 110] Connection timed out", _TIMED_OUT),
        ("All connection attempts failed", _UNREACHABLE),
        ("[Errno 111] Connection refused", _UNREACHABLE),
        ("[Errno -2] Name or service not known", _UNREACHABLE),
        ("[Errno -5] No address associated with hostname", _UNREACHABLE),
        ("OpenAPI specification could not be loaded (OutboundDNSResolutionError)", _UNREACHABLE),
        ("[Errno -3] Temporary failure in name resolution", _UNREACHABLE),
        ("Failed to connect to MCP server: the server is unreachable. Check the URL.", _UNREACHABLE),
        ("Reachability check failed (ConnectError)", _UNREACHABLE),
        ("OpenAPI specification could not be loaded (ConnectError)", _UNREACHABLE),
        ("Health check was cancelled", _CANCELLED),
        ("Reachability check was cancelled", _CANCELLED),
        ("OpenAPI specification check was cancelled", _CANCELLED),
        ("Session terminated", _ERROR),
        ("Connection closed", _ERROR),
        ("Server returned an error response", _ERROR),
        ("unhandled errors in a TaskGroup (1 sub-exception)", _ERROR),
        ("Redirect response '307 Temporary Redirect'" + _MORE, _ERROR),
        ("Failed to load OpenAPI spec: Client error '401 Unauthorized'", _ERROR),
        ("OpenAPI specification could not be loaded (ValueError)", _ERROR),
        ("OpenAPI specification could not be loaded (ConnectTimeout)", _TIMED_OUT),
        ("OpenAPI specification could not be loaded (ReadTimeout)", _TIMED_OUT),
        ("OpenAPI specification could not be loaded (ReadError)", _ERROR),
        ("Reachability check failed (RemoteProtocolError)", _ERROR),
        ("Reachability check failed (ReadError)", _ERROR),
        ("Server not found", _ERROR),
        ("key zq-401-secret was refused", _ERROR),
        ("upstream returned HTTP 4010", _ERROR),
        ("upstream returned HTTP 200", _ERROR),
    ],
)
def test_an_upstream_error_is_replaced_by_a_reason_of_our_own(said: str | None, reason: str | None) -> None:
    assert upstream_reason(said) == reason


_OPENINGS: Final = st.sampled_from(
    [
        "",
        "Client error '",
        "Server error '",
        "Failed to connect to MCP server: it returned HTTP ",
        "upstream returned HTTP ",
        "Upstream MCP server 'x' returned ",
        "Health check timed out after ",
        "Reachability check failed (",
        "[Errno 111] Connection refused",
    ]
)


@settings(deadline=None)
@given(opening=_OPENINGS, rest=st.text())
def test_a_reason_never_carries_the_upstreams_words(opening: str, rest: str) -> None:
    reason: Final = upstream_reason(opening + rest)
    fixed: Final = {None, _TIMED_OUT, _UNREACHABLE, _CANCELLED, _ERROR}
    assert reason in fixed or re.fullmatch(re.escape(_STATUS_LINE).replace(r"\{\}", "[45][0-9]{2}"), str(reason))
