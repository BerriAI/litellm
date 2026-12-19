from base64 import b64encode
from datetime import datetime, timezone
from typing import Final
from urllib.parse import quote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_view import (
    CONFIG,
    DISCOVERY,
    HIDDEN,
    NEVER,
    REWRITTEN,
    hide_upstream_details,
    host_only,
    names_hidden_value,
    server_for_role,
    shared_credential_version,
    submission_for_role,
    union_of_views,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer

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
            "health_check_error": f"401 from https://mcp.example.com/{secret}: Bearer {secret} was refused",
            "rpm": 60,
            **fields,
        }
    )


def test_every_field_of_a_server_is_placed_in_one_group() -> None:
    groups: Final = (DISCOVERY, CONFIG, REWRITTEN, NEVER)
    assert LiteLLM_MCPServerTable.model_fields.keys() ^ frozenset().union(*groups) == set()
    assert sum(map(len, groups)) == len(frozenset().union(*groups))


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
        assert view.health_check_error == f"401 from {HIDDEN} Bearer {HIDDEN} was refused"


def test_a_reviewer_sees_the_whole_address_they_judge_and_no_credential() -> None:
    server: Final = _server(url="https://mcp.example.com/mcp?tenant=7", approval_status="pending_review")
    shown: Final = submission_for_role(server)
    assert (shown.url, shown.credentials, shown.static_headers) == (server.url, None, {"X-Token": HIDDEN})


@pytest.mark.parametrize("status", ["active", "rejected", None])
def test_a_decided_submission_is_shown_by_its_host(status: str | None) -> None:
    server: Final = _server(url="https://mcp.example.com/mcp?tenant=7", approval_status=status)
    assert submission_for_role(server).url == "https://mcp.example.com"


def test_an_edit_made_from_a_view_is_caught_by_its_placeholder() -> None:
    shown: Final = server_for_role(_server(), READ_CONFIG).model_dump()
    assert names_hidden_value([shown["static_headers"]])
    assert names_hidden_value([shown["env_vars"]])
    assert not names_hidden_value(["plain", {"X-Token": "new"}, ["a"], None, 3])


def test_a_role_fills_what_today_hides_and_replaces_nothing_it_shows() -> None:
    today: Final = LiteLLM_MCPServerTable(server_id="server", transport="http", url="https://mcp.example.com/mcp")
    both: Final = union_of_views(today, server_for_role(_server(), READ_CONFIG))
    assert (both.url, both.description, both.rpm) == ("https://mcp.example.com/mcp", "searches things", 60)
    blank: Final = today.model_copy(update={"description": ""})
    assert union_of_views(blank, server_for_role(_server(), READ)).description == "searches things"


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
    ],
)
def test_an_address_is_shown_as_its_host(address: str | None, shown: str | None) -> None:
    assert host_only(address) == shown


@pytest.mark.parametrize(
    "said",
    [
        "connect to https://user:zq-secret-value@mcp.example.com failed",
        "key zq-secret-value was refused",
        "key zq%2Fsecret%2Fvalue was refused",
        "header 'Bearer zq-token' was refused: zq-token",
        "mcp.example.com:8443 did not answer",
        "wss://edge.example.com/zq closed the connection",
        "zq: could not connect to 10.20.30.40 (example.com)",
    ],
)
def test_an_error_text_loses_addresses_and_stored_values(said: str) -> None:
    server: Final = _server(
        credentials={"auth_value": "zq/secret/value"}, static_headers={"Authorization": "Bearer zq-token"}
    )
    shown: Final = hide_upstream_details(said, server)
    assert shown is not None
    assert HIDDEN in shown and "zq" not in shown and "example.com" not in shown


def test_an_error_text_loses_a_basic_credential_in_the_form_it_is_sent() -> None:
    server: Final = _server(credentials={"auth_value": "zq-user:zq-password"})
    sent: Final = b64encode(b"zq-user:zq-password").decode()
    assert hide_upstream_details(f"Basic {sent} was refused", server) == f"Basic {HIDDEN} was refused"


@pytest.mark.parametrize(
    "login, sent",
    [("zq-user:zq-pass", "zq-user:zq-pass"), ("zq-key", "zq-key:"), ("zq-user:zq%40pass", "zq-user:zq@pass")],
)
def test_an_error_text_loses_a_login_that_is_part_of_the_address(login: str, sent: str) -> None:
    server: Final = _server(url=f"https://{login}@mcp.example.com/mcp")
    said: Final = f"Basic {b64encode(sent.encode()).decode()} was refused"
    assert hide_upstream_details(said, server) == f"Basic {HIDDEN} was refused"


def test_an_error_text_keeps_the_rest_of_its_words() -> None:
    assert hide_upstream_details("connection timed out after 30s", _server()) == "connection timed out after 30s"
    assert hide_upstream_details(None, _server()) is None


@pytest.mark.parametrize(
    "stored",
    [
        {"url": "https://zq-secret-value:p@mcp.example.com"},
        {"url": "https://u:zq-secret-value@mcp.example.com"},
        {"url": "https://mcp.example.com/v1/zq-secret-value/mcp"},
        {"url": "https://mcp.example.com/mcp?key=zq-secret-value&page=1"},
        {"token_url": "https://id.example.com/zq-secret-value"},
        {"credentials": {"client_secret": "zq-secret-value"}},
        {"static_headers": {"X-Token": "zq-secret-value"}},
        {"env": {"TOKEN": "zq-secret-value"}},
        {"args": ["--token", "zq-secret-value"]},
        {"command": "zq-secret-value"},
        {"env_vars": [{"name": "TOKEN", "value": "zq-secret-value", "scope": "global"}]},
    ],
    ids=str,
)
def test_an_error_text_loses_a_secret_stored_in_only_one_place(stored: dict[str, object]) -> None:
    server: Final = LiteLLM_MCPServerTable.model_validate({"server_id": "server", "transport": "http", **stored})
    assert hide_upstream_details("key zq-secret-value was refused", server) == f"key {HIDDEN} was refused"


def test_a_secret_inside_another_never_leaves_the_rest_of_it_showing() -> None:
    server: Final = LiteLLM_MCPServerTable(
        server_id="server", transport="http", static_headers={"A": "zq12", "B": "my-zq12-and-more", "C": "x=1/2"}
    )
    assert hide_upstream_details("my-zq12-and-more, zq12, x%3D1%2F2", server) == f"{HIDDEN}, {HIDDEN}, {HIDDEN}"


def test_the_running_servers_own_credentials_are_hidden_too() -> None:
    running: Final = MCPServer(
        server_id="server", name="srv", transport="http", url="https://mcp.example.com", authentication_token="zq-live"
    )
    assert hide_upstream_details("key zq-live was refused", running) == f"key {HIDDEN} was refused"


@pytest.mark.parametrize(
    "fields, shared",
    [
        ({}, True),
        ({"auth_type": "bearer_token", "authentication_token": "zq-live"}, True),
        ({"env_vars": [{"name": "REGION", "value": "eu", "scope": "global"}]}, True),
        ({"auth_type": "api_key", "is_byok": True}, False),
        ({"auth_type": "oauth2"}, False),
        ({"auth_type": "true_passthrough"}, False),
        ({"extra_headers": ["X-User-Token"]}, False),
        ({"auth_type": "bearer_token", "auth_profile_id": "finance"}, False),
        ({"updated_at": None}, False),
        ({"env_vars": [{"name": "TOKEN", "value": "", "scope": "user"}]}, False),
    ],
    ids=str,
)
def test_which_servers_never_see_a_callers_own_credential(fields: dict[str, object], shared: bool) -> None:
    saved: Final = datetime(2026, 3, 1, tzinfo=timezone.utc)
    given: Final = {"server_id": "server", "name": "srv", "transport": "http", "updated_at": saved, **fields}
    assert shared_credential_version(MCPServer.model_validate(given)) == (saved.isoformat() if shared else None)
