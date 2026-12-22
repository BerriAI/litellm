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
    host_only,
    server_for_role,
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
    assert host_only(address) == shown
