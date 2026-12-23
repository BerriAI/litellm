import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, gateway_from_environment
from integration._support.database import write_rows
from integration._support.mcp import McpPeer, call_tool, mcp_peer, tool_calls
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import owned_proxy
from pydantic import TypeAdapter

_SERVER: Final = "tickets-stable"
_PLAIN: Final = "archive-stable"


@pytest.fixture(scope="module")
def tickets(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, McpPeer, AuthorizationServer]]:
    directory: Final = tmp_path_factory.mktemp("profile-keys")
    config: Final = directory / "config.yaml"
    with mcp_peer() as peer, oauth_server() as issuer, gateway_from_environment() as gateway:
        machine: Final = {
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_secret": "os.environ/TEST_MACHINE_SECRET",
            "token_url": issuer.issuer + "/token",
        }
        servers: Final = {
            "tickets": {
                **peer.registration(),
                "server_id": _SERVER,
                "alias": "tickets",
                "auth_type": "oauth2",
                "oauth2_flow": "authorization_code",
                "client_id": "interactive",
                "client_secret": "os.environ/TEST_INTERACTIVE_SECRET",
                "authorization_url": issuer.issuer + "/authorize",
                "token_url": issuer.issuer + "/token",
                "additional_auth": [
                    {**machine, "client_id": name.lower(), "id": name} for name in ("Reader", "Writer")
                ],
            },
            "archive": {
                **peer.registration(),
                **machine,
                "server_id": _PLAIN,
                "alias": "archive",
                "client_id": "ordinary",
            },
        }
        defaults: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
        config.write_text(defaults.read_text() + "\n" + yaml.safe_dump({"mcp_servers": servers}))
        environment: Final = {"TEST_MACHINE_SECRET": "stub-machine", "TEST_INTERACTIVE_SECRET": "stub-interactive"}
        with issuer.lock:
            issuer.clients.update(dict.fromkeys(("reader", "writer", "ordinary"), environment["TEST_MACHINE_SECRET"]))
        with owned_proxy(gateway, directory, environment, config=config, workers=2) as active:
            yield active, peer, issuer


def _existing_key(scenario: Scenario, server: str, profile: str) -> str:
    key: Final = scenario.key(object_permission={"mcp_servers": [server]})
    write_rows(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles=%s::jsonb '
        'WHERE object_permission_id=(SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token=%s)',
        (json.dumps({server: profile}), sha256(key.encode()).hexdigest()),
        database_url=scenario.gateway.database_url,
    )
    return key


def _upstream_client(peer: McpPeer, issuer: AuthorizationServer) -> str:
    (call,) = tool_calls(peer.drain())
    headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(call["headers"])
    bearer: Final = headers.get(b"authorization")
    assert isinstance(bearer, bytes) and bearer.startswith(b"Bearer ")
    token: Final = bearer.decode().removeprefix("Bearer ")
    assert issuer.is_live(token)
    with issuer.lock:
        return issuer.access_tokens[token]["client_id"]


def test_existing_grant_selects_a_configured_machine_on_an_interactive_server(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        key: Final = _existing_key(scenario, _SERVER, "reader")
        peer.drain()
        response: Final = call_tool(gateway, key, _SERVER, "tickets-add", {"a": 2, "b": 3})
        assert response.status_code == 200, response.text
        assert _upstream_client(peer, issuer) == "reader"


def test_missing_last_profile_stops_dispatch_even_when_the_server_has_a_working_default(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        default: Final = _existing_key(scenario, _PLAIN, "default")
        reader: Final = _existing_key(scenario, _PLAIN, "Reader")
        peer.drain()
        allowed: Final = call_tool(gateway, default, _PLAIN, "archive-add", {"a": 2, "b": 3})
        assert allowed.status_code == 200, allowed.text
        assert _upstream_client(peer, issuer) == "ordinary"
        refused: Final = call_tool(gateway, reader, _PLAIN, "archive-add", {"a": 2, "b": 3})
        assert refused.status_code == 500, refused.text
        assert "Reader" in refused.text and "does not exist" in refused.text
        assert not tool_calls(peer.drain())
