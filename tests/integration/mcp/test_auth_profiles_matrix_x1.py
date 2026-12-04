import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.database import read_rows, scratch_database
from integration._support.mcp_profile_matrix import (
    ALPHA,
    BRAVO,
    DEFAULT_SECRET,
    KINDS,
    SECRET_MARK,
    Entry,
    Kind,
    Rig,
    assert_clean,
    profile_fixture,
    profile_peer,
    register_profiled_server,
    run_entry,
    seeded,
    sweep_responses,
)
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import owned_proxy_process
from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class Debugged:
    gateway: Gateway
    log: Path
    issuer: AuthorizationServer

    def assert_log_clean(self) -> None:
        assert_clean(self.log.read_text(errors="replace"))


def _token(grant: str) -> str:
    return f"{SECRET_MARK}-token-{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def debugged(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Debugged]:
    directory: Final = tmp_path_factory.mktemp("profile-secrecy")
    with (
        pytest.MonkeyPatch.context() as environment,
        gateway_from_environment() as seed,
        scratch_database() as database_url,
        oauth_server(mint=_token) as issuer,
    ):
        environment.setenv("DATABASE_URL", database_url)
        with owned_proxy_process(
            seed,
            directory,
            {
                "DATABASE_URL": database_url,
                "LITELLM_SALT_KEY": "profile-secrecy-salt",
                "LITELLM_ENABLE_MCP_STDIO": "true",
            },
            remove_environment=("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
            extra_arguments=("--detailed_debug",),
        ) as owned:
            yield Debugged(owned.gateway, owned.log, issuer)
            owned_log: Final = owned.log.read_text(errors="replace")
    assert_clean(owned_log)


def _stored_secret_rows(server_id: str, secrets: tuple[str, ...]) -> list[dict[str, JsonValue]]:
    return [
        row
        for secret in secrets
        for row in read_rows(
            'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_id = %s AND '
            "(additional_auth::text LIKE %s OR credentials::text LIKE %s OR static_headers::text LIKE %s)",
            (server_id, f"%{secret}%", f"%{secret}%", f"%{secret}%"),
        )
    ]


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.value)
def test_no_response_row_or_debug_log_line_holds_a_profile_secret_through_its_whole_life(
    debugged: Debugged, kind: Kind
) -> None:
    gateway: Final = debugged.gateway
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(kind, ALPHA, debugged.issuer)
        other: Final = profile_fixture(Kind.BEARER, BRAVO)
        alias: Final = "x1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(scenario, peer.url, alias, (selected, other))
        key: Final = scenario.key(
            object_permission={"mcp_servers": [server_id], "mcp_auth_profiles": {server_id: ALPHA}}
        )

        assert gateway.request("GET", f"/v1/mcp/server/{server_id}").status_code == 200
        assert gateway.request("GET", "/v1/mcp/server").status_code == 200
        assert gateway.request("GET", f"/v1/mcp/server/{server_id}", key=key).status_code == 200
        assert gateway.request("GET", "/v1/mcp/server", key=key).status_code == 200
        assert gateway.request("GET", "/key/info", key=key).status_code == 200
        edited: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {"server_id": server_id, "description": "x1", "additional_auth": [selected.submitted, other.submitted]},
        )
        assert edited.status_code == 202, edited.text
        (called,) = run_entry(Rig(gateway, server_id, alias, peer, key, {}), Entry.REST_CALL)
        assert not called.is_error, called
        assert run_entry(Rig(gateway, server_id, alias, peer, key, {}), Entry.MCP_LIST)

        secrets: Final = (*selected.secrets, *other.secrets, DEFAULT_SECRET)
        assert _stored_secret_rows(server_id, secrets) == [], "a secret is stored in plaintext"
        debugged.assert_log_clean()


REJECTED_PROFILES: Final = {
    "unknown-field": {"id": "Leak", "auth_type": "bearer_token", "authentication_token": "S", "leak": "S"},
    "unknown-auth-type": {"id": "Leak", "auth_type": "nonsense", "authentication_token": "S"},
    "reserved-id": {"id": "default", "auth_type": "bearer_token", "authentication_token": "S"},
    "bad-id": {"id": "has space", "auth_type": "bearer_token", "authentication_token": "S"},
    "incomplete-client-credentials": {
        "id": "Leak",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "S",
    },
    "wrong-flow": {"id": "Leak", "auth_type": "oauth2", "oauth2_flow": "authorization_code", "client_secret": "S"},
}


@pytest.mark.parametrize("label", tuple(REJECTED_PROFILES))
def test_a_rejected_profile_never_echoes_the_secret_it_was_submitted_with(debugged: Debugged, label: str) -> None:
    profile: Final = REJECTED_PROFILES[label]
    gateway: Final = debugged.gateway
    secret: Final = seeded(label)
    submitted: Final = {name: secret if value == "S" else value for name, value in profile.items()}
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        server_id: Final = register_profiled_server(scenario, peer.url, "x1" + uuid.uuid4().hex[:8], ())

        refused: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "additional_auth": [submitted]}
        )

        assert refused.status_code in (400, 422), refused.text
        assert secret not in refused.text
        debugged.assert_log_clean()


def test_a_duplicate_profile_id_is_refused_without_echoing_either_secret(debugged: Debugged) -> None:
    gateway: Final = debugged.gateway
    first, second = profile_fixture(Kind.BEARER, ALPHA), profile_fixture(Kind.BEARER, ALPHA.lower())
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        server_id: Final = register_profiled_server(scenario, peer.url, "x1" + uuid.uuid4().hex[:8], ())

        refused: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "additional_auth": [first.submitted, second.submitted]}
        )

        assert refused.status_code in (400, 422), refused.text
        debugged.assert_log_clean()


def test_a_profile_on_a_stdio_server_is_refused_without_echoing_its_secret(debugged: Debugged) -> None:
    gateway: Final = debugged.gateway
    selected: Final = profile_fixture(Kind.BEARER, ALPHA)
    with sweep_responses(gateway):
        refused: Final = gateway.request(
            "POST",
            "/v1/mcp/server",
            {
                "server_name": "x1" + uuid.uuid4().hex[:8],
                "transport": "stdio",
                "command": "python3",
                "args": ["matrix"],
                "additional_auth": [selected.submitted],
            },
        )

        assert refused.status_code == 400, refused.text
        debugged.assert_log_clean()


def test_a_grant_naming_a_profile_the_server_lacks_is_refused_without_secrets(debugged: Debugged) -> None:
    gateway: Final = debugged.gateway
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        server_id: Final = register_profiled_server(
            scenario, peer.url, "x1" + uuid.uuid4().hex[:8], (profile_fixture(Kind.BEARER, ALPHA),)
        )

        refused: Final = gateway.request(
            "POST",
            "/key/generate",
            {"object_permission": {"mcp_servers": [server_id], "mcp_auth_profiles": {server_id: "Ghost"}}},
        )

        assert refused.status_code == 400, refused.text
        debugged.assert_log_clean()


def test_a_failed_token_fetch_logs_no_profile_credential(debugged: Debugged) -> None:
    gateway: Final = debugged.gateway
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(
            Kind.OAUTH2_CLIENT_CREDENTIALS, ALPHA, debugged.issuer, marked_client_id=False
        )
        with debugged.issuer.lock:
            debugged.issuer.clients[str(selected.submitted["client_id"])] = seeded("rotated-at-the-issuer")
        alias: Final = "x1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(scenario, peer.url, alias, (selected,))
        key: Final = scenario.key(
            object_permission={"mcp_servers": [server_id], "mcp_auth_profiles": {server_id: ALPHA}}
        )

        observed: Final = run_entry(Rig(gateway, server_id, alias, peer, key, {}), Entry.REST_CALL)

        assert all(outcome.is_error for outcome in observed), observed
        debugged.assert_log_clean()


def test_a_submitted_server_keeps_its_profile_secrets_out_of_every_response_and_row(debugged: Debugged) -> None:
    gateway: Final = debugged.gateway
    selected: Final = profile_fixture(Kind.BEARER, ALPHA)
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        member: Final = scenario.key(team_id=scenario.team())
        alias: Final = "x1" + uuid.uuid4().hex[:8]

        submitted: Final = gateway.client.post(
            "/v1/mcp/server/register",
            json={
                "server_name": alias,
                "alias": alias,
                "transport": "http",
                "url": peer.url,
                "additional_auth": [selected.submitted],
            },
            headers={"x-litellm-api-key": member},
        )
        assert submitted.status_code == 201, submitted.text
        server_id: Final = str(submitted.json()["server_id"])
        scenario.cleanups.callback(
            lambda: gateway.request("DELETE", f"/v1/mcp/server/{server_id}"),
        )
        queue: Final = gateway.request("GET", "/v1/mcp/server/submissions")

        assert queue.status_code == 200, queue.text
        assert _stored_secret_rows(server_id, selected.secrets) == []
        eventually(lambda: debugged.log.read_text(errors="replace"), lambda text: bool(text), seconds=5)
        debugged.assert_log_clean()
