import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import OwnedState, owned_proxy
from integration._support.roles import ROLES, holder, person, role_of_user, unique
from integration._support.wire import Reply, Request, wire_server
from jwt.algorithms import RSAAlgorithm

AUDIENCE: Final = "litellm-integration"
KEY_ID: Final = "integration-signing-key"
SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
CONFIGURED: Final = "configured_server"


@pytest.fixture(scope="module")
def configured(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, str]]:
    directory: Final = tmp_path_factory.mktemp("roles")
    public: Final = json.loads(RSAAlgorithm.to_jwk(SIGNING_KEY.public_key()))
    keys: Final = json.dumps({"keys": [{**public, "kid": KEY_ID, "use": "sig", "alg": "RS256"}]}).encode()
    config: Final[Path] = directory / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "mcp_servers": {CONFIGURED: {"url": "https://mcp.example.invalid/mcp", "transport": "http"}},
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "admin_only_routes": ["/v1/mcp/toolset"],
                    "allow_requests_on_db_unavailable": True,
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub", "user_id_upsert": True},
                },
            }
        )
    )

    def respond(_: Request) -> Reply:
        return Reply(body=keys)

    with gateway_from_environment() as shared, wire_server(respond) as issuer:
        overrides: Final = {"JWT_PUBLIC_KEY_URL": f"{issuer.url}/jwks", "JWT_AUDIENCE": AUDIENCE}
        with owned_proxy(shared, directory, overrides, config=config, state=OwnedState.PRIVATE) as owned:
            assert owned.database_url is not None
            yield owned, owned.database_url


def _token(user_id: str, **claims: str) -> str:
    now: Final = int(time.time())
    body: Final = {"sub": user_id, "aud": AUDIENCE, "iat": now, "exp": now + 300, **claims}
    return jwt.encode(body, SIGNING_KEY, algorithm="RS256", headers={"kid": KEY_ID})


@pytest.mark.timeout(300)
def test_a_route_reserved_for_admins_stays_reserved(configured: tuple[Gateway, str]) -> None:
    with configured[0].scenario() as scenario:
        refusals: Final = [
            scenario.gateway.request("GET", "/v1/mcp/toolset", key=who.key)
            for who in (person(scenario), holder(scenario, "mcp.toolset.read"))
        ]
        assert [(each.status_code, "is an admin only route" in each.text) for each in refusals] == [(403, True)] * 2


@pytest.mark.timeout(300)
def test_a_proxy_told_to_serve_without_its_database_still_refuses_unread_roles(
    configured: tuple[Gateway, str],
) -> None:
    with configured[0].scenario() as scenario:
        auditor: Final = person(scenario, "mcp-auditor")
        assert scenario.gateway.request("GET", "/audit", key=auditor.key).status_code == 200
        with psycopg.connect(configured[1]) as holding:
            holding.execute('LOCK TABLE "LiteLLM_RoleAssignment" IN ACCESS EXCLUSIVE MODE')
            stalled: Final = scenario.gateway.request("GET", "/audit", key=auditor.key)
            holding.rollback()
        assert stalled.status_code == 503, stalled.text


@pytest.mark.timeout(300)
def test_a_signed_in_admin_hands_out_roles_by_current_claim_or_current_user_row(
    configured: tuple[Gateway, str],
) -> None:
    with configured[0].scenario() as scenario:
        someone: Final = person(scenario)
        target: Final = role_of_user(someone.user_id, "mcp-viewer")
        by_claim: Final = _token(unique("admin"), scope="litellm_proxy_admin")
        given: Final = scenario.gateway.request("PUT", target, key=by_claim)
        assert given.status_code == 204, given.text

        by_row: Final = scenario.user(user_role="proxy_admin")
        assert scenario.gateway.request("GET", ROLES, key=_token(by_row)).status_code == 200
        with psycopg.connect(configured[1]) as database:
            database.execute(
                """UPDATE "LiteLLM_UserTable" SET user_role = 'internal_user' WHERE user_id = %s""", (by_row,)
            )
        assert scenario.gateway.request("DELETE", target, key=_token(by_row)).status_code in (401, 403)
        assert scenario.gateway.request("PUT", target, key=_token(someone.user_id)).status_code in (401, 403)


@pytest.mark.timeout(300)
def test_a_name_from_the_config_file_needs_the_connection_permission(configured: tuple[Gateway, str]) -> None:
    with configured[0].scenario() as scenario:
        creator: Final = holder(scenario, "mcp.server.create")
        body: Final = {"server_name": CONFIGURED, "transport": "http", "url": "https://elsewhere.example.invalid/mcp"}
        refused: Final = scenario.gateway.request("POST", "/v1/mcp/server", body, key=creator.key)
        assert (refused.status_code, "mcp.server.connection.update" in refused.text) == (403, True), refused.text
