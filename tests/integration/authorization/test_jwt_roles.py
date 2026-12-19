import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, Scenario
from integration._support.mcp import mcp_peer, register_mcp
from integration._support.process import owned_proxy
from integration._support.roles import ROLES, assign, role_of_user, unique
from integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "role-signing-key"
ADMIN_SCOPE: Final = "litellm_proxy_admin"
OWN_PERMISSIONS: Final = "/management/v1/users/me/permissions"


class Issuer:
    def __init__(self) -> None:
        self._private: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def keys(self, request: Request) -> Reply:
        assert request.method == "GET", request
        public: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self._private.public_key()))
        return Reply(body=json.dumps({"keys": [{**public, "kid": KEY_ID}]}).encode())

    def token(self, **claims: object) -> str:
        expiring: Final = {**claims, "exp": int(time.time()) + 300}
        return jwt.encode(expiring, self._private, algorithm="RS256", headers={"kid": KEY_ID})


@contextmanager
def _proxy_trusting(issuer: Issuer, gateway: Gateway, directory: Path) -> Iterator[Gateway]:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    signs_in: Final = {"user_id_jwt_field": "sub", "team_ids_jwt_field": "groups"}
    general: Final = {**config["general_settings"], "enable_jwt_auth": True, "litellm_jwtauth": signs_in}
    path: Final = directory / "jwt_roles.yaml"
    path.write_text(yaml.safe_dump({**config, "general_settings": general}))
    with wire_server(issuer.keys) as jwks:
        with owned_proxy(gateway, directory, {"JWT_PUBLIC_KEY_URL": jwks.url}, config=path) as proxy:
            yield proxy


def _own_permissions(proxy: Gateway, token: str) -> list[str]:
    answer: Final = proxy.request("GET", OWN_PERMISSIONS, key=token)
    assert answer.status_code == 200, answer.text
    return answer.json()["permissions"]


def _edit(proxy: Gateway, token: str, server_id: str, **change: object) -> int:
    return proxy.request("PUT", "/v1/mcp/server", {"server_id": server_id, **change}, key=token).status_code


def test_a_role_applies_to_a_token_that_names_its_holder(gateway: Gateway, scenario: Scenario, tmp_path: Path) -> None:
    issuer: Final = Issuer()
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    operator, plain = (scenario.user(user_role="internal_user") for _ in range(2))
    assign(gateway, operator, "mcp-operator")
    team_id: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": operator}])

    with _proxy_trusting(issuer, gateway, tmp_path) as proxy:
        for token in (issuer.token(sub=operator), issuer.token(sub=operator, groups=[team_id])):
            assert _edit(proxy, token, server_id, rpm=60) == 202
            assert _edit(proxy, token, server_id, url="https://example.com/mcp") == 403
            assert "mcp.server.limits.update" in _own_permissions(proxy, token)
        assert _edit(proxy, issuer.token(sub=plain), server_id, rpm=61) == 403


def test_only_a_token_with_the_admin_scope_manages_roles(gateway: Gateway, scenario: Scenario, tmp_path: Path) -> None:
    issuer: Final = Issuer()
    person_id: Final = scenario.user(user_role="internal_user")
    path: Final = role_of_user(person_id, "mcp-viewer")
    with _proxy_trusting(issuer, gateway, tmp_path) as proxy:
        refused: Final = proxy.request("PUT", path, key=issuer.token(sub=person_id))
        assert refused.status_code in (401, 403), refused.text
        admin: Final = issuer.token(sub="an-admin-without-a-row", scope=ADMIN_SCOPE)
        assert proxy.request("GET", ROLES, key=admin).status_code == 200
        assert proxy.request("PUT", path, key=admin).status_code == 204
        assert proxy.request("DELETE", path, key=admin).status_code == 204


def test_an_admin_known_by_their_row_manages_roles(gateway: Gateway, scenario: Scenario, tmp_path: Path) -> None:
    issuer: Final = Issuer()
    admin: Final = scenario.user(user_role="proxy_admin")
    with _proxy_trusting(issuer, gateway, tmp_path) as proxy:
        listed: Final = proxy.request("GET", ROLES, key=issuer.token(sub=admin))
    assert listed.status_code == 200, listed.text
