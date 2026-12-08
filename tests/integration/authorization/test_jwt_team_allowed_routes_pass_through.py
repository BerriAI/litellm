import json
import time
import uuid
from pathlib import Path
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa

from tests.integration._support.client import Gateway
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "integration-jwt-signing-key"
ENDPOINT: Final = "/model-host/v1/extractor"


def test_jwt_team_exact_route_grant_reaches_a_pass_through_endpoint_that_forwards_subpaths_but_not_its_subpaths(
    gateway: Gateway, tmp_path: Path
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key())

    def respond(request: Request) -> Reply:
        assert request.method == "GET", request
        if request.target == "/jwks":
            return Reply(body=json.dumps({"keys": [{**json.loads(public_jwk), "kid": KEY_ID}]}).encode())
        return Reply(body=json.dumps({"upstream_saw": request.target}).encode())

    with wire_server(respond) as peer:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["general_settings"] = {
            **config["general_settings"],
            "enable_jwt_auth": True,
            "litellm_jwtauth": {
                "team_id_jwt_field": "team_id",
                "team_id_upsert": True,
                "team_allowed_routes": [ENDPOINT],
            },
            "pass_through_endpoints": [
                {"path": ENDPOINT, "target": f"{peer.url}/extract", "auth": True, "include_subpath": True}
            ],
        }
        path: Final = tmp_path / "jwt_team_pass_through.yaml"
        path.write_text(yaml.safe_dump(config))
        team: Final = f"integration-jwt-team-{uuid.uuid4().hex}"
        token: Final = jwt.encode(
            {
                "sub": f"integration-jwt-{uuid.uuid4().hex}",
                "team_id": team,
                "iat": int(time.time()),
                "exp": int(time.time()) + 300,
            },
            private_key,
            algorithm="RS256",
            headers={"kid": KEY_ID},
        )
        with (
            owned_proxy(gateway, tmp_path, {"JWT_PUBLIC_KEY_URL": f"{peer.url}/jwks"}, config=path) as candidate,
            candidate.scenario() as scenario,
        ):
            scenario.cleanups.callback(scenario.delete_team, team)
            exact: Final = candidate.request("GET", ENDPOINT, key=token)
            subpath: Final = candidate.request("GET", f"{ENDPOINT}/sub", key=token)

            assert exact.status_code == 200, exact.text
            assert exact.json() == {"upstream_saw": "/extract"}, exact.text
            assert subpath.status_code == 403, subpath.text
