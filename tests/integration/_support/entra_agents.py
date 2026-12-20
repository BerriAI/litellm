"""Agents that sign in with their own Entra application token, and the key set the gateway checks those tokens against."""

import json
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Scenario
from integration._support.mcp_grants import create_agent
from integration._support.wire import Reply, wire_server
from pydantic import JsonValue

KEY_ID: Final = "integration-entra-key"
TENANT: Final = str(uuid.uuid4())
ISSUER: Final = f"https://login.microsoftonline.com/{TENANT}/v2.0"
AUDIENCE: Final = "api://integration-gateway"
TOKEN_SECONDS: Final = 1800


@dataclass(frozen=True, slots=True)
class Signer:
    private_key: rsa.RSAPrivateKey
    jwks_url: str

    def general_settings(self) -> dict[str, JsonValue]:
        return {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"issuers": [{"issuer": ISSUER, "jwks_url": self.jwks_url, "audience": AUDIENCE}]},
        }


@contextmanager
def entra_signer() -> Iterator[Signer]:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    body: Final = json.dumps({"keys": [{**public_jwk, "kid": KEY_ID}]}).encode()
    with wire_server(lambda request: Reply(body=body)) as jwks:
        yield Signer(private_key, jwks.url)


def entra_agent_token(scenario: Scenario, signer: Signer, object_permission: Mapping[str, object]) -> str:
    """Register an agent bound to a new Entra application, and sign in as that application."""
    client_id: Final = str(uuid.uuid4())
    service_principal: Final = str(uuid.uuid4())
    create_agent(
        scenario,
        f"integration-{uuid.uuid4().hex[:10]}",
        object_permission,
        identity={
            "provider": "microsoft_entra",
            "tenant_id": TENANT,
            "client_id": client_id,
            "service_principal_id": service_principal,
        },
        execution_mode="autonomous",
    )
    issued_at: Final = int(time.time())
    return jwt.encode(
        {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "tid": TENANT,
            "azp": client_id,
            "oid": service_principal,
            "sub": service_principal,
            "idtyp": "app",
            "iat": issued_at,
            "exp": issued_at + TOKEN_SECONDS,
        },
        signer.private_key,
        algorithm="RS256",
        headers={"kid": KEY_ID},
    )
