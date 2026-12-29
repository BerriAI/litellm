from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.database import read_rows
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

pytestmark: Final = [pytest.mark.timeout(300), pytest.mark.shares_worker_state]

KEY_ID: Final = "integration-jwt-signing-key"
SERVICE_PRINCIPAL: Final = "integration-service-principal"


def _json(body: JsonValue) -> Reply:
    return Reply(body=json.dumps(body).encode())


def _microsoft_reply(request: Request, user: str, group: str, public_jwk: str) -> Reply:
    target: Final = urlparse(request.target)
    match target.path:
        case "/jwks":
            return _json({"keys": [{**json.loads(public_jwk), "kid": KEY_ID}]})
        case "/authorize":
            query: Final = parse_qs(target.query)
            state: Final = {"state": query["state"][0]} if "state" in query else {}
            location: Final = f"{query['redirect_uri'][0]}?{urlencode({'code': 'code', **state})}"
            return Reply(status=302, body=b"", headers={"location": location})
        case "/token":
            return _json({"access_token": "entra-access", "token_type": "Bearer", "expires_in": 3600})
        case "/v1.0/me":
            return _json({"id": user, "userPrincipalName": f"{user}@example.com", "mail": f"{user}@example.com"})
        case "/v1.0/me/memberOf":
            return _json({"value": [{"@odata.type": "#microsoft.graph.group", "id": group, "displayName": group}]})
        case path if path == f"/v1.0/servicePrincipals/{SERVICE_PRINCIPAL}/appRoleAssignedTo":
            return _json({"value": [{"principalType": "Group", "principalId": group, "principalDisplayName": group}]})
        case _:
            return Reply(status=404, body=b"{}")


@pytest.mark.parametrize("user_models", [["no-default-models"], []], ids=["limited-user", "unlimited-user"])
@pytest.mark.parametrize(
    "team_claim",
    [{}, {"team_ids_jwt_field": "groups", "team_claim_fallback": True}],
    ids=["no-team-claim", "token-names-only-the-new-group"],
)
def test_microsoft_login_with_a_new_group_keeps_the_users_only_team_for_jwt_calls(
    gateway: Gateway, tmp_path: Path, team_claim: dict[str, JsonValue], user_models: list[JsonValue]
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key())
    group: Final = f"integration-group-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        outside_model: Final = scenario.model()
        organization: Final = scenario.organization(models=[model])
        team: Final = scenario.team(organization_id=organization, models=[model])
        user: Final = scenario.user(user_role="internal_user", models=user_models)
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user}})

        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["general_settings"] |= {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_id_jwt_field": "sub", **team_claim},
        }
        config["litellm_settings"]["default_team_params"] = {
            "models": ["no-default-models"],
            "organization_id": organization,
        }
        path: Final = tmp_path / "microsoft-groups.yaml"
        path.write_text(yaml.safe_dump(config))
        token: Final = jwt.encode(
            {"sub": user, "groups": [group], "iat": int(time.time()), "exp": int(time.time()) + 300},
            private_key,
            algorithm="RS256",
            headers={"kid": KEY_ID},
        )

        with wire_server(lambda request: _microsoft_reply(request, user, group, public_jwk)) as microsoft:
            environment: Final = {
                "JWT_PUBLIC_KEY_URL": f"{microsoft.url}/jwks",
                "MICROSOFT_CLIENT_ID": "integration-client",
                "MICROSOFT_CLIENT_SECRET": "integration-secret",
                "MICROSOFT_TENANT": "integration-tenant",
                "MICROSOFT_SERVICE_PRINCIPAL_ID": SERVICE_PRINCIPAL,
                "MICROSOFT_AUTHORIZATION_ENDPOINT": f"{microsoft.url}/authorize",
                "MICROSOFT_TOKEN_ENDPOINT": f"{microsoft.url}/token",
                "MICROSOFT_USERINFO_ENDPOINT": f"{microsoft.url}/v1.0/me",
                "MICROSOFT_GRAPH_ENDPOINT": f"{microsoft.url}/v1.0",
                "OAUTHLIB_INSECURE_TRANSPORT": "1",
            }
            with (
                owned_proxy(
                    gateway,
                    tmp_path,
                    environment,
                    config=path,
                    remove_environment=("GOOGLE_CLIENT_ID", "GENERIC_CLIENT_ID", "PROXY_BASE_URL"),
                ) as candidate,
                httpx.Client(follow_redirects=False, trust_env=False, timeout=30) as browser,
            ):
                login: Final = browser.get(f"{str(candidate.client.base_url).rstrip('/')}/sso/key/generate")
                callback: Final = browser.get(browser.get(login.headers["location"]).headers["location"])
                assert callback.cookies.get("token"), f"{callback.status_code} {callback.text}"

                served: Final = candidate.chat(model, key=token)
                refused: Final = candidate.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": outside_model, "messages": [{"role": "user", "content": "outside the organization"}]},
                    key=token,
                )

        assert refused.status_code == 403, refused.text
        spend: Final = eventually(
            lambda: read_rows(
                'SELECT team_id, organization_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (str(served["id"]),)
            ),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert spend == [{"team_id": team, "organization_id": organization}]
        assert read_rows('SELECT teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (user,)) == [{"teams": [team]}]
