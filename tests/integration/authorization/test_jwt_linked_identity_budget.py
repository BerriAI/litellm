import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa

from tests.integration._support.client import Gateway, Scenario, eventually
from tests.integration._support.database import read_rows
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

KEY_ID: Final = "integration-jwt-linked-identity"
CLAUDE_CODE: Final = "claude-cli/2.1.0 (external, cli)"
COPILOT: Final = "GitHubCopilotChat/0.30.0"

pytestmark: Final = [pytest.mark.timeout(240), pytest.mark.shares_worker_state]


def _config(directory: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"] = {
        **config["general_settings"],
        "enable_jwt_auth": True,
        "litellm_jwtauth": {"user_id_jwt_field": "sub", "user_id_upsert": True},
    }
    path: Final = directory / "jwt_linked_identity.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@contextmanager
def _issuer() -> Iterator[tuple[rsa.RSAPrivateKey, str]]:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwks: Final = json.dumps({"keys": [{**public_jwk, "kid": KEY_ID, "use": "sig", "alg": "RS256"}]}).encode()

    def respond(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=jwks)

    with wire_server(respond) as server:
        yield private_key, server.url


def _token(private_key: rsa.RSAPrivateKey, subject: str) -> str:
    now: Final = int(time.time())
    return jwt.encode(
        {"sub": subject, "iat": now, "exp": now + 300}, private_key, algorithm="RS256", headers={"kid": KEY_ID}
    )


def _chat(candidate: Gateway, model: str, token: str, user_agent: str) -> httpx.Response:
    return candidate.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": "linked identity control"}]},
        key=token,
        headers={"User-Agent": user_agent},
    )


def _user_spend(user_id: str) -> float:
    rows: Final = read_rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))
    return float(str(rows[0]["spend"])) if rows else -1.0


def _billed_users(*responses: httpx.Response) -> frozenset[str]:
    call_ids: Final = tuple(response.headers["x-litellm-call-id"] for response in responses)
    rows: Final = eventually(
        lambda: read_rows('SELECT "user" FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = ANY(%s)', (list(call_ids),)),
        lambda values: len(values) == len(call_ids),
        seconds=70,
    )
    return frozenset(str(row["user"]) for row in rows)


def test_two_tool_identities_of_one_employee_share_its_record_budget_and_spend(
    gateway: Gateway, scenario: Scenario, tmp_path: Path
) -> None:
    with _issuer() as (private_key, jwks_url):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
        employee: Final = scenario.user(user_role="internal_user", max_budget=1000)
        colleague: Final = scenario.user(user_role="internal_user", max_budget=1000)
        copilot_identity: Final = f"gh-{uuid.uuid4().hex}"
        linked: Final = gateway.post("/user/identity/link", {"user_id": employee, "identity": copilot_identity})
        scenario.cleanups.callback(gateway.post, "/user/identity/unlink", {"identity": copilot_identity})
        assert linked == {"user_id": employee, "identities": [copilot_identity]}

        with owned_proxy(gateway, tmp_path, {"JWT_PUBLIC_KEY_URL": jwks_url}, config=_config(tmp_path)) as candidate:
            claude: Final = _chat(candidate, model, _token(private_key, employee), CLAUDE_CODE)
            copilot: Final = _chat(candidate, model, _token(private_key, copilot_identity), COPILOT)
            assert claude.status_code == 200, claude.text
            assert copilot.status_code == 200, copilot.text
            total: Final = float(claude.headers["x-litellm-response-cost"]) + float(
                copilot.headers["x-litellm-response-cost"]
            )
            assert total > 0
            assert _billed_users(claude, copilot) == {employee}
            eventually(lambda: _user_spend(employee), lambda spend: spend == pytest.approx(total), seconds=70)
            assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (copilot_identity,)) == []

            gateway.post("/user/update", {"user_id": employee, "max_budget": total / 2})
            blocked: Final = eventually(
                lambda: _chat(candidate, model, _token(private_key, copilot_identity), COPILOT),
                lambda response: response.status_code != 200,
                seconds=30,
            )
            assert blocked.status_code == 422, blocked.text
            assert f"User={employee} over budget" in blocked.text, blocked.text
            unaffected: Final = _chat(candidate, model, _token(private_key, colleague), COPILOT)
            assert unaffected.status_code == 200, unaffected.text


def test_an_identity_cannot_be_linked_over_an_existing_user_or_to_a_missing_one(
    gateway: Gateway, scenario: Scenario
) -> None:
    employee: Final = scenario.user()
    other: Final = scenario.user()
    shadowing: Final = gateway.request("POST", "/user/identity/link", {"user_id": employee, "identity": other})
    assert shadowing.status_code == 409, shadowing.text
    missing: Final = gateway.request(
        "POST", "/user/identity/link", {"user_id": f"missing-{uuid.uuid4().hex}", "identity": f"gh-{uuid.uuid4().hex}"}
    )
    assert missing.status_code == 404, missing.text
    assert gateway.get("/user/identity/list", {"user_id": employee}) == {"user_id": employee, "identities": []}
