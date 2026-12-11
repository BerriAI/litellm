import json
import os
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "integration-jwt-signing-key"
UNREACHABLE_BASE: Final = "http://127.0.0.1:9/v1"


@dataclass(frozen=True, slots=True)
class JwtProxy:
    gateway: Gateway
    signing_key: rsa.RSAPrivateKey

    def token(self, team_id: str, subject: str | None = None) -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {"team_id": team_id, "iat": now, "exp": now + 300, **({} if subject is None else {"sub": subject})},
            self.signing_key,
            algorithm="RS256",
            headers={"kid": KEY_ID},
        )


@pytest.fixture(scope="module")
def jwt_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[JwtProxy]:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))
    directory: Final = tmp_path_factory.mktemp("jwt-session-key")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "jwt_session_key.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "general_settings": {
                    **config["general_settings"],
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub", "team_id_jwt_field": "team_id"},
                },
            }
        )
    )

    def jwks(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": KEY_ID}]}).encode())

    with (
        gateway_from_environment() as base,
        wire_server(jwks) as identity_provider,
        owned_proxy(base, directory, {"JWT_PUBLIC_KEY_URL": identity_provider.url}, config=path) as owned,
    ):
        yield JwtProxy(owned, signing_key)


def _chat(proxy: Gateway, model: str, key: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"jwt session key {uuid.uuid4().hex}"}]},
        key=key,
    )


def _logged_key(proxy: Gateway, response: httpx.Response) -> JsonValue:
    assert response.status_code == 200, response.text
    rows: Final = eventually(
        lambda: proxy.rows('SELECT api_key FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (response.json()["id"],)),
        lambda values: len(values) == 1,
        seconds=70,
    )
    return rows[0]["api_key"]


def _key_owners_in_team_activity(proxy: Gateway, team: str) -> dict[str, JsonValue]:
    today: Final = datetime.now(UTC)
    activity: Final = proxy.get(
        "/team/daily/activity",
        {
            "team_ids": team,
            "start_date": (today - timedelta(days=1)).strftime("%Y-%m-%d"),
            "end_date": (today + timedelta(days=1)).strftime("%Y-%m-%d"),
        },
    )
    days: Final = activity["results"]
    assert isinstance(days, list), activity
    return {
        key: object_value(object_value(entry)["metadata"])["user_id"]
        for day in days
        for key, entry in object_value(object_value(object_value(day)["breakdown"])["api_keys"]).items()
    }


def test_jwt_requests_are_logged_under_one_session_key_per_user(jwt_proxy: JwtProxy) -> None:
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        failing_model: Final = scenario.model(api_base=UNREACHABLE_BASE, cooldown_time=0)
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(
            models=[model, failing_model],
            members_with_roles=[{"role": "user", "user_id": alice}, {"role": "user", "user_id": bob}],
        )
        alice_key: Final = f"jwt-session-{alice}"
        bob_key: Final = f"jwt-session-{bob}"

        assert _chat(proxy, model, jwt_proxy.token(team, alice)).status_code == 200
        assert _chat(proxy, model, jwt_proxy.token(team, bob)).status_code == 200
        failed: Final = _chat(proxy, failing_model, jwt_proxy.token(team, alice))
        assert failed.status_code >= 500, failed.text

        logged: Final = eventually(
            lambda: {
                (row["user"], row["status"]): row["api_key"]
                for row in proxy.rows(
                    'SELECT "user", status, api_key FROM "LiteLLM_SpendLogs" WHERE team_id=%s', (team,)
                )
            },
            lambda keys: len(keys) == 3,
            seconds=70,
        )
        assert logged == {(alice, "success"): alice_key, (alice, "failure"): alice_key, (bob, "success"): bob_key}

        daily: Final = eventually(
            lambda: {
                row["api_key"]: (row["succeeded"], row["failed"] > 0)
                for row in proxy.rows(
                    """SELECT api_key, sum(successful_requests)::int AS succeeded, sum(failed_requests)::int AS failed
                    FROM "LiteLLM_DailyTeamSpend" WHERE team_id=%s GROUP BY api_key""",
                    (team,),
                )
            },
            lambda totals: (
                sum(succeeded for succeeded, _ in totals.values()) == 2 and any(failed for _, failed in totals.values())
            ),
            seconds=70,
        )
        assert daily == {alice_key: (1, True), bob_key: (1, False)}

        assert _key_owners_in_team_activity(proxy, team) == {alice_key: alice, bob_key: bob}

        charged: Final = {
            row["user"]: row["spend"]
            for row in proxy.rows(
                'SELECT "user", sum(spend)::float8 AS spend FROM "LiteLLM_SpendLogs" WHERE team_id=%s GROUP BY "user"',
                (team,),
            )
        }
        assert charged[alice] > 0 and charged[bob] > 0, charged
        spent: Final = eventually(
            lambda: (
                {
                    row["user_id"]: row["spend"]
                    for row in proxy.rows(
                        'SELECT user_id, spend FROM "LiteLLM_UserTable" WHERE user_id IN (%s, %s)', (alice, bob)
                    )
                },
                proxy.rows('SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id=%s', (team,))[0]["spend"],
            ),
            lambda spends: spends == (pytest.approx(charged), pytest.approx(sum(charged.values()))),
            seconds=70,
            return_last_on_timeout=True,
        )
        assert spent == (pytest.approx(charged), pytest.approx(sum(charged.values())))


def test_callers_that_are_not_a_jwt_user_keep_their_logged_key(
    jwt_proxy: JwtProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user}])
        virtual_key: Final = scenario.key(team_id=team, user_id=user, models=[model])
        cli_session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            user_info=LiteLLM_UserTable(user_id=user, user_role="internal_user", teams=[team], models=[]),
            team_id=team,
            team_alias="cli-team",
        )

        assert _logged_key(proxy, _chat(proxy, model, jwt_proxy.token(team))) == ""
        assert _logged_key(proxy, _chat(proxy, model, virtual_key)) == sha256(virtual_key.encode()).hexdigest()
        assert _logged_key(proxy, _chat(proxy, model, cli_session)) == f"cli-session-{user}"
