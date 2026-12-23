import json
import os
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import JsonValue

from litellm.constants import PTU_SENTINEL_API_KEY
from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from tests.integration._support.actors import Actor
from tests.integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    list_value,
    object_value,
    string_value,
)
from tests.integration._support.daily_activity import (
    DAY,
    SPEND_LOGS_TABLE,
    TEAM_SPEND,
    USER_SPEND,
    DailyRow,
    SpendLogRow,
    daily_rows,
    digest_no_key_table_holds,
    insert_daily_rows,
    key_no_key_table_holds,
    locked_table,
    seeded_row,
    spend_logs_of_key,
    started_at,
)
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.openai_wire import answering_model_discovery, chat_reply
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

# GET /team/spend/by_user shares the team-scope resolver with
# /team/daily/activity, so the membership matrix must hold here too. team_ids
# is mandatory on this route (a per-user rollup with no team is meaningless),
# so the bare query is 400 for everyone instead of defaulting to own teams.
_MEMBERS = {
    "alpha": {
        Actor.TEAM_ADMIN,
        Actor.INTERNAL_USER,
        Actor.OWNER,
        Actor.UNRELATED_SAME_ORG,
        Actor.SERVICE_ACCOUNT,
    },
    "beta": {Actor.CROSS_ORG_USER},
}


def _expected(actor: Actor, team: str) -> int:
    if team == "none":
        return 400
    if actor == Actor.PROXY_ADMIN:
        return 200
    return 200 if actor in _MEMBERS.get(team, set()) else 404


_CASES = [
    (f"{team}/{actor.value}", actor, team, _expected(actor, team))
    for team in ("none", "alpha", "beta")
    for actor in Actor
]

_DATES = "start_date=2024-01-01&end_date=2024-12-31"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "actor,team,expected_status",
    [(a, t, s) for (_id, a, t, s) in _CASES],
    ids=[c[0] for c in _CASES],
)
async def test_team_spend_by_user_matrix(actor: Actor, team: str, expected_status: int, gateway_client, actors):
    team_id = {"alpha": actors.team_alpha_id, "beta": actors.team_beta_id}.get(team)
    query = _DATES if team_id is None else f"{_DATES}&team_ids={team_id}"

    resp = await gateway_client.get(
        f"/team/spend/by_user?{query}",
        headers={"Authorization": f"Bearer {actors.keys[actor].cleartext}"},
    )
    assert resp.status_code == expected_status, f"{actor.value} -> {team}: {resp.status_code} {resp.text}"
    if expected_status == 200:
        body = resp.json()
        assert (body["start_date"], body["end_date"]) == ("2024-01-01", "2024-12-31")
        assert all(row["team_id"] == team_id for row in body["results"])


INPUT_RATE: Final = 0.001
OUTPUT_RATE: Final = 0.002
PROMPT_TOKENS_OF_A_REPLY: Final = 5
COMPLETION_TOKENS_OF_A_REPLY: Final = 3
SPEND_OF_A_REQUEST: Final = PROMPT_TOKENS_OF_A_REPLY * INPUT_RATE + COMPLETION_TOKENS_OF_A_REPLY * OUTPUT_RATE
SPEND_OF_A_SEEDED_ROW: Final = 0.25
PROMPT_TOKENS_OF_A_SEEDED_ROW: Final = 10
COMPLETION_TOKENS_OF_A_SEEDED_ROW: Final = 5
DAY_BEFORE: Final = "2026-02-02"
DAY_AFTER: Final = "2026-02-04"
JWT_KEY_ID: Final = "integration-team-spend-by-user"
USER_HEADER: Final = "x-integration-internal-user"
USER_HEADER_MAPPINGS: Final[list[JsonValue]] = [{"header_name": USER_HEADER, "litellm_user_role": "internal_user"}]
SIGNED_IN_USER_HEADER: Final = "x-integration-signed-in-user"
SIGNED_IN_TEAM_HEADER: Final = "x-integration-signed-in-team"
TRUSTED_HEADER_SIGN_IN: Final[Mapping[str, JsonValue]] = {
    "enable_oauth2_proxy_auth": True,
    "trusted_proxy_ranges": ["127.0.0.1/32"],
    "oauth2_config_mappings": {"user_id": SIGNED_IN_USER_HEADER, "team_id": SIGNED_IN_TEAM_HEADER},
}
CUSTOM_AUTH_WITHOUT_A_KEY: Final = f"""
import os

from fastapi import Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


async def user_api_key_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.PROXY_ADMIN)
    return UserAPIKeyAuth(
        user_id=request.headers.get("{SIGNED_IN_USER_HEADER}"), team_id=request.headers["{SIGNED_IN_TEAM_HEADER}"]
    )
"""
REPORTED: Final = (
    "team_id",
    "user_id",
    "user_email",
    "user_alias",
    "spend",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "api_requests",
    "successful_requests",
    "failed_requests",
)
ROLLED_UP: Final = (
    "SELECT COALESCE(SUM(api_requests), 0)::int AS requests, COALESCE(SUM(spend), 0)::float AS spend "
    'FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
)
LOGGED: Final = 'SELECT COUNT(*)::int AS logged FROM "LiteLLM_SpendLogs" WHERE team_id = %s'
REQUESTS_OF_KEY: Final = (
    'SELECT team_id AS name, SUM(api_requests)::int AS requests FROM "LiteLLM_DailyTeamSpend" '
    "WHERE api_key = %s GROUP BY 1 UNION ALL "
    'SELECT user_id, SUM(api_requests)::int FROM "LiteLLM_DailyUserSpend" WHERE api_key = %s GROUP BY 1'
)
KEYS_ROLLED_UP: Final = 'SELECT DISTINCT api_key FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
DELETE_SPEND_LOGS_OF_TEAM: Final = 'DELETE FROM "LiteLLM_SpendLogs" WHERE team_id = %s'
DELETE_ROLLUP_OF_TEAM: Final = 'DELETE FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
COUNT_ONE_MORE_REQUEST_OF_TEAM: Final = (
    'UPDATE "LiteLLM_DailyTeamSpend" SET api_requests = api_requests + 1 WHERE team_id = %s'
)
DELETE_USER_ROLLUP_OF_USER: Final = 'DELETE FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s'


@dataclass(frozen=True, slots=True)
class Member:
    user: str
    email: str
    key: str

    @property
    def stored_key(self) -> str:
        return sha256(self.key.encode()).hexdigest()


def _answer(_request: Request) -> Reply:
    return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "ok", stream=False)


def _priced_model(scenario: Scenario, provider_url: str) -> str:
    return scenario.model(
        api_base=f"{provider_url}/v1",
        input_cost_per_token=INPUT_RATE,
        output_cost_per_token=OUTPUT_RATE,
        num_retries=0,
    )


def _user_in(scenario: Scenario, team: str, role: str = "user") -> tuple[str, str]:
    email: Final = f"integration-{uuid.uuid4().hex}@example.com"
    user: Final = scenario.user(user_role="internal_user", user_email=email)
    scenario.gateway.post("/team/member_add", {"team_id": team, "member": {"role": role, "user_id": user}})
    return user, email


def _member(scenario: Scenario, team: str, role: str = "user") -> Member:
    user, email = _user_in(scenario, team, role)
    return Member(user, email, scenario.key(user_id=user, team_id=team))


def _team_with_rollup_rows(scenario: Scenario, rows_of_team: int) -> tuple[str, tuple[DailyRow, ...]]:
    team: Final = scenario.team()
    scenario.cleanups.callback(write_rows, DELETE_ROLLUP_OF_TEAM, (team,))
    return team, tuple(
        replace(seeded_row(TEAM_SPEND, "team_id", team, "", DAY), model=f"seeded-model-{index}")
        for index in range(rows_of_team)
    )


def _requests_of_key(table: str, entity_column: str, entity: str | None, key: str, requests: int) -> DailyRow:
    return replace(
        seeded_row(table, entity_column, entity, key, DAY),
        spend=SPEND_OF_A_SEEDED_ROW * requests,
        prompt_tokens=PROMPT_TOKENS_OF_A_SEEDED_ROW * requests,
        completion_tokens=COMPLETION_TOKENS_OF_A_SEEDED_ROW * requests,
        successful_requests=requests,
    )


def _requests_of_teams(key: str, requests_of_team: Mapping[str, int]) -> tuple[DailyRow, ...]:
    return tuple(
        _requests_of_key(TEAM_SPEND, "team_id", team, key, requests) for team, requests in requests_of_team.items()
    )


def _requests_of_users(key: str, requests_of_user: Mapping[str | None, int]) -> tuple[DailyRow, ...]:
    return tuple(
        _requests_of_key(USER_SPEND, "user_id", user, key, requests) for user, requests in requests_of_user.items()
    )


def _around_today() -> tuple[str, str]:
    today: Final = datetime.now(UTC).date()
    return str(today - timedelta(days=1)), str(today + timedelta(days=1))


def _spend_by_user(
    gateway: Gateway, teams: tuple[str, ...], start: str, end: str, *, key: str | None = None
) -> httpx.Response:
    return gateway.request(
        "GET",
        "/team/spend/by_user",
        params={"team_ids": ",".join(teams), "start_date": start, "end_date": end},
        key=key,
    )


def _reported(response: httpx.Response) -> list[dict[str, JsonValue]]:
    assert response.status_code == 200, response.text
    results: Final = list_value(object_value(response.json())["results"])
    return [{name: object_value(row)[name] for name in REPORTED} for row in results]


def _row(
    team: str, user: str, email: str | None, *, spend: float, prompt: int, completion: int, requests: int
) -> dict[str, JsonValue]:
    return {
        "team_id": team,
        "user_id": user,
        "user_email": email,
        "user_alias": None,
        "spend": spend,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "api_requests": requests,
        "successful_requests": requests,
        "failed_requests": 0,
    }


def _served(team: str, member: Member, requests: int) -> dict[str, JsonValue]:
    return _row(
        team,
        member.user,
        member.email,
        spend=SPEND_OF_A_REQUEST * requests,
        prompt=PROMPT_TOKENS_OF_A_REPLY * requests,
        completion=COMPLETION_TOKENS_OF_A_REPLY * requests,
        requests=requests,
    )


def _seeded(team: str, user: str, email: str | None, rows: int) -> dict[str, JsonValue]:
    return _row(
        team,
        user,
        email,
        spend=SPEND_OF_A_SEEDED_ROW * rows,
        prompt=PROMPT_TOKENS_OF_A_SEEDED_ROW * rows,
        completion=COMPLETION_TOKENS_OF_A_SEEDED_ROW * rows,
        requests=rows,
    )


def _rolled_up(team: str, requests: int) -> dict[str, JsonValue]:
    return eventually(
        lambda: read_rows(ROLLED_UP, (team,)),
        lambda rows: rows[0]["requests"] == requests,
        seconds=70,
    )[0]


def _prompt() -> str:
    return f"spend per user {uuid.uuid4().hex}"


def _delete_spend_logs_once_logged(team: str, requests: int) -> None:
    eventually(lambda: read_rows(LOGGED, (team,)), lambda rows: rows[0]["logged"] == requests, seconds=70)
    write_rows(DELETE_SPEND_LOGS_OF_TEAM, (team,))
    assert read_rows(LOGGED, (team,)) == [{"logged": 0}]


def test_spend_per_user_is_read_from_the_daily_rollup_once_the_spend_logs_are_gone(gateway: Gateway) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        heavy: Final = _member(scenario, team)
        light: Final = _member(scenario, team)
        gateway.chat(model, key=heavy.key, text=_prompt())
        gateway.chat(model, key=heavy.key, text=_prompt())
        gateway.chat(model, key=light.key, text=_prompt())
        rolled_up: Final = _rolled_up(team, 3)
        _delete_spend_logs_once_logged(team, 3)
        rows: Final = _reported(_spend_by_user(gateway, (team,), *_around_today()))
    assert rows == [pytest.approx(_served(team, heavy, 2)), pytest.approx(_served(team, light, 1))]
    assert sum(float(str(row["spend"])) for row in rows) == pytest.approx(rolled_up["spend"])
    assert sum(int(str(row["api_requests"])) for row in rows) == rolled_up["requests"]


def test_spend_per_user_answers_while_the_spend_logs_table_is_locked(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    member: Final = _member(scenario, team)
    insert_daily_rows((seeded_row(TEAM_SPEND, "team_id", team, member.stored_key, DAY),))
    with locked_table(SPEND_LOGS_TABLE):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, member.user, member.email, 1))]


def test_a_key_named_only_by_a_spend_log_stays_unattributed(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    named_by_the_log: Final = scenario.user()
    purged_key: Final = digest_no_key_table_holds()
    insert_daily_rows((seeded_row(TEAM_SPEND, "team_id", team, purged_key, DAY),))
    with spend_logs_of_key(purged_key, (SpendLogRow(started_at(0), {}, team_id=team, user=named_by_the_log),)):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, "", None, 1))]


def test_spend_per_user_counts_only_the_days_inside_the_requested_range(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    member: Final = _member(scenario, team)
    insert_daily_rows(
        tuple(
            seeded_row(TEAM_SPEND, "team_id", team, member.stored_key, day)
            for day in ("2026-02-02", "2026-02-03", "2026-02-04", "2026-02-05")
        )
    )
    rows: Final = _reported(_spend_by_user(gateway, (team,), "2026-02-03", "2026-02-04"))
    assert rows == [pytest.approx(_seeded(team, member.user, member.email, 2))]


def test_spend_per_user_reports_only_the_requested_team(gateway: Gateway, scenario: Scenario) -> None:
    requested, keyless_of_requested = _team_with_rollup_rows(scenario, 1)
    _, keyless_of_another_team = _team_with_rollup_rows(scenario, 1)
    insert_daily_rows((*keyless_of_requested, *keyless_of_another_team))
    rows: Final = _reported(_spend_by_user(gateway, (requested,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(requested, "", None, 1))]


def test_cli_session_spend_is_reported_under_the_user_of_the_session(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        member: Final = _member(scenario, team)
        session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            user_info=LiteLLM_UserTable(user_id=member.user, user_role="internal_user", teams=[team], models=[]),
            team_id=team,
            team_alias="cli-team",
        )
        gateway.chat(model, key=session)
        _rolled_up(team, 1)
        assert read_rows(KEYS_ROLLED_UP, (team,)) == [{"api_key": f"cli-session-{member.user}"}]
        rows: Final = _reported(_spend_by_user(gateway, (team,), *_around_today()))
    assert rows == [pytest.approx(_served(team, member, 1))]


def test_rows_without_a_key_owner_fold_into_one_unattributed_row_per_team(gateway: Gateway, scenario: Scenario) -> None:
    first, keyless_of_first = _team_with_rollup_rows(scenario, 2)
    second, keyless_of_second = _team_with_rollup_rows(scenario, 1)
    ownerless_key: Final = sha256(scenario.key(team_id=first).encode()).hexdigest()
    insert_daily_rows(
        (
            *keyless_of_first,
            *keyless_of_second,
            seeded_row(TEAM_SPEND, "team_id", first, ownerless_key, DAY),
            seeded_row(TEAM_SPEND, "team_id", first, key_no_key_table_holds(), DAY),
            seeded_row(TEAM_SPEND, "team_id", first, PTU_SENTINEL_API_KEY, DAY),
        )
    )
    rows: Final = _reported(_spend_by_user(gateway, (first, second), DAY, DAY))
    assert rows == [pytest.approx(_seeded(first, "", None, 4)), pytest.approx(_seeded(second, "", None, 1))]


def test_spend_of_a_deleted_key_stays_under_its_owner(gateway: Gateway) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        user, email = _user_in(scenario, team)
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user, "team_id": team})["key"])
        try:
            gateway.chat(model, key=key)
            _rolled_up(team, 1)
        finally:
            scenario.delete_key(key)
        rows: Final = _reported(_spend_by_user(gateway, (team,), *_around_today()))
    assert rows == [pytest.approx(_served(team, Member(user, email, key), 1))]


def test_plain_member_reads_only_their_own_row_and_a_team_admin_reads_every_row(
    gateway: Gateway, scenario: Scenario
) -> None:
    team, keyless = _team_with_rollup_rows(scenario, 1)
    admin: Final = _member(scenario, team, role="admin")
    member: Final = _member(scenario, team)
    teammate: Final = _member(scenario, team)
    insert_daily_rows(
        (
            *keyless,
            seeded_row(TEAM_SPEND, "team_id", team, member.stored_key, DAY),
            seeded_row(TEAM_SPEND, "team_id", team, teammate.stored_key, DAY),
        )
    )
    own: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY, key=member.key))
    every: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY, key=admin.key))
    assert own == [pytest.approx(_seeded(team, member.user, member.email, 1))]
    assert sorted(every, key=lambda row: str(row["user_id"])) == [
        pytest.approx(expected)
        for expected in sorted(
            (
                _seeded(team, "", None, 1),
                _seeded(team, member.user, member.email, 1),
                _seeded(team, teammate.user, teammate.email, 1),
            ),
            key=lambda row: str(row["user_id"]),
        )
    ]


def _jwt_of(private_key: rsa.RSAPrivateKey, subject: str, team: str) -> str:
    return jwt.encode(
        {"sub": subject, "team_id": team, "iat": int(time.time()), "exp": int(time.time()) + 300},
        private_key,
        algorithm="RS256",
        headers={"kid": JWT_KEY_ID},
    )


@pytest.mark.shares_worker_state
def test_jwt_spend_is_reported_under_each_jwt_user(gateway: Gateway, tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwks_body: Final = json.dumps({"keys": [{**public_jwk, "kid": JWT_KEY_ID}]}).encode()
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **shipped,
        "general_settings": {
            **shipped["general_settings"],
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_id_jwt_field": "sub", "user_id_upsert": True, "team_id_jwt_field": "team_id"},
        },
    }
    path: Final = tmp_path / "jwt_team_spend_by_user.yaml"
    path.write_text(yaml.safe_dump(config))
    twice: Final = f"integration-jwt-{uuid.uuid4().hex}"
    once_with_two_dots: Final = f"integration.jwt-{uuid.uuid4().hex}@example.com"
    with wire_server(lambda _request: Reply(body=jwks_body)) as jwks, gateway.scenario() as scenario:
        team: Final = scenario.team()
        other_team: Final = scenario.team()
        with owned_proxy(gateway, tmp_path, {"JWT_PUBLIC_KEY_URL": jwks.url}, config=path) as candidate:
            model: Final = scenario.model()
            scenario.cleanups.callback(scenario.delete_user, twice)
            scenario.cleanups.callback(scenario.delete_user, once_with_two_dots)
            for subject, team_of_request in (
                (twice, team),
                (twice, team),
                (once_with_two_dots, team),
                (twice, other_team),
            ):
                candidate.chat(model, key=_jwt_of(private_key, subject, team_of_request), text=_prompt())
            for team_id, requests in ((team, 3), (other_team, 1)):
                _rolled_up(team_id, requests)
                _delete_spend_logs_once_logged(team_id, requests)
            rows: Final = _reported(_spend_by_user(candidate, (team, other_team), *_around_today()))
    assert {(row["team_id"], row["user_id"]): row["api_requests"] for row in rows} == {
        (team, twice): 2,
        (team, once_with_two_dots): 1,
        (other_team, twice): 1,
    }


@pytest.mark.shares_worker_state
@pytest.mark.parametrize(
    "user_header,sign_in",
    [
        pytest.param(SIGNED_IN_USER_HEADER, {"custom_auth": "keyless_custom_auth.user_api_key_auth"}, id="custom_auth"),
        pytest.param(
            USER_HEADER,
            {"custom_auth": "keyless_custom_auth.user_api_key_auth", "user_header_mappings": USER_HEADER_MAPPINGS},
            id="custom_auth_of_a_team_with_a_mapped_user",
        ),
        pytest.param(SIGNED_IN_USER_HEADER, TRUSTED_HEADER_SIGN_IN, id="trusted_header"),
        pytest.param(
            USER_HEADER,
            {**TRUSTED_HEADER_SIGN_IN, "user_header_mappings": USER_HEADER_MAPPINGS},
            id="trusted_header_of_a_team_with_a_mapped_user",
        ),
    ],
)
def test_spend_of_users_who_sign_in_without_a_key_is_reported_under_each_user(
    gateway: Gateway, tmp_path: Path, user_header: str, sign_in: Mapping[str, JsonValue]
) -> None:
    (tmp_path / "keyless_custom_auth.py").write_text(CUSTOM_AUTH_WITHOUT_A_KEY)
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = tmp_path / "keyless_team_spend_by_user.yaml"
    path.write_text(yaml.safe_dump({**shipped, "general_settings": {**shipped["general_settings"], **sign_in}}))
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        twice: Final = _member(scenario, team)
        once: Final = _member(scenario, team)
        logged_before_session_keys: Final = (
            *_requests_of_teams("", {team: 1}),
            *_requests_of_users("", {once.user: 1}),
        )
        today: Final = datetime.now(UTC).strftime("%Y-%m-%d")
        with (
            daily_rows(tuple(replace(row, date=today) for row in logged_before_session_keys)),
            owned_proxy(gateway, tmp_path, {}, config=path) as candidate,
        ):
            for user in (twice.user, twice.user, once.user):
                sent: httpx.Response = candidate.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": _prompt()}]},
                    key="signed-in-without-a-key",
                    headers={user_header: user, SIGNED_IN_TEAM_HEADER: team},
                )
                assert sent.status_code == 200, sent.text
            _rolled_up(team, 4)
            _delete_spend_logs_once_logged(team, 3)
            every: Final = _reported(_spend_by_user(gateway, (team,), *_around_today()))
            own: Final = _reported(_spend_by_user(gateway, (team,), *_around_today(), key=once.key))
    assert every == [
        pytest.approx(_seeded(team, "", None, 1)),
        pytest.approx(_served(team, twice, 2)),
        pytest.approx(_served(team, once, 1)),
    ]
    assert own == [pytest.approx(_served(team, once, 1))]


def _config_with_mapped_users(directory: Path) -> Path:
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "shared_key_team_spend_by_user.yaml"
    settings: Final = {**shipped["general_settings"], "user_header_mappings": USER_HEADER_MAPPINGS}
    path.write_text(yaml.safe_dump({**shipped, "general_settings": settings}))
    return path


def _chat_as(proxy: Gateway, model: str, key: str, user: str) -> None:
    sent: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": _prompt()}]},
        key=key,
        headers={USER_HEADER: user},
    )
    assert sent.status_code == 200, sent.text


@pytest.mark.shares_worker_state
def test_a_key_shared_by_header_mapped_users_is_split_between_them(gateway: Gateway, tmp_path: Path) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        owner: Final = _member(scenario, team)
        twice: Final = _member(scenario, team)
        once: Final = _member(scenario, team)
        with owned_proxy(gateway, tmp_path, {}, config=_config_with_mapped_users(tmp_path)) as candidate:
            for user in (twice.user, twice.user, once.user):
                _chat_as(candidate, model, owner.key, user)
            _rolled_up(team, 3)
            _delete_spend_logs_once_logged(team, 3)
            every: Final = _reported(_spend_by_user(candidate, (team,), *_around_today()))
            own: Final = _reported(_spend_by_user(candidate, (team,), *_around_today(), key=twice.key))
            of_owner: Final = _reported(_spend_by_user(candidate, (team,), *_around_today(), key=owner.key))
    assert every == [pytest.approx(_served(team, twice, 2)), pytest.approx(_served(team, once, 1))]
    assert own == [pytest.approx(_served(team, twice, 2))]
    assert of_owner == []


@pytest.mark.shares_worker_state
def test_a_request_a_shared_key_served_before_it_joined_the_team_is_taken_off_its_users(
    gateway: Gateway, tmp_path: Path
) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        owner_id, owner_email = _user_in(scenario, team)
        owner: Final = Member(owner_id, owner_email, scenario.key(user_id=owner_id))
        user: Final = _member(scenario, team)
        user_before: Final = _member(scenario, team)
        with owned_proxy(gateway, tmp_path, {}, config=_config_with_mapped_users(tmp_path)) as candidate:
            _chat_as(candidate, model, owner.key, user_before.user)
            candidate.post("/key/update", {"key": owner.key, "team_id": team})
            for _ in range(3):
                _chat_as(candidate, model, owner.key, user.user)
            eventually(
                lambda: read_rows(REQUESTS_OF_KEY, (owner.stored_key, owner.stored_key)),
                lambda rows: (
                    {row["name"]: row["requests"] for row in rows}
                    == {"": 1, team: 3, user_before.user: 1, user.user: 3}
                ),
                seconds=70,
            )
            every: Final = _reported(_spend_by_user(candidate, (team,), *_around_today()))
            own: Final = _reported(_spend_by_user(candidate, (team,), *_around_today(), key=user.key))
            of_owner: Final = _reported(_spend_by_user(candidate, (team,), *_around_today(), key=owner.key))
    assert every == [pytest.approx(_served(team, user, 2)), pytest.approx(_served(team, owner, 1))]
    assert own == [pytest.approx(_served(team, user, 2))]
    assert of_owner == [pytest.approx(_served(team, owner, 1))]


def test_spend_a_shared_key_does_not_explain_stays_with_its_owner(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 7}),
        *_requests_of_users(owner.stored_key, {user.user: 2, None: 1}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [
        pytest.approx(_seeded(team, owner.user, owner.email, 5)),
        pytest.approx(_seeded(team, user.user, user.email, 2)),
    ]


def test_spend_on_a_shared_key_outside_the_team_is_never_shown_as_the_teams(
    gateway: Gateway, scenario: Scenario
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    inside: Final = _member(scenario, team)
    outside: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 5}),
        *_requests_of_users(owner.stored_key, {inside.user: 5, outside.user: 2}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
        of_outside: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY, key=outside.key))
    assert rows == [
        pytest.approx(_seeded(team, inside.user, inside.email, 3)),
        pytest.approx(_seeded(team, owner.user, owner.email, 2)),
    ]
    assert of_outside == []


@pytest.mark.parametrize(
    "requests_of_user,requests_of_another_user",
    [(3, 1), (3, 0), (4, 1)],
    ids=["both_rollups_agree", "user_rollup_lags", "user_rollup_holds_more"],
)
def test_spend_of_a_shared_key_with_no_team_is_taken_off_each_user(
    gateway: Gateway, scenario: Scenario, requests_of_user: int, requests_of_another_user: int
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    another: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 3, "": 1}),
        *_requests_of_users(owner.stored_key, {user.user: requests_of_user, another.user: requests_of_another_user}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
        of_user, of_owner, of_another = (
            _reported(_spend_by_user(gateway, (team,), DAY, DAY, key=member.key)) for member in (user, owner, another)
        )
    assert rows == [
        pytest.approx(_seeded(team, user.user, user.email, 2)),
        pytest.approx(_seeded(team, owner.user, owner.email, 1)),
    ]
    assert of_user == [pytest.approx(_seeded(team, user.user, user.email, 2))]
    assert of_owner == [pytest.approx(_seeded(team, owner.user, owner.email, 1))]
    assert of_another == []


def test_a_key_used_in_a_team_the_caller_cannot_see_stays_with_its_owner(gateway: Gateway, scenario: Scenario) -> None:
    visible, _ = _team_with_rollup_rows(scenario, 0)
    hidden, _ = _team_with_rollup_rows(scenario, 0)
    admin: Final = _member(scenario, visible, role="admin")
    owner: Final = _member(scenario, visible)
    user: Final = _member(scenario, visible)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {visible: 3, hidden: 1}),
        *_requests_of_users(owner.stored_key, {user.user: 4}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (visible,), DAY, DAY, key=admin.key))
        of_both: Final = _reported(_spend_by_user(gateway, (visible, hidden), DAY, DAY))
    assert rows == [pytest.approx(_seeded(visible, owner.user, owner.email, 3))]
    assert of_both == [
        pytest.approx(_seeded(visible, owner.user, owner.email, 3)),
        pytest.approx(_seeded(hidden, owner.user, owner.email, 1)),
    ]


def test_a_session_key_used_in_two_teams_stays_with_its_user_who_has_no_user_row(
    gateway: Gateway, scenario: Scenario
) -> None:
    first, _ = _team_with_rollup_rows(scenario, 0)
    second, _ = _team_with_rollup_rows(scenario, 0)
    user: Final = f"integration-without-a-row-{uuid.uuid4().hex}"
    session_key: Final = f"jwt-session-{user}"
    rows_of_key: Final = (
        *_requests_of_teams(session_key, {first: 2, second: 1}),
        *_requests_of_users(session_key, {user: 3}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (first, second), DAY, DAY))
    assert rows == [pytest.approx(_seeded(first, user, None, 2)), pytest.approx(_seeded(second, user, None, 1))]


def test_a_key_moved_between_teams_is_split_in_a_range_with_only_one_of_them(
    gateway: Gateway, scenario: Scenario
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    other_team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    in_other_team: Final = (
        *_requests_of_teams(owner.stored_key, {other_team: 1}),
        *_requests_of_users(owner.stored_key, {owner.user: 1}),
    )
    rows_of_key: Final = (
        *(replace(row, date=DAY_BEFORE) for row in in_other_team),
        *_requests_of_teams(owner.stored_key, {team: 2}),
        *_requests_of_users(owner.stored_key, {user.user: 2}),
        *(replace(row, date=DAY_AFTER) for row in in_other_team),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, user.user, user.email, 2))]


@pytest.mark.parametrize("key,unattributed", [("", 1), (PTU_SENTINEL_API_KEY, 0)], ids=["no_key", "ptu_flat_cost"])
def test_a_row_of_no_key_is_never_shown_as_the_user_its_daily_user_spend_names(
    gateway: Gateway, scenario: Scenario, key: str, unattributed: int
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    user: Final = scenario.user()
    scenario.cleanups.callback(write_rows, DELETE_USER_ROLLUP_OF_USER, (user,))
    insert_daily_rows((*_requests_of_teams(key, {team: 1}), *_requests_of_users(key, {user: 1})))
    rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, "", None, 1))] * unattributed


def test_spend_of_a_user_adds_up_over_a_shared_key_and_their_own_key_in_each_team(
    gateway: Gateway, scenario: Scenario
) -> None:
    first, _ = _team_with_rollup_rows(scenario, 0)
    second, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, first)
    user: Final = _member(scenario, first)
    shared_in_second: Final = digest_no_key_table_holds()
    rows_of_keys: Final = (
        *_requests_of_teams(owner.stored_key, {first: 5}),
        *_requests_of_users(owner.stored_key, {user.user: 3, owner.user: 2}),
        *_requests_of_teams(user.stored_key, {first: 4}),
        *_requests_of_teams(shared_in_second, {second: 6}),
        *_requests_of_users(shared_in_second, {user.user: 6}),
    )
    with daily_rows(rows_of_keys):
        rows: Final = _reported(_spend_by_user(gateway, (first, second), DAY, DAY))
        own: Final = _reported(_spend_by_user(gateway, (first,), DAY, DAY, key=user.key))
    assert rows == [
        pytest.approx(_seeded(first, user.user, user.email, 7)),
        pytest.approx(_seeded(second, user.user, user.email, 6)),
        pytest.approx(_seeded(first, owner.user, owner.email, 2)),
    ]
    assert own == [pytest.approx(_seeded(first, user.user, user.email, 7))]


def test_requests_of_no_user_go_to_the_owner_when_both_rollups_agree(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 5}),
        *_requests_of_users(owner.stored_key, {user.user: 3, None: 2}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [
        pytest.approx(_seeded(team, user.user, user.email, 3)),
        pytest.approx(_seeded(team, owner.user, owner.email, 2)),
    ]


@pytest.mark.parametrize("without_a_team", [0, 1], ids=["another_team", "another_team_and_no_team"])
def test_a_key_also_used_elsewhere_stays_with_its_owner_when_its_users_add_up_to_the_team(
    gateway: Gateway, scenario: Scenario, without_a_team: int
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    another_team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 3, another_team: 1, "": without_a_team}),
        *_requests_of_users(owner.stored_key, {user.user: 3}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, owner.user, owner.email, 3))]


@pytest.mark.parametrize(
    "counter,missing",
    [
        ("spend", 0.125),
        ("prompt_tokens", 1),
        ("completion_tokens", 1),
        ("successful_requests", 1),
        ("failed_requests", 1),
    ],
)
def test_whatever_the_user_rollup_misses_of_a_shared_key_goes_to_its_owner(
    gateway: Gateway, scenario: Scenario, counter: str, missing: float
) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    of_team, of_user = (
        replace(row, failed_requests=1)
        for row in (
            *_requests_of_teams(owner.stored_key, {team: 3}),
            *_requests_of_users(owner.stored_key, {user.user: 3}),
        )
    )
    with daily_rows((of_team, replace(of_user, **{counter: getattr(of_user, counter) - missing}))):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    of_each: Final = {row["user_id"]: row[counter] for row in rows}
    assert of_each == pytest.approx({user.user: getattr(of_team, counter) - missing, owner.user: missing})


def test_a_request_that_neither_succeeded_nor_failed_goes_to_the_owner(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 2}),
        *_requests_of_users(owner.stored_key, {user.user: 2}),
    )
    with daily_rows(rows_of_key):
        write_rows(COUNT_ONE_MORE_REQUEST_OF_TEAM, (team,))
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert {row["user_id"]: (row["api_requests"], row["successful_requests"]) for row in rows} == {
        user.user: (2, 2),
        owner.user: (1, 0),
    }


def test_a_user_who_used_nothing_of_a_shared_key_is_left_out(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    idle: Final = _member(scenario, team)
    rows_of_key: Final = (
        *_requests_of_teams(owner.stored_key, {team: 2}),
        *_requests_of_users(owner.stored_key, {user.user: 2, idle.user: 0}),
    )
    with daily_rows(rows_of_key):
        rows: Final = _reported(_spend_by_user(gateway, (team,), DAY, DAY))
    assert rows == [pytest.approx(_seeded(team, user.user, user.email, 2))]
