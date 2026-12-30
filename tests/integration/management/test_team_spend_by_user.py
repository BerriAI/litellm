import json
import os
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import jwt
import psycopg
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import JsonValue
from redis import Redis

from litellm.constants import PTU_SENTINEL_API_KEY, REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY
from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key
from litellm.proxy.management_endpoints.team_endpoints import OLD_DAYS_READ_TIMEOUT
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
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.redis_process import owned_redis
from tests.integration._support.timing import assert_enforced_within, timed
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
KEYS_ROLLED_UP: Final = 'SELECT DISTINCT api_key FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
DELETE_SPEND_LOGS_OF_TEAM: Final = 'DELETE FROM "LiteLLM_SpendLogs" WHERE team_id = %s'
DELETE_ROLLUP_OF_TEAM: Final = 'DELETE FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
STORE_USER_OF_ROWS: Final = (
    'UPDATE "LiteLLM_DailyTeamSpend" SET sole_user_id = %s'
    " WHERE team_id = %s AND api_key = %s AND date = %s AND model = %s"
)
STORE_NO_USER_LIKE_AN_OLDER_RELEASE: Final = (
    'UPDATE "LiteLLM_DailyTeamSpend" SET sole_user_id = NULL WHERE team_id = %s'
)
ROWS_OF_TEAM: Final = 'SELECT COUNT(*)::int AS rows FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s'
STORED_USERS: Final = (
    'SELECT model, sole_user_id, SUM(api_requests)::int AS requests FROM "LiteLLM_DailyTeamSpend"'
    " WHERE team_id = %s GROUP BY model, sole_user_id ORDER BY model"
)
DELIVERIES: Final = 'SELECT COUNT(*)::int AS deliveries FROM "LiteLLM_SpendLogDelivery"'
LOG_REQUESTS: Final = (
    'INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, api_key, "startTime", "endTime", team_id, "user", spend,'
    " prompt_tokens, completion_tokens, total_tokens, status)"
    " SELECT 'integration-' || gen_random_uuid(), 'acompletion', %s, %s::timestamp, %s::timestamp, %s, %s, %s, %s, %s, %s, %s"
    " FROM generate_series(1, %s)"
)
OLD_DAY: Final = DAY
UPGRADE_DAY: Final = "2026-02-04"
NEW_DAY: Final = "2026-02-05"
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


def _priced_model(scenario: Scenario, provider_url: str, model: str = "openai/gpt-4o-mini") -> str:
    return scenario.model(
        model=model,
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


def _insert_rows_storing_a_user(rows: Sequence[DailyRow], user: str = "") -> None:
    insert_daily_rows(rows)
    for row in rows:
        write_rows(STORE_USER_OF_ROWS, (user, row.entity, row.api_key, row.date, row.model))


def _daily_total(team: str, key: str, day: str, requests: int, model: str = "gpt-4o-mini") -> DailyRow:
    return replace(_requests_of_key(TEAM_SPEND, "team_id", team, key, requests), date=day, model=model)


def _store_savings_like_the_proxy(team: str, key: str, day: str) -> None:
    savings: Final = {"team_id": team, "date": day, "api_key": key, "model": "router", "autorouter_savings_spend": 0.5}
    table: Final = DAILY_SPEND_TABLES["team"]
    statement, params = build_bulk_upsert(table, merge_by_conflict_key(table, (savings,)))
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        psycopg.RawCursor(connection).execute(statement.encode(), params)


def _log_requests(
    team: str, key: str, day: str, requests_of_user: Mapping[str | None, int], status: str = "success"
) -> None:
    for user, requests in requests_of_user.items():
        write_rows(
            LOG_REQUESTS,
            (
                key,
                f"{day} 23:59:59",
                f"{day} 23:59:59",
                team,
                user,
                SPEND_OF_A_SEEDED_ROW,
                PROMPT_TOKENS_OF_A_SEEDED_ROW,
                COMPLETION_TOKENS_OF_A_SEEDED_ROW,
                PROMPT_TOKENS_OF_A_SEEDED_ROW + COMPLETION_TOKENS_OF_A_SEEDED_ROW,
                status,
                requests,
            ),
        )


def _team_with_old_usage(scenario: Scenario) -> str:
    team, _ = _team_with_rollup_rows(scenario, 0)
    scenario.cleanups.callback(write_rows, DELETE_SPEND_LOGS_OF_TEAM, (team,))
    return team


def _requests_per_user(rows: Sequence[Mapping[str, JsonValue]]) -> dict[tuple[JsonValue, JsonValue], JsonValue]:
    return {(row["team_id"], row["user_id"]): row["api_requests"] for row in rows}


def _older_usage_by_key_owner(response: httpx.Response) -> JsonValue:
    return object_value(response.json())["older_usage_by_key_owner"]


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
    row: Final = seeded_row(TEAM_SPEND, "team_id", team, member.stored_key, DAY)
    _insert_rows_storing_a_user((row,))
    insert_daily_rows((_daily_total(team, member.stored_key, DAY, 0, "row-without-usage"),))
    with locked_table(SPEND_LOGS_TABLE):
        answer: Final = _spend_by_user(gateway, (team,), DAY, DAY)
    assert _reported(answer) == [pytest.approx(_seeded(team, member.user, member.email, 1))]
    assert _older_usage_by_key_owner(answer) is False


def test_a_key_named_only_by_a_spend_log_stays_unattributed(gateway: Gateway, scenario: Scenario) -> None:
    team, _ = _team_with_rollup_rows(scenario, 0)
    named_by_the_log: Final = scenario.user()
    purged_key: Final = digest_no_key_table_holds()
    _insert_rows_storing_a_user((seeded_row(TEAM_SPEND, "team_id", team, purged_key, DAY),))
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


def _config_with_mapped_users(directory: Path, extra: Mapping[str, JsonValue] = MappingProxyType({})) -> Path:
    shipped: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "shared_key_team_spend_by_user.yaml"
    settings: Final = {**shipped["general_settings"], "user_header_mappings": USER_HEADER_MAPPINGS, **extra}
    path.write_text(yaml.safe_dump({**shipped, "general_settings": settings}))
    return path


@contextmanager
def _private_proxy(
    gateway: Gateway, directory: Path, environment: pytest.MonkeyPatch, settings: Mapping[str, JsonValue]
) -> Iterator[tuple[Gateway, Redis]]:
    with (
        owned_redis(directory) as cache,
        Redis(host=cache.host, port=cache.port) as redis,
        owned_proxy(
            gateway,
            directory,
            {"REDIS_HOST": cache.host, "REDIS_PORT": str(cache.port), "PROXY_BATCH_WRITE_AT": "2"},
            config=_config_with_mapped_users(directory, settings),
            state=OwnedState.PRIVATE,
        ) as owned,
        environment.context() as patched,
    ):
        assert owned.database_url is not None
        patched.setenv("DATABASE_URL", owned.database_url)
        yield owned, redis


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
def test_spend_of_a_key_is_reported_under_the_user_who_made_the_requests_until_another_one_shares_its_row(
    gateway: Gateway, tmp_path: Path
) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        shared_model: Final = _priced_model(scenario, wire.url)
        own_model: Final = _priced_model(scenario, wire.url, "openai/gpt-4o")
        team: Final = scenario.team(models=[shared_model, own_model])
        owner: Final = _member(scenario, team)
        first: Final = _member(scenario, team)
        second: Final = _member(scenario, team)
        with owned_proxy(gateway, tmp_path, {}, config=_config_with_mapped_users(tmp_path)) as candidate:
            for model, user in (
                (shared_model, first.user),
                (shared_model, second.user),
                (shared_model, second.user),
                (own_model, first.user),
                (own_model, first.user),
            ):
                _chat_as(candidate, model, owner.key, user)
            _rolled_up(team, 5)
            _delete_spend_logs_once_logged(team, 5)
            every: Final = _reported(_spend_by_user(candidate, (team,), *_around_today()))
            of_first, of_second, of_owner = (
                _reported(_spend_by_user(candidate, (team,), *_around_today(), key=member.key))
                for member in (first, second, owner)
            )
    assert every == [pytest.approx(_served(team, owner, 3)), pytest.approx(_served(team, first, 2))]
    assert of_first == [pytest.approx(_served(team, first, 2))]
    assert of_second == []
    assert of_owner == [pytest.approx(_served(team, owner, 3))]


@pytest.mark.shares_worker_state
def test_a_key_moved_between_teams_names_the_user_of_each_team(gateway: Gateway, tmp_path: Path) -> None:
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        before: Final = scenario.team(models=[model])
        after: Final = scenario.team(models=[model])
        owner: Final = _member(scenario, before)
        user_before: Final = _member(scenario, before)
        user_after: Final = _member(scenario, after)
        gateway.post("/team/member_add", {"team_id": after, "member": {"role": "user", "user_id": owner.user}})
        with owned_proxy(gateway, tmp_path, {}, config=_config_with_mapped_users(tmp_path)) as candidate:
            _chat_as(candidate, model, owner.key, user_before.user)
            _rolled_up(before, 1)
            candidate.post("/key/update", {"key": owner.key, "team_id": after})
            for _ in range(2):
                _chat_as(candidate, model, owner.key, user_after.user)
            _rolled_up(after, 2)
            rows: Final = _reported(_spend_by_user(candidate, (before, after), *_around_today()))
    assert rows == [pytest.approx(_served(after, user_after, 2)), pytest.approx(_served(before, user_before, 1))]


def test_a_session_key_logged_before_the_user_was_stored_stays_with_its_user_who_has_no_user_row(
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


def test_days_before_the_upgrade_are_split_per_request_from_their_spend_logs(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    other_team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    alice: Final = _member(scenario, team)
    signed_in: Final = f"integration-jwt-{uuid.uuid4().hex}"
    keyless: Final = replace(_daily_total(team, "", OLD_DAY, 9), successful_requests=7, failed_requests=2)
    insert_daily_rows(
        (_daily_total(team, owner.stored_key, OLD_DAY, 3), keyless, _daily_total(other_team, "", OLD_DAY, 5))
    )
    _log_requests(team, owner.stored_key, OLD_DAY, {alice.user: 2, owner.user: 1})
    _log_requests(team, "", OLD_DAY, {alice.user: 2, signed_in: 4, "": 1})
    _log_requests(team, "", OLD_DAY, {signed_in: 2}, status="failure")
    _log_requests(other_team, "", OLD_DAY, {alice.user: 5})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert rows[:2] == [
        pytest.approx({**_seeded(team, signed_in, None, 6), "successful_requests": 4, "failed_requests": 2}),
        pytest.approx(_seeded(team, alice.user, alice.email, 4)),
    ]
    assert _requests_per_user(rows[2:]) == {(team, ""): 1, (team, owner.user): 1}


def test_a_plain_member_reads_their_own_usage_from_before_the_upgrade(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    member: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 3), _daily_total(team, "", OLD_DAY, 6)))
    _log_requests(team, owner.stored_key, OLD_DAY, {member.user: 2, owner.user: 1})
    _log_requests(team, "", OLD_DAY, {member.user: 1, owner.user: 4, "": 1})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY, key=member.key))
    assert rows == [pytest.approx(_seeded(team, member.user, member.email, 3))]


@pytest.mark.parametrize(
    "logged,named,left_to_the_owner",
    [
        pytest.param({}, 0, 6, id="every_log_deleted"),
        pytest.param({OLD_DAY: 1, UPGRADE_DAY: 1}, 2, 4, id="some_logs_deleted_on_each_day"),
        pytest.param({OLD_DAY: 5, UPGRADE_DAY: 1}, 6, 2, id="a_day_with_extra_logs_covers_no_other_day"),
    ],
)
def test_old_usage_without_a_spend_log_stays_under_the_key_owner(
    gateway: Gateway, scenario: Scenario, logged: Mapping[str, int], named: int, left_to_the_owner: int
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    insert_daily_rows(tuple(_daily_total(team, owner.stored_key, day, 3) for day in (OLD_DAY, UPGRADE_DAY)))
    for day, requests in logged.items():
        _log_requests(team, owner.stored_key, day, {user.user: requests})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, UPGRADE_DAY))
    expected: Final = (
        _seeded(team, user.user, user.email, named),
        _seeded(team, owner.user, owner.email, left_to_the_owner),
    )
    assert rows == [
        pytest.approx(row) for row in sorted(expected, key=lambda row: -float(str(row["spend"]))) if row["api_requests"]
    ]


@pytest.mark.parametrize(
    "logged,expected",
    [
        pytest.param({"first": 2, "second": 3}, {"first": 2, "second": 3}, id="logs_kept"),
        pytest.param({"second": 1}, {"first": 3, "owner": 2}, id="logs_partly_deleted"),
        pytest.param({}, {"first": 3, "owner": 2}, id="logs_deleted"),
    ],
)
def test_a_key_both_releases_wrote_on_the_upgrade_day_is_split_from_its_spend_logs(
    gateway: Gateway, scenario: Scenario, logged: Mapping[str, int], expected: Mapping[str, int]
) -> None:
    team: Final = _team_with_old_usage(scenario)
    members: Final = {name: _member(scenario, team) for name in ("owner", "first", "second")}
    key: Final = members["owner"].stored_key
    insert_daily_rows((_daily_total(team, "", OLD_DAY, 1), _daily_total(team, key, UPGRADE_DAY, 2, "old-release")))
    _insert_rows_storing_a_user((_daily_total(team, key, UPGRADE_DAY, 3, "stored-user"),), members["first"].user)
    _log_requests(team, key, UPGRADE_DAY, {members[name].user: requests for name, requests in logged.items()})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, UPGRADE_DAY))
    assert _requests_per_user(rows) == {
        (team, ""): 1,
        **{(team, members[name].user): requests for name, requests in expected.items()},
    }


@pytest.mark.parametrize(
    "named_by_a_row,logged,shown",
    [
        pytest.param(
            ("alice", "bob"),
            {"alice": (10, 0), "bob": (1, 3)},
            {"alice": (10, 0, 10, 0.5), "bob": (2, 2, 0, 0.5), "owner": (12, 8, 4, 9.0)},
            id="rows_that_name_users_stay_as_they_are",
        ),
        pytest.param(
            ("alice", "bob"),
            {"alice": (3, 8), "carol": (12, 0)},
            {"alice": (10, 0, 10, 0.5), "bob": (2, 2, 0, 0.5), "owner": (12, 8, 4, 9.0)},
            id="the_logs_name_nobody_next_to_them",
        ),
        pytest.param(
            (),
            {"alice": (9, 0), "carol": (1, 0)},
            {"alice": (9, 9, 0, 2.25), "carol": (1, 1, 0, 0.25), "owner": (2, 0, 2, 6.5)},
            id="logged_successes_exceed_the_daily_count",
        ),
        pytest.param(
            (),
            {"alice": (2, 0), "carol": (0, 8)},
            {"alice": (2, 2, 0, 0.5), "carol": (8, 0, 8, 2.0), "owner": (2, 2, 0, 6.5)},
            id="logged_failures_exceed_the_daily_count",
        ),
    ],
)
def test_partly_deleted_logs_show_only_results_that_fit_together(
    gateway: Gateway,
    scenario: Scenario,
    named_by_a_row: tuple[str, ...],
    logged: Mapping[str, tuple[int, int]],
    shown: Mapping[str, tuple[int, int, int, float]],
) -> None:
    team: Final = _team_with_old_usage(scenario)
    members: Final = {name: _member(scenario, team) for name in ("owner", "alice", "bob", "carol")}
    key: Final = members["owner"].stored_key
    insert_daily_rows(
        (
            _daily_total(team, key, OLD_DAY, 8, "first-model"),
            replace(
                _daily_total(team, key, OLD_DAY, 4, "second-model"),
                successful_requests=0,
                failed_requests=4,
                spend=7.0,
            ),
        )
    )
    results_of_row: Final = {"alice": (0, 10), "bob": (2, 0)}
    for name in named_by_a_row:
        succeeded, failed = results_of_row[name]
        row: DailyRow = _daily_total(team, key, OLD_DAY, succeeded + failed, name)
        results: DailyRow = replace(row, successful_requests=succeeded, failed_requests=failed, spend=0.5)
        _insert_rows_storing_a_user((results,), members[name].user)
    for name, (succeeded, failed) in logged.items():
        _log_requests(team, key, OLD_DAY, {members[name].user: succeeded})
        _log_requests(team, key, OLD_DAY, {members[name].user: failed}, status="failure")
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert {
        row["user_id"]: tuple(row[name] for name in ("api_requests", "successful_requests", "failed_requests", "spend"))
        for row in rows
    } == {members[name].user: pytest.approx(counters) for name, counters in shown.items()}


def test_spend_without_a_request_stays_with_the_owner_when_the_logs_name_every_request(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    key: Final = owner.stored_key
    _insert_rows_storing_a_user((_daily_total(team, key, UPGRADE_DAY, 1, "chat"),), user.user)
    insert_daily_rows((replace(_daily_total(team, key, UPGRADE_DAY, 0, "storage"), spend=0.5),))
    _log_requests(team, key, UPGRADE_DAY, {user.user: 1})
    rows: Final = _reported(_spend_by_user(gateway, (team,), UPGRADE_DAY, UPGRADE_DAY))
    assert rows == [
        pytest.approx(_row(team, owner.user, owner.email, spend=0.5, prompt=0, completion=0, requests=0)),
        pytest.approx(_seeded(team, user.user, user.email, 1)),
    ]


@pytest.mark.parametrize(
    "spend,prompt,completion",
    [(0.5, 0, 0), (1e-8, 0, 0), (0.0, 1, 0), (0.0, 0, 1)],
)
def test_a_missing_charge_without_a_request_stays_with_the_named_user(
    gateway: Gateway, scenario: Scenario, spend: float, prompt: int, completion: int
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    key: Final = owner.stored_key
    insert_daily_rows((_daily_total(team, key, UPGRADE_DAY, 1, "chat"),))
    charge: Final = _daily_total(team, key, UPGRADE_DAY, 0, "storage")
    _insert_rows_storing_a_user(
        (replace(charge, spend=spend, prompt_tokens=prompt, completion_tokens=completion),), user.user
    )
    _log_requests(team, key, UPGRADE_DAY, {"old-user": 1})
    rows: Final = _reported(_spend_by_user(gateway, (team,), UPGRADE_DAY, UPGRADE_DAY))
    assert {row["user_id"]: row for row in rows} == {
        owner.user: pytest.approx(_seeded(team, owner.user, owner.email, 1)),
        user.user: pytest.approx(
            _row(team, user.user, user.email, spend=spend, prompt=prompt, completion=completion, requests=0)
        ),
    }


@pytest.mark.parametrize(
    "metadata,complete",
    [
        pytest.param({"billed_retry_attempt": True}, False, id="missing_free_request"),
        pytest.param({"internal_call_origin": "classifier"}, False, id="missing_request_next_to_internal_call"),
        pytest.param({"billed_retry_attempt": True}, True, id="all_logged_attempts_stay_visible"),
    ],
)
def test_a_log_for_an_extra_attempt_cannot_replace_a_missing_request(
    gateway: Gateway, scenario: Scenario, metadata: Mapping[str, bool | str], complete: bool
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    key: Final = owner.stored_key
    attempts: Final = _daily_total(team, key, UPGRADE_DAY, 2, "old")
    insert_daily_rows((replace(attempts, successful_requests=1),))
    named: Final = _daily_total(team, key, UPGRADE_DAY, int(complete), "new")
    _insert_rows_storing_a_user((replace(named, successful_requests=1),), user.user)
    _log_requests(team, key, UPGRADE_DAY, {"old-user": 1})
    _log_requests(team, key, UPGRADE_DAY, {"old-user": 1}, status="failure")
    write_rows(
        """UPDATE "LiteLLM_SpendLogs" SET metadata = %s::jsonb WHERE team_id = %s AND status = 'failure'""",
        (json.dumps(metadata), team),
    )
    if complete:
        _log_requests(team, key, UPGRADE_DAY, {user.user: 1})
    rows: Final = _reported(_spend_by_user(gateway, (team,), UPGRADE_DAY, UPGRADE_DAY))
    expected: Final = (
        {**_seeded(team, "old-user", None, 2), "successful_requests": 1, "failed_requests": 1}
        if complete
        else {**_seeded(team, owner.user, owner.email, 2), "api_requests": 1, "successful_requests": 1}
    )
    named_row: Final = _seeded(team, user.user, user.email, int(complete))
    assert rows == [
        pytest.approx(expected),
        pytest.approx({**named_row, "api_requests": 1, "successful_requests": 1}),
    ]


def test_partly_deleted_logs_never_count_a_request_twice(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    alice: Final = _member(scenario, team)
    bob: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, UPGRADE_DAY, 4, "only-bob"),))
    alices_five_and_two_an_old_pod_added_for_bob: Final = _daily_total(team, owner.stored_key, UPGRADE_DAY, 7, "both")
    _insert_rows_storing_a_user((alices_five_and_two_an_old_pod_added_for_bob,), alice.user)
    _log_requests(team, owner.stored_key, UPGRADE_DAY, {alice.user: 2, bob.user: 6})
    rows: Final = _reported(_spend_by_user(gateway, (team,), UPGRADE_DAY, UPGRADE_DAY))
    assert rows == [
        pytest.approx(_seeded(team, alice.user, alice.email, 7)),
        pytest.approx(_seeded(team, owner.user, owner.email, 4)),
    ]


def test_a_row_that_only_holds_savings_shows_nobody(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    team_with_savings_only: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    _insert_rows_storing_a_user((_daily_total(team, owner.stored_key, NEW_DAY, 2),), user.user)
    insert_daily_rows((_daily_total(team, "", OLD_DAY, 1),))
    for saving_team in (team, team_with_savings_only):
        _store_savings_like_the_proxy(saving_team, owner.stored_key, NEW_DAY)
    answers: Final = tuple(
        _reported(_spend_by_user(gateway, (asked,), start, NEW_DAY))
        for asked, start in ((team, NEW_DAY), (team, OLD_DAY), (team_with_savings_only, OLD_DAY))
    )
    assert answers == (
        [pytest.approx(_seeded(team, user.user, user.email, 2))],
        [pytest.approx(_seeded(team, user.user, user.email, 2)), pytest.approx(_seeded(team, "", None, 1))],
        [],
    )


def test_a_row_with_any_kind_of_usage_stays_on_the_card(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    member: Final = _member(scenario, team)
    nothing: Final = _daily_total(team, member.stored_key, NEW_DAY, 0)
    rows_of_one_kind: Final = (
        replace(nothing, successful_requests=1),
        replace(nothing, prompt_tokens=10),
        replace(nothing, completion_tokens=5),
        replace(nothing, spend=SPEND_OF_A_SEEDED_ROW),
    )
    _insert_rows_storing_a_user(tuple(replace(row, model=f"kind-{i}") for i, row in enumerate(rows_of_one_kind)))
    rows: Final = _reported(_spend_by_user(gateway, (team,), NEW_DAY, NEW_DAY))
    assert rows == [pytest.approx(_seeded(team, member.user, member.email, 1))]


def test_a_small_charge_without_a_log_is_not_a_rounding_error(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    storage: Final = _daily_total(team, owner.stored_key, OLD_DAY, 0, "storage")
    insert_daily_rows((replace(storage, spend=1e-8),))
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert rows == [pytest.approx(_row(team, owner.user, owner.email, spend=1e-8, prompt=0, completion=0, requests=0))]


def test_a_small_logged_charge_keeps_the_other_users_named_despite_rounding(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    key: Final = owner.stored_key
    old: Final = _daily_total(team, key, UPGRADE_DAY, 1, "old")
    tiny: Final = replace(_daily_total(team, key, UPGRADE_DAY, 1, "new"), spend=1e-8)
    insert_daily_rows((replace(old, spend=old.spend + 1e-9),))
    _insert_rows_storing_a_user((tiny,), "new-user")
    _log_requests(team, key, UPGRADE_DAY, {"old-user": 1, "new-user": 1})
    write_rows(
        """UPDATE "LiteLLM_SpendLogs" SET spend = %s WHERE team_id = %s AND "user" = %s""",
        (tiny.spend, team, "new-user"),
    )
    rows: Final = _reported(_spend_by_user(gateway, (team,), UPGRADE_DAY, UPGRADE_DAY))
    assert rows == [
        pytest.approx(_seeded(team, "old-user", None, 1)),
        pytest.approx({**_seeded(team, "new-user", None, 1), "spend": tiny.spend}),
    ]


def test_a_rounding_difference_between_logs_and_daily_usage_shows_no_row(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    row: Final = _daily_total(team, owner.stored_key, OLD_DAY, 3)
    insert_daily_rows((replace(row, spend=row.spend + 1e-9),))
    _log_requests(team, owner.stored_key, OLD_DAY, {user.user: 3})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert rows == [pytest.approx(_seeded(team, user.user, user.email, 3))]


def test_days_after_the_upgrade_keep_shared_usage_under_the_key_owner_next_to_old_days(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    team_without_old_days: Final = _team_with_old_usage(scenario)
    team_rolled_back: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    owner_without_old_days: Final = _member(scenario, team_without_old_days)
    user: Final = _member(scenario, team)
    seen_only_on_the_new_day: Final = _member(scenario, team)
    insert_daily_rows(
        (
            _daily_total(team, owner.stored_key, OLD_DAY, 2),
            _daily_total(team, "", OLD_DAY, 6),
            _daily_total(team_rolled_back, "", OLD_DAY, 1),
            _daily_total(team_rolled_back, "", NEW_DAY, 1),
        )
    )
    _insert_rows_storing_a_user((_daily_total(team, owner.stored_key, UPGRADE_DAY, 1),), owner.user)
    _insert_rows_storing_a_user(
        (
            _daily_total(team, owner.stored_key, NEW_DAY, 4),
            _daily_total(team_without_old_days, owner_without_old_days.stored_key, OLD_DAY, 3),
            _daily_total(team_without_old_days, "", OLD_DAY, 7),
        )
    )
    _log_requests(team, owner.stored_key, OLD_DAY, {user.user: 2})
    _log_requests(team, "", OLD_DAY, {user.user: 6})
    _log_requests(team_without_old_days, "", OLD_DAY, {user.user: 7})
    _log_requests(team, owner.stored_key, NEW_DAY, {seen_only_on_the_new_day.user: 4})
    _log_requests(team_without_old_days, owner_without_old_days.stored_key, OLD_DAY, {user.user: 3})
    teams: Final = (team, team_without_old_days, team_rolled_back)
    answer: Final = _spend_by_user(gateway, teams, OLD_DAY, NEW_DAY)
    assert _older_usage_by_key_owner(answer) is False
    assert _reported(answer) == [
        pytest.approx(_seeded(team, user.user, user.email, 8)),
        pytest.approx(_seeded(team_without_old_days, "", None, 7)),
        pytest.approx(_seeded(team, owner.user, owner.email, 5)),
        pytest.approx(_seeded(team_without_old_days, owner_without_old_days.user, owner_without_old_days.email, 3)),
        pytest.approx(_seeded(team_rolled_back, "", None, 2)),
    ]


def test_a_day_only_the_new_release_wrote_reads_the_same_in_every_range(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    first: Final = _member(scenario, team)
    second: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 3),))
    _insert_rows_storing_a_user((_daily_total(team, owner.stored_key, NEW_DAY, 2), _daily_total(team, "", NEW_DAY, 4)))
    _log_requests(team, owner.stored_key, OLD_DAY, {first.user: 3})
    _log_requests(team, owner.stored_key, NEW_DAY, {first.user: 1, second.user: 1})
    alone, with_old_days = (
        _requests_per_user(_reported(_spend_by_user(gateway, (team,), start, NEW_DAY))) for start in (NEW_DAY, OLD_DAY)
    )
    assert alone == {(team, owner.user): 2, (team, ""): 4}
    assert with_old_days == {(team, owner.user): 2, (team, ""): 4, (team, first.user): 3}


@pytest.mark.shares_worker_state
def test_a_row_both_releases_wrote_names_each_user_in_a_range_of_that_day_alone(
    gateway: Gateway, tmp_path: Path
) -> None:
    today: Final = datetime.now(UTC).date()
    with wire_server(answering_model_discovery(_answer)) as wire, gateway.scenario() as scenario:
        model: Final = _priced_model(scenario, wire.url)
        team: Final = scenario.team(models=[model])
        owner: Final = _member(scenario, team)
        before: Final = _member(scenario, team)
        after: Final = _member(scenario, team)
        with owned_proxy(gateway, tmp_path, {}, config=_config_with_mapped_users(tmp_path)) as candidate:
            _chat_as(candidate, model, owner.key, before.user)
            _rolled_up(team, 1)
            write_rows(STORE_NO_USER_LIKE_AN_OLDER_RELEASE, (team,))
            _chat_as(candidate, model, owner.key, after.user)
            _rolled_up(team, 2)
            eventually(lambda: read_rows(LOGGED, (team,)), lambda rows: rows[0]["logged"] == 2, seconds=70)
            assert read_rows(ROWS_OF_TEAM, (team,)) == [{"rows": 1}]
            rows: Final = _reported(_spend_by_user(candidate, (team,), str(today), str(datetime.now(UTC).date())))
    assert sorted(rows, key=lambda row: str(row["user_id"])) == [
        pytest.approx(_served(team, member, 1)) for member in sorted((before, after), key=lambda member: member.user)
    ]


def test_old_days_stay_under_the_key_owner_when_the_spend_logs_do_not_answer_in_time(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    user: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 3), _daily_total(team, "", OLD_DAY, 2)))
    _log_requests(team, owner.stored_key, OLD_DAY, {user.user: 3})
    _log_requests(team, "", OLD_DAY, {user.user: 2})
    with locked_table(SPEND_LOGS_TABLE):
        answer: Final = timed(lambda: _spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert _reported(answer.value) == [
        pytest.approx(_seeded(team, owner.user, owner.email, 3)),
        pytest.approx(_seeded(team, "", None, 2)),
    ]
    assert _older_usage_by_key_owner(answer.value) is True
    assert_enforced_within(answer.seconds, configured=OLD_DAYS_READ_TIMEOUT.total_seconds(), slack=10)


@pytest.mark.parametrize(
    "settings,through_redis,deliveries",
    [
        pytest.param({"use_redis_transaction_buffer": True}, True, 0, id="redis_buffer"),
        pytest.param({"use_spend_logs_ledger": True}, False, 4, id="spend_logs_ledger"),
    ],
)
def test_each_way_to_store_team_usage_names_a_user_until_another_one_shares_the_row(
    gateway: Gateway,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: Mapping[str, JsonValue],
    through_redis: bool,
    deliveries: int,
) -> None:
    with (
        wire_server(answering_model_discovery(_answer)) as wire,
        _private_proxy(gateway, tmp_path, monkeypatch, settings) as (owned, redis),
        owned.scenario() as scenario,
        redis.pubsub() as buffer_events,
    ):
        redis.config_set("notify-keyspace-events", "Kl")
        buffer_events.subscribe(f"__keyspace@0__:{REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY}")
        shared_model: Final = _priced_model(scenario, wire.url)
        own_model: Final = _priced_model(scenario, wire.url, "openai/gpt-4o")
        team: Final = scenario.team(models=[shared_model, own_model])
        owner: Final = _member(scenario, team)
        first: Final = _member(scenario, team)
        second: Final = _member(scenario, team)
        _chat_as(owned, shared_model, owner.key, first.user)
        _rolled_up(team, 1)
        _chat_as(owned, shared_model, owner.key, second.user)
        _chat_as(owned, own_model, owner.key, first.user)
        _chat_as(owned, own_model, owner.key, first.user)
        _rolled_up(team, 4)
        _delete_spend_logs_once_logged(team, 4)
        answer: Final = _spend_by_user(owned, (team,), *_around_today())
        assert sorted(_reported(answer), key=lambda row: str(row["user_id"])) == [
            pytest.approx(_served(team, member, 2)) for member in sorted((owner, first), key=lambda member: member.user)
        ]
        stored: Final = {(row["sole_user_id"], row["requests"]) for row in read_rows(STORED_USERS, (team,))}
        delivered: Final = read_rows(DELIVERIES, ())
        events: Final = frozenset(
            message["data"] for message in iter(lambda: buffer_events.get_message(timeout=1), None)
        )
    assert _older_usage_by_key_owner(answer) is False
    assert stored == {("", 2), (first.user, 2)}
    assert (b"rpush" in events, delivered) == (through_redis, [{"deliveries": deliveries}])


def test_usage_an_older_pod_queued_in_redis_is_counted_once_and_named_after_nobody(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _private_proxy(gateway, tmp_path, monkeypatch, {"use_redis_transaction_buffer": True}) as (owned, redis),
        owned.scenario() as scenario,
    ):
        team: Final = scenario.team()
        owner: Final = _member(scenario, team)
        user: Final = _member(scenario, team)
        today: Final = datetime.now(UTC).strftime("%Y-%m-%d")
        queued_by_an_older_pod: Final = {
            "team_id": team,
            "date": today,
            "api_key": owner.stored_key,
            "model": "gpt-4o-mini",
            "model_group": "gpt-4o-mini",
            "custom_llm_provider": "openai",
            "mcp_namespaced_tool_name": "",
            "endpoint": "/chat/completions",
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "spend": 0.5,
            "api_requests": 2,
            "successful_requests": 2,
            "failed_requests": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        _log_requests(team, owner.stored_key, today, {user.user: 2})
        redis.rpush(REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY, json.dumps({"older-key": queued_by_an_older_pod}))
        _rolled_up(team, 2)
        answer: Final = _spend_by_user(owned, (team,), *_around_today())
        assert _reported(answer) == [pytest.approx(_seeded(team, owner.user, owner.email, 2))]
        stored: Final = read_rows(STORED_USERS, (team,))
    assert _older_usage_by_key_owner(answer) is False
    assert stored == [{"model": "gpt-4o-mini", "sole_user_id": "", "requests": 2}]


def test_a_spend_log_read_that_fails_shows_old_days_under_the_key_owner_until_it_works_again(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _private_proxy(gateway, tmp_path, monkeypatch, {}) as (owned, _redis), owned.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = _member(scenario, team)
        user: Final = _member(scenario, team)
        insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 3), _daily_total(team, "", OLD_DAY, 2)))
        _log_requests(team, owner.stored_key, OLD_DAY, {user.user: 3})
        _log_requests(team, "", OLD_DAY, {user.user: 2})
        write_rows('ALTER TABLE "LiteLLM_SpendLogs" RENAME COLUMN prompt_tokens TO moved_prompt_tokens', ())
        try:
            failed: Final = _spend_by_user(owned, (team,), OLD_DAY, OLD_DAY)
        finally:
            write_rows('ALTER TABLE "LiteLLM_SpendLogs" RENAME COLUMN moved_prompt_tokens TO prompt_tokens', ())
        works_again: Final = _spend_by_user(owned, (team,), OLD_DAY, OLD_DAY)
    assert _reported(failed) == [
        pytest.approx(_seeded(team, owner.user, owner.email, 3)),
        pytest.approx(_seeded(team, "", None, 2)),
    ]
    assert _older_usage_by_key_owner(failed) is True
    assert _reported(works_again) == [pytest.approx(_seeded(team, user.user, user.email, 5))]
    assert _older_usage_by_key_owner(works_again) is False


def test_a_plain_member_never_reads_teammates_while_old_days_show_under_the_key_owner(
    gateway: Gateway, scenario: Scenario
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    member: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 3), _daily_total(team, "", OLD_DAY, 2)))
    _log_requests(team, owner.stored_key, OLD_DAY, {member.user: 3})
    _log_requests(team, "", OLD_DAY, {member.user: 2})
    with locked_table(SPEND_LOGS_TABLE):
        of_member: Final = _spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY, key=member.key)
        of_owner: Final = _spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY, key=owner.key)
    assert _reported(of_member) == []
    assert _older_usage_by_key_owner(of_member) is True
    assert _reported(of_owner) == [pytest.approx(_seeded(team, owner.user, owner.email, 3))]
    assert _older_usage_by_key_owner(of_owner) is True


def test_old_days_of_several_teams_that_used_one_key_are_split_per_team(gateway: Gateway, scenario: Scenario) -> None:
    first_team: Final = _team_with_old_usage(scenario)
    second_team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, first_team)
    alice: Final = _member(scenario, first_team)
    bob: Final = _member(scenario, second_team)
    insert_daily_rows(
        (
            _daily_total(first_team, owner.stored_key, OLD_DAY, 3),
            _daily_total(first_team, "", OLD_DAY, 2),
            _daily_total(second_team, owner.stored_key, OLD_DAY, 2),
        )
    )
    _insert_rows_storing_a_user((_daily_total(second_team, "", OLD_DAY, 4),))
    _log_requests(first_team, owner.stored_key, OLD_DAY, {alice.user: 2, owner.user: 1})
    _log_requests(first_team, "", OLD_DAY, {bob.user: 2})
    _log_requests(second_team, owner.stored_key, OLD_DAY, {bob.user: 1})
    _log_requests(second_team, "", OLD_DAY, {alice.user: 4})
    answer: Final = _spend_by_user(gateway, (first_team, second_team), OLD_DAY, OLD_DAY)
    assert _requests_per_user(_reported(answer)) == {
        (first_team, alice.user): 2,
        (first_team, owner.user): 1,
        (first_team, bob.user): 2,
        (second_team, bob.user): 1,
        (second_team, owner.user): 1,
        (second_team, ""): 4,
    }
    assert _older_usage_by_key_owner(answer) is False


@pytest.mark.parametrize("logged_user", ["", None], ids=["empty_user", "null_user"])
def test_old_usage_of_a_key_whose_logs_name_nobody_has_no_user(
    gateway: Gateway, scenario: Scenario, logged_user: str | None
) -> None:
    team: Final = _team_with_old_usage(scenario)
    owner: Final = _member(scenario, team)
    insert_daily_rows((_daily_total(team, owner.stored_key, OLD_DAY, 2),))
    _log_requests(team, owner.stored_key, OLD_DAY, {logged_user: 2})
    rows: Final = _reported(_spend_by_user(gateway, (team,), OLD_DAY, OLD_DAY))
    assert rows == [pytest.approx(_seeded(team, "", None, 2))]
