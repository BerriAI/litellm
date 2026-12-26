import os
import uuid
from hashlib import sha256
from collections.abc import Mapping
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually, list_value, object_value, string_value
from integration._support.database import read_rows, write_rows
from pydantic import JsonValue

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

DEVELOPERS: Final = "/vscode-copilot/developers"
TEAM_SPEND: Final = "/vscode-copilot/team-spend"
EXTENSION_SPEND_OF_KEY: Final = (
    'SELECT COALESCE(SUM(spend), 0)::float8 AS spend FROM "LiteLLM_SpendLogs" '
    "WHERE api_key = %s AND request_tags @> '[\"User-Agent: litellm-vscode\"]'::jsonb"
)

ROLLUP_REQUESTS: Final = (
    "SELECT "
    '(SELECT COALESCE(SUM(api_requests), 0) FROM "LiteLLM_DailyTagSpend" '
    "WHERE tag = 'User-Agent: litellm-vscode' AND api_key = ANY(string_to_array(%s, ',')))::int AS tagged, "
    '(SELECT COALESCE(SUM(api_requests), 0) FROM "LiteLLM_DailyUserSpend" '
    "WHERE api_key = ANY(string_to_array(%s, ',')))::int AS users, "
    '(SELECT COALESCE(SUM(api_requests), 0) FROM "LiteLLM_DailyTeamSpend" '
    "WHERE api_key = ANY(string_to_array(%s, ',')))::int AS teams"
)
SHARED_READ_WINDOW_SECONDS: Final = 150


def _await_rollups(gateway: Gateway, logged_keys: tuple[str, ...], tagged: int, total: int) -> None:
    keys: Final = ",".join(logged_keys)
    eventually(
        lambda: read_rows(ROLLUP_REQUESTS, (keys, keys, keys), database_url=gateway.database_url),
        lambda rows: (rows[0]["tagged"], rows[0]["users"], rows[0]["teams"]) == (tagged, total, total),
        seconds=90,
    )


def _ask(gateway: Gateway, model: str, key: str, user_agent: str) -> int:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"vscode rollout {uuid.uuid4().hex}"}]},
        key=key,
        headers={"User-Agent": user_agent},
    ).status_code


def _rows_by(path: str, field: str, wanted: frozenset[str], gateway: Gateway) -> dict[str, Mapping[str, JsonValue]]:
    body: Final = gateway.get(path)
    collection: Final = "developers" if path == DEVELOPERS else "teams"
    rows: Final = (object_value(row) for row in list_value(body[collection]))
    return {string_value(row[field]): row for row in rows if row[field] in wanted}


def _session_token(user_id: str, team_id: str) -> str:
    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id=user_id, user_role="internal_user", teams=[team_id], models=[]),
        team_id=team_id,
        team_alias="vscode-rollout",
    )


def _developer(scenario: Scenario, alias: str) -> str:
    return scenario.user(
        user_role="internal_user", user_email=f"vscode-{uuid.uuid4().hex}@example.com", user_alias=alias
    )


def test_the_rollout_page_lists_extension_developers_and_team_spend_for_sso_sessions_and_keys(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002, num_retries=0)
        broken: Final = scenario.model(api_base="http://127.0.0.1:9/v1", num_retries=0)
        sso_developer: Final = _developer(scenario, "SSO Developer")
        key_developer: Final = _developer(scenario, "Key Developer")
        failing_developer: Final = _developer(scenario, "Failing Developer")
        payments: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": sso_developer}])
        banking: Final = scenario.team(
            models=[model, broken],
            members_with_roles=[
                {"role": "user", "user_id": key_developer},
                {"role": "user", "user_id": failing_developer},
            ],
        )
        session: Final = _session_token(sso_developer, payments)
        key: Final = scenario.key(user_id=key_developer, team_id=banking)
        failing_key: Final = scenario.key(user_id=failing_developer, team_id=banking)

        statuses: Final = (
            _ask(gateway, model, session, "litellm-vscode/2.0.0"),
            _ask(gateway, model, session, "litellm-vscode/2.0.0"),
            _ask(gateway, model, key, "litellm-vscode/1.4.2"),
            _ask(gateway, model, key, "curl/8.7.1"),
            _ask(gateway, broken, failing_key, "litellm-vscode/2.0.0"),
        )
        assert statuses[:4] == (200, 200, 200, 200)
        assert statuses[4] >= 400

        _await_rollups(
            gateway,
            (
                f"cli-session-{sso_developer}",
                sha256(key.encode()).hexdigest(),
                sha256(failing_key.encode()).hexdigest(),
            ),
            tagged=4,
            total=5,
        )
        people: Final = frozenset({sso_developer, key_developer, failing_developer})
        developers: Final = eventually(
            lambda: _rows_by(DEVELOPERS, "user_id", people, gateway),
            lambda rows: (
                {user: row["requests"] for user, row in rows.items()}
                == {sso_developer: 2, key_developer: 1, failing_developer: 1}
            ),
            seconds=SHARED_READ_WINDOW_SECONDS,
        )
        summary: Final = {
            user: (
                row["status"],
                row["extension_version"],
                [string_value(object_value(team)["team_id"]) for team in list_value(row["teams"])],
                row["last_active_day_failed_requests"],
            )
            for user, row in developers.items()
        }
        assert summary == {
            sso_developer: ("connected", "2.0.0", [payments], 0),
            key_developer: ("connected", "1.4.2", [banking], 0),
            failing_developer: ("failing", "2.0.0", [banking], 1),
        }
        assert developers[sso_developer]["user_alias"] == "SSO Developer"
        assert developers[sso_developer]["last_request_at"] is not None

        session_spend: Final = eventually(
            lambda: gateway.rows(EXTENSION_SPEND_OF_KEY, (f"cli-session-{sso_developer}",)),
            lambda rows: float(str(rows[0]["spend"])) > 0,
            seconds=90,
        )
        key_spend: Final = eventually(
            lambda: gateway.rows(EXTENSION_SPEND_OF_KEY, (sha256(key.encode()).hexdigest(),)),
            lambda rows: float(str(rows[0]["spend"])) > 0,
            seconds=90,
        )
        teams: Final = _rows_by(TEAM_SPEND, "team_id", frozenset({payments, banking}), gateway)
        assert {team: (row["developers"], row["requests"]) for team, row in teams.items()} == {
            payments: (1, 2),
            banking: (2, 2),
        }
        assert float(str(teams[payments]["spend"])) == pytest.approx(float(str(session_spend[0]["spend"])))
        assert float(str(teams[banking]["spend"])) == pytest.approx(float(str(key_spend[0]["spend"])))


def test_a_developer_without_a_connected_copilot_seat_is_reported_once_the_gateway_needs_one(
    gateway: Gateway,
) -> None:
    credential: Final = f"vscode-rollout-copilot-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        model: Final = scenario.model(num_retries=0)
        connected: Final = _developer(scenario, "Seat Connected")
        unconnected: Final = _developer(scenario, "Seat Missing")
        team: Final = scenario.team(
            models=[model],
            members_with_roles=[{"role": "user", "user_id": connected}, {"role": "user", "user_id": unconnected}],
        )
        connected_key: Final = scenario.key(user_id=connected, team_id=team)
        unconnected_key: Final = scenario.key(user_id=unconnected, team_id=team)
        assert _ask(gateway, model, connected_key, "litellm-vscode/2.0.0") == 200
        assert _ask(gateway, model, unconnected_key, "litellm-vscode/2.0.0") == 200
        _await_rollups(
            gateway,
            (sha256(connected_key.encode()).hexdigest(), sha256(unconnected_key.encode()).hexdigest()),
            tagged=2,
            total=2,
        )
        gateway.post(
            "/credentials",
            {
                "credential_name": credential,
                "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                "credential_info": {"custom_llm_provider": "github_copilot"},
            },
        )
        scenario.cleanups.callback(gateway.request, "DELETE", f"/credentials/{credential}")
        write_rows(
            'INSERT INTO "LiteLLM_UserProviderCredentials" '
            "(id, user_id, credential_name, provider, credential_b64, updated_at) "
            "VALUES (%s, %s, %s, 'github_copilot', 'sealed', now())",
            (str(uuid.uuid4()), connected, credential),
            database_url=gateway.database_url,
        )

        people: Final = frozenset({connected, unconnected})
        reported: Final = eventually(
            lambda: gateway.get(DEVELOPERS),
            lambda body: (
                body["copilot_seat_required"] is True
                and len([row for row in list_value(body["developers"]) if object_value(row)["user_id"] in people]) == 2
            ),
            seconds=SHARED_READ_WINDOW_SECONDS,
        )
        statuses: Final = {
            string_value(object_value(row)["user_id"]): object_value(row)["status"]
            for row in list_value(reported["developers"])
            if object_value(row)["user_id"] in people
        }
        assert statuses == {connected: "connected", unconnected: "seat_not_connected"}


def test_proxy_admin_viewers_can_read_the_rollout_data_and_developers_cannot(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        developer_key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        viewer_key: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin_viewer"))
        calls: Final = (
            (developer_key, DEVELOPERS),
            (developer_key, TEAM_SPEND),
            (viewer_key, DEVELOPERS),
            (viewer_key, TEAM_SPEND),
        )
        statuses: Final = [gateway.request("GET", path, key=key).status_code for key, path in calls]
        assert statuses == [401, 401, 200, 200]
