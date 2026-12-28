import uuid
from datetime import date, timedelta
from hashlib import sha256
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, object_value, string_value
from integration._support.database import read_rows, write_rows
from pydantic import JsonValue

COST_PER_REQUEST: Final = 20 * 0.001 + 20 * 0.002


def _activity_result(payload: JsonValue, path: str, group: str) -> dict[str, JsonValue]:
    if path not in ("/model", "/exceptions/deployment"):
        return object_value(payload)
    assert isinstance(payload, list)
    field: Final = "model" if path == "/model" else "api_base"
    (row,) = (object_value(item) for item in payload if object_value(item)[field] == group)
    return row


@pytest.mark.parametrize("end", [date(2008, 4, 1), date(2008, 3, 9), date(2008, 11, 2)])
@pytest.mark.parametrize("path", ["", "/model", "/exceptions", "/exceptions/deployment"])
def test_activity_reports_return_full_utc_days_in_time_order(gateway: Gateway, end: date, path: str) -> None:
    group: Final = uuid.uuid4().hex
    start: Final = end - timedelta(days=1)
    errors: Final = path.startswith("/exceptions")
    try:
        write_rows(
            """WITH events AS (
                   SELECT name || id AS request_id, name, day + offset_time AS ts, tokens
                   FROM (SELECT %s::text AS name, %s::date AS day) AS seed CROSS JOIN (VALUES
                       ('a', interval '-1 day -1 millisecond', 16),
                       ('b', interval '-1 day', 1),
                       ('c', interval '1 hour', 2),
                       ('d', interval '1 day -1 millisecond', 4),
                       ('e', interval '1 day', 8)
                   ) AS sample(id, offset_time, tokens)
               ), calls AS (
                   INSERT INTO "LiteLLM_SpendLogs"
                       (request_id, call_type, "startTime", "endTime", model_group, total_tokens)
                   SELECT request_id, 'completion', ts, ts, name, tokens FROM events
               )
               INSERT INTO "LiteLLM_ErrorLogs" (request_id, "startTime", "endTime", model_group, api_base, status_code)
               SELECT request_id, ts, ts, name, name, '429' FROM events""",
            (group, end.isoformat()),
        )
        params: Final = {"start_date": start.isoformat(), "end_date": end.isoformat()}
        response: Final = gateway.request(
            "GET", "/global/activity" + path, params={**params, "model_group": group} if errors else params
        )
        assert response.status_code == 200
        row: Final = _activity_result(response.json(), path, group)
        days: Final = row["daily_data"]
        assert isinstance(days, list)
        count: Final = "num_rate_limit_exceptions" if errors else "api_requests"
        assert row["sum_" + count] == 3
        assert [(object_value(item)["date"], object_value(item)[count]) for item in days] == [
            (start.strftime("%b %d"), 1),
            (end.strftime("%b %d"), 2),
        ]
        if not errors:
            assert row["sum_total_tokens"] == 7
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,))
        write_rows('DELETE FROM "LiteLLM_ErrorLogs" WHERE model_group = %s', (group,))


def _logged(key: str, requests: int) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            'SELECT model, to_char("startTime", \'YYYY-MM-DD\') AS day FROM "LiteLLM_SpendLogs" WHERE api_key=%s',
            (sha256(key.encode()).hexdigest(),),
        ),
        lambda rows: len(rows) == requests,
        seconds=70,
    )


def _team_entries(report: JsonValue, day: str, team_names: frozenset[str]) -> dict[str, dict[str, JsonValue]]:
    assert isinstance(report, list), report
    days: Final = [
        object_value(row) for row in report if string_value(object_value(row)["group_by_day"]).startswith(day)
    ]
    assert len(days) == 1, report
    assert days[0]["group_by_day"] == f"{day}T00:00:00+00:00"
    teams: Final = days[0]["teams"]
    assert isinstance(teams, list)
    return {
        string_value(object_value(team)["team_name"]): object_value(team)
        for team in teams
        if object_value(team)["team_name"] in team_names
    }


def test_default_report_groups_each_days_spend_by_team_with_per_key_breakdown(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        busy_alias: Final = f"integration-{uuid.uuid4().hex}"
        quiet_alias: Final = f"integration-{uuid.uuid4().hex}"
        busy: Final = scenario.team(team_alias=busy_alias, models=[model])
        quiet: Final = scenario.team(team_alias=quiet_alias, models=[model])
        busy_key: Final = scenario.key(team_id=busy, models=[model])
        quiet_key: Final = scenario.key(team_id=quiet, models=[model])
        traffic: Final = tuple(
            gateway.chat(model, key=key, text=f"report {uuid.uuid4().hex}") for key in (busy_key, busy_key, quiet_key)
        )
        assert len({response["id"] for response in traffic}) == 3
        busy_rows: Final = _logged(busy_key, 2)
        _logged(quiet_key, 1)
        day: Final = string_value(busy_rows[0]["day"])
        stored_model: Final = busy_rows[0]["model"]
        response: Final = gateway.request("GET", "/global/spend/report", params={"start_date": day, "end_date": day})
        assert response.status_code == 200, response.text
        entries: Final = _team_entries(response.json(), day, frozenset({busy_alias, quiet_alias}))
        assert sorted(entries) == sorted((busy_alias, quiet_alias))
        assert float(str(entries[busy_alias]["total_spend"])) == pytest.approx(2 * COST_PER_REQUEST)
        assert float(str(entries[quiet_alias]["total_spend"])) == pytest.approx(COST_PER_REQUEST)
        breakdown: Final = entries[busy_alias]["metadata"]
        assert isinstance(breakdown, list)
        assert [
            (entry["model"], entry["api_key"], float(str(entry["spend"])), entry["total_tokens"])
            for entry in map(object_value, breakdown)
        ] == [(stored_model, sha256(busy_key.encode()).hexdigest(), pytest.approx(2 * COST_PER_REQUEST), 80)]
        filtered: Final = gateway.request(
            "GET", "/global/spend/report", params={"start_date": day, "end_date": day, "team_id": quiet}
        )
        assert filtered.status_code == 200, filtered.text
        only: Final = filtered.json()
        assert len(only) == 1 and [object_value(team)["team_name"] for team in only[0]["teams"]] == [quiet_alias], only


def test_report_narrows_every_grouping_to_one_customer(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(team_id=scenario.team(models=[model]), models=[model])
        wanted, other = (f"integration-{uuid.uuid4().hex}" for _ in range(2))
        for customer in (wanted, other, other):
            gateway.post(
                "/v1/chat/completions",
                {
                    "model": model,
                    "user": customer,
                    "messages": [{"role": "user", "content": f"report {uuid.uuid4().hex}"}],
                },
                key=key,
            )
        day: Final = string_value(_logged(key, 3)[0]["day"])
        window: Final = {"start_date": day, "end_date": day}
        hashed: Final = sha256(key.encode()).hexdigest()

        def report(**params: str) -> list[dict[str, JsonValue]]:
            response: Final = gateway.request("GET", "/global/spend/report", params={**window, **params})
            assert response.status_code == 200, response.text
            rows: Final = response.json()
            assert isinstance(rows, list), rows
            return [object_value(row) for row in rows]

        customers: Final = report(group_by="customer", customer_id=wanted)
        assert len(customers) == 1 and isinstance(customers[0]["customers"], list), customers
        assert [object_value(row)["customer"] for row in customers[0]["customers"]] == [wanted]
        for scope in ({"group_by": "api_key"}, {"api_key": hashed}):
            keys = report(customer_id=wanted, **scope)
            assert [(row["api_key"], float(str(row["total_cost"]))) for row in keys] == [
                (hashed, pytest.approx(COST_PER_REQUEST))
            ]
        teams: Final = report(customer_id=wanted)
        assert len(teams) == 1 and isinstance(teams[0]["teams"], list), teams
        assert [float(str(object_value(row)["total_spend"])) for row in teams[0]["teams"]] == [
            pytest.approx(COST_PER_REQUEST)
        ]
