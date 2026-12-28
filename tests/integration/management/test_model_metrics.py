import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, list_value, object_value
from integration._support.database import write_rows
from pydantic import JsonValue


@pytest.fixture(scope="module")
def metric_group() -> Iterator[str]:
    group: Final = uuid.uuid4().hex
    try:
        write_rows(
            """INSERT INTO "LiteLLM_SpendLogs"
                 (request_id, call_type, "startTime", "endTime", "completionStartTime", api_base,
                  model_group, model, cache_hit, api_key, end_user, completion_tokens)
               SELECT name || id, 'completion', ts, ts + elapsed * interval '1 second',
                      ts + first_token * interval '1 second', 'https://metric.invalid/openai/deployments',
                      name, 'local', hit, actor, customer, tokens
               FROM (SELECT %s::text AS name) AS seed CROSS JOIN (VALUES
                 ('1','2025-04-10 09:30'::timestamp,1,0.25,'False','a','u',2),
                 ('2','2025-04-10 12:05'::timestamp,90,0.75,'False','b','u',5),
                 ('3','2025-04-11 01:05'::timestamp,30,0.5,'False','a','v',3),
                 ('4','2025-04-10 07:05'::timestamp,300,0.1,'True','a','u',1),
                 ('5','2025-04-10 08:00'::timestamp,7200,7200,'False','b','v',0),
                 ('6','2025-04-12 00:01'::timestamp,10,0.5,'False','a','u',10)
               ) AS v(id,ts,elapsed,first_token,hit,actor,customer,tokens)""",
            (group,),
        )
        write_rows(
            """INSERT INTO "LiteLLM_ErrorLogs"
                   (request_id, "startTime", "endTime", model_group, litellm_model_name, exception_type)
               SELECT name || id, '2025-04-10 10:10'::timestamp, finished, name, 'local', kind
               FROM (SELECT %s::text AS name) AS seed CROSS JOIN (VALUES
                   ('a','Timeout','2025-04-10 10:11'::timestamp), ('b','Timeout','2025-04-10 10:12'::timestamp),
                   ('c','Limited','2025-04-10 10:13'::timestamp), ('d','Outside','2025-04-13'::timestamp)
               ) AS v(id,kind,finished)""",
            (group,),
        )
        yield group
    finally:
        write_rows('DELETE FROM "LiteLLM_ErrorLogs" WHERE model_group = %s', (group,))
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,))


def _metrics(gateway: Gateway, group: str, path: str, **options: str) -> JsonValue:
    response: Final = gateway.request(
        "GET",
        "/model/" + path,
        params={
            "_selected_model_group": group,
            "startTime": "2025-04-10T00:00:00Z",
            "endTime": "2025-04-12T00:00:00Z",
            **options,
        },
    )
    assert response.status_code == 200
    return response.json()


def test_model_latency_averages_per_request_and_filters_before_aggregation(gateway: Gateway, metric_group: str) -> None:
    base: Final = "https://metric.invalid"
    assert _metrics(gateway, metric_group, "metrics") == {
        "all_api_bases": [base],
        "data": [{"date": "2025-04-10", base: 9.25}, {"date": "2025-04-11", base: 10.0}],
    }
    assert _metrics(gateway, metric_group, "metrics", api_key="a", customer="u") == {
        "all_api_bases": [base],
        "data": [{"date": "2025-04-10", base: 0.5}],
    }
    assert _metrics(gateway, metric_group, "metrics", customer="other") == {"all_api_bases": [], "data": []}
    assert _metrics(gateway, metric_group, "metrics/slow_responses") == [
        {"api_base": base, "total_count": 4, "slow_count": 1}
    ]
    assert _metrics(gateway, metric_group, "metrics/slow_responses", api_key="a", customer="v") == [
        {"api_base": base, "total_count": 1, "slow_count": 0}
    ]


def test_first_token_metrics_use_request_ids_for_one_day_and_daily_means_for_a_range(
    gateway: Gateway, metric_group: str
) -> None:
    base: Final = "https://metric.invalid"
    assert _metrics(gateway, metric_group, "streaming_metrics", endTime="2025-04-10T00:01:00Z") == {
        "all_api_bases": [base],
        "data": [{"date": metric_group + "1", base: 0.25}, {"date": metric_group + "2", base: 0.75}],
    }
    assert _metrics(gateway, metric_group, "streaming_metrics") == {
        "all_api_bases": [base],
        "data": [{"date": "2025-04-10", base: 0.5}, {"date": "2025-04-11", base: 0.5}],
    }


@pytest.mark.parametrize(
    ("first", "second", "series"),
    [
        (None, "", "local"),
        ("https://timing.invalid/openai/a", "https://timing.invalid/openai/b", "https://timing.invalid"),
    ],
    ids=("missing-base", "shared-host"),
)
@pytest.mark.parametrize(
    ("route", "per_request"), [("metrics", False), ("streaming_metrics", False), ("streaming_metrics", True)]
)
def test_timing_averages_include_every_request_in_the_displayed_series(
    gateway: Gateway, first: str | None, second: str, series: str, route: str, per_request: bool
) -> None:
    group: Final = uuid.uuid4().hex
    try:
        write_rows(
            """INSERT INTO "LiteLLM_SpendLogs"
                 (request_id, call_type, "startTime", "endTime", "completionStartTime", api_base,
                  model_group, model, cache_hit, completion_tokens)
               SELECT name || id, 'completion', ts, ts + elapsed * interval '1 second',
                      ts + first_token * interval '1 second', endpoint, name, 'local', 'False', tokens
               FROM (SELECT %s::text AS name, '2025-04-10 12:00'::timestamp AS ts) AS seed CROSS JOIN (VALUES
                 ('1', %s::text, 2, 0.25, 2),
                 ('2', %s::text, 2, 0.25, 2),
                 ('3', %s::text, 7, 1.00, 1)
               ) AS v(id, endpoint, elapsed, first_token, tokens)""",
            (group, first, first, second),
        )
        end: Final = "2025-04-10T23:59:59Z" if per_request else "2025-04-11T00:00:00Z"
        result: Final = _metrics(gateway, group, route, endTime=end)
        expected: Final = (
            [{"date": group + str(i), series: value} for i, value in enumerate((0.25, 0.25, 1.0), 1)]
            if per_request
            else [{"date": "2025-04-10", series: 3.0 if route == "metrics" else 0.5}]
        )
        assert result == {"all_api_bases": [series], "data": expected}
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,))


def test_slow_responses_count_each_visible_api_base_once(gateway: Gateway) -> None:
    group: Final = uuid.uuid4().hex
    try:
        write_rows(
            """INSERT INTO "LiteLLM_SpendLogs"
                   (request_id, call_type, "startTime", "endTime", api_base, model_group, cache_hit)
               SELECT name || id, 'completion', ts, ts + elapsed * interval '1 second', endpoint, name, 'False'
               FROM (SELECT %s::text AS name, '2025-04-10 10:00'::timestamp AS ts) AS seed CROSS JOIN (VALUES
                   ('a', 'https://slow.invalid/openai/a', 7200),
                   ('b', 'https://slow.invalid/openai/b', 7200),
                   ('c', 'https://slow.invalid/openai/b', 0),
                   ('d', NULL, 0),
                   ('e', '', 0)
               ) AS sample(id, endpoint, elapsed)""",
            (group,),
        )
        assert _metrics(gateway, group, "metrics/slow_responses") == [
            {"api_base": "https://slow.invalid", "total_count": 3, "slow_count": 2},
            {"api_base": "", "total_count": 2, "slow_count": 0},
        ]
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,))


def test_error_totals_count_every_failed_request_and_keep_counts_by_type(gateway: Gateway, metric_group: str) -> None:
    data: Final = object_value(_metrics(gateway, metric_group, "metrics/exceptions", api_key="b", customer="u"))
    assert data["data"] == [{"model": "local", "total_exceptions": 3, "Timeout": 2, "Limited": 1}]
    assert data["exception_types"] in (["Timeout", "Limited"], ["Limited", "Timeout"])


@pytest.mark.parametrize("route", ["metrics", "metrics/slow_responses", "streaming_metrics", "metrics/exceptions"])
def test_an_explicit_metric_start_excludes_a_request_one_microsecond_before_it(
    gateway: Gateway, metric_group: str, route: str
) -> None:
    second: Final = "10:10:00" if route == "metrics/exceptions" else "09:30:00"
    instant: Final = f"2025-04-10T{second}"
    at: Final = _metrics(gateway, metric_group, route, startTime=f"{instant}Z")
    just_after: Final = _metrics(gateway, metric_group, route, startTime=f"{instant}.000001Z")
    after: Final = _metrics(gateway, metric_group, route, startTime=f"{instant}.001Z")
    assert at != after
    assert just_after == after


def test_equivalent_offsets_choose_the_same_first_token_series(gateway: Gateway, metric_group: str) -> None:
    utc: Final = _metrics(
        gateway, metric_group, "streaming_metrics", startTime="2025-04-10T08:00:00Z", endTime="2025-04-11T01:10:00Z"
    )
    shifted: Final = _metrics(
        gateway,
        metric_group,
        "streaming_metrics",
        startTime="2025-04-10T04:00:00-04:00",
        endTime="2025-04-10T21:10:00-04:00",
    )
    assert len(list_value(object_value(utc)["data"])) == 2
    assert shifted == utc


@pytest.mark.parametrize("route", ["metrics", "metrics/slow_responses", "streaming_metrics", "metrics/exceptions"])
def test_default_metric_windows_include_recent_utc_requests_regardless_of_host_timezone(
    gateway: Gateway, route: str
) -> None:
    group: Final = uuid.uuid4().hex
    try:
        write_rows(
            """WITH sample AS (
                   SELECT %s::text AS marker, (now() AT TIME ZONE 'UTC') - interval '1 hour' AS started
               ), errors AS (
                   INSERT INTO "LiteLLM_ErrorLogs"
                       (request_id, "startTime", "endTime", model_group, litellm_model_name, exception_type)
                   SELECT marker, started, started + interval '1 second', marker, 'local', 'Timeout' FROM sample
               )
               INSERT INTO "LiteLLM_SpendLogs"
                 (request_id, call_type, "startTime", "endTime", "completionStartTime", api_base,
                  model_group, model, cache_hit, api_key, completion_tokens)
               SELECT marker, 'completion', started, started + interval '1 second', started + interval '0.25 second',
                      '', marker, 'local', 'False', marker, 1 FROM sample""",
            (group,),
        )
        response: Final = gateway.request("GET", f"/model/{route}", params={"_selected_model_group": group})
        assert response.status_code == 200
        payload: Final = response.json()
        assert len(list_value(payload if isinstance(payload, list) else object_value(payload)["data"])) == 1, route
    finally:
        write_rows('DELETE FROM "LiteLLM_ErrorLogs" WHERE model_group = %s', (group,))
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,))
