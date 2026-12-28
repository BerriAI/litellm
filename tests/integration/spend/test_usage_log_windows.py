import uuid
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, list_value, object_value, string_value
from tests.integration._support.database import write_rows

DAY: Final = "2025-02-15"


@pytest.fixture
def marker(gateway: Gateway) -> Iterator[str]:
    name: Final = uuid.uuid4().hex
    write_rows(
        """WITH runs AS (
            SELECT %s::text AS marker, %s::date + delta AS stamp, label, status
            FROM (VALUES ('prev',interval '-1 millisecond','success'),
                         ('start',interval '0','guardrail_flagged'),
                         ('whole',interval '23:59:59','success'),
                         ('part',interval '23:59:59.001','guardrail_flagged'),
                         ('last',interval '23:59:59.999','success'),
                         ('next',interval '1 day','success')) t(label,delta,status)
           ), spend AS (
            INSERT INTO "LiteLLM_SpendLogs" (
                request_id,call_type,api_key,spend,"startTime","endTime",metadata,model,"user",end_user
            )
            SELECT marker || label,'acompletion',marker,0,stamp,stamp,
                   jsonb_build_object('guardrail_information',jsonb_build_array(
                       jsonb_build_object('guardrail_id',marker,'guardrail_status',status))),marker,
                   marker || 'user_' || label,marker || 'end_' || label
            FROM runs
           ), guards AS (
            INSERT INTO "LiteLLM_SpendLogGuardrailIndex" (request_id,guardrail_id,policy_id,start_time)
            SELECT marker || label,marker,marker,stamp FROM runs
           )
           INSERT INTO "LiteLLM_SpendLogToolIndex" (request_id,tool_name,start_time)
           SELECT marker || label,marker,stamp FROM runs""",
        (name, DAY),
        database_url=gateway.database_url,
    )
    try:
        yield name
    finally:
        write_rows(
            """WITH guards AS (DELETE FROM "LiteLLM_SpendLogGuardrailIndex" WHERE guardrail_id = %s),
                    tools AS (DELETE FROM "LiteLLM_SpendLogToolIndex" WHERE tool_name = %s)
               DELETE FROM "LiteLLM_SpendLogs" WHERE model = %s""",
            (name, name, name),
            database_url=gateway.database_url,
        )


def _ids(response: Mapping[str, JsonValue], field: str = "logs") -> tuple[str, ...]:
    key: Final = "id" if field == "logs" else "request_id"
    return tuple(string_value(object_value(item)[key]) for item in list_value(response[field]))


def test_date_only_windows_cover_the_whole_utc_day_in_the_page_and_total(gateway: Gateway, marker: str) -> None:
    params: Final = {"start_date": DAY, "end_date": DAY}
    expected: Final = tuple(marker + label for label in ("last", "part", "whole", "start"))
    for route, selector, field in (
        (f"/v1/tool/{marker}/logs", {}, "logs"),
        ("/guardrails/usage/logs", {"guardrail_id": marker}, "logs"),
        ("/guardrails/usage/logs", {"policy_id": marker}, "logs"),
        ("/spend/logs/v2", {"model": marker}, "data"),
    ):
        page: Final = gateway.get(route, {**params, **selector})
        assert _ids(page, field) == expected, route
        assert page["total"] == len(expected), route


def test_explicit_log_times_do_not_expand_to_day_boundaries_or_lose_microseconds(gateway: Gateway, marker: str) -> None:
    whole: Final = f"{DAY} 23:59:59"
    spend: Final = gateway.get("/spend/logs/v2", {"model": marker, "start_date": whole, "end_date": whole})
    assert _ids(spend, "data") == (marker + "whole",)
    for lower, upper, labels in (
        ("23:59:59Z", "23:59:59Z", ("whole",)),
        ("23:59:59.000001Z", "23:59:59.999Z", ("last", "part")),
        ("23:59:59.001Z", "23:59:59.998999Z", ("part",)),
    ):
        page: Final = gateway.get(
            "/guardrails/usage/logs",
            {"guardrail_id": marker, "start_date": f"{DAY}T{lower}", "end_date": f"{DAY}T{upper}"},
        )
        assert _ids(page) == tuple(marker + label for label in labels)
        assert page["total"] == len(labels)


@pytest.mark.parametrize(("facet", "prefix"), (("users", "user_"), ("end_users", "end_")))
def test_spend_facets_page_only_identities_in_the_exact_window(
    gateway: Gateway, marker: str, facet: str, prefix: str
) -> None:
    path: Final = f"/management/v1/spend_logs/{facet}"
    params: Final = {
        "q": marker,
        "filter[startTime][gte]": f"{DAY}T23:59:59.000001Z",
        "filter[startTime][lte]": f"{DAY}T23:59:59.999Z",
        "page_size": "1",
    }
    for page, expected in enumerate(("last", "part"), 1):
        result: Final = gateway.get(path, {**params, "page": str(page)})
        assert result["data"] == [marker + prefix + expected]
        assert object_value(result["meta"])["has_more"] is (page == 1)


def test_guardrail_actions_filter_before_pagination_and_count(gateway: Gateway, marker: str) -> None:
    for selector in ("guardrail_id", "policy_id"):
        for page, labels in ((1, ("part",)), (2, ("start",)), (3, ())):
            result: Final = gateway.get(
                "/guardrails/usage/logs", {selector: marker, "action": "flagged", "page_size": "1", "page": str(page)}
            )
            assert _ids(result) == tuple(marker + label for label in labels)
            assert result["total"] == 2


def test_action_pages_match_the_displayed_verdict_for_each_run(gateway: Gateway, marker: str) -> None:
    write_rows(
        """UPDATE "LiteLLM_SpendLogs" SET metadata = CASE
               WHEN request_id = model || 'prev' THEN to_jsonb('invalid'::text)
               WHEN request_id = model || 'start' THEN to_jsonb(metadata::text)
               ELSE jsonb_build_object('guardrail_information', jsonb_build_array(
                   jsonb_build_object('guardrail_id', 'other', 'guardrail_status', 'blocked'),
                   jsonb_build_object('guardrail_name', model, 'guardrail_status',
                       CASE WHEN request_id = model || 'next' THEN 'not_run' ELSE 'success' END),
                   jsonb_build_object('guardrail_id', model, 'guardrail_status', CASE
                       WHEN request_id = model || 'whole' THEN 'guardrail_intervened'
                       WHEN request_id = model || 'part' THEN 'guardrail_FLAGGED'
                       WHEN request_id = model || 'last' THEN 'error'
                       ELSE 'not_run' END, 'guardrail_response', 'review')))
               END WHERE model = %s""",
        (marker,),
        database_url=gateway.database_url,
    )
    params: Final = {"guardrail_id": marker}
    route: Final = "/guardrails/usage/logs"
    rows: Final = tuple(object_value(row) for row in list_value(gateway.get(route, params)["logs"]))
    assert tuple(row["action"] for row in rows) == ("not_run", "flagged", "flagged", "blocked", "flagged", "passed")
    for action in ("blocked", "passed", "flagged", "not_run", "unknown"):
        expected: Final = tuple(row for row in rows if row["action"] == action)
        result: Final = gateway.get(route, {**params, "action": action})
        assert tuple(list_value(result["logs"])) == expected
        assert result["total"] == len(expected)
