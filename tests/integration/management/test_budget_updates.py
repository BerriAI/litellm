from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.client import Gateway, Scenario, object_value, string_value
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.process import owned_proxy

pytestmark: Final = pytest.mark.shares_worker_state


def _persisted_reset_at(budget_id: str) -> datetime:
    rows: Final = read_rows(
        'SELECT budget_reset_at::text AS reset_at FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (budget_id,)
    )
    assert len(rows) == 1, rows
    reset_at: Final = datetime.fromisoformat(string_value(rows[0]["reset_at"]))
    return reset_at if reset_at.tzinfo is not None else reset_at.replace(tzinfo=timezone.utc)


@pytest.mark.covers("mgmt.budget.update.duration_change_recomputes_reset_at")
def test_shortening_budget_duration_moves_reset_at_onto_the_new_schedule(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        budget_id: Final = scenario.budget(max_budget=10.0, budget_duration="10d")
        ten_day_reset_at: Final = _persisted_reset_at(budget_id)
        before: Final = datetime.now(timezone.utc)
        response: Final = gateway.request("POST", "/budget/update", {"budget_id": budget_id, "budget_duration": "1d"})
        assert response.status_code == 200, response.text
        updated: Final = _persisted_reset_at(budget_id)
        assert updated < ten_day_reset_at, f"{updated} not before {ten_day_reset_at}"
        assert before < updated <= before + timedelta(days=1, minutes=5), f"{updated} not within 1d of {before}"


BUDGET_COLUMNS: Final = (
    "budget_id, name, max_budget, soft_budget, max_parallel_requests, tpm_limit, rpm_limit, tpd_limit, "
    "model_max_budget, model_tpm_limit, model_rpm_limit, budget_duration, budget_limits, cap_policy, "
    "budget_reset_count, allowed_models, temp_budget_increase, temp_budget_expiry, created_by, updated_by"
)
VOLATILE_INFO_FIELDS: Final = frozenset({"created_at", "updated_at", "budget_reset_at"})
UNLOADED_RELATIONS: Final[dict[str, JsonValue]] = dict.fromkeys(
    (
        "apps",
        "app_groups",
        "app_group_org_budgets",
        "app_default_tiers",
        "app_default_members",
        "app_org_tiers",
        "app_org_budgets",
        "app_member_budgets",
        "app_org_overrides",
        "app_org_members",
        "app_member_overrides",
        "customer_organization_defaults",
        "customer_organizations",
        "customer_teams",
        "customer_members",
        "customer_member_overrides",
        "customer_team_overrides",
        "organization",
        "projects",
        "keys",
        "end_users",
        "tags",
        "model_access_groups",
        "team_membership",
        "organization_membership",
    )
)


def _budget_row(budget_id: str) -> dict[str, JsonValue]:
    rows: Final = read_rows(
        f'SELECT {BUDGET_COLUMNS}, budget_reset_at::text AS reset_at FROM "LiteLLM_BudgetTable" WHERE budget_id = %s',
        (budget_id,),
    )
    assert len(rows) == 1, rows
    return rows[0]


def _budget_info(gateway: Gateway, budget_id: str) -> dict[str, JsonValue]:
    response: Final = gateway.request("POST", "/budget/info", {"budgets": [budget_id]})
    assert response.status_code == 200, response.text
    entries: Final = TypeAdapter(list[dict[str, JsonValue]]).validate_json(response.content)
    assert len(entries) == 1, entries
    return entries[0]


def _reset_at(value: JsonValue) -> datetime | None:
    if value is None:
        return None
    parsed: Final = datetime.fromisoformat(string_value(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _assert_budget(
    gateway: Gateway,
    budget_id: str,
    expected: dict[str, JsonValue],
    reset_after: datetime | None,
    reset_within: timedelta,
) -> None:
    row: Final = _budget_row(budget_id)
    reset_at: Final = _reset_at(row.pop("reset_at"))
    assert row == expected, row
    info: Final = _budget_info(gateway, budget_id)
    assert {name: value for name, value in info.items() if name not in VOLATILE_INFO_FIELDS} == {
        **expected,
        **UNLOADED_RELATIONS,
    }, info
    assert VOLATILE_INFO_FIELDS <= info.keys(), info
    assert _reset_at(info["budget_reset_at"]) == reset_at, info
    if reset_after is None:
        assert reset_at is None, row
    else:
        assert reset_at is not None and reset_after < reset_at <= reset_after + reset_within, (reset_at, reset_after)


def _update(gateway: Gateway, body: dict[str, JsonValue]) -> None:
    response: Final = gateway.request("POST", "/budget/update", body)
    assert response.status_code == 200, response.text


def test_partial_update_keeps_sibling_budget_fields(gateway: Gateway) -> None:
    model_budget: Final[dict[str, JsonValue]] = {"openai/gpt-4o-mini": {"max_budget": 1, "budget_duration": "1d"}}
    with gateway.scenario() as scenario:
        created_at: Final = datetime.now(timezone.utc)
        budget_id: Final = scenario.budget(
            max_budget=10.0,
            soft_budget=5.0,
            tpm_limit=1000,
            rpm_limit=60,
            tpd_limit=100000,
            model_max_budget=model_budget,
            budget_duration="30d",
        )
        creator: Final = string_value(_budget_row(budget_id)["created_by"])
        expected: Final[dict[str, JsonValue]] = {
            "budget_id": budget_id,
            "name": None,
            "max_budget": 10.0,
            "soft_budget": 5.0,
            "max_parallel_requests": None,
            "tpm_limit": 1000,
            "rpm_limit": 60,
            "tpd_limit": 100000,
            "model_max_budget": {"openai/gpt-4o-mini": {"max_budget": 1.0, "budget_duration": "1d"}},
            "model_tpm_limit": None,
            "model_rpm_limit": None,
            "budget_duration": "30d",
            "budget_limits": None,
            "cap_policy": None,
            "budget_reset_count": 0,
            "allowed_models": [],
            "temp_budget_increase": None,
            "temp_budget_expiry": None,
            "created_by": creator,
            "updated_by": creator,
        }
        _assert_budget(gateway, budget_id, expected, created_at, timedelta(days=31, minutes=5))

        before_partial: Final = datetime.now(timezone.utc)
        _update(gateway, {"budget_id": budget_id, "max_budget": 20.0})
        expected["max_budget"] = 20.0
        _assert_budget(gateway, budget_id, expected, created_at, timedelta(days=31, minutes=5))

        _update(
            gateway,
            {
                "budget_id": budget_id,
                "model_max_budget": {"openai/gpt-4o-mini": {"max_budget": 2, "budget_duration": "1d"}},
            },
        )
        expected["model_max_budget"] = {"openai/gpt-4o-mini": {"max_budget": 2.0, "budget_duration": "1d"}}
        _assert_budget(gateway, budget_id, expected, created_at, timedelta(days=31, minutes=5))

        _update(gateway, {"budget_id": budget_id, "soft_budget": None})
        expected["soft_budget"] = None
        _assert_budget(gateway, budget_id, expected, created_at, timedelta(days=31, minutes=5))

        before_hourly: Final = datetime.now(timezone.utc)
        _update(gateway, {"budget_id": budget_id, "budget_duration": "1h"})
        expected["budget_duration"] = "1h"
        _assert_budget(gateway, budget_id, expected, before_hourly, timedelta(hours=1, minutes=5))
        assert before_partial <= before_hourly

        _update(gateway, {"budget_id": budget_id, "budget_duration": None})
        expected["budget_duration"] = None
        _assert_budget(gateway, budget_id, expected, None, timedelta())

        pinned: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
        _update(gateway, {"budget_id": budget_id, "budget_duration": None, "budget_reset_at": pinned.isoformat()})
        _assert_budget(gateway, budget_id, expected, pinned - timedelta(microseconds=1), timedelta(microseconds=1))

        rejected: Final = gateway.request(
            "POST",
            "/budget/update",
            {"budget_id": budget_id, "model_max_budget": {"openai/gpt-4o-mini": {"max_budget": "lots"}}},
        )
        assert rejected.status_code == 422, rejected.text
        assert rejected.json() == {
            "detail": [
                {
                    "type": "float_parsing",
                    "loc": ["body", "model_max_budget", "openai/gpt-4o-mini", "max_budget"],
                    "msg": "Input should be a valid number, unable to parse string as a number",
                }
            ]
        }, rejected.text
        _assert_budget(gateway, budget_id, expected, pinned - timedelta(microseconds=1), timedelta(microseconds=1))


def test_model_max_budget_update_is_refused_by_the_handler_without_a_license(gateway: Gateway, tmp_path: Path) -> None:
    model_budget: Final[dict[str, JsonValue]] = {"openai/gpt-4o-mini": {"max_budget": 1, "budget_duration": "1d"}}
    with gateway.scenario() as scenario:
        budget_id: Final = scenario.budget(max_budget=10.0, model_max_budget=model_budget)
        before: Final = _budget_row(budget_id)
        with owned_proxy(gateway, tmp_path, {}, remove_environment=("LITELLM_LICENSE",)) as unlicensed:
            rejected: Final = unlicensed.request(
                "POST",
                "/budget/update",
                {"budget_id": budget_id, "model_max_budget": {"openai/gpt-4o-mini": {"max_budget": 2}}},
            )
            assert rejected.status_code == 400, rejected.text
            assert rejected.json() == {
                "detail": {
                    "error": "Invalid model_max_budget: You must have an enterprise license to set model_max_budget. "
                    "You must be a LiteLLM Enterprise user to use this feature. If you have a license please set "
                    "`LITELLM_LICENSE` in your env. Get a 7 day trial key here: https://www.litellm.ai/enterprise#trial. "
                    "\nPricing: https://www.litellm.ai/#pricing. Example of valid model_max_budget: "
                    "https://docs.litellm.ai/docs/proxy/users"
                }
            }, rejected.text
            assert _budget_row(budget_id) == before
            served: Final = unlicensed.request("POST", "/budget/update", {"budget_id": budget_id, "max_budget": 20.0})
            assert served.status_code == 200, served.text
            assert _budget_row(budget_id) == {**before, "max_budget": 20.0}


def _team_metadata(gateway: Gateway, team_id: str) -> dict[str, object]:
    info: Final = object_value(gateway.get("/team/info", params={"team_id": team_id})["team_info"])
    return dict(object_value(info["metadata"]))


def test_team_takes_a_new_member_budget_after_its_member_budget_is_deleted(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team(team_member_budget=10.0, metadata={"cost_center": "kept"})
        untouched_team_id: Final = scenario.team(team_member_budget=5.0)
        deleted_budget_id: Final = string_value(_team_metadata(gateway, team_id)["team_member_budget_id"])
        untouched_metadata: Final = _team_metadata(gateway, untouched_team_id)

        deleted: Final = gateway.request("POST", "/budget/delete", {"id": deleted_budget_id})
        assert deleted.status_code == 200, deleted.text
        assert _team_metadata(gateway, team_id) == {"cost_center": "kept"}
        assert _team_metadata(gateway, untouched_team_id) == untouched_metadata

        updated: Final = gateway.request("POST", "/team/update", {"team_id": team_id, "team_member_budget": 20.0})
        assert updated.status_code == 200, updated.text
        new_budget_id: Final = string_value(_team_metadata(gateway, team_id)["team_member_budget_id"])
        assert new_budget_id != deleted_budget_id
        scenario.cleanups.callback(scenario.delete_budget, new_budget_id)
        assert gateway.rows('SELECT max_budget FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (new_budget_id,)) == [
            {"max_budget": 20.0}
        ]


def test_team_whose_metadata_names_a_missing_member_budget_takes_a_new_one(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team(metadata={"cost_center": "kept"})
        write_rows(
            """UPDATE "LiteLLM_TeamTable" SET metadata = metadata || '{"team_member_budget_id": "missing-budget"}'
            WHERE team_id = %s""",
            (team_id,),
        )

        updated: Final = gateway.request("POST", "/team/update", {"team_id": team_id, "team_member_budget": 20.0})
        assert updated.status_code == 200, updated.text
        metadata: Final = _team_metadata(gateway, team_id)
        new_budget_id: Final = string_value(metadata["team_member_budget_id"])
        scenario.cleanups.callback(scenario.delete_budget, new_budget_id)
        assert metadata == {"cost_center": "kept", "team_member_budget_id": new_budget_id}
        assert gateway.rows('SELECT max_budget FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (new_budget_id,)) == [
            {"max_budget": 20.0}
        ]


def _customer_on_budget(scenario: Scenario, budget_id: str) -> str:
    customer: Final = f"integration-customer-{uuid4().hex}"
    scenario.gateway.post("/customer/new", {"user_id": customer, "budget_id": budget_id})
    scenario.cleanups.callback(scenario.gateway.post, "/customer/delete", {"user_ids": [customer]})
    return customer


def _tag_on_budget(scenario: Scenario, budget_id: str) -> str:
    tag: Final = f"integration-tag-{uuid4().hex}"
    scenario.gateway.post("/tag/new", {"name": tag, "budget_id": budget_id})
    scenario.cleanups.callback(scenario.gateway.post, "/tag/delete", {"name": tag})
    return tag


def _organization_on_budget(scenario: Scenario, budget_id: str) -> str:
    created: Final = scenario.gateway.post(
        "/organization/new", {"organization_alias": f"integration-{uuid4().hex}", "budget_id": budget_id}
    )
    organization_id: Final = string_value(created["organization_id"])
    scenario.cleanups.callback(
        scenario.gateway.request, "DELETE", "/organization/delete", {"organization_ids": [organization_id]}
    )
    return organization_id


_CUSTOMER_LIMITS: Final = (
    'SELECT b.budget_id, b.max_budget, b.rpm_limit FROM "LiteLLM_EndUserTable" e '
    'JOIN "LiteLLM_BudgetTable" b USING (budget_id) WHERE e.user_id = %s'
)
_TAG_LIMITS: Final = (
    'SELECT b.budget_id, b.max_budget, b.rpm_limit FROM "LiteLLM_TagTable" t '
    'JOIN "LiteLLM_BudgetTable" b USING (budget_id) WHERE t.tag_name = %s'
)
_ORGANIZATION_LIMITS: Final = (
    'SELECT b.budget_id, b.max_budget, b.rpm_limit FROM "LiteLLM_OrganizationTable" o '
    'JOIN "LiteLLM_BudgetTable" b USING (budget_id) WHERE o.organization_id = %s'
)


@pytest.mark.parametrize(
    ("attach", "method", "path", "id_field", "limits_sql"),
    [
        (_customer_on_budget, "POST", "/customer/update", "user_id", _CUSTOMER_LIMITS),
        (_tag_on_budget, "POST", "/tag/update", "name", _TAG_LIMITS),
        (_organization_on_budget, "PATCH", "/organization/update", "organization_id", _ORGANIZATION_LIMITS),
    ],
    ids=["customer", "tag", "organization"],
)
def test_raising_one_holders_max_budget_leaves_others_on_the_same_budget_alone(
    gateway: Gateway,
    attach: Callable[[Scenario, str], str],
    method: str,
    path: str,
    id_field: str,
    limits_sql: str,
) -> None:
    with gateway.scenario() as scenario:
        tier: Final = scenario.budget(max_budget=0.03, rpm_limit=7)
        raised: Final = attach(scenario, tier)
        neighbor: Final = attach(scenario, tier)
        on_tier: Final = {"budget_id": tier, "max_budget": 0.03, "rpm_limit": 7}

        unchanged: Final = gateway.request(method, path, {id_field: raised, "max_budget": 0.03})
        assert unchanged.status_code == 200, unchanged.text
        assert read_rows(limits_sql, (raised,)) == [on_tier]

        updated: Final = gateway.request(method, path, {id_field: raised, "max_budget": 100})
        assert updated.status_code == 200, updated.text
        own: Final = read_rows(limits_sql, (raised,))
        assert [(row["max_budget"], row["rpm_limit"]) for row in own] == [(100, 7)]
        assert read_rows(limits_sql, (neighbor,)) == [on_tier]

        again: Final = gateway.request(method, path, {id_field: raised, "max_budget": 200})
        assert again.status_code == 200, again.text
        assert read_rows(limits_sql, (raised,)) == [{**own[0], "max_budget": 200}]


def test_naming_a_shared_tier_with_a_limit_again_keeps_the_copy_the_first_call_made(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        tier: Final = scenario.budget(max_budget=0.03, rpm_limit=7)
        customer: Final = _customer_on_budget(scenario, tier)
        _customer_on_budget(scenario, tier)
        request: Final = {"user_id": customer, "budget_id": tier, "max_budget": 50}

        gateway.post("/customer/update", request)
        own: Final = read_rows(_CUSTOMER_LIMITS, (customer,))
        assert [(row["max_budget"], row["rpm_limit"]) for row in own] == [(50, 7)]
        assert own[0]["budget_id"] != tier

        gateway.post("/customer/update", request)
        assert read_rows(_CUSTOMER_LIMITS, (customer,)) == own


@pytest.mark.parametrize("named_in", ["key", "nowhere"])
def test_a_budget_a_key_names_for_its_end_users_is_copied_not_edited(gateway: Gateway, named_in: str) -> None:
    with gateway.scenario() as scenario:
        budget: Final = scenario.budget(max_budget=0.03)
        if named_in == "key":
            scenario.key(end_user_budget_id=budget)
        customer: Final = _customer_on_budget(scenario, budget)

        gateway.post("/customer/update", {"user_id": customer, "max_budget": 50})

        own: Final = read_rows(_CUSTOMER_LIMITS, (customer,))
        assert own[0]["max_budget"] == 50
        assert (own[0]["budget_id"] == budget) is (named_in == "nowhere")


def test_changing_one_keys_soft_budget_leaves_other_keys_on_the_same_budget_alone(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        tier: Final = scenario.budget(max_budget=10, soft_budget=5)
        changed: Final = scenario.key(budget_id=tier)
        neighbor: Final = scenario.key(budget_id=tier)
        gateway.post("/key/update", {"key": changed, "soft_budget": 1})

        def limits(key: str) -> tuple[JsonValue, JsonValue]:
            info: Final = object_value(gateway.get("/key/info", {"key": key})["info"])
            budget: Final = object_value(info["litellm_budget_table"])
            return budget["max_budget"], budget["soft_budget"]

        assert limits(changed) == (10, 1)
        assert limits(neighbor) == (10, 5)
