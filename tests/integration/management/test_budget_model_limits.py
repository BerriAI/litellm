import uuid
from typing import Final

import pytest
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.client import Gateway, object_value
from tests.integration._support.database import read_rows, write_rows

pytestmark: Final = pytest.mark.shares_worker_state

_JSON_OBJECTS: Final = TypeAdapter(list[dict[str, JsonValue]])


def _budget_columns(budget_id: str) -> dict[str, JsonValue]:
    rows: Final = read_rows(
        'SELECT model_tpm_limit, model_rpm_limit FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (budget_id,)
    )
    assert len(rows) == 1, rows
    return rows[0]


def _budget_info(gateway: Gateway, budget_id: str) -> dict[str, JsonValue]:
    response: Final = gateway.request("POST", "/budget/info", {"budgets": [budget_id]})
    assert response.status_code == 200, response.text
    entries: Final = _JSON_OBJECTS.validate_json(response.content)
    assert len(entries) == 1, entries
    return entries[0]


def test_budget_stores_and_returns_per_model_tpm_and_rpm_limits(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        budget_id: Final = scenario.budget(model_tpm_limit={"gpt-4o": 400000}, model_rpm_limit={"gpt-4o": 200})

        info: Final = _budget_info(gateway, budget_id)
        assert info["model_tpm_limit"] == {"gpt-4o": 400000}, info
        assert info["model_rpm_limit"] == {"gpt-4o": 200}, info
        row: Final = _budget_columns(budget_id)
        assert row == {"model_tpm_limit": {"gpt-4o": 400000}, "model_rpm_limit": {"gpt-4o": 200}}, row

        response: Final = gateway.request(
            "POST", "/budget/update", {"budget_id": budget_id, "model_tpm_limit": {"gpt-4o": 100000, "gpt-4o-mini": 50}}
        )
        assert response.status_code == 200, response.text
        updated: Final = _budget_columns(budget_id)
        assert updated == {
            "model_tpm_limit": {"gpt-4o": 100000, "gpt-4o-mini": 50},
            "model_rpm_limit": {"gpt-4o": 200},
        }, updated


def test_customer_created_with_inline_per_model_limits_gets_a_budget_that_carries_them(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        customer: Final = f"integration-customer-{uuid.uuid4().hex}"
        created: Final = gateway.post(
            "/customer/new",
            {"user_id": customer, "model_tpm_limit": {"gpt-4o": 400000}, "model_rpm_limit": {"gpt-4o": 200}},
        )
        scenario.cleanups.callback(gateway.post, "/customer/delete", {"user_ids": [customer]})
        budget_id: Final = created["budget_id"]
        assert isinstance(budget_id, str) and budget_id, created
        scenario.cleanups.callback(scenario.delete_budget, budget_id)

        response: Final = gateway.request("GET", f"/customer/info?end_user_id={customer}", None)
        assert response.status_code == 200, response.text
        budget: Final = object_value(
            TypeAdapter(dict[str, JsonValue]).validate_json(response.content)["litellm_budget_table"]
        )
        assert budget["model_tpm_limit"] == {"gpt-4o": 400000}, budget
        assert budget["model_rpm_limit"] == {"gpt-4o": 200}, budget


@pytest.mark.parametrize("field", ["model_tpm_limit", "model_rpm_limit"])
def test_budget_rejects_a_negative_per_model_limit(gateway: Gateway, field: str) -> None:
    budget_id: Final = f"integration-budget-{uuid.uuid4().hex}"
    response: Final = gateway.request("POST", "/budget/new", {"budget_id": budget_id, field: {"gpt-4o": -1}})
    assert response.status_code == 422, response.text
    assert read_rows('SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (budget_id,)) == []


def test_budget_list_pages_shared_budgets_and_never_lists_the_rules_one_entity_owns(gateway: Gateway) -> None:
    run: Final = uuid.uuid4().hex
    shared: Final = [f"integration-{run}-{at}" for at in range(3)]
    owned: Final = [f"applied-own:key:{run}", f"applied-window:user:{run}:1d"]
    with gateway.scenario() as scenario:
        for budget_id in (*shared, *owned):
            write_rows(
                """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by, updated_at)
                   VALUES (%s, 1, 'integration', 'integration', NOW())""",
                (budget_id,),
            )
            scenario.cleanups.callback(
                write_rows, 'DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (budget_id,)
            )

        complete: Final = gateway.request("GET", "/budget/list", None)
        paged: Final = gateway.request("GET", "/budget/list?page=1&page_size=500", None)

        assert complete.status_code == 200, complete.text
        assert paged.status_code == 200, paged.text
        listed: Final = [row["budget_id"] for row in complete.json()]
        page: Final = paged.json()
        assert sorted(budget_id for budget_id in listed if run in budget_id) == shared, listed
        assert [row["budget_id"] for row in page["budgets"] if run in row["budget_id"]] == shared, page
        assert (page["total"], page["page"], page["page_size"]) == (len(listed), 1, 500), page
        dashboard: Final = gateway.request("GET", f"/management/v1/budgets?q={run}", None)
        assert dashboard.status_code == 200, dashboard.text
        assert sorted(row["budget_id"] for row in dashboard.json()["data"]) == shared, dashboard.text
        assert dashboard.json()["meta"]["total_count"] == len(shared), dashboard.text
