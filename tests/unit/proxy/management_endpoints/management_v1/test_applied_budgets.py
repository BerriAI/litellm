from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.list_api.common import ManagementProblem, problem_response
from litellm.proxy.management_endpoints.management_v1 import router
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX

app = FastAPI()


@app.exception_handler(ManagementProblem)
async def management_problem_exception_handler(request: Request, exc: ManagementProblem):
    return problem_response(exc.problem)


app.include_router(router)
client = TestClient(app)

APPLIED_PATH = f"{MANAGEMENT_V1_PREFIX}/applied-budgets"
ALL_TYPES = ["key", "user", "customer", "organization", "team", "team_member", "project", "tag"]


def _row(entity_type: str, entity_id: str, **overrides: Any) -> dict[str, Any]:
    return {
        "entity_type": entity_type,
        "entity_id": entity_id,
        "entity_name": None,
        "parent_id": None,
        "budget_id": "tpl-1",
        "spend": 1.5,
        "max_budget": 10.0,
        "tpm_limit": 1000,
        "rpm_limit": 10,
        "budget_duration": "30d",
        "budget_reset_at": None,
        **overrides,
    }


@pytest.fixture
def query_raw(monkeypatch):
    mock = AsyncMock(return_value=[])
    prisma_client = MagicMock()
    transaction = MagicMock(query_raw=mock, execute_raw=AsyncMock())
    prisma_client.read_db.tx.return_value.__aenter__ = AsyncMock(return_value=transaction)
    prisma_client.read_db.tx.return_value.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    return mock


@pytest.fixture
def as_role():
    def set_role(role: LitellmUserRoles) -> None:
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="u", user_role=role)

    set_role(LitellmUserRoles.PROXY_ADMIN)
    yield set_role
    app.dependency_overrides.clear()


def _get(path: str = APPLIED_PATH, query: str = ""):
    return client.get(f"{path}?{query}" if query else path, headers={"Authorization": "Bearer k"})


def _branch_types(sql: str) -> list[str]:
    return [t for t in ALL_TYPES if f"'{t}' AS entity_type" in sql]


def test_lists_one_row_per_entity_with_its_limits_and_spend(query_raw, as_role):
    rows = [
        _row("key", "hashed-1", entity_name="ci-key", budget_id=None, max_budget=40.0),
        _row("team_member", "user-1:team-1", entity_name="user-1", parent_id="team-1"),
    ]
    query_raw.side_effect = [[{"entity_type": "key", "count": 1}, {"entity_type": "team_member", "count": 1}], rows]

    response = _get()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data"] == rows
    assert body["meta"] == {"total_count": 2, "page": 1, "page_size": 50, "total_pages": 1}


def test_all_types_are_read_when_no_type_is_filtered(query_raw, as_role):
    query_raw.side_effect = [[{"entity_type": "key", "count": 1}], [_row("key", "k")]]

    _get()

    assert _branch_types(query_raw.call_args_list[1].args[0]) == ALL_TYPES


def test_a_type_filter_reads_only_that_types_table(query_raw, as_role):
    query_raw.side_effect = [[{"entity_type": "customer", "count": 1}], [_row("customer", "c-1")]]

    _get(query="filter[entity_type][in]=customer")

    count_sql, select_sql = (call.args[0] for call in query_raw.call_args_list)
    assert _branch_types(count_sql) == ["customer"]
    assert _branch_types(select_sql) == ["customer"]
    assert "LiteLLM_VerificationToken" not in select_sql


def test_each_table_is_cut_to_the_requested_window_before_the_union(query_raw, as_role):
    query_raw.side_effect = [[{"entity_type": "key", "count": 500}], [_row("key", "k")]]

    _get(query="page=3&page_size=25")

    sql, *params = query_raw.call_args_list[1].args
    assert sql.count('ORDER BY "entity_id" ASC LIMIT $1)') == len(ALL_TYPES)
    assert sql.endswith("LIMIT $3 OFFSET $2")
    assert params == [75, 50, 25]


def test_q_is_bound_not_interpolated_and_searches_id_name_and_template(query_raw, as_role):
    query_raw.side_effect = [[{"entity_type": "key", "count": 1}], [_row("key", "k")]]

    _get(query="q=acme'%3B--&filter[entity_type][in]=key")

    sql, *params = query_raw.call_args_list[1].args
    assert "acme" not in sql
    assert params[0] == "%acme';--%"
    assert all(f'"{column}"' in sql for column in ("entity_id", "entity_name", "budget_id"))


def test_rejects_an_unknown_entity_type_filter_operator(query_raw, as_role):
    response = _get(query="filter[entity_type][eq]=key")

    assert response.status_code == 400, response.text
    query_raw.assert_not_called()


def test_counts_reports_each_type(query_raw, as_role):
    query_raw.return_value = [{"entity_type": "key", "count": 3}, {"entity_type": "tag", "count": 0}]

    response = _get(f"{APPLIED_PATH}/counts")

    assert response.status_code == 200, response.text
    assert response.json() == {"counts": {"key": 3, "tag": 0}}
    assert _branch_types(query_raw.call_args.args[0]) == ALL_TYPES


@pytest.mark.parametrize("path", [APPLIED_PATH, f"{APPLIED_PATH}/counts"])
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY])
def test_refuses_a_caller_without_admin_view(query_raw, as_role, path, role):
    as_role(role)

    response = _get(path)

    assert response.status_code == 403, response.text
    query_raw.assert_not_called()


@pytest.mark.parametrize("path", [APPLIED_PATH, f"{APPLIED_PATH}/counts"])
def test_an_admin_viewer_may_read(query_raw, as_role, path):
    as_role(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    query_raw.return_value = []

    assert _get(path).status_code == 200


@pytest.mark.parametrize("path", [APPLIED_PATH, f"{APPLIED_PATH}/counts"])
def test_responses_are_not_stored_by_caches(query_raw, as_role, path):
    assert _get(path).headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path", [APPLIED_PATH, f"{APPLIED_PATH}/counts"])
def test_a_grant_on_the_template_route_does_not_reach_applied_budgets(path):
    assert not RouteChecks._route_matches_allowed_route(route=path, allowed_route=f"{MANAGEMENT_V1_PREFIX}/budgets")


@pytest.mark.parametrize("path", [APPLIED_PATH, f"{APPLIED_PATH}/counts"])
def test_dashboard_login_keys_are_left_out_but_keys_without_a_team_stay(query_raw, as_role, path):
    _get(path, "filter[entity_type][in]=key")

    assert "e.team_id IS DISTINCT FROM 'litellm-dashboard'" in query_raw.await_args.args[0]
