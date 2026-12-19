import asyncio
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy._types import (
    BlockUsers,
    BudgetWriteRequest,
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    LitellmUserRoles,
    ProxyException,
)
from litellm.proxy.auth.auth_checks import check_end_user_budget
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.management_endpoints.customer_endpoints import _should_update_field, router, unblock_user
from litellm.types.proxy.management_endpoints.common_daily_activity import (
    SpendAnalyticsPaginatedResponse,
)
from litellm.types.proxy.management_endpoints.customer_endpoints import (
    BlockUsersResponse,
    CustomerResponse,
    DeleteCustomersResponse,
    UnblockUsersResponse,
)
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

app = FastAPI()


@app.exception_handler(ProxyException)
async def openai_exception_handler(request: Request, exc: ProxyException):
    headers = exc.headers
    error_dict = exc.to_dict()
    return JSONResponse(
        status_code=(int(exc.code) if exc.code else status.HTTP_500_INTERNAL_SERVER_ERROR),
        content={"error": error_dict},
        headers=headers,
    )


app.include_router(router)
client = TestClient(app)


@pytest.mark.parametrize(
    ("field", "value", "sent_fields", "expected"),
    (
        ("models", None, frozenset({"models"}), False),
        ("blocked", False, frozenset({"blocked"}), True),
        ("blocked", False, frozenset(), False),
        ("models", [], frozenset({"models"}), True),
        ("models", [], frozenset(), False),
        ("metadata", {}, frozenset({"metadata"}), False),
        ("object_permission", {"mcp_servers": ["s1"]}, frozenset(), True),
        ("object_permission", {"mcp_servers": ["s1"]}, frozenset({"object_permission"}), True),
        ("metadata", ["m1"], frozenset(), True),
        ("models", ["m1"], frozenset(), True),
        ("max_budget", 0, frozenset({"max_budget"}), False),
        ("max_budget", 5.0, frozenset(), True),
        ("alias", "a", frozenset(), True),
    ),
    ids=(
        "null-models",
        "explicit-false",
        "omitted-false",
        "clear-models",
        "omitted-empty-models",
        "empty-metadata",
        "nonempty-object-permission-omitted",
        "nonempty-object-permission-sent",
        "nonempty-list-other-field",
        "nonempty-models",
        "zero-budget",
        "nonzero-budget",
        "alias",
    ),
)
def test_should_update_field(
    field: str,
    value: object,
    sent_fields: frozenset[str],
    expected: bool,
) -> None:
    assert _should_update_field(field, value, sent_fields) is expected


@pytest.fixture
def mock_prisma_client():
    with patch("litellm.proxy.proxy_server.prisma_client") as mock:
        mock.writer_db = mock.db
        mock.db.litellm_budgettable.find_unique = AsyncMock(return_value=LiteLLM_BudgetTable(budget_id="existing"))
        yield mock


@pytest.fixture
def mock_user_api_key_auth():
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        yield
    finally:
        app.dependency_overrides = original_overrides


@pytest.mark.parametrize("path", ("/customer/new", "/customer/update"))
def test_customer_rejects_an_attached_budget_with_windows(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: object,
    path: str,
) -> None:
    mock_prisma_client.db.litellm_budgettable.find_unique.return_value = BudgetWriteRequest.model_validate(
        {
            "budget_id": "combined",
            "budget_limits": [{"budget_duration": "1mo", "max_budget": 0}],
        }
    )
    response: Final = client.post(path, json={"user_id": "customer", "budget_id": "combined"})
    assert response.status_code == 400, response.text


def test_update_customer_success(mock_prisma_client, mock_user_api_key_auth):
    # Mock the database responses
    mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", alias="Test User", blocked=False)
    updated_mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", alias="Updated Test User", blocked=False)

    # Mock the find_first response
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=mock_end_user)

    # Mock the update response
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=updated_mock_end_user)

    # Test data
    test_data = {"user_id": "test-user-1", "alias": "Updated Test User"}

    # Make the request
    response = client.post("/customer/update", json=test_data, headers={"Authorization": "Bearer test-key"})

    # Assert response
    assert response.status_code == 200
    assert response.json()["user_id"] == "test-user-1"
    assert response.json()["alias"] == "Updated Test User"


def test_update_customer_unblock(mock_prisma_client, mock_user_api_key_auth):
    mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", blocked=True)
    updated_mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", blocked=False)

    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=mock_end_user)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=updated_mock_end_user)

    response = client.post(
        "/customer/update",
        json={"user_id": "test-user-1", "blocked": False},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    assert response.json()["blocked"] is False
    update_mock = mock_prisma_client.db.litellm_endusertable.update
    update_mock.assert_called_once()
    assert update_mock.call_args.kwargs["data"]["blocked"] is False


def test_update_customer_keeps_blocked_when_omitted(mock_prisma_client, mock_user_api_key_auth):
    """
    Regression test: updating a blocked customer without supplying `blocked`
    must NOT reset it to unblocked. `blocked=False` is the model default and
    should only be applied when explicitly provided by the caller.
    """
    mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", blocked=True)
    updated_mock_end_user = LiteLLM_EndUserTable(user_id="test-user-1", blocked=True)

    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=mock_end_user)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=updated_mock_end_user)

    response = client.post(
        "/customer/update",
        json={"user_id": "test-user-1", "alias": "Updated Test User"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    update_mock = mock_prisma_client.db.litellm_endusertable.update
    update_mock.assert_called_once()
    assert "blocked" not in update_mock.call_args.kwargs["data"]


def test_update_customer_not_found(mock_prisma_client, mock_user_api_key_auth):
    """
    Test that update_end_user raises a 404 ProxyException when user_id does not exist.
    """
    # Mock the database response to return None (user not found)
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=None)

    # Test data
    test_data = {"user_id": "non-existent-user", "alias": "Test User"}

    # Make the request
    response = client.post(
        "/customer/update",
        json=test_data,
        headers={"Authorization": "Bearer test-key"},
    )

    # Assert response
    assert response.status_code == 404
    response_json = response.json()
    assert "error" in response_json
    assert response_json["error"]["message"] == "End User Id=non-existent-user does not exist in db"
    assert response_json["error"]["type"] == "not_found"
    assert response_json["error"]["param"] == "user_id"
    assert response_json["error"]["code"] == "404"


def test_info_customer_not_found(mock_prisma_client, mock_user_api_key_auth):
    """
    Test that end_user_info raises a 404 ProxyException when end_user_id does not exist.
    """
    # Mock the database response to return None (user not found)
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=None)

    # Make the request
    response = client.get(
        "/customer/info?end_user_id=non-existent-user",
        headers={"Authorization": "Bearer test-key"},
    )

    # Assert response
    assert response.status_code == 404
    response_json = response.json()
    assert "error" in response_json
    assert response_json["error"]["message"] == "End User Id=non-existent-user does not exist in db"
    assert response_json["error"]["type"] == "not_found"
    assert response_json["error"]["param"] == "end_user_id"
    assert response_json["error"]["code"] == "404"


@pytest.mark.parametrize("path", ["/customer/info", "/end_user/info"])
@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.ORG_ADMIN, LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_info_customer_refuses_a_caller_who_is_not_a_proxy_admin(
    mock_prisma_client: MagicMock, path: str, user_role: LitellmUserRoles
) -> None:
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(
        return_value=LiteLLM_EndUserTable(user_id="another-customer", alias="private alias", blocked=False)
    )
    original_overrides: Final = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="caller", user_role=user_role)
    try:
        response: Final = client.get(path, params={"end_user_id": "another-customer"})
    finally:
        app.dependency_overrides = original_overrides

    assert response.status_code == 401, response.text
    assert "private alias" not in response.text, response.text


def test_delete_customer_not_found(mock_prisma_client, mock_user_api_key_auth):
    """
    Test that delete_end_user raises a 404 ProxyException when user_ids do not exist.
    """
    # Mock the database response to return empty list (no users found)
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=[])

    # Test data
    test_data = {"user_ids": ["non-existent-user-1", "non-existent-user-2"]}

    # Make the request
    response = client.post(
        "/customer/delete",
        json=test_data,
        headers={"Authorization": "Bearer test-key"},
    )

    # Assert response
    assert response.status_code == 404
    response_json = response.json()
    assert "error" in response_json
    assert "do not exist in db" in response_json["error"]["message"]
    assert "non-existent-user-1" in response_json["error"]["message"]
    assert response_json["error"]["type"] == "not_found"
    assert response_json["error"]["param"] == "user_ids"
    assert response_json["error"]["code"] == "404"


@pytest.fixture(autouse=True)
def spend_counters(monkeypatch: pytest.MonkeyPatch) -> FakeSpendCounters:
    """A fresh spend counter store and floor cache per test, so no counter a delete writes outlives its test."""
    spend: Final = FakeSpendCounters(redis={})
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", spend.store())
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_cache", DualCache())
    return spend


def _over_budget_customers(spend: FakeSpendCounters) -> None:
    from litellm.proxy.proxy_server import spend_counter_cache

    assert spend.redis is not None
    for user_id, spent in (("cust-gone", 7.0), ("cust-stays", 3.0)):
        spend.redis[f"spend:end_user:{user_id}"] = spent
        spend.redis[f"spend:committed:end_user:{user_id}"] = spent
        spend_counter_cache.in_memory_cache.set_cache(key=f"spend_db_floor:spend:end_user:{user_id}", value=spent)


async def _check_budget_of_new_customer(user_id: str) -> None:
    await check_end_user_budget(
        end_user_obj=LiteLLM_EndUserTable(
            user_id=user_id, blocked=False, spend=0.0, litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0)
        ),
        route="/chat/completions",
    )


@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.asyncio
async def test_a_deleted_customer_recreated_under_the_same_id_is_admitted_while_others_stay_over_budget(
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    spend_counters: FakeSpendCounters,
    fail_closed: bool,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"fail_closed_budget_enforcement": fail_closed})
    _over_budget_customers(spend_counters)
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(
        return_value=[LiteLLM_EndUserTable(user_id="cust-gone", blocked=False)]
    )
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(return_value=1)

    response: Final = client.post(
        "/customer/delete", json={"user_ids": ["cust-gone"]}, headers={"Authorization": "Bearer test-key"}
    )

    assert response.status_code == 200, response.text
    await _check_budget_of_new_customer("cust-gone")
    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await _check_budget_of_new_customer("cust-stays")
    assert exc_info.value.current_cost == 3.0
    assert spend_counters.redis is not None
    assert "spend:committed:end_user:cust-gone" not in spend_counters.redis
    assert spend_counters.redis["spend:committed:end_user:cust-stays"] == 3.0


@pytest.mark.parametrize(
    ("existing", "delete_error"),
    [
        pytest.param([], None, id="customer-missing"),
        pytest.param(
            [LiteLLM_EndUserTable(user_id="cust-gone", blocked=False)], RuntimeError("db down"), id="db-fails"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_customer_delete_keeps_its_spend_enforced(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    spend_counters: FakeSpendCounters,
    existing: list[LiteLLM_EndUserTable],
    delete_error: Exception | None,
) -> None:
    _over_budget_customers(spend_counters)
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=existing)
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(side_effect=delete_error, return_value=1)

    response: Final = client.post(
        "/customer/delete", json={"user_ids": ["cust-gone"]}, headers={"Authorization": "Bearer test-key"}
    )

    assert response.status_code >= 400
    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await _check_budget_of_new_customer("cust-gone")
    assert exc_info.value.current_cost == 7.0


@pytest.mark.parametrize(
    ("failing", "redis_down"),
    [
        pytest.param(frozenset({"set"}), False, id="redis-rejects-writes"),
        pytest.param(frozenset(), True, id="redis-down"),
    ],
)
@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.asyncio
async def test_a_recreated_customer_is_admitted_when_redis_rejects_the_counter_reset(
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    failing: frozenset[str],
    redis_down: bool,
    fail_closed: bool,
) -> None:
    spend: Final = FakeSpendCounters(redis={}, failing=failing, fail=redis_down)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", spend.store())
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"fail_closed_budget_enforcement": fail_closed})
    _over_budget_customers(spend)
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(
        return_value=[LiteLLM_EndUserTable(user_id="cust-gone", blocked=False)]
    )
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(return_value=1)

    response: Final = client.post(
        "/customer/delete", json={"user_ids": ["cust-gone"]}, headers={"Authorization": "Bearer test-key"}
    )

    assert response.status_code == 200, response.text
    await _check_budget_of_new_customer("cust-gone")


def test_error_schema_consistency(mock_prisma_client, mock_user_api_key_auth):
    """
    Test that all customer endpoints return the same error schema format.
    All ProxyException errors should have: message, type, param, and code fields.
    """

    def validate_error_schema(response_json):
        assert "error" in response_json, "Response should have 'error' key"
        error = response_json["error"]
        assert "message" in error, "Error should have 'message' field"
        assert "type" in error, "Error should have 'type' field"
        assert "param" in error, "Error should have 'param' field"
        assert "code" in error, "Error should have 'code' field"
        assert isinstance(error["message"], str), "message should be a string"
        assert isinstance(error["type"], str), "type should be a string"
        assert isinstance(error["code"], str), "code should be a string"
        return error

    # Test /customer/info - not found error
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=None)
    response = client.get(
        "/customer/info?end_user_id=non-existent",
        headers={"Authorization": "Bearer test-key"},
    )
    error = validate_error_schema(response.json())
    assert error["type"] == "not_found"
    assert error["code"] == "404"

    # Test /customer/update - not found error
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=None)
    response = client.post(
        "/customer/update",
        json={"user_id": "non-existent", "alias": "Test"},
        headers={"Authorization": "Bearer test-key"},
    )
    error = validate_error_schema(response.json())
    assert error["type"] == "not_found"
    assert error["code"] == "404"

    # Test /customer/delete - not found error
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    response = client.post(
        "/customer/delete",
        json={"user_ids": ["non-existent"]},
        headers={"Authorization": "Bearer test-key"},
    )
    error = validate_error_schema(response.json())
    assert error["type"] == "not_found"
    assert error["code"] == "404"

    # Test /customer/new - duplicate user error
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(
        side_effect=Exception("Unique constraint failed on the fields: (`user_id`)")
    )
    response = client.post(
        "/customer/new",
        json={"user_id": "existing-user"},
        headers={"Authorization": "Bearer test-key"},
    )
    error = validate_error_schema(response.json())
    assert error["type"] == "bad_request"
    assert error["code"] == "400"


def test_customer_endpoints_error_schema_consistency(mock_prisma_client, mock_user_api_key_auth):
    """
    Test the exact scenarios from the curl examples provided.

    Scenario 1: GET /end_user/info with non-existent user
    OLD (incorrect): {"detail":{"error":"End User Id=... does not exist in db"}}
    NEW (correct):   {"error":{"message":"...","type":"not_found","param":"end_user_id","code":"404"}}

    Scenario 2: POST /end_user/new with existing user
    Expected:        {"error":{"message":"...","type":"bad_request","param":"user_id","code":"400"}}

    Both should use the same error format structure.
    """

    # Scenario 1: GET /end_user/info with non-existent user
    # Should return 404 with proper error schema
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=None)

    response1 = client.get(
        "/end_user/info?end_user_id=fake-test-end-user-michaels-local-testng",
        headers={"Authorization": "Bearer test-key"},
    )

    assert response1.status_code == 404, "Should return 404 for non-existent user"
    response1_json = response1.json()

    # Should have the correct format with {"error": {...}}
    assert "error" in response1_json, "Should have top-level 'error' key"
    error1 = response1_json["error"]
    assert "message" in error1, "Error should have 'message' field"
    assert "type" in error1, "Error should have 'type' field"
    assert "param" in error1, "Error should have 'param' field"
    assert "code" in error1, "Error should have 'code' field"
    assert error1["type"] == "not_found"
    assert error1["code"] == "404"
    assert "does not exist in db" in error1["message"]

    # Scenario 2: POST /end_user/new with existing user
    # Should return 400 with proper error schema
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(
        side_effect=Exception("Unique constraint failed on the fields: (`user_id`)")
    )

    response2 = client.post(
        "/end_user/new",
        json={
            "user_id": "fake-test-end-user-michaels-local-testing",
            "budget_id": "Tier0",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response2.status_code == 400, "Should return 400 for duplicate user"
    response2_json = response2.json()

    # Should have the same error structure as Scenario 1
    assert "error" in response2_json, "Should have top-level 'error' key"
    error2 = response2_json["error"]
    assert "message" in error2, "Error should have 'message' field"
    assert "type" in error2, "Error should have 'type' field"
    assert "param" in error2, "Error should have 'param' field"
    assert "code" in error2, "Error should have 'code' field"
    assert error2["type"] == "bad_request"
    assert error2["code"] == "400"
    assert "Customer already exists" in error2["message"]

    # Verify both errors have the same schema structure
    assert set(error1.keys()) == set(error2.keys()), "Both errors should have the same top-level keys"

    # Both should have string values for all fields
    for key in ["message", "type", "code"]:
        assert isinstance(error1[key], str), f"error1[{key}] should be a string"
        assert isinstance(error2[key], str), f"error2[{key}] should be a string"


EXPECTED_RESPONSE_MODELS = {
    "/customer/block": BlockUsersResponse,
    "/customer/unblock": UnblockUsersResponse,
    "/customer/new": CustomerResponse,
    "/customer/update": CustomerResponse,
    "/customer/delete": DeleteCustomersResponse,
    "/customer/info": CustomerResponse,
    "/customer/list": list[CustomerResponse],
    "/customer/daily/activity": SpendAnalyticsPaginatedResponse,
}


@pytest.mark.parametrize("path, expected_model", EXPECTED_RESPONSE_MODELS.items())
def test_customer_routes_declare_response_model(path, expected_model):
    """
    Every public /customer/* operation must declare a typed response_model so
    the generated OpenAPI schema documents the response body. Regression for the
    OpenAPI response-type coverage goal: drop a response_model and this fails.
    """
    route = next(r for r in router.routes if isinstance(r, APIRoute) and r.path == path)
    assert route.response_model == expected_model


def test_customer_new_documented_in_openapi_schema():
    """
    The response_model must surface in the OpenAPI schema as a concrete ref, not
    an empty/default response. This is what the coverage metric measures.
    """
    schema = app.openapi()["paths"]["/customer/new"]["post"]
    json_schema = schema["responses"]["200"]["content"]["application/json"]["schema"]
    assert json_schema["$ref"].endswith("/CustomerResponse")


def test_update_customer_response_preserves_budget_id(mock_prisma_client, mock_user_api_key_auth):
    """
    Regression for the response_model field-stripping concern: budget_id is a real
    column on the end-user table that /customer/update echoes. response_model=
    LiteLLM_EndUserTable must NOT drop it, so budget_id stays in LiteLLM_EndUserTable.
    """
    existing = LiteLLM_EndUserTable(user_id="cust-1", blocked=False)
    updated = LiteLLM_EndUserTable(user_id="cust-1", blocked=False, budget_id="budget-123")
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=existing)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=updated)

    response = client.post(
        "/customer/update",
        json={"user_id": "cust-1", "budget_id": "budget-123"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    assert response.json()["budget_id"] == "budget-123"


@pytest.mark.parametrize(
    "budget_payload",
    [{"max_budget": None}, {}],
    ids=["explicit-null", "omitted"],
)
def test_update_customer_budget_omission_and_null_preserve_existing_budget(
    mock_prisma_client, mock_user_api_key_auth, budget_payload
):
    from litellm.proxy._types import LiteLLM_BudgetTable

    class BudgetState:
        def __init__(self) -> None:
            self.max_budget: float | None = 100.0

        def store(self, data) -> None:
            self.max_budget = data.get("max_budget", self.max_budget)

    budget_state = BudgetState()

    def end_user_row():
        return LiteLLM_EndUserTable(
            user_id="cust-1",
            blocked=False,
            budget_id="budget-1",
            litellm_budget_table=LiteLLM_BudgetTable(budget_id="budget-1", max_budget=budget_state.max_budget),
        )

    def response_row():
        row = MagicMock()
        row.model_dump.return_value = {
            "user_id": "cust-1",
            "blocked": False,
            "budget_id": "budget-1",
            "litellm_budget_table": {
                "budget_id": "budget-1",
                "max_budget": budget_state.max_budget,
                "created_at": "2024-01-01T00:00:00",
            },
        }
        return row

    async def update_budget(*, where, data):
        budget_state.store(data)
        return LiteLLM_BudgetTable(budget_id="budget-1", max_budget=budget_state.max_budget)

    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=end_user_row())
    mock_prisma_client.db.litellm_budgettable.update = AsyncMock(side_effect=update_budget)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(side_effect=lambda **_: response_row())

    response = client.post(
        "/customer/update",
        json={"user_id": "cust-1", **budget_payload},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["litellm_budget_table"]["max_budget"] == 100.0


def test_update_customer_response_keeps_nested_budget_server_fields(mock_prisma_client, mock_user_api_key_auth):
    """
    Faithfulness regression: /customer/update embeds the full budget row. The
    response_model must keep the server-managed budget fields the endpoint used
    to return (budget_reset_at, created_at) instead of the narrow write-allowlist
    shape. The intentionally-internal audit fields (created_by/updated_by) stay out.
    """
    existing = LiteLLM_EndUserTable(user_id="cust-1", blocked=False)
    raw_row = MagicMock()
    raw_row.model_dump.return_value = {
        "user_id": "cust-1",
        "blocked": False,
        "alias": "renamed",
        "spend": 0.0,
        "allowed_model_region": None,
        "default_model": None,
        "budget_id": "b-1",
        "object_permission_id": None,
        "object_permission": None,
        "litellm_budget_table": {
            "budget_id": "b-1",
            "max_budget": 10.0,
            "budget_duration": "30d",
            "budget_reset_at": "2024-02-01T00:00:00",
            "created_at": "2024-01-01T00:00:00",
            "created_by": "admin",
            "updated_at": "2024-01-02T00:00:00",
            "updated_by": "admin",
        },
    }
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=existing)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=raw_row)

    response = client.post(
        "/customer/update",
        json={"user_id": "cust-1", "alias": "renamed"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    budget = response.json()["litellm_budget_table"]
    assert budget["budget_reset_at"] == "2024-02-01T00:00:00"
    assert budget["created_at"] == "2024-01-01T00:00:00"
    assert "created_by" not in budget
    assert "updated_by" not in budget


def test_block_customer_success_serializes_through_response_model(mock_prisma_client, mock_user_api_key_auth):
    """
    /customer/block returns {"blocked_users": [<end user rows>]}. With
    response_model=BlockUsersResponse, a shape mismatch would raise a 500
    ResponseValidationError, so a clean 200 proves the model matches runtime output.
    """
    blocked_row = LiteLLM_EndUserTable(user_id="blocked-1", blocked=True)
    mock_prisma_client.db.litellm_endusertable.upsert = AsyncMock(return_value=blocked_row)

    response = client.post(
        "/customer/block",
        json={"user_ids": ["blocked-1"]},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["blocked_users"][0]["user_id"] == "blocked-1"
    assert body["blocked_users"][0]["blocked"] is True


@pytest.mark.asyncio
async def test_concurrent_unblocks_each_remove_their_own_listed_id(
    mock_prisma_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def update_many(**_: object) -> int:
        await asyncio.sleep(0)
        return 0

    mock_prisma_client.db.litellm_endusertable.update_many = update_many
    monkeypatch.setattr(litellm, "blocked_user_list", ["first", "second", "third"])
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", DualCache())

    _ = await asyncio.gather(
        unblock_user(BlockUsers(user_ids=["first"])),
        unblock_user(BlockUsers(user_ids=["second"])),
    )

    assert litellm.blocked_user_list == ["third"]


def test_delete_customer_success_serializes_through_response_model(mock_prisma_client, mock_user_api_key_auth):
    """
    /customer/delete returns {"deleted_customers": <int>, "message": <str>}.
    response_model=DeleteCustomersResponse enforces that exact shape.
    """
    existing = [
        LiteLLM_EndUserTable(user_id="u1", blocked=False),
        LiteLLM_EndUserTable(user_id="u2", blocked=False),
    ]
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=existing)
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(return_value=2)

    response = client.post(
        "/customer/delete",
        json={"user_ids": ["u1", "u2"]},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "deleted_customers": 2,
        "message": "Successfully deleted customers with ids: ['u1', 'u2']",
    }


@pytest.mark.asyncio
async def test_get_customer_daily_activity_admin_param_passing(monkeypatch):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import customer_endpoints
    from litellm.proxy.management_endpoints.customer_endpoints import (
        get_customer_daily_activity,
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    mocked_response = MagicMock(name="SpendAnalyticsPaginatedResponse")
    get_daily_activity_mock = AsyncMock(return_value=mocked_response)
    monkeypatch.setattr(customer_endpoints, "get_daily_activity", get_daily_activity_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin1")
    result = await get_customer_daily_activity(
        end_user_ids="end-user-1,end-user-2",
        start_date="2024-01-01",
        end_date="2024-01-31",
        model="gpt-4",
        api_key="test-key",
        page=2,
        page_size=5,
        exclude_end_user_ids="end-user-3",
        user_api_key_dict=auth,
    )

    get_daily_activity_mock.assert_awaited_once()
    kwargs = get_daily_activity_mock.call_args.kwargs
    assert kwargs["table_name"] == "litellm_dailyenduserspend"
    assert kwargs["entity_id_field"] == "end_user_id"
    assert kwargs["entity_id"] == ["end-user-1", "end-user-2"]
    assert kwargs["exclude_entity_ids"] == ["end-user-3"]
    assert kwargs["start_date"] == "2024-01-01"
    assert kwargs["end_date"] == "2024-01-31"
    assert kwargs["model"] == "gpt-4"
    assert kwargs["api_key"] == "test-key"
    assert kwargs["page"] == 2
    assert kwargs["page_size"] == 5

    assert result is mocked_response


@pytest.mark.asyncio
async def test_get_customer_daily_activity_with_end_user_aliases(monkeypatch):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import customer_endpoints
    from litellm.proxy.management_endpoints.customer_endpoints import (
        get_customer_daily_activity,
    )

    mock_prisma_client = AsyncMock()
    mock_end_user1 = MagicMock()
    mock_end_user1.user_id = "end-user-1"
    mock_end_user1.alias = "Customer One"
    mock_end_user2 = MagicMock()
    mock_end_user2.user_id = "end-user-2"
    mock_end_user2.alias = "Customer Two"

    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=[mock_end_user1, mock_end_user2])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    mocked_response = MagicMock(name="SpendAnalyticsPaginatedResponse")
    get_daily_activity_mock = AsyncMock(return_value=mocked_response)
    monkeypatch.setattr(customer_endpoints, "get_daily_activity", get_daily_activity_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin1")
    await get_customer_daily_activity(
        end_user_ids="end-user-1,end-user-2",
        start_date="2024-01-01",
        end_date="2024-01-31",
        model=None,
        api_key=None,
        page=1,
        page_size=10,
        exclude_end_user_ids=None,
        user_api_key_dict=auth,
    )

    kwargs = get_daily_activity_mock.call_args.kwargs
    assert kwargs["entity_metadata_field"] == {
        "end-user-1": {"alias": "Customer One"},
        "end-user-2": {"alias": "Customer Two"},
    }


@pytest.mark.asyncio
async def test_get_customer_daily_activity_non_admin_is_rejected(monkeypatch):
    """
    Security regression: any non-admin caller must receive 401 from
    /customer/daily/activity and /end_user/daily/activity.

    Before this fix, the endpoint performed no role check. A caller with
    user_role=INTERNAL_USER could omit end_user_ids, causing entity_id=None
    to flow into get_daily_activity where the SQL builder treats it as no
    filter — returning every tenant's spend across the full
    LiteLLM_DailyEndUserSpend table.

    LiteLLM_EndUserTable has no per-tenant ownership column, so non-admin
    scoping is not possible. The correct fix is admin-only, matching the
    existing /customer/list gate.
    """
    from litellm.proxy.management_endpoints import customer_endpoints
    from litellm.proxy.management_endpoints.customer_endpoints import (
        get_customer_daily_activity,
    )

    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    get_daily_activity_mock = AsyncMock()
    monkeypatch.setattr(customer_endpoints, "get_daily_activity", get_daily_activity_mock)

    non_admin_key = UserAPIKeyAuth(
        user_id="regular-user-abc",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with pytest.raises(HTTPException) as exc_info:
        await get_customer_daily_activity(
            end_user_ids=None,
            start_date="2025-01-01",
            end_date="2025-01-31",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_end_user_ids=None,
            user_api_key_dict=non_admin_key,
        )

    assert exc_info.value.status_code == 401
    assert "Admin-only endpoint" in str(exc_info.value.detail)
    get_daily_activity_mock.assert_not_called()


@pytest.mark.asyncio
async def test_get_customer_daily_activity_service_account_key_is_rejected(monkeypatch):
    """
    Security regression: service-account keys (user_id=None, role=INTERNAL_USER)
    must be rejected at the admin gate before reaching get_daily_activity.

    A service-account key with end_user_ids omitted is the worst-case caller:
    entity_id=None and no user identity to scope by — the SQL builder would
    return the full LiteLLM_DailyEndUserSpend table with no WHERE clause.
    """
    from litellm.proxy.management_endpoints import customer_endpoints
    from litellm.proxy.management_endpoints.customer_endpoints import (
        get_customer_daily_activity,
    )

    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    get_daily_activity_mock = AsyncMock()
    monkeypatch.setattr(customer_endpoints, "get_daily_activity", get_daily_activity_mock)

    service_account_key = UserAPIKeyAuth(
        user_id=None,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with pytest.raises(HTTPException) as exc_info:
        await get_customer_daily_activity(
            end_user_ids=None,
            start_date="2025-01-01",
            end_date="2025-01-31",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_end_user_ids=None,
            user_api_key_dict=service_account_key,
        )

    assert exc_info.value.status_code == 401
    assert "Admin-only endpoint" in str(exc_info.value.detail)
    get_daily_activity_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Characterization (golden-master) tests.
#
# These lock the EXACT JSON body every customer-object endpoint returns today,
# so a type-safety refactor of the handlers is only allowed to land if it
# reproduces these byte for byte. The input below is what a Prisma row's
# .model_dump() yields (full nested budget incl. audit fields + object_permission
# incl. reverse relations); the expected output is what the live endpoint emits.
# ---------------------------------------------------------------------------

_FULL_DB_ROW = {
    "user_id": "c1",
    "blocked": False,
    "alias": "Acme",
    "spend": 1.5,
    "allowed_model_region": None,
    "default_model": None,
    "models": ["allowed-model"],
    "budget_id": "b1",
    "object_permission_id": "p1",
    "litellm_budget_table": {
        "budget_id": "b1",
        "max_budget": 10.0,
        "soft_budget": None,
        "max_parallel_requests": None,
        "tpm_limit": None,
        "rpm_limit": None,
        "model_max_budget": None,
        "model_tpm_limit": None,
        "model_rpm_limit": None,
        "budget_duration": "30d",
        "allowed_models": [],
        "budget_reset_at": "2024-02-01T00:00:00",
        "created_at": "2024-01-01T00:00:00",
        "created_by": "admin",
        "updated_at": "2024-01-02T00:00:00",
        "updated_by": "admin",
    },
    "object_permission": {
        "object_permission_id": "p1",
        "mcp_servers": ["s1"],
        "mcp_access_groups": [],
        "mcp_tool_permissions": None,
        "vector_stores": [],
        "agents": [],
        "agent_access_groups": [],
        "models": [],
        "mcp_toolsets": None,
        "blocked_tools": [],
        "search_tools": [],
        "teams": [{"team_id": "t1"}],
        "users": [{"user_id": "x"}],
        "end_users": [],
        "organizations": [],
        "verification_tokens": [],
    },
}

_EXPECTED_CUSTOMER = {
    "user_id": "c1",
    "blocked": False,
    "alias": "Acme",
    "spend": 1.5,
    "allowed_model_region": None,
    "default_model": None,
    "models": ["allowed-model"],
    "budget_id": "b1",
    "litellm_budget_table": {
        "budget_id": "b1",
        "soft_budget": None,
        "max_budget": 10.0,
        "max_parallel_requests": None,
        "tpm_limit": None,
        "rpm_limit": None,
        "tpd_limit": None,
        "model_max_budget": None,
        "model_tpm_limit": None,
        "model_rpm_limit": None,
        "budget_duration": "30d",
        "allowed_models": [],
        "temp_budget_increase": None,
        "temp_budget_expiry": None,
        "budget_reset_at": "2024-02-01T00:00:00",
        "created_at": "2024-01-01T00:00:00",
    },
    "object_permission_id": "p1",
    "object_permission": {
        "object_permission_id": "p1",
        "mcp_servers": ["s1"],
        "mcp_access_groups": [],
        "mcp_tool_permissions": None,
        "vector_stores": [],
        "agents": [],
        "agent_access_groups": [],
        "models": [],
        "mcp_toolsets": None,
        "blocked_tools": [],
        "search_tools": [],
        "mcp_tool_search_enabled": None,
        "mcp_tool_search_ranking": None,
        "mcp_tool_search_embedding_model": None,
        "skills": None,
        "apps": None,
    },
}


def _row(dump: dict) -> MagicMock:
    row = MagicMock()
    row.model_dump.return_value = dump
    return row


def test_char_info_body(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(return_value=_row(_FULL_DB_ROW))
    response = client.get("/customer/info?end_user_id=c1", headers={"Authorization": "Bearer k"})
    assert response.status_code == 200
    assert response.json() == _EXPECTED_CUSTOMER


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
def test_char_list_body(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
) -> None:
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(return_value=[_row(_FULL_DB_ROW)])
    response: Final = client.get(path, headers={"Authorization": "Bearer k"})
    assert response.status_code == 200
    assert response.json() == [_EXPECTED_CUSTOMER]


class _CustomerListTable:
    def __init__(self) -> None:
        self.rows: Final = tuple(
            LiteLLM_EndUserTable(user_id=f"customer-{i:04d}", alias=f"Title {i}", blocked=False)
            for i in reversed(range(251))
        )
        self.materialized_rows: tuple[int, ...] = ()

    async def find_many(
        self,
        *,
        include: Mapping[str, bool] | None = None,
        where: Mapping[str, Sequence[Mapping[str, Mapping[str, str]]]] | None = None,
        order: Mapping[str, str] | None = None,
        skip: int = 0,
        take: int | None = None,
    ) -> tuple[LiteLLM_EndUserTable, ...]:
        def customer_id(row: LiteLLM_EndUserTable) -> str:
            return row.user_id

        filtered: Final = tuple(row for row in self.rows if self._matches(row, where))
        ordered: Final = (
            tuple(sorted(filtered, key=customer_id, reverse=order["user_id"] == "desc")) if order else filtered
        )
        selected: Final = ordered[skip:] if take is None else ordered[skip : skip + take]
        self.materialized_rows += (len(selected),)
        return selected

    @staticmethod
    def _matches(
        row: LiteLLM_EndUserTable,
        where: Mapping[str, Sequence[Mapping[str, Mapping[str, str]]]] | None,
    ) -> bool:
        if not where:
            return True
        values: Final = {"user_id": row.user_id, "alias": row.alias or ""}
        for clause in where["OR"]:
            for field, predicate in clause.items():
                value: Final = values[field]
                needle: Final = predicate["contains"]
                if predicate.get("mode") == "insensitive":
                    if needle.casefold() in value.casefold():
                        return True
                elif needle in value:
                    return True
        return False


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
def test_customer_list_defaults_bound_database_reads(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
    role: LitellmUserRoles,
) -> None:
    table: Final = _CustomerListTable()
    mock_prisma_client.db.litellm_endusertable = table

    def authenticated_user() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="admin", user_role=role)

    app.dependency_overrides[user_api_key_auth] = authenticated_user
    response: Final = client.get(path)

    assert response.status_code == 200, response.text
    assert table.materialized_rows == (50,)
    assert [row["user_id"] for row in response.json()] == [f"customer-{i:04d}" for i in range(50)]


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
def test_customer_list_pages_cover_the_directory_once(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
) -> None:
    table: Final = _CustomerListTable()
    mock_prisma_client.db.litellm_endusertable = table
    responses: Final = tuple(client.get(path, params={"page": page, "page_size": 100}) for page in range(1, 5))

    for response in responses:
        assert response.status_code == 200, response.text
    pages: Final = tuple([row["user_id"] for row in response.json()] for response in responses)
    assert pages == (
        [f"customer-{i:04d}" for i in range(100)],
        [f"customer-{i:04d}" for i in range(100, 200)],
        [f"customer-{i:04d}" for i in range(200, 251)],
        [],
    )
    assert table.materialized_rows == (100, 100, 51, 0)


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
@pytest.mark.parametrize(
    "search,page,expected",
    [("", 1, [0, 1, 2]), ("CuStOmEr-0249", 1, [249]), ("TITLE 24", 2, [242, 243, 244]), ("missing", 1, [])],
)
def test_customer_list_search_filters_before_pagination(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
    search: str,
    page: int,
    expected: list[int],
) -> None:
    table: Final = _CustomerListTable()
    mock_prisma_client.db.litellm_endusertable = table
    response: Final = client.get(path, params={"search": search, "page": page, "page_size": 3})

    assert response.status_code == 200, response.text
    assert [row["user_id"] for row in response.json()] == [f"customer-{i:04d}" for i in expected]
    assert table.materialized_rows == (len(expected),)


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
@pytest.mark.parametrize("query", ["page=0", "page=-1", "page_size=0", "page_size=-1", "page_size=101", "page=bad"])
def test_customer_list_invalid_pagination_never_reads_database(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
    query: str,
) -> None:
    table: Final = _CustomerListTable()
    mock_prisma_client.db.litellm_endusertable = table
    response: Final = client.get(f"{path}?{query}")

    assert table.materialized_rows == ()
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("path", ["/customer/list", "/end_user/list"])
def test_customer_list_non_admin_never_reads_database(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    path: str,
) -> None:
    table: Final = _CustomerListTable()
    mock_prisma_client.db.litellm_endusertable = table

    def authenticated_user() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="user", user_role=LitellmUserRoles.INTERNAL_USER)

    app.dependency_overrides[user_api_key_auth] = authenticated_user
    response: Final = client.get(path)

    assert response.status_code == 401, response.text
    assert table.materialized_rows == ()


def test_char_new_body(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    response = client.post("/customer/new", json={"user_id": "c1"}, headers={"Authorization": "Bearer k"})
    assert response.status_code == 200
    assert response.json() == _EXPECTED_CUSTOMER


def test_customer_new_forwards_models_to_db(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))

    response = client.post(
        "/customer/new",
        json={"user_id": "c1", "models": ["allowed-model"]},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    assert mock_prisma_client.db.litellm_endusertable.create.call_args.kwargs["data"]["models"] == ["allowed-model"]


_TIER_STARTS: Final = {
    "default-tier": datetime(2026, 11, 2, tzinfo=timezone.utc),
    "own-tier": datetime(2026, 11, 3, tzinfo=timezone.utc),
}


def _tier_row(where: Mapping[str, str]) -> MagicMock:
    tier: Final = MagicMock(
        budget_duration="1d",
        budget_reset_at=datetime.now(timezone.utc) + timedelta(days=1),
        budget_period_start=_TIER_STARTS.get(where["budget_id"]),
    )
    tier.model_dump.return_value = {"budget_id": where["budget_id"]}
    return tier


@pytest.mark.parametrize(
    ("path", "body", "default_budget", "started"),
    [
        ("/customer/new", {"user_id": "c1"}, "default-tier", "default-tier"),
        ("/end_user/new", {"user_id": "c1", "budget_id": "own-tier"}, "default-tier", "own-tier"),
        ("/customer/new", {"user_id": "c1", "max_budget": 10.0}, "default-tier", None),
        ("/customer/new", {"user_id": "c1"}, None, None),
        ("/customer/block", {"user_ids": ["c1"]}, "default-tier", "default-tier"),
        ("/customer/block", {"user_ids": ["c1"]}, None, None),
    ],
    ids=["default-tier", "own-tier", "new-budget", "no-tier", "blocked-on-default-tier", "blocked-without-a-tier"],
)
def test_a_new_customer_row_starts_in_the_current_period_of_the_tier_it_rides(
    mock_prisma_client: MagicMock,
    mock_user_api_key_auth: None,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: Mapping[str, object],
    default_budget: str | None,
    started: str | None,
) -> None:
    """A request served before its customer existed and delivered after the tier's last reset belongs to the closed
    period, so the row starts where the tier's current period did and the delivery leaves that charge out."""
    monkeypatch.setattr(litellm, "max_end_user_budget_id", default_budget)
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(side_effect=_tier_row)
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=_row({"budget_id": "new-budget"}))
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    mock_prisma_client.db.litellm_endusertable.upsert = AsyncMock(
        return_value=LiteLLM_EndUserTable(user_id="c1", blocked=True)
    )

    response: Final = client.post(path, json=body, headers={"Authorization": "Bearer k"})

    assert response.status_code == 200, response.text
    created: Final = (
        mock_prisma_client.db.litellm_endusertable.upsert.call_args.kwargs["data"]["create"]
        if path == "/customer/block"
        else mock_prisma_client.db.litellm_endusertable.create.call_args.kwargs["data"]
    )
    assert created["budget_period_start"] == (None if started is None else _TIER_STARTS[started])


def test_customer_new_without_a_license_refuses_model_budget(
    mock_prisma_client: MagicMock, mock_user_api_key_auth: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=_row({"budget_id": "b1"}))

    response = client.post(
        "/customer/new",
        json={"user_id": "c1", "model_max_budget": {"model-spruce": {"budget_limit": 5, "time_period": "1d"}}},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 400, response.text
    assert "enterprise license" in response.text
    mock_prisma_client.db.litellm_budgettable.create.assert_not_awaited()
    mock_prisma_client.db.litellm_endusertable.create.assert_not_awaited()


def test_customer_new_with_a_license_accepts_model_budget(
    mock_prisma_client: MagicMock, mock_user_api_key_auth: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=_row({"budget_id": "b1"}))

    response = client.post(
        "/customer/new",
        json={"user_id": "c1", "model_max_budget": {"model-spruce": {"budget_limit": 5, "time_period": "1d"}}},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    mock_prisma_client.db.litellm_budgettable.create.assert_awaited_once()


@pytest.mark.parametrize("bad_duration", ["0s", "-5m"])
def test_customer_new_rejects_a_duration_that_never_advances(mock_prisma_client, mock_user_api_key_auth, bad_duration):
    """A zero-length window resets to "now", leaving the customer's budget row
    permanently due for the reset job to re-read every tick."""
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))

    response = client.post(
        "/customer/new",
        json={"user_id": "c1", "max_budget": 10.0, "budget_duration": bad_duration},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 400, response.text
    assert "Invalid budget_duration" in response.text
    mock_prisma_client.db.litellm_endusertable.create.assert_not_awaited()


def test_customer_new_accepts_a_normal_duration(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(
        return_value=_row({"budget_id": "b1", "max_budget": 10.0})
    )

    response = client.post(
        "/customer/new",
        json={"user_id": "c1", "max_budget": 10.0, "budget_duration": "30d"},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text


def test_char_update_body(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(
        return_value=_row({"user_id": "c1", "blocked": False})
    )
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=_row(_FULL_DB_ROW))
    response = client.post(
        "/customer/update",
        json={"user_id": "c1", "alias": "Acme"},
        headers={"Authorization": "Bearer k"},
    )
    assert response.status_code == 200
    assert response.json() == _EXPECTED_CUSTOMER
    assert "models" not in mock_prisma_client.db.litellm_endusertable.update.call_args.kwargs["data"]


def test_customer_update_clears_models_allowlist(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(
        return_value=_row({"user_id": "c1", "blocked": False})
    )
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=_row(_FULL_DB_ROW))

    response = client.post(
        "/customer/update",
        json={"user_id": "c1", "models": []},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    assert mock_prisma_client.db.litellm_endusertable.update.call_args.kwargs["data"]["models"] == []


def test_customer_update_applies_nonempty_object_permission(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(
        return_value=_row({"user_id": "c1", "blocked": False, "object_permission_id": None})
    )
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(return_value=None)
    updated_permission = MagicMock()
    updated_permission.object_permission_id = "permission-1"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(return_value=updated_permission)
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(
        return_value=LiteLLM_EndUserTable(user_id="c1", blocked=False, object_permission_id="permission-1")
    )

    response = client.post(
        "/customer/update",
        json={"user_id": "c1", "object_permission": {"mcp_servers": ["s1"]}},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    mock_prisma_client.db.litellm_objectpermissiontable.upsert.assert_awaited_once()
    permission_upsert = mock_prisma_client.db.litellm_objectpermissiontable.upsert.call_args.kwargs
    assert permission_upsert["data"]["create"]["mcp_servers"] == ["s1"]
    assert mock_prisma_client.db.litellm_endusertable.update.call_args.kwargs["data"]["object_permission_id"] == (
        "permission-1"
    )


def test_char_delete_body(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(
        return_value=[
            LiteLLM_EndUserTable(user_id="c1", blocked=False),
            LiteLLM_EndUserTable(user_id="c2", blocked=False),
        ]
    )
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(return_value=2)
    response = client.post(
        "/customer/delete",
        json={"user_ids": ["c1", "c2"]},
        headers={"Authorization": "Bearer k"},
    )
    assert response.status_code == 200
    assert response.json() == {
        "deleted_customers": 2,
        "message": "Successfully deleted customers with ids: ['c1', 'c2']",
    }


class _RecordingAuthCache:
    """Captures the keys an endpoint evicts, so tests assert on cache keys not mock plumbing."""

    def __init__(self):
        self.deleted: list[str] = []

    async def async_delete_cache(self, key: str) -> None:
        self.deleted.append(key)


@contextmanager
def _end_user_cache_doubles():
    """Swaps in the auth cache and the cross-worker publisher a customer mutation is expected to hit."""
    recording_cache = _RecordingAuthCache()
    mock_publish = AsyncMock()
    with (
        patch("litellm.proxy.proxy_server.user_api_key_cache", recording_cache),
        patch(
            "litellm.proxy.common_utils.cache_invalidation_pubsub.publish_cache_invalidation",
            mock_publish,
        ),
    ):
        yield recording_cache, mock_publish


def _published_keys(mock_publish) -> list[str]:
    return [call.kwargs["cache_key"] for call in mock_publish.call_args_list]


def test_customer_new_invalidates_end_user_and_registry_caches(mock_prisma_client, mock_user_api_key_auth):
    """
    A customer created on one worker must be visible to every worker's auth path immediately.

    Auth serves end users cache-first, and the cached restricted-id registry is what decides whether
    the row is read at all, so a create that leaves both entries stale means the new customer's
    budget or block goes unenforced until the TTL expires.
    """
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))

    with _end_user_cache_doubles() as (recording_cache, mock_publish):
        response = client.post(
            "/customer/new",
            json={"user_id": "c1", "blocked": True},
            headers={"Authorization": "Bearer k"},
        )

    assert response.status_code == 200, response.text
    assert recording_cache.deleted == ["end_user_id:c1", "end_user_restricted_registry"]
    assert _published_keys(mock_publish) == ["end_user_id:c1", "end_user_restricted_registry"]


def test_customer_update_invalidates_end_user_and_registry_caches(mock_prisma_client, mock_user_api_key_auth):
    """An update can add or drop a budget, block, region or permission, moving the id in the registry."""
    mock_prisma_client.db.litellm_endusertable.find_first = AsyncMock(
        return_value=_row({"user_id": "c1", "blocked": False})
    )
    mock_prisma_client.db.litellm_endusertable.update = AsyncMock(return_value=_row(_FULL_DB_ROW))

    with _end_user_cache_doubles() as (recording_cache, mock_publish):
        response = client.post(
            "/customer/update",
            json={"user_id": "c1", "budget_id": "b1"},
            headers={"Authorization": "Bearer k"},
        )

    assert response.status_code == 200, response.text
    assert recording_cache.deleted == ["end_user_id:c1", "end_user_restricted_registry"]
    assert _published_keys(mock_publish) == ["end_user_id:c1", "end_user_restricted_registry"]


def test_customer_block_invalidates_end_user_and_registry_caches(mock_prisma_client, mock_user_api_key_auth):
    """Blocking is the one mutation that must take effect instantly; a stale registry keeps serving it."""
    mock_prisma_client.db.litellm_endusertable.upsert = AsyncMock(
        return_value=LiteLLM_EndUserTable(user_id="c1", blocked=True)
    )

    with _end_user_cache_doubles() as (recording_cache, mock_publish):
        response = client.post(
            "/customer/block",
            json={"user_ids": ["c1", "c2"]},
            headers={"Authorization": "Bearer k"},
        )

    assert response.status_code == 200, response.text
    assert recording_cache.deleted == [
        "end_user_id:c1",
        "end_user_id:c2",
        "end_user_restricted_registry",
    ]
    assert _published_keys(mock_publish) == [
        "end_user_id:c1",
        "end_user_id:c2",
        "end_user_restricted_registry",
    ]


def test_customer_block_success_serializes_db_model_instance(mock_prisma_client, mock_user_api_key_auth):
    class MockPrismaEndUser(BaseModel):
        user_id: str
        blocked: bool
        spend: float | None = None

    mock_prisma_client.db.litellm_endusertable.upsert = AsyncMock(
        return_value=MockPrismaEndUser(user_id="c1", blocked=True, spend=None)
    )

    response = client.post(
        "/customer/block",
        json={"user_ids": ["c1"]},
        headers={"Authorization": "Bearer k"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["blocked_users"][0]["user_id"] == "c1"
    assert body["blocked_users"][0]["blocked"] is True
    assert body["blocked_users"][0]["spend"] == 0.0


def test_customer_delete_invalidates_end_user_and_registry_caches(mock_prisma_client, mock_user_api_key_auth):
    """Without this a deleted customer keeps its cached budget and block enforced until the TTL expires."""
    mock_prisma_client.db.litellm_endusertable.find_many = AsyncMock(
        return_value=[
            LiteLLM_EndUserTable(user_id="c1", blocked=False),
            LiteLLM_EndUserTable(user_id="c2", blocked=False),
        ]
    )
    mock_prisma_client.db.litellm_endusertable.delete_many = AsyncMock(return_value=2)

    with _end_user_cache_doubles() as (recording_cache, mock_publish):
        response = client.post(
            "/customer/delete",
            json={"user_ids": ["c1", "c2"]},
            headers={"Authorization": "Bearer k"},
        )

    assert response.status_code == 200, response.text
    assert recording_cache.deleted == [
        "end_user_id:c1",
        "end_user_id:c2",
        "end_user_restricted_registry",
    ]
    assert _published_keys(mock_publish) == [
        "end_user_id:c1",
        "end_user_id:c2",
        "end_user_restricted_registry",
    ]


@pytest.mark.asyncio
async def test_new_customer_writes_model_max_budget_as_one_json_string() -> None:
    """model_max_budget uses keys like openai/gpt-4o-mini, which aren't GraphQL names, so it goes in as JSON text."""
    import json

    from litellm.proxy._types import NewCustomerRequest
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user

    budgets: Final = {"openai/gpt-4o-mini": {"max_budget": 1.0, "budget_duration": "1d"}}
    with (
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.prisma_client") as prisma_client,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
    ):
        prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="b1"))
        prisma_client.db.litellm_endusertable.create = AsyncMock(side_effect=RuntimeError("stop after the budget row"))
        with pytest.raises(ProxyException, match="stop after the budget row"):
            await new_end_user(
                NewCustomerRequest(user_id="c1", model_max_budget=budgets),
                UserAPIKeyAuth(user_id="admin"),
            )

    written: Final = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    assert isinstance(written["model_max_budget"], str)
    assert json.loads(written["model_max_budget"])["openai/gpt-4o-mini"]["max_budget"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ("model_tpm_limit", "model_rpm_limit"))
async def test_new_customer_writes_per_model_limits_as_one_json_string(limit_field: str) -> None:
    """Model names like gpt-4o-mini aren't GraphQL names, so a per-model limit map goes in as JSON text."""
    import json

    from litellm.proxy._types import NewCustomerRequest
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as prisma_client,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
    ):
        prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="b1"))
        prisma_client.db.litellm_endusertable.create = AsyncMock(side_effect=RuntimeError("stop after the budget row"))
        with pytest.raises(ProxyException, match="stop after the budget row"):
            await new_end_user(
                NewCustomerRequest.model_validate({"user_id": "c1", limit_field: {"gpt-4o-mini": 7}}),
                UserAPIKeyAuth(user_id="admin"),
            )

    written: Final = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    assert isinstance(written[limit_field], str)
    assert json.loads(written[limit_field]) == {"gpt-4o-mini": 7}


@pytest.mark.asyncio
async def test_new_customer_with_null_model_max_budget_leaves_it_out_of_the_budget_row() -> None:
    """An explicit null is not written at all; only a real mapping is turned into JSON text."""
    from litellm.proxy._types import NewCustomerRequest
    from litellm.proxy.management_endpoints.customer_endpoints import new_end_user

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as prisma_client,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
    ):
        prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="b1"))
        prisma_client.db.litellm_endusertable.create = AsyncMock(side_effect=RuntimeError("stop after the budget row"))
        with pytest.raises(ProxyException, match="stop after the budget row"):
            await new_end_user(
                NewCustomerRequest(user_id="c1", max_budget=1.0, model_max_budget=None), UserAPIKeyAuth(user_id="admin")
            )

    written: Final = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    assert "model_max_budget" not in written
    assert written["max_budget"] == 1.0


def test_customer_new_keeps_a_shared_budget(mock_prisma_client, mock_user_api_key_auth):
    mock_prisma_client.db.litellm_endusertable.create = AsyncMock(return_value=_row(_FULL_DB_ROW))
    response = client.post(
        "/customer/new", json={"user_id": "c1", "budget_id": "shared"}, headers={"Authorization": "Bearer k"}
    )
    assert response.status_code == 200, response.text
    assert mock_prisma_client.db.litellm_endusertable.create.await_args.kwargs["data"]["budget_id"] == "shared"
