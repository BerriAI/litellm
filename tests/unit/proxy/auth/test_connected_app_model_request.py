import pytest
from starlette.requests import Request

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy.auth.connected_app_admission import ConnectedAdmissionError, ConnectedRoute
from litellm.proxy.auth.connected_app_model_request import (
    InvalidConnectedModelRequest,
    validate_connected_model_request,
)
from litellm.proxy.auth.connected_app_models import (
    ConnectedModelDenied,
    connected_model_auth,
    dispatch_connected_model,
    enforce_connected_model_budgets,
    resolve_connected_model,
)
from litellm.proxy.db.connected_app_model_policy import ConnectedLimits, ConnectedModelPolicy
from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


@pytest.mark.asyncio
async def test_connected_dispatch_requires_server_owned_delegated_policy():
    caller_fields = {
        "is_delegated": True,
        "requires_delegated_model_scope": True,
        "requires_delegated_budget_reservation": True,
    }
    auth = UserAPIKeyAuth.model_validate(caller_fields)
    assert not auth.is_delegated
    assert {"requires_delegated_model_scope", "requires_delegated_budget_reservation"}.isdisjoint(
        UserAPIKeyAuth.model_fields
    )
    request = Request({"type": "http"})
    with pytest.raises(ConnectedAdmissionError) as denied:
        await dispatch_connected_model(request, {}, "acompletion", None, auth)
    assert denied.value.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "team", "member"])
async def test_connected_per_model_budgets_deny_a_zero_cap_and_carry_spend_tracking_fields(scope: str):
    budget = {"served": {"max_budget": 0, "budget_duration": "1d"}}
    limits = ConnectedLimits(model_max_budget=budget)
    policy = ConnectedModelPolicy(
        user_id="u",
        team_id="t",
        organization_id=None,
        user=limits if scope == "user" else ConnectedLimits(),
        team=limits if scope == "team" else ConnectedLimits(),
        member=limits if scope == "member" else None,
        organization=None,
        aliases={},
        registry_generation="revision",
    )
    auth = connected_model_auth(policy, "/v1/chat/completions")
    assert auth.is_delegated
    assert (auth.user_model_max_budget, auth.team_model_max_budget, auth.team_member_model_max_budget) == (
        budget if scope == "user" else None,
        budget if scope == "team" else None,
        budget if scope == "member" else None,
    )
    assert (auth.token, auth.model_max_budget) == (None, {})
    with pytest.raises(litellm.BudgetExceededError):
        await enforce_connected_model_budgets(policy, "served", PROXY_VirtualKeyModelMaxBudgetLimiter(DualCache()))


@pytest.mark.parametrize(
    "override",
    [
        {"api_key": "override"},
        {"api_base": "https://provider.example"},
        {"custom_llm_provider": "override"},
        {"user": "override"},
        {"metadata": {"user_api_key_team_id": "override"}},
        {"metadata": {"user_id": "override"}},
        {"extra_body": {"store": True}},
        {"previous_response_id": "resp_old"},
        {"conversation": "conv_old"},
        {"background": True},
        {"store": True},
        {"tools": [{"type": "mcp"}]},
        {"tools": [{"type": "file_search"}]},
        {"input": [{"type": "item_reference", "id": "item_old"}]},
    ],
)
def test_connected_responses_denies_routing_identity_and_stored_resource_overrides(override):
    with pytest.raises(InvalidConnectedModelRequest):
        validate_connected_model_request(ConnectedRoute.RESPONSES, {"model": "served", "input": "Hello", **override})


@pytest.mark.parametrize(
    "route, payload, expected",
    [
        (ConnectedRoute.CHAT, {"messages": [], "stream": True}, {"messages": [], "stream": True}),
        (
            ConnectedRoute.RESPONSES,
            {"input": "Hello", "metadata": {"label": "demo"}},
            {"input": "Hello", "metadata": {"label": "demo"}, "store": False},
        ),
        (
            ConnectedRoute.COMPACT,
            {"input": "Hello", "instructions": "Shorten"},
            {"input": "Hello", "instructions": "Shorten"},
        ),
    ],
)
def test_connected_model_requests_keep_foreground_payload(route, payload, expected):
    assert validate_connected_model_request(route, {"model": "served", **payload}) == {"model": "served", **expected}


def test_connected_router_alias_does_not_override_primary_model_scope():
    router = litellm.Router(
        model_list=[
            {"model_name": "allowed", "litellm_params": {"model": "openai/gpt-4.1-mini"}, "model_info": {"id": "ok"}},
            {"model_name": "private", "litellm_params": {"model": "openai/gpt-4.1-mini"}, "model_info": {"id": "no"}},
        ],
        model_group_alias={"approved-alias": "allowed", "unapproved-alias": "private"},
    )
    policy = ConnectedModelPolicy(
        user_id="u",
        team_id=None,
        organization_id=None,
        user=ConnectedLimits(models=("allowed",)),
        team=None,
        member=None,
        organization=None,
        aliases={},
        registry_generation="revision",
    )
    try:
        assert resolve_connected_model(policy, router, "approved-alias") == ("allowed", frozenset({"ok"}))
        with pytest.raises(ConnectedModelDenied):
            resolve_connected_model(policy, router, "unapproved-alias")
    finally:
        router.retire()
