import pytest

import litellm
from litellm.proxy.auth.connected_app_admission import ConnectedRoute
from litellm.proxy.auth.connected_app_model_request import (
    InvalidConnectedModelRequest,
    validate_connected_model_request,
)
from litellm.proxy.auth.connected_app_models import ConnectedModelDenied, resolve_connected_model
from litellm.proxy.db.connected_app_model_policy import ConnectedLimits, ConnectedModelPolicy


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
