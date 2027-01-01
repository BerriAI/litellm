from collections.abc import Mapping
from typing import Final

import pytest

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.proxy.management_helpers.admin_only_key_grants import key_has_admin_only_grants

MEMBER_ROUTES: Final = frozenset({"llm_api_routes", "info_routes"})
TEAM_GROUPS: Final = frozenset({"team-group"})


@pytest.mark.parametrize(
    "stored",
    [
        {"permissions": {"get_spend_routes": True}},
        {"agent_id": "agent-1"},
        {"config": {"model_list": [{"model_name": "private"}]}},
        {"allowed_routes": ["management_routes"]},
        {"allowed_routes": ["llm_api_routes", "/global/spend/teams"]},
        {"metadata": {"allowed_passthrough_routes": ["/private"]}},
        {"metadata": {"allowed_vector_store_indexes": [{"index_name": "private", "index_permissions": ["read"]}]}},
        {"metadata": {"disable_global_guardrails": True}},
        {"metadata": {"opted_out_global_guardrails": ["pii"]}},
        {"metadata": {"throttle_on_budget_exceeded": True}},
        {"metadata": {"customer_org_id": "customer-1"}},
        {"metadata": {"customer_team_id": "customer-team-1"}},
        {"metadata": {"customer_member_id": "customer-member-1"}},
        {"metadata": {"end_user_budget_id": "budget-1"}},
        {"metadata": {"default_estimated_output_tokens": 1}},
        {"metadata": {"default_estimated_output_tokens_per_model": {"model-a": 1}}},
        {"metadata": {"model_limit_max_borrow_multiple": 2}},
        {"metadata": {"batch_enqueued_token_limit": 100}},
        {"metadata": {"max_batch_file_records": 5}},
        {"metadata": {"max_batch_file_uploads_per_day": 5}},
        {"metadata": {"max_file_downloads_per_minute": 5}},
        {"metadata": {"cache_params": {"similarity_threshold": 0.5}}},
        {"metadata": {"logging": [{"callback_name": "langfuse", "litellm_credential_name": "team-langfuse"}]}},
        {"access_group_ids": ["other-group"]},
        {"access_group_ids": ["team-group", "other-group"]},
    ],
)
def test_a_grant_only_an_admin_can_set_is_reported(stored: Mapping[str, object]) -> None:
    assert key_has_admin_only_grants(LiteLLM_VerificationToken.model_validate(stored), None, MEMBER_ROUTES, TEAM_GROUPS)


@pytest.mark.parametrize(
    "stored",
    [
        {},
        {"allowed_routes": None},
        {"allowed_routes": ["llm_api_routes", "info_routes"]},
        {"config": {"temperature": 0}},
        {"access_group_ids": None},
        {"access_group_ids": ["team-group"]},
        {"metadata": {"auto_registered": True, "jwt_claim_field": "client_id", "jwt_claim_value": "client-1"}},
        {"metadata": {"logging": [{"callback_name": "langfuse", "callback_vars": {"langfuse_host": "https://x"}}]}},
        {
            "rpm_limit": 50,
            "models": ["model-a"],
            "metadata": {
                "service_account_id": "ci",
                "allowed_passthrough_routes": [],
                "disable_global_guardrails": False,
            },
        },
    ],
)
def test_settings_a_member_could_have_chosen_are_not_reported(stored: Mapping[str, object]) -> None:
    assert not key_has_admin_only_grants(
        LiteLLM_VerificationToken.model_validate(stored), None, MEMBER_ROUTES, TEAM_GROUPS
    )


@pytest.mark.parametrize(
    "permission, reported",
    [
        ({"mcp_auth_profiles": {"server-1": "finance"}}, True),
        ({"mcp_auth_profiles": StoredProfileGrantError.UNAVAILABLE}, True),
        ({"apps": ["app-1"]}, True),
        ({"mcp_servers": ["server-1", "all-proxy-mcpservers"]}, True),
        ({"mcp_servers": ["server-1"], "vector_stores": ["store-1"], "models": ["model-a"]}, False),
    ],
)
def test_object_permission_grants(permission: Mapping[str, object], reported: bool) -> None:
    linked: Final = LiteLLM_ObjectPermissionTable.model_validate({"object_permission_id": "permission-1", **permission})
    assert key_has_admin_only_grants(LiteLLM_VerificationToken(), linked, MEMBER_ROUTES, TEAM_GROUPS) is reported
