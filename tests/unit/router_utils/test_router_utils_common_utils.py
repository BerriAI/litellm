import logging
from collections.abc import Callable, Mapping
from itertools import chain
from types import SimpleNamespace
from collections.abc import Mapping
from typing import Dict, Final, List, Optional, Union
from unittest.mock import AsyncMock, Mock, patch

import pytest

import litellm
from litellm import Router
from litellm.constants import ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.router_api import ChangeSet
from litellm.litellm_core_utils.routing_common_utils import (
    _deployment_supports_web_search,
    add_model_file_id_mappings,
    filter_team_based_models,
    filter_web_search_deployments,
    format_content_policy_no_fallback_note,
    format_fallback_outcome_message,
    provider_for_generic_call,
    resolve_model_group_alias,
    truncate_fallback_error_detail,
    PROVIDER_SCOPED_CREDENTIAL_PARAMS,
    warn_on_provider_credential_mismatch,
)
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.router import Deployment, FallbackSkipReason, LiteLLM_Params, ModelInfo, SkippedFallbackTarget
from litellm.types.utils import ProviderSpecificModelInfo
from tests.unit.conftest import BEDROCK_TTL_PROBE, ONE_HOUR_CACHE_WRITE_PRICE


class TestFilterTeamBasedModels:
    """Test cases for filter_team_based_models function"""

    @pytest.fixture
    def sample_deployments_with_teams(self) -> List[Dict]:
        """Sample deployments where some have team_id and some don't"""
        return [
            {"model_info": {"id": "deployment-1", "team_id": "team-a"}},
            {"model_info": {"id": "deployment-2", "team_id": "team-b"}},
            {
                "model_info": {
                    "id": "deployment-3"
                    # No team_id - should always be included
                }
            },
            {"model_info": {"id": "deployment-4", "team_id": "team-a"}},
        ]

    @pytest.fixture
    def sample_deployments_no_teams(self) -> List[Dict]:
        """Sample deployments with no team_id restrictions"""
        return [
            {"model_info": {"id": "deployment-1"}},
            {"model_info": {"id": "deployment-2"}},
        ]

    def test_an_admin_without_a_team_gets_a_400_for_a_model_name_two_teams_share(self) -> None:
        deployments: Final = [
            {"model_name": "shared-gpt", "model_info": {"id": "deployment-a", "team_id": "team-a"}},
            {"model_name": "shared-gpt", "model_info": {"id": "deployment-b", "team_id": "team-b"}},
        ]
        request_kwargs: Final = {
            "model": "shared-gpt",
            "metadata": {"user_api_key_auth": UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)},
        }

        with pytest.raises(
            litellm.BadRequestError, match="'shared-gpt' matches deployments from multiple teams"
        ) as error:
            filter_team_based_models(deployments, request_kwargs)

        assert error.value.model == "shared-gpt"
        assert error.value.status_code == 400

    def test_filter_team_based_models_none_request_kwargs(self, sample_deployments_with_teams):
        """Test that when request_kwargs is None, all deployments are returned unchanged"""
        result = filter_team_based_models(sample_deployments_with_teams, None)
        assert result == sample_deployments_with_teams

    def test_filter_team_based_models_empty_request_kwargs(self, sample_deployments_with_teams):
        """Test with empty request_kwargs"""
        result = filter_team_based_models(sample_deployments_with_teams, {})
        # Should include all deployments since no team_id in request
        assert len(result) == 1

    def test_filter_team_based_models_no_metadata(self, sample_deployments_with_teams):
        """Test with request_kwargs that has no metadata"""
        request_kwargs = {"some_other_key": "value"}
        result = filter_team_based_models(sample_deployments_with_teams, request_kwargs)
        # Should include only non-team based deployments
        assert len(result) == 1

    def test_filter_team_based_models_team_match_metadata(self, sample_deployments_with_teams):
        """Test filtering when team_id is in metadata"""
        request_kwargs = {"metadata": {"user_api_key_team_id": "team-a"}}
        result = filter_team_based_models(sample_deployments_with_teams, request_kwargs)

        # Should include:
        # - deployment-1 (team-a matches)
        # - deployment-3 (no team_id restriction)
        # - deployment-4 (team-a matches)
        # Should exclude:
        # - deployment-2 (team-b doesn't match)
        expected_ids = ["deployment-1", "deployment-3", "deployment-4"]
        result_ids = [d.get("model_info", {}).get("id") for d in result]
        assert sorted(result_ids) == sorted(expected_ids)

    def test_filter_team_based_models_team_match_litellm_metadata(self, sample_deployments_with_teams):
        """Test filtering when team_id is in litellm_metadata"""
        request_kwargs = {"litellm_metadata": {"user_api_key_team_id": "team-b"}}
        result = filter_team_based_models(sample_deployments_with_teams, request_kwargs)

        # Should include:
        # - deployment-2 (team-b matches)
        # - deployment-3 (no team_id restriction)
        # Should exclude:
        # - deployment-1 (team-a doesn't match)
        # - deployment-4 (team-a doesn't match)
        expected_ids = ["deployment-2", "deployment-3"]
        result_ids = [d.get("model_info", {}).get("id") for d in result]
        assert sorted(result_ids) == sorted(expected_ids)

    def test_filter_team_based_models_priority_metadata_over_litellm(self, sample_deployments_with_teams):
        """Test that metadata.user_api_key_team_id takes priority over litellm_metadata.user_api_key_team_id"""
        request_kwargs = {
            "metadata": {
                "user_api_key_team_id": "team-a",  # This should take priority
                "litellm_metadata": {"user_api_key_team_id": "team-b"},
            }
        }
        result = filter_team_based_models(sample_deployments_with_teams, request_kwargs)

        # Should filter based on team-a (from metadata, not litellm_metadata)
        expected_ids = ["deployment-1", "deployment-3", "deployment-4"]
        result_ids = [d.get("model_info", {}).get("id") for d in result]
        assert sorted(result_ids) == sorted(expected_ids)

    def test_filter_team_based_models_no_matching_team(self, sample_deployments_with_teams):
        """Test when request team doesn't match any deployment teams"""
        request_kwargs = {"metadata": {"user_api_key_team_id": "team-nonexistent"}}
        result = filter_team_based_models(sample_deployments_with_teams, request_kwargs)

        # Should only include deployment-3 (no team_id restriction)
        expected_ids = ["deployment-3"]
        result_ids = [d.get("model_info", {}).get("id") for d in result]
        assert result_ids == expected_ids

    def test_filter_team_based_models_no_team_restrictions(self, sample_deployments_no_teams):
        """Test with deployments that have no team restrictions"""
        request_kwargs = {"metadata": {"user_api_key_team_id": "any-team"}}
        result = filter_team_based_models(sample_deployments_no_teams, request_kwargs)

        # Should include all deployments since none have team_id restrictions
        assert result == sample_deployments_no_teams

    def test_filter_team_based_models_missing_model_info(self):
        """Test with deployments missing model_info"""
        deployments = [
            {"model_info": {"id": "deployment-1", "team_id": "team-a"}},
            {
                # Missing model_info entirely
            },
            {
                "model_info": {
                    # Missing id
                    "team_id": "team-b"
                }
            },
        ]

        request_kwargs = {"metadata": {"user_api_key_team_id": "team-a"}}
        result = filter_team_based_models(deployments, request_kwargs)

        # Should handle missing model_info gracefully
        # deployment-1 should be included (team matches)
        # others should be included since they don't have proper team_id setup
        assert len(result) >= 1  # At least deployment-1 should be included

    def test_filter_team_based_models_dict_input(self):
        """Test with Dict input instead of List[Dict]"""
        # Note: Based on the function signature, it accepts Union[List[Dict], Dict]
        # But the implementation seems to expect List[Dict] for the filtering logic
        # This test documents the current behavior
        deployments_dict = {"key1": "value1", "key2": "value2"}

        request_kwargs = {"metadata": {"user_api_key_team_id": "team-a"}}

        # This should not crash, though the filtering logic won't apply to Dict input
        result = filter_team_based_models(deployments_dict, request_kwargs)
        # The function will likely return the dict unchanged or handle it differently
        assert result is not None

    def test_filter_team_based_models_empty_deployments(self):
        """Test with empty deployments list"""
        result = filter_team_based_models([], {"metadata": {"user_api_key_team_id": "team-a"}})
        assert result == []

    def test_filter_team_based_models_none_team_id_in_deployment(self):
        """Test with explicit None team_id in deployment"""
        deployments = [
            {"model_info": {"id": "deployment-1", "team_id": None}},
            {"model_info": {"id": "deployment-2", "team_id": "team-a"}},
        ]

        request_kwargs = {"metadata": {"user_api_key_team_id": "team-a"}}
        result = filter_team_based_models(deployments, request_kwargs)

        # Both should be included:
        # - deployment-1 (None team_id is treated as no restriction)
        # - deployment-2 (team matches)
        expected_ids = ["deployment-1", "deployment-2"]
        result_ids = [d.get("model_info", {}).get("id") for d in result]
        assert sorted(result_ids) == sorted(expected_ids)


class TestDeploymentSupportsWebSearch:
    """Test cases for _deployment_supports_web_search helper function"""

    def test_model_info_true(self):
        """model_info.supports_web_search=True returns True"""
        deployment = {"model_info": {"supports_web_search": True}}
        assert _deployment_supports_web_search(deployment) is True

    def test_model_info_false(self):
        """model_info.supports_web_search=False returns False"""
        deployment = {"model_info": {"supports_web_search": False}}
        assert _deployment_supports_web_search(deployment) is False

    def test_no_config_defaults_to_true(self):
        """When no supports_web_search in config, default to True"""
        deployment = {"litellm_params": {"model": "gpt-4"}, "model_info": {"id": "123"}}
        assert _deployment_supports_web_search(deployment) is True

    def test_empty_deployment_defaults_to_true(self):
        """Empty deployment defaults to True"""
        assert _deployment_supports_web_search({}) is True

    def test_missing_model_info_defaults_to_true(self):
        """When model_info missing, default to True"""
        deployment = {"litellm_params": {"model": "gpt-4"}}
        assert _deployment_supports_web_search(deployment) is True


class TestFilterWebSearchDeployments:
    """Test cases for filter_web_search_deployments function"""

    @pytest.fixture
    def sample_deployments(self) -> List[Dict]:
        """Sample deployments with varying web search support"""
        return [
            {"model_info": {"id": "deployment-1"}},  # default True
            {"model_info": {"id": "deployment-2", "supports_web_search": True}},
            {"model_info": {"id": "deployment-3", "supports_web_search": False}},
        ]

    def test_no_request_kwargs_returns_all(self, sample_deployments):
        """When request_kwargs is None, return all deployments"""
        result = filter_web_search_deployments(sample_deployments, None)
        assert result == sample_deployments

    def test_no_tools_returns_all(self, sample_deployments):
        """When no tools in request, return all deployments"""
        result = filter_web_search_deployments(sample_deployments, {"other": "value"})
        assert result == sample_deployments

    def test_empty_tools_returns_all(self, sample_deployments):
        """When tools list is empty, return all deployments"""
        result = filter_web_search_deployments(sample_deployments, {"tools": []})
        assert result == sample_deployments

    def test_none_tools_returns_all(self, sample_deployments):
        """When tools is explicitly None, return all deployments (regression test for #17672)"""
        result = filter_web_search_deployments(sample_deployments, {"tools": None})
        assert result == sample_deployments

    def test_non_web_search_tools_returns_all(self, sample_deployments):
        """When tools don't include web_search, return all deployments"""
        request_kwargs = {"tools": [{"type": "function", "function": {}}]}
        result = filter_web_search_deployments(sample_deployments, request_kwargs)
        assert result == sample_deployments

    def test_web_search_filters_unsupported(self, sample_deployments):
        """When web_search tool present, filter out deployments that don't support it"""
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments(sample_deployments, request_kwargs)
        # Should exclude deployment-3 (supports_web_search=False)
        assert len(result) == 2
        result_ids = [d["model_info"]["id"] for d in result]
        assert "deployment-1" in result_ids
        assert "deployment-2" in result_ids
        assert "deployment-3" not in result_ids

    def test_web_search_in_a_tuple_filters_unsupported(self, sample_deployments: list[dict[str, object]]) -> None:
        result: Final = filter_web_search_deployments(sample_deployments, {"tools": ({"type": "web_search"},)})
        assert [d["model_info"]["id"] for d in result] == ["deployment-1", "deployment-2"]

    @pytest.mark.parametrize("tool_type", [{}, [], None, 5], ids=["object", "list", "null", "int"])
    def test_a_non_string_tool_type_is_no_web_search_request(
        self, sample_deployments: list[dict[str, object]], tool_type: object
    ) -> None:
        result: Final = filter_web_search_deployments(
            sample_deployments, {"tools": [{"type": tool_type}, {"type": "function"}]}
        )
        assert result == sample_deployments

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 1},
            {"type": "web_search_20260301", "name": "web_search"},
            {"googleSearch": {}},
            {"google_search": {}},
        ],
        ids=["anthropic_versioned", "anthropic_newer_version", "gemini_camel_case", "gemini_snake_case"],
    )
    def test_a_provider_native_web_search_tool_filters_unsupported(
        self, sample_deployments: list[dict[str, object]], tool: dict[str, object]
    ) -> None:
        result: Final = filter_web_search_deployments(sample_deployments, {"tools": [{"type": "function"}, tool]})
        assert [d["model_info"]["id"] for d in result] == ["deployment-1", "deployment-2"]

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "function", "function": {"name": "web_search"}},
            {"codeExecution": {}},
        ],
        ids=["function_named_web_search", "gemini_code_execution"],
    )
    def test_a_tool_that_is_no_web_search_keeps_every_deployment(
        self, sample_deployments: list[dict[str, object]], tool: dict[str, object]
    ) -> None:
        assert filter_web_search_deployments(sample_deployments, {"tools": [tool]}) == sample_deployments

    def test_web_search_preview_filters_unsupported(self, sample_deployments):
        """web_search_preview type should also trigger filtering"""
        request_kwargs = {"tools": [{"type": "web_search_preview"}]}
        result = filter_web_search_deployments(sample_deployments, request_kwargs)
        assert len(result) == 2
        result_ids = [d["model_info"]["id"] for d in result]
        assert "deployment-3" not in result_ids

    def test_web_search_with_other_tools(self, sample_deployments):
        """Web search filtering works when mixed with other tools"""
        request_kwargs = {
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {"type": "web_search"},
            ]
        }
        result = filter_web_search_deployments(sample_deployments, request_kwargs)
        assert len(result) == 2
        result_ids = [d["model_info"]["id"] for d in result]
        assert "deployment-3" not in result_ids

    def test_all_deployments_support_web_search(self):
        """When all deployments support web search, none are filtered"""
        deployments = [
            {"model_info": {"id": "d1", "supports_web_search": True}},
            {"model_info": {"id": "d2", "supports_web_search": True}},
        ]
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments(deployments, request_kwargs)
        assert len(result) == 2

    def test_no_deployments_support_web_search(self):
        """When no deployments support web search, all are filtered out"""
        deployments = [
            {"model_info": {"id": "d1", "supports_web_search": False}},
            {"model_info": {"id": "d2", "supports_web_search": False}},
        ]
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments(deployments, request_kwargs)
        assert len(result) == 0

    def test_missing_config_defaults_to_supported(self):
        """Deployments without supports_web_search config default to True"""
        deployments = [
            {"model_info": {"id": "d1"}},  # No supports_web_search - defaults to True
            {"model_info": {"id": "d2"}},  # No supports_web_search - defaults to True
            {"model_info": {"id": "d3", "supports_web_search": False}},  # Explicit False
        ]
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments(deployments, request_kwargs)
        # d1 and d2 should be included (default True), d3 excluded (explicit False)
        assert len(result) == 2
        result_ids = [d["model_info"]["id"] for d in result]
        assert "d1" in result_ids
        assert "d2" in result_ids
        assert "d3" not in result_ids

    def test_empty_deployments_list(self):
        """Empty deployments list returns empty list"""
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments([], request_kwargs)
        assert result == []

    def test_dict_deployment_passthrough(self):
        """When deployment is a dict (single deployment), pass through unchanged"""
        deployment = {"model_info": {"id": "d1", "supports_web_search": False}}
        request_kwargs = {"tools": [{"type": "web_search"}]}
        result = filter_web_search_deployments(deployment, request_kwargs)
        # Should return the dict unchanged, not filter it
        assert result == deployment


@pytest.mark.asyncio
async def test_filter_deployments_by_model_access_groups_access_group_only_key():
    """
    Access-group-only keys should only route to deployments in allowed groups,
    even when multiple deployments share the same public model name.
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-5",
                "litellm_params": {"model": "openai/gpt-5.1", "api_key": "key-1", "mock_response": "ag1"},
                "model_info": {"id": "ag1", "access_groups": ["AG1"]},
            },
            {
                "model_name": "gpt-5",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "key-2", "mock_response": "ag2"},
                "model_info": {"id": "ag2", "access_groups": ["AG2"]},
            },
        ]
    )

    scoped_key = UserAPIKeyAuth(
        api_key="hashed-key",
        team_id="team-2",
        models=["AG2"],
        team_models=["AG2"],
    )
    metadata = {"user_api_key_team_id": "team-2", "user_api_key_auth": scoped_key}

    healthy = await router.select("gpt-5", {"metadata": metadata}, kind="healthy")
    served = {
        (
            await router.acompletion(
                model="gpt-5", messages=[{"role": "user", "content": "hi"}], metadata=dict(metadata)
            )
        )._hidden_params["model_id"]
        for _ in range(5)
    }

    assert [deployment["model_info"]["id"] for deployment in healthy] == ["ag2"]
    assert served == {"ag2"}


def _shared_name_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-1", "mock_response": "open"},
                "model_info": {"id": "open"},
            },
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-2", "mock_response": "grouped"},
                "model_info": {"id": "grouped", "access_groups": ["G"]},
            },
        ]
    )


def _auth_held_to(scope: tuple[str, ...], key_models: list[str] | None = None) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", models=key_models or [])
    auth.apply_object_model_scopes((scope,))
    return auth


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth", "expected"),
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-key"), {"open", "grouped"}, id="unrestricted"),
        pytest.param(_auth_held_to(("G",)), {"grouped"}, id="end-user-or-project"),
        pytest.param(_auth_held_to(("G",), key_models=["gpub"]), {"grouped"}, id="team-under-a-key-naming-the-model"),
        pytest.param(_auth_held_to(("G", "gp*")), {"open", "grouped"}, id="a-pattern-reaching-the-model"),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed-key").with_customer_model_scopes((("G",),)),
            {"grouped"},
            id="customer-usage",
        ),
        pytest.param(
            UserAPIKeyAuth(
                api_key="hashed-key",
                customer_hierarchy=CustomerHierarchyAuth(
                    scopes=(CustomerScopeAuth(key="customer_member", entity_id="member", allowed_models=("G",)),)
                ),
            ),
            {"grouped"},
            id="customer-hierarchy",
        ),
    ],
)
async def test_a_callers_other_model_lists_keep_a_shared_name_to_their_access_groups(
    auth: UserAPIKeyAuth, expected: set[str]
) -> None:
    router: Final = _shared_name_router()
    metadata: Final = {"user_api_key_auth": auth}

    healthy: Final = await router.select("gpub", {"model": "gpub", "metadata": metadata}, kind="healthy")
    served: Final = {
        (
            await router.acompletion(
                model="gpub", messages=[{"role": "user", "content": "hi"}], metadata=dict(metadata)
            )
        )._hidden_params["model_id"]
        for _ in range(10)
    }

    assert {deployment["model_info"]["id"] for deployment in healthy} == expected
    assert served <= expected


@pytest.mark.asyncio
async def test_a_model_list_reaching_a_pinned_deployment_through_a_pattern_keeps_it() -> None:
    auth: Final = UserAPIKeyAuth(api_key="hashed-key").with_customer_model_scopes((("G", "gp*"),))

    response: Final = await _shared_name_router().acompletion(
        model="open", messages=[{"role": "user", "content": "hi"}], metadata={"user_api_key_auth": auth}
    )

    assert response._hidden_params["model_id"] == "open"


def test_the_routable_lookup_sees_a_pattern_reaching_the_model_as_calls_do() -> None:
    routable: Final = _shared_name_router().registry().deployments(
        "gpub", source="routable", request={"metadata": {"user_api_key_auth": _auth_held_to(("G", "gp*"))}}
    )

    assert {deployment["model_info"]["id"] for deployment in routable} == {"open", "grouped"}


@pytest.mark.asyncio
async def test_a_scope_naming_a_router_alias_reaches_its_targets_deployments_and_a_key_does_not() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-1", "mock_response": "open"},
                "model_info": {"id": "open"},
            },
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-2", "mock_response": "grouped"},
                "model_info": {"id": "grouped", "access_groups": ["G"]},
            },
        ],
        model_group_alias={"fast": "gpub"},
    )
    scoped: Final = {"user_api_key_auth": _auth_held_to(("fast", "G"))}
    keyed: Final = {"user_api_key_auth": UserAPIKeyAuth(api_key="hashed-key", models=["fast", "G"])}

    scoped_healthy: Final = await router.select("fast", {"model": "fast", "metadata": scoped}, kind="healthy")
    keyed_healthy: Final = await router.select("fast", {"model": "fast", "metadata": keyed}, kind="healthy")

    assert {deployment["model_info"]["id"] for deployment in scoped_healthy} == {"open", "grouped"}
    assert {deployment["model_info"]["id"] for deployment in keyed_healthy} == {"grouped"}


def _wildcard_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "key-1", "mock_response": "open"},
                "model_info": {"id": "open"},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "key-2", "mock_response": "grouped"},
                "model_info": {"id": "grouped", "access_groups": ["G"]},
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth", "expected"),
    [
        pytest.param(_auth_held_to(("G",)), {"grouped"}, id="end-user-kept-to-its-group"),
        pytest.param(_auth_held_to(("G", "openai/*")), {"open", "grouped"}, id="end-user-with-the-pattern"),
        pytest.param(UserAPIKeyAuth(api_key="hashed-key", models=["G"]), {"open", "grouped"}, id="key-as-on-main"),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed-key", models=["G", "openai/*"]),
            {"open", "grouped"},
            id="key-with-the-pattern-as-on-main",
        ),
    ],
)
async def test_a_wildcard_route_is_narrowed_by_model_scopes_only(auth: UserAPIKeyAuth, expected: set[str]) -> None:
    healthy: Final = await _wildcard_router().select(
        "openai/gpt-6-luna",
        {"model": "openai/gpt-6-luna", "metadata": {"user_api_key_auth": auth}},
        kind="healthy",
    )

    assert {deployment["model_info"]["id"] for deployment in healthy} == expected


@pytest.mark.asyncio
async def test_a_fallback_hop_to_a_wildcard_model_gets_the_grant_a_direct_call_gets() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-0", "mock_response": "primary"},
                "model_info": {"id": "primary", "access_groups": ["G"]},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "key-1", "mock_response": "open"},
                "model_info": {"id": "open"},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "key-2", "mock_response": "grouped"},
                "model_info": {"id": "grouped", "access_groups": ["G"]},
            },
        ]
    )
    auth: Final = _auth_held_to(("G", "openai/*"))

    served: Final = {
        (
            await router.acompletion(
                model="primary",
                messages=[{"role": "user", "content": "hi"}],
                metadata={"user_api_key_auth": auth},
                mock_testing_fallbacks=True,
                fallbacks=["openai/gpt-6-luna"],
            )
        )._hidden_params["model_id"]
        for _ in range(24)
    }

    assert served == {"open", "grouped"}


@pytest.mark.asyncio
async def test_an_auth_object_carrying_only_key_models_still_routes_by_them() -> None:
    auth: Final = SimpleNamespace(models=["G"], team_models=[])

    healthy: Final = await _shared_name_router().select(
        "gpub", {"model": "gpub", "metadata": {"user_api_key_auth": auth}}, kind="healthy"
    )

    assert [deployment["model_info"]["id"] for deployment in healthy] == ["grouped"]


def _disjoint_groups_router(
    fallbacks: list[dict[str, list[str]]] | None = None, retry_policy: Mapping[str, object] | None = None
) -> Router:
    return Router(
        fallbacks=fallbacks,
        retry_policy=retry_policy,
        model_list=[
            {
                "model_name": "inter",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-1", "mock_response": "g"},
                "model_info": {"id": "g-only", "access_groups": ["G"]},
            },
            {
                "model_name": "inter",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-2", "mock_response": "h"},
                "model_info": {"id": "h-only", "access_groups": ["H"]},
            },
            {
                "model_name": "solo",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-3", "mock_response": "solo"},
                "model_info": {"id": "solo"},
            },
            {
                "model_name": "broken",
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_key": "key-4",
                    "mock_response": "litellm.InternalServerError",
                },
                "model_info": {"id": "broken"},
            },
        ]
    )


@pytest.mark.asyncio
async def test_model_limits_sharing_no_deployment_of_the_model_refuse_with_a_model_access_error() -> None:
    auth: Final = _auth_held_to(("G",), key_models=["H"])

    with pytest.raises(litellm.PermissionDeniedError) as refused:
        await _disjoint_groups_router().acompletion(
            model="inter", messages=[{"role": "user", "content": "hi"}], metadata={"user_api_key_auth": auth}
        )

    assert type(refused.value) is litellm.PermissionDeniedError
    assert refused.value.status_code == 403
    assert (refused.value.type, refused.value.param) == ("key_model_access_denied", "model")
    assert "model limits" in refused.value.message
    assert "'inter'" in refused.value.message


@pytest.mark.asyncio
async def test_a_model_limits_refusal_under_a_retry_policy_still_falls_back() -> None:
    router: Final = _disjoint_groups_router(retry_policy={"DefaultRetries": 3, "PermissionDeniedErrorRetries": 3})
    metadata: Final = {"user_api_key_auth": _auth_held_to(("G",), key_models=["H"])}

    with pytest.raises(litellm.PermissionDeniedError):
        await router.acompletion(model="inter", messages=[{"role": "user", "content": "hi"}], metadata=metadata)
    response: Final = await router.acompletion(
        model="inter", messages=[{"role": "user", "content": "hi"}], metadata=metadata, fallbacks=["solo"]
    )

    assert response._hidden_params["model_id"] == "solo"


@pytest.mark.asyncio
async def test_a_model_limits_refusal_names_no_fallback_to_configure() -> None:
    router: Final = _disjoint_groups_router(fallbacks=[{"solo": ["inter"]}])

    with pytest.raises(litellm.PermissionDeniedError) as refused:
        await router.acompletion(
            model="inter",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"user_api_key_auth": _auth_held_to(("G",), key_models=["H"])},
        )

    assert "fallback" not in refused.value.message.lower()


@pytest.mark.asyncio
async def test_a_model_limits_refusal_whose_fallback_fails_says_the_fallback_failed() -> None:
    with pytest.raises(litellm.PermissionDeniedError) as refused:
        await _disjoint_groups_router().acompletion(
            model="inter",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"user_api_key_auth": _auth_held_to(("G",), key_models=["H"])},
            fallbacks=["broken"],
        )

    assert "model limits" in refused.value.message
    assert "also failed" in refused.value.message


@pytest.mark.asyncio
async def test_an_upstream_model_access_refusal_keeps_the_fallback_hint() -> None:
    import httpx

    upstream: Final = litellm.PermissionDeniedError(
        message="upstream refused",
        llm_provider="openai",
        model="gpt-6.3-astra",
        response=httpx.Response(status_code=403, request=httpx.Request("POST", "https://litellm.invalid")),
        body={"type": "key_model_access_denied", "param": "model"},
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "upstream",
                "litellm_params": {"model": "openai/gpt-6.3-astra", "api_key": "key-1"},
                "model_info": {"id": "upstream"},
            },
        ],
        fallbacks=[{"solo": ["upstream"]}],
    )

    with pytest.raises(litellm.PermissionDeniedError) as refused:
        await router.acompletion(
            model="upstream", messages=[{"role": "user", "content": "hi"}], mock_response=upstream
        )

    assert "Add a fallbacks entry" in refused.value.message


@pytest.mark.asyncio
async def test_a_model_refused_by_model_limits_still_falls_back() -> None:
    auth: Final = _auth_held_to(("G",), key_models=["H"])

    response: Final = await _disjoint_groups_router().acompletion(
        model="inter",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"user_api_key_auth": auth},
        fallbacks=["solo"],
    )

    assert response._hidden_params["model_id"] == "solo"


@pytest.mark.asyncio
async def test_a_container_create_the_model_limits_refuse_never_reaches_the_provider() -> None:
    auth: Final = _auth_held_to(("G",), key_models=["H"])

    with patch("litellm.containers.acreate_container", new_callable=AsyncMock) as create:
        with pytest.raises(litellm.PermissionDeniedError) as refused:
            await _disjoint_groups_router(retry_policy={"DefaultRetries": 2}).acreate_container(
                model="inter", name="sandbox", metadata={"user_api_key_auth": auth}
            )

    assert refused.value.status_code == 403
    assert "model limits" in refused.value.message
    create.assert_not_called()


@pytest.mark.asyncio
async def test_a_container_create_for_a_name_no_deployment_serves_still_passes_through() -> None:
    auth: Final = _auth_held_to(("G",), key_models=["H"])

    with patch("litellm.containers.acreate_container", new_callable=AsyncMock) as create:
        create.return_value = {"id": "cntr_upstream"}
        served: Final = await _disjoint_groups_router().acreate_container(
            model="not-a-group", name="sandbox", metadata={"user_api_key_auth": auth}
        )

    assert served["id"] == "cntr_upstream"
    assert (create.call_args.kwargs["model"], "api_key" in create.call_args.kwargs) == ("not-a-group", False)


class TestAddModelFileIdMappings:
    """Test cases for add_model_file_id_mappings.

    The router may pass either a list of deployment dicts (multiple matched
    deployments) or a single deployment dict (when a specific deployment was
    resolved, e.g. because the requested model matched a `model_info.id`).
    Both shapes must produce a `{model_id: file_id}` mapping by extracting
    `model_info.id` from each deployment.
    """

    @staticmethod
    def _make_response(file_id: str):
        response = Mock()
        response.id = file_id
        return response

    def test_should_map_each_deployment_id_when_given_list(self):
        deployments = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {"id": "deployment-1"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {"id": "deployment-2"},
            },
        ]
        responses = [self._make_response("file-1"), self._make_response("file-2")]

        result = add_model_file_id_mappings(deployments, responses)

        assert result == {"deployment-1": "file-1", "deployment-2": "file-2"}

    def test_should_extract_model_info_id_when_given_single_deployment_dict(self):
        """Regression test: when `_common_checks_available_deployment` resolves
        a specific deployment (returned as a dict, not a list), the function
        must still extract `model_info.id` rather than iterate over the
        deployment's own keys (`model_name`, `litellm_params`, `model_info`).
        """
        deployment = {
            "model_name": "gpt-4",
            "litellm_params": {"model": "gpt-4", "api_key": "sk-test"},
            "model_info": {"id": "deployment-1", "mode": "chat"},
        }
        responses = [self._make_response("file-1")]

        result = add_model_file_id_mappings(deployment, responses)

        assert result == {"deployment-1": "file-1"}
        assert all(isinstance(v, str) for v in result.values())

    def test_should_handle_batch_model_when_id_matches_model_name(self):
        """Regression test for the batch-model case: when `model_info.id` is
        intentionally set equal to `model_name`, the router resolves a single
        deployment via `has_model_id` and returns it as a dict. The mapping
        must contain only `{id: file_id}` with string values so the resulting
        `LiteLLM_ManagedFileTable` Pydantic validation passes.
        """
        deployment = {
            "model_name": "openai/openai/gpt-5.5-batch",
            "litellm_params": {
                "model": "openai/gpt-5.5",
                "api_key": "sk-test",
                "tpm": 40000000,
                "rpm": 15000,
            },
            "model_info": {
                "id": "openai/openai/gpt-5.5-batch",
                "mode": "batch",
                "base_model": "gpt-5.5",
                "access_groups": ["default-models"],
            },
        }
        responses = [self._make_response("file-batch-1")]

        result = add_model_file_id_mappings(deployment, responses)

        # Bug case would have produced keys ["model_name", "litellm_params",
        # "model_info"] with non-string values.
        assert result == {"openai/openai/gpt-5.5-batch": "file-batch-1"}
        assert "litellm_params" not in result
        assert "model_info" not in result

    def test_should_skip_deployment_when_model_info_id_missing(self):
        deployments = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {"id": "deployment-2"},
            },
        ]
        responses = [self._make_response("file-1"), self._make_response("file-2")]

        result = add_model_file_id_mappings(deployments, responses)

        assert result == {"deployment-2": "file-2"}

    def test_should_return_empty_mapping_when_given_empty_list(self):
        result = add_model_file_id_mappings([], [])
        assert result == {}


class TestResolveModelGroupAlias:
    """``model_group_alias`` maps reach this helper from validated config and
    from key/team rows, so both entry shapes must resolve and malformed entries
    must not raise mid-request."""

    @pytest.mark.parametrize(
        "alias_map, expected",
        [
            ({"group-a": "group-b"}, "group-b"),
            ({"group-a": {"model": "group-b", "hidden": True}}, "group-b"),
            ({"group-a": {"model": "group-b"}}, "group-b"),
            ({"other": "group-b"}, None),
            ({}, None),
            (None, None),
            ("not-a-map", None),
            ({"group-a": {"hidden": True}}, None),
            ({"group-a": {"model": 5}}, None),
            ({"group-a": 5}, None),
            ({"group-a": None}, None),
            ({"group-a": ""}, None),
        ],
    )
    def test_resolves_both_entry_shapes_and_tolerates_malformed_entries(self, alias_map, expected):
        assert resolve_model_group_alias(alias_map, "group-a") == expected

    def test_router_alias_resolution_uses_the_shared_helper(self):
        router = Router(
            model_list=[
                {
                    "model_name": "group-b",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"},
                }
            ],
            model_group_alias={"group-a": "group-b", "group-item": {"model": "group-b", "hidden": True}},
        )

        assert router.get_model_from_alias("group-a") == "group-b"
        assert router.get_model_from_alias("group-item") == "group-b"
        assert router.get_model_from_alias("group-b") is None


class TestTruncateFallbackErrorDetail:
    def test_short_detail_is_returned_unchanged(self):
        assert truncate_fallback_error_detail("boom") == "boom"

    def test_detail_at_the_limit_is_returned_unchanged(self):
        detail = "x" * ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS
        assert truncate_fallback_error_detail(detail) == detail

    def test_long_detail_is_bounded_and_reports_what_was_dropped(self):
        detail = "x" * (ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS + 500)

        truncated = truncate_fallback_error_detail(detail)

        assert truncated.startswith("x" * ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS)
        assert truncated.endswith("... [truncated 500 characters]")
        assert len(truncated) < len(detail)

    def test_a_megabyte_of_detail_comes_back_small(self):
        """The detail is what a fallback level records about the level below it, so it has
        to stay small enough that a walk over many model groups cannot compound it into an
        output volume that starves the process."""
        assert len(truncate_fallback_error_detail("x" * 1_000_000)) < 3_000


def test_format_fallback_outcome_reports_unauthorized_skips_without_failure_detail() -> None:
    message: Final = format_fallback_outcome_message(
        "primary",
        ("restricted-model",),
        "",
        skipped=(SkippedFallbackTarget("restricted-model", FallbackSkipReason.NOT_AUTHORIZED),),
    )

    assert "Fallback to restricted-model was skipped because the caller is not authorized to call it." in message
    assert "also failed" not in message


def test_format_fallback_outcome_separates_attempted_failures_from_skipped_targets() -> None:
    message: Final = format_fallback_outcome_message(
        "primary",
        ("restricted-model", "dead-allowed"),
        "boom",
        skipped=(SkippedFallbackTarget("restricted-model", FallbackSkipReason.NOT_AUTHORIZED),),
    )
    failed_sentence: Final = message.split("Fallback to dead-allowed also failed:", 1)[1].split(
        " Fallback to restricted-model was skipped", 1
    )[0]

    assert "Fallback to dead-allowed also failed: boom" in message
    assert "Fallback to restricted-model was skipped because the caller is not authorized" in message
    assert "restricted-model" not in failed_sentence


def test_format_fallback_outcome_uses_plural_for_multiple_over_budget_skips() -> None:
    message: Final = format_fallback_outcome_message(
        "primary",
        ("paid-one", "paid-two"),
        "",
        skipped=(
            SkippedFallbackTarget("paid-one", FallbackSkipReason.OVER_BUDGET),
            SkippedFallbackTarget("paid-two", FallbackSkipReason.OVER_BUDGET),
        ),
    )

    assert "Fallback to paid-one, paid-two was skipped because the caller is over budget for them." in message


def test_format_fallback_outcome_names_every_group_skipped_for_its_configured_mode() -> None:
    message: Final = format_fallback_outcome_message(
        "document-ocr",
        ("chat-one", "chat-two", "reachable"),
        "boom",
        skipped=(
            SkippedFallbackTarget("chat-one", FallbackSkipReason.MODE_INCOMPATIBLE),
            SkippedFallbackTarget("chat-two", FallbackSkipReason.MODE_INCOMPATIBLE),
        ),
    )

    assert message.endswith(
        "Fallback to reachable also failed: boom "
        "Fallback to chat-one, chat-two was skipped because they cannot serve this call type."
    )


def test_format_fallback_outcome_preserves_attempted_failure_wording_without_skips() -> None:
    assert (
        format_fallback_outcome_message("primary", ("fallback",), "detail")
        == "\n\nLiteLLM: model group 'primary' failed with the error above. "
        "Fallback to fallback also failed: detail"
    )


def test_content_policy_note_explains_the_failure_when_fallbacks_are_a_plain_model_list() -> None:
    note: Final = format_content_policy_no_fallback_note("gpt-bg", ("gpt-bg",), None, ["backup"], False)

    assert "content_policy_fallback=None" in note
    assert "LiteLLM: model group 'gpt-bg' failed with the error above. No fallback was attempted." in note
    assert "Fallbacks are configured for" not in note


class TestWarnOnProviderCredentialMismatch:
    """A deployment that carries one provider's credentials while resolving to
    another is silently broken: litellm ignores the credentials and sends the
    request to the resolved provider, which 401s. The classic shape is a bedrock
    model group where one entry lost its route prefix, which fails only on the
    requests the router happens to send to that entry."""

    def test_warns_when_aws_params_sit_on_an_anthropic_model(self):
        warning = warn_on_provider_credential_mismatch(
            model_name="claude-sonnet-5",
            litellm_params={"model": "claude-sonnet-5", "aws_region_name": "eu-central-1"},
        )

        assert warning is not None
        assert "aws_region_name" in warning
        assert "anthropic" in warning
        assert "bedrock/claude-sonnet-5" in warning

    def test_silent_when_the_prefix_is_present(self):
        assert (
            warn_on_provider_credential_mismatch(
                model_name="claude-sonnet-5",
                litellm_params={
                    "model": "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                    "aws_region_name": "eu-central-1",
                },
            )
            is None
        )

    def test_silent_when_custom_llm_provider_supplies_the_route(self):
        """An operator may name the provider explicitly instead of prefixing the
        model; that is consistent and must not warn."""
        assert (
            warn_on_provider_credential_mismatch(
                model_name="claude-sonnet-5",
                litellm_params={
                    "model": "anthropic.claude-sonnet-4-5-20250929-v1:0",
                    "custom_llm_provider": "bedrock",
                    "aws_region_name": "eu-central-1",
                },
            )
            is None
        )

    def test_silent_when_no_provider_scoped_credentials_are_set(self):
        assert warn_on_provider_credential_mismatch(model_name="gpt-5.5", litellm_params={"model": "gpt-5.5"}) is None

    def test_vertex_params_name_vertex_not_bedrock(self):
        """The hint must follow the params that were actually set, otherwise it
        sends the operator to the wrong prefix."""
        warning = warn_on_provider_credential_mismatch(
            model_name="claude-on-vertex",
            litellm_params={"model": "claude-sonnet-5", "vertex_project": "my-project"},
        )

        assert warning is not None
        assert "vertex_ai/claude-sonnet-5" in warning
        assert "bedrock" not in warning

    def test_silent_when_claude_on_google_cloud_reads_the_google_credentials(self):
        assert (
            warn_on_provider_credential_mismatch(
                model_name="claude-gcp",
                litellm_params={
                    "model": "anthropic_google_cloud/claude-haiku-5-5",
                    "vertex_credentials": "/path/to/service-account.json",
                    "vertex_project": "my-project",
                },
            )
            is None
        )

    def test_vertex_location_still_warns_on_claude_on_google_cloud(self):
        warning = warn_on_provider_credential_mismatch(
            model_name="claude-gcp",
            litellm_params={"model": "anthropic_google_cloud/claude-haiku-5-5", "vertex_location": "us-east5"},
        )

        assert warning is not None
        assert "vertex_location" in warning

    def test_silent_for_a_model_litellm_cannot_classify(self):
        """An unresolvable model must not warn and must not raise: this runs on
        the router startup path, so a wrong guess would spam every boot."""
        assert (
            warn_on_provider_credential_mismatch(
                model_name="mystery",
                litellm_params={"model": "not-a-real-provider-model-xyz", "aws_region_name": "us-east-1"},
            )
            is None
        )

    def test_router_warns_for_a_config_shaped_model_list(self, caplog):
        """The whole point is that this fires where operators declare models, so
        drive Router rather than the helper."""
        with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
            Router(
                model_list=[
                    {
                        "model_name": "claude-sonnet-5",
                        "litellm_params": {
                            "model": "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                            "aws_region_name": "us-east-1",
                        },
                    },
                    {
                        "model_name": "claude-sonnet-5",
                        "litellm_params": {
                            "model": "claude-sonnet-5",
                            "aws_region_name": "us-east-1",
                        },
                    },
                ]
            )

        mismatch_warnings = [r for r in caplog.records if "resolves to provider" in r.getMessage()]
        assert len(mismatch_warnings) == 1, (
            f"exactly the prefix-less deployment should warn; got {[r.getMessage() for r in mismatch_warnings]}"
        )
        assert "aws_region_name" in mismatch_warnings[0].getMessage()

    @pytest.mark.parametrize(
        "model",
        [
            "bedrock/mantle/anthropic.claude-sonnet-4-5-20250929-v1:0",
            "bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "sagemaker/my-endpoint",
        ],
    )
    def test_silent_for_every_aws_family_route(self, model):
        """The AWS family is wider than 'bedrock': mantle, sagemaker and the
        sagemaker variants all read aws_* legitimately. Warning on any of them
        would tell an operator to 'fix' a working deployment, so the provider
        set is derived from LlmProviders rather than hand-listed."""
        assert (
            warn_on_provider_credential_mismatch(
                model_name="aws-deployment",
                litellm_params={"model": model, "aws_region_name": "us-east-1"},
            )
            is None
        )

    def test_every_aws_family_provider_is_covered(self):
        """Pins the derivation itself: a newly added bedrock_*/sagemaker_* provider
        must join the set automatically, or it starts drawing false warnings."""
        from litellm.types.utils import LlmProviders

        aws_family = {p.value for p in LlmProviders if p.value.startswith(("bedrock", "sagemaker"))}
        assert aws_family <= PROVIDER_SCOPED_CREDENTIAL_PARAMS["aws_region_name"]
        assert {"bedrock", "bedrock_mantle", "sagemaker", "sagemaker_chat", "sagemaker_nova"} <= aws_family

    def test_silent_when_credentials_come_from_a_named_credential(self):
        """Named credentials resolve after registration, so the params are absent
        here. Warning on that absence would fire on every such deployment."""
        assert (
            warn_on_provider_credential_mismatch(
                model_name="claude-sonnet-5",
                litellm_params={
                    "model": "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                    "litellm_credential_name": "my-aws-creds",
                },
            )
            is None
        )

    @pytest.mark.parametrize("provider", ["bedrock_mantle", "sagemaker_nova"])
    def test_silent_for_aws_providers_named_explicitly(self, provider):
        """The false-positive shape: an operator names a less common AWS provider
        directly, so the model string carries no route prefix to key off. A
        hand-listed provider set misses these and tells them to 'fix' a working
        deployment by prefixing it with bedrock/."""
        assert (
            warn_on_provider_credential_mismatch(
                model_name="aws-deployment",
                litellm_params={
                    "model": "anthropic.claude-sonnet-4-5-20250929-v1:0",
                    "custom_llm_provider": provider,
                    "aws_region_name": "us-east-1",
                },
            )
            is None
        )


@pytest.mark.parametrize(
    ("litellm_params", "expected"),
    [
        ({"model": "azure_ai/gpt-5.4-mini", "custom_llm_provider": "azure"}, "azure"),
        ({"model": "azure_ai/gpt-5.4-mini", "api_base": "https://my-resource.openai.azure.com"}, "azure_ai"),
        ({"model": "cohere/command-r"}, "cohere"),
        ({"model": "gpt-5.4-mini"}, "openai"),
        ({"model": "no-provider-knows-this-model"}, None),
        ({"api_base": "https://my-resource.openai.azure.com"}, None),
    ],
    ids=[
        "declared_wins",
        "prefix_beats_host_flip",
        "prefix_beats_cohere_chat_flip",
        "unprefixed_inferred",
        "unknown",
        "no_model",
    ],
)
def test_provider_for_generic_call(litellm_params, expected, monkeypatch):
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://unrelated.openai.azure.com")
    assert provider_for_generic_call(litellm_params) == expected


def test_router_warns_only_for_a_capability_flag_set_under_litellm_params(caplog):
    bedrock_model: Final = "bedrock/invoke/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "flag-in-litellm-params",
                    "litellm_params": {"model": bedrock_model, "supports_max_reasoning_effort": False},
                },
                {
                    "model_name": "flag-in-model-info",
                    "litellm_params": {"model": bedrock_model},
                    "model_info": {"supports_max_reasoning_effort": False},
                },
                {
                    "model_name": "declared-litellm-param",
                    "litellm_params": {"model": bedrock_model, "supports_system_message": False},
                },
            ]
        )

    capability_warnings: Final = [r.getMessage() for r in caplog.records if "model_info" in r.getMessage()]
    assert len(capability_warnings) == 1, capability_warnings
    assert "flag-in-litellm-params" in capability_warnings[0]
    assert "supports_max_reasoning_effort" in capability_warnings[0]


def test_router_serves_deployments_without_model_capability_flags():
    capability_flags: Final = frozenset(ProviderSpecificModelInfo.__annotations__) | frozenset(
        key
        for key in chain.from_iterable(GetModelCostMap.loaded_model_cost_map().values())
        if key.startswith("supports_")
    )
    declared_params: Final = {"supports_system_message": False, "supports_system_prompt": True}
    router: Final = Router(
        model_list=[
            {
                "model_name": "every-flag",
                "litellm_params": {
                    "model": "replicate/meta/meta-llama-3-8b-instruct",
                    **dict.fromkeys(capability_flags - declared_params.keys(), True),
                    **declared_params,
                },
            }
        ]
    )

    served_params: Final = router.get_model_list()[0]["litellm_params"]
    assert sorted(capability_flags & served_params.keys() - declared_params.keys()) == []
    assert {key: served_params.get(key) for key in declared_params} == declared_params


def test_router_keeps_a_provider_param_that_another_deployments_model_info_names():
    Router(
        model_list=[
            {
                "model_name": "registers-the-name",
                "litellm_params": {"model": "openai/litellm-qa-registered-capability"},
                "model_info": {"supports_system_prompt": True},
            }
        ]
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "replicate-system-prompt",
                "litellm_params": {"model": "replicate/meta/meta-llama-3-8b-instruct", "supports_system_prompt": True},
            }
        ]
    )

    assert router.get_model_list()[0]["litellm_params"].get("supports_system_prompt") is True


def test_router_warns_once_and_serves_no_flag_for_a_deployment_synced_from_the_db(caplog):
    router: Final = Router(model_list=[])
    db_deployment: Final = Deployment(
        model_name="db-model",
        litellm_params=LiteLLM_Params(
            model="bedrock/invoke/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            supports_max_reasoning_effort=False,
        ),
        model_info=ModelInfo(id="db-model-id"),
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        first_sync: Final = router.upsert_deployment(db_deployment)
        second_sync: Final = router.upsert_deployment(db_deployment)

    capability_warnings: Final = [r.getMessage() for r in caplog.records if "model_info" in r.getMessage()]
    assert first_sync is not None
    assert second_sync is None
    assert len(capability_warnings) == 1, capability_warnings
    assert "db-model" in capability_warnings[0]
    assert "supports_max_reasoning_effort" not in router.get_model_list()[0]["litellm_params"]


_PRICING: Final = {"input_cost_per_token": 7.2e-08, "output_cost_per_token": 1.44e-07}


def _nested_model_info_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "model_info under litellm_params" in r.getMessage()]


def test_router_warns_only_for_model_info_nested_under_litellm_params(caplog):
    model: Final = "deepinfra/example-org/house-model"
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {"model_name": "pricing-nested", "litellm_params": {"model": model, "model_info": _PRICING}},
                {"model_name": "pricing-beside", "litellm_params": {"model": model}, "model_info": _PRICING},
                {"model_name": "empty-nested", "litellm_params": {"model": model, "model_info": {}}},
            ]
        )

    warnings: Final = _nested_model_info_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'pricing-nested'" in warnings[0]
    assert str(sorted(_PRICING)) in warnings[0]


def test_router_warns_once_for_nested_model_info_on_a_deployment_synced_from_the_db(caplog):
    router: Final = Router(model_list=[])
    db_deployment: Final = Deployment(
        model_name="db-model",
        litellm_params=LiteLLM_Params(model="deepinfra/example-org/house-model", model_info=_PRICING),
        model_info=ModelInfo(id="db-model-nested-pricing"),
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router.upsert_deployment(db_deployment)
        router.upsert_deployment(db_deployment)

    warnings: Final = _nested_model_info_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'db-model'" in warnings[0]


def test_router_registers_a_deployment_whose_nested_model_info_has_mixed_key_types(caplog):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                {
                    "model_name": "mixed-keys",
                    "litellm_params": {
                        "model": "deepinfra/example-org/house-model",
                        "model_info": {1: "one", "mode": "chat"},
                    },
                }
            ]
        )

    assert router.get_model_names() == ["mixed-keys"]
    warnings: Final = _nested_model_info_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "['1', 'mode']" in warnings[0]


_TTL_FLAG_ON: Final = {"bedrock_supports_prompt_cache_ttl": True}
_HOUR_PRICED_BASE_MODEL: Final = "anthropic.claude-ttl-base-9"
_HOUR_PRICED_MAPPED_MODEL: Final = "anthropic.claude-ttl-mapped-9"


def _unpriced_ttl_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "sets bedrock_supports_prompt_cache_ttl" in r.getMessage()]


def _bedrock_ttl_probe(name: str) -> str:
    return f"bedrock/invoke/us.anthropic.claude-ttl-{name}-9"


def test_router_warns_only_for_a_bedrock_ttl_flag_with_no_one_hour_cache_write_price(
    caplog: pytest.LogCaptureFixture,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
) -> None:
    map_bedrock_rows(
        {_HOUR_PRICED_BASE_MODEL: ONE_HOUR_CACHE_WRITE_PRICE, _HOUR_PRICED_MAPPED_MODEL: ONE_HOUR_CACHE_WRITE_PRICE}
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "flag-without-price",
                    "litellm_params": {"model": _bedrock_ttl_probe("unpriced")},
                    "model_info": _TTL_FLAG_ON,
                },
                {
                    "model_name": "priced-in-model-info",
                    "litellm_params": {"model": _bedrock_ttl_probe("info-priced")},
                    "model_info": {**_TTL_FLAG_ON, **ONE_HOUR_CACHE_WRITE_PRICE},
                },
                {
                    "model_name": "priced-in-litellm-params",
                    "litellm_params": {"model": _bedrock_ttl_probe("params-priced"), **ONE_HOUR_CACHE_WRITE_PRICE},
                    "model_info": _TTL_FLAG_ON,
                },
                {
                    "model_name": "priced-by-the-map",
                    "litellm_params": {"model": f"bedrock/converse/us.{_HOUR_PRICED_MAPPED_MODEL}"},
                    "model_info": _TTL_FLAG_ON,
                },
                {
                    "model_name": "priced-by-its-base-model",
                    "litellm_params": {"model": _bedrock_ttl_probe("based")},
                    "model_info": {**_TTL_FLAG_ON, "base_model": f"bedrock/{_HOUR_PRICED_BASE_MODEL}"},
                },
                {
                    "model_name": "flag-off",
                    "litellm_params": {"model": _bedrock_ttl_probe("off")},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": False},
                },
                {"model_name": "no-flag", "litellm_params": {"model": _bedrock_ttl_probe("silent")}},
                {
                    "model_name": "not-bedrock",
                    "litellm_params": {"model": "anthropic/claude-ttl-unpriced-9"},
                    "model_info": _TTL_FLAG_ON,
                },
            ]
        )

    warnings: Final = _unpriced_ttl_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'flag-without-price'" in warnings[0]
    assert "no 1-hour cache write price" in warnings[0]
    assert "cache_creation_input_token_cost_above_1hr" in warnings[0]


def test_router_warns_once_for_a_bedrock_ttl_flag_with_no_price_on_a_deployment_synced_from_the_db(
    caplog: pytest.LogCaptureFixture,
) -> None:
    router: Final = Router(model_list=[])
    db_deployment: Final = Deployment(
        model_name="db-ttl-model",
        litellm_params=LiteLLM_Params(model=f"bedrock/us.{BEDROCK_TTL_PROBE}"),
        model_info=ModelInfo(id="db-ttl-model-id", **_TTL_FLAG_ON),
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router.apply(ChangeSet(upsert=[db_deployment]))
        router.apply(ChangeSet(upsert=[db_deployment]))

    warnings: Final = _unpriced_ttl_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'db-ttl-model'" in warnings[0]


def test_router_warns_for_a_bedrock_mantle_ttl_flag_with_no_one_hour_cache_write_price(
    caplog: pytest.LogCaptureFixture,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
) -> None:
    map_bedrock_rows({f"bedrock_mantle/{_HOUR_PRICED_MAPPED_MODEL}": ONE_HOUR_CACHE_WRITE_PRICE})
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "mantle-flag-without-price",
                    "litellm_params": {"model": "bedrock_mantle/us-east-1/anthropic.claude-ttl-unpriced-9"},
                    "model_info": _TTL_FLAG_ON,
                },
                {
                    "model_name": "mantle-priced-by-its-mantle-row",
                    "litellm_params": {"model": f"bedrock_mantle/us-east-1/{_HOUR_PRICED_MAPPED_MODEL}"},
                    "model_info": _TTL_FLAG_ON,
                },
            ]
        )

    warnings: Final = _unpriced_ttl_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'mantle-flag-without-price'" in warnings[0]


def test_router_warns_for_a_bedrock_mantle_route_ttl_flag_only_when_its_route_row_lacks_the_hour_price(
    caplog: pytest.LogCaptureFixture,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
) -> None:
    map_bedrock_rows({f"bedrock/mantle/{_HOUR_PRICED_MAPPED_MODEL}": ONE_HOUR_CACHE_WRITE_PRICE})
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "mantle-route-flag-without-price",
                    "litellm_params": {"model": "bedrock/mantle/anthropic.claude-ttl-unpriced-9"},
                    "model_info": _TTL_FLAG_ON,
                },
                {
                    "model_name": "mantle-route-priced-by-its-route-row",
                    "litellm_params": {"model": f"bedrock/mantle/{_HOUR_PRICED_MAPPED_MODEL}"},
                    "model_info": _TTL_FLAG_ON,
                },
            ]
        )

    warnings: Final = _unpriced_ttl_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'mantle-route-flag-without-price'" in warnings[0]


def _unflagged_ttl_price_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "prices 1-hour cache writes" in r.getMessage()]


def test_router_warns_only_when_a_bedrock_deployment_prices_one_hour_cache_writes_its_ttl_decision_drops(
    caplog: pytest.LogCaptureFixture,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
) -> None:
    map_bedrock_rows(
        {
            _HOUR_PRICED_MAPPED_MODEL: ONE_HOUR_CACHE_WRITE_PRICE,
            "anthropic.claude-ttl-row-flagged-9": {"bedrock_supports_prompt_cache_ttl": True},
        }
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "bedrock-priced-unknown-model",
                    "litellm_params": {"model": _bedrock_ttl_probe("unknown")},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
                {
                    "model_name": "mantle-priced-unknown-model",
                    "litellm_params": {"model": "bedrock_mantle/us-east-1/anthropic.claude-ttl-unknown-9"},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
                {
                    "model_name": "map-prices-the-hour",
                    "litellm_params": {"model": f"bedrock/converse/us.{_HOUR_PRICED_MAPPED_MODEL}"},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
                {
                    "model_name": "map-flags-the-model",
                    "litellm_params": {"model": _bedrock_ttl_probe("row-flagged")},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
                {
                    "model_name": "flag-on",
                    "litellm_params": {"model": _bedrock_ttl_probe("unknown")},
                    "model_info": {**_TTL_FLAG_ON, **ONE_HOUR_CACHE_WRITE_PRICE},
                },
                {
                    "model_name": "flag-off",
                    "litellm_params": {"model": _bedrock_ttl_probe("unknown")},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": False, **ONE_HOUR_CACHE_WRITE_PRICE},
                },
                {
                    "model_name": "not-bedrock",
                    "litellm_params": {"model": "anthropic/claude-ttl-unknown-9"},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
            ]
        )

    warnings: Final = _unflagged_ttl_price_warnings(caplog)
    assert sorted(warning.split("'")[1] for warning in warnings) == [
        "bedrock-priced-unknown-model",
        "mantle-priced-unknown-model",
    ]
    assert "drop the caller's cache ttl on /v1/messages and Converse calls" in warnings[0]
    assert "bedrock_supports_prompt_cache_ttl: true" in warnings[0]


def _non_bool_ttl_flag_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "which litellm ignores. Set it to true or false" in r.getMessage()]


def test_router_warns_that_a_non_bool_bedrock_ttl_flag_is_ignored(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {
                    "model_name": "bedrock-string-flag",
                    "litellm_params": {"model": _bedrock_ttl_probe("string")},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": "true"},
                },
                {
                    "model_name": "mantle-number-flag",
                    "litellm_params": {"model": "bedrock_mantle/anthropic.claude-ttl-number-9"},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": 1},
                },
                {
                    "model_name": "bool-flag",
                    "litellm_params": {"model": _bedrock_ttl_probe("bool")},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": False},
                },
                {
                    "model_name": "not-bedrock",
                    "litellm_params": {"model": "anthropic/claude-ttl-string-9"},
                    "model_info": {"bedrock_supports_prompt_cache_ttl": "true"},
                },
            ]
        )

    warnings: Final = _non_bool_ttl_flag_warnings(caplog)
    assert sorted(warning.split("'")[1] for warning in warnings) == ["bedrock-string-flag", "mantle-number-flag"]
    assert "'true'" in next(warning for warning in warnings if "bedrock-string-flag" in warning)


def test_router_serves_a_bedrock_ttl_flag_set_under_litellm_params_without_it_and_names_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                {
                    "model_name": "misplaced-ttl-flag",
                    "litellm_params": {"model": _bedrock_ttl_probe("misplaced"), "bedrock_supports_prompt_cache_ttl": True},
                }
            ]
        )

    served_params: Final = router.get_model_list()[0]["litellm_params"]
    capability_warnings: Final = [r.getMessage() for r in caplog.records if "under litellm_params" in r.getMessage()]
    assert "bedrock_supports_prompt_cache_ttl" not in served_params
    assert len(capability_warnings) == 1, capability_warnings
    assert "bedrock_supports_prompt_cache_ttl" in capability_warnings[0]


@pytest.mark.parametrize("flagged_first", [True, False], ids=["flagged-first", "flagged-last"])
def test_router_warns_about_each_bedrock_deployments_own_ttl_setup_whatever_its_siblings_set(
    caplog: pytest.LogCaptureFixture,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    flagged_first: bool,
) -> None:
    map_bedrock_rows({f"us.{BEDROCK_TTL_PROBE}": {}})
    flagged: Final = {
        "model_name": "flag-without-price",
        "litellm_params": {"model": f"bedrock/invoke/us.{BEDROCK_TTL_PROBE}"},
        "model_info": _TTL_FLAG_ON,
    }
    priced: Final = {
        "model_name": "price-without-flag",
        "litellm_params": {"model": f"bedrock/converse/us.{BEDROCK_TTL_PROBE}"},
        "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
    }
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[flagged, priced] if flagged_first else [priced, flagged])

    assert [warning.split("'")[1] for warning in _unpriced_ttl_warnings(caplog)] == ["flag-without-price"]
    assert [warning.split("'")[1] for warning in _unflagged_ttl_price_warnings(caplog)] == ["price-without-flag"]


def test_router_reads_a_bedrock_one_hour_cache_write_price_under_litellm_params_for_both_ttl_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    router: Final = Router(model_list=[])
    params_priced: Final = {"model": _bedrock_ttl_probe("params-priced"), **ONE_HOUR_CACHE_WRITE_PRICE}
    deployments: Final = [
        Deployment.model_validate(
            {
                "model_name": "flag-priced-in-params",
                "litellm_params": params_priced,
                "model_info": {"id": "flagged", **_TTL_FLAG_ON},
            }
        ),
        Deployment.model_validate(
            {
                "model_name": "no-flag-priced-in-params",
                "litellm_params": params_priced,
                "model_info": {"id": "unflagged"},
            }
        ),
    ]
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router.apply(ChangeSet(upsert=deployments))

    assert _unpriced_ttl_warnings(caplog) == []
    assert [warning.split("'")[1] for warning in _unflagged_ttl_price_warnings(caplog)] == ["no-flag-priced-in-params"]


@pytest.mark.parametrize("base_model", ["global", "us"])
def test_router_serves_a_bedrock_ttl_deployment_whose_base_model_is_a_bare_region(base_model: str) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "flag-without-price",
                "litellm_params": {"model": _bedrock_ttl_probe("bare-region")},
                "model_info": {**_TTL_FLAG_ON, "base_model": base_model},
            },
            {
                "model_name": "price-without-flag",
                "litellm_params": {"model": _bedrock_ttl_probe("bare-region")},
                "model_info": {**ONE_HOUR_CACHE_WRITE_PRICE, "base_model": base_model},
            },
        ]
    )

    assert sorted(deployment["model_name"] for deployment in router.get_model_list()) == [
        "flag-without-price",
        "price-without-flag",
    ]


def test_router_warns_about_no_prompt_cache_ttl_setup_on_a_bedrock_wildcard_deployment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                {"model_name": "flagged/*", "litellm_params": {"model": "bedrock/*"}, "model_info": dict(_TTL_FLAG_ON)},
                {
                    "model_name": "priced/*",
                    "litellm_params": {"model": "bedrock/*"},
                    "model_info": dict(ONE_HOUR_CACHE_WRITE_PRICE),
                },
            ]
        )

    assert _unpriced_ttl_warnings(caplog) == []
    assert _unflagged_ttl_price_warnings(caplog) == []
