"""
Tests for zero-cost model budget bypass functionality.

When a user exceeds their budget, the system should still allow requests
to models with zero cost (e.g., on-premises models).
"""

from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from starlette.requests import Request as StarletteRequest
from starlette.routing import Route

import litellm
from litellm.constants import MODEL_GROUP_ALIAS_RESOLVED_SCOPE_KEY
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (
    common_checks,
    is_model_cost_zero,
)
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router


@pytest.mark.parametrize(
    ("model", "expected_free"),
    [("parallel_ai/decision", False), ("fireworks_ai/accounts/fireworks/routers/rune", True)],
)
def test_query_price_keeps_budgets_only_where_it_is_billed(model: str, expected_free: bool) -> None:
    router = Router(
        model_list=[
            {
                "model_name": "query-priced",
                "litellm_params": {
                    "model": model,
                    "api_key": "test-key",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "input_cost_per_query": 0.025,
                },
            }
        ]
    )

    assert is_model_cost_zero("query-priced", router) is expected_free


@pytest.fixture
def mock_router_with_zero_cost_model():
    """Create a mock router with a zero-cost model."""
    router = Router(
        model_list=[
            {
                "model_name": "on-prem-model",
                "litellm_params": {
                    "model": "ollama/llama2",
                    "api_base": "http://localhost:11434",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "on-prem-model-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "cloud-model",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "sk-test",
                },
                "model_info": {
                    "id": "cloud-model-id",
                },
            },
        ]
    )
    return router


@pytest.fixture
def mock_router_with_paid_model():
    """Create a mock router with only paid models."""
    router = Router(
        model_list=[
            {
                "model_name": "cloud-model",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "sk-test",
                },
                "model_info": {
                    "id": "cloud-model-id",
                },
            }
        ]
    )
    return router


@pytest.fixture
def mock_proxy_logging():
    """Create a mock ProxyLogging instance."""
    proxy_logging = ProxyLogging(user_api_key_cache=None)

    async def mock_budget_alerts(*args, **kwargs):
        pass

    proxy_logging.budget_alerts = mock_budget_alerts
    return proxy_logging


class TestIsModelCostZero:
    """Tests for _is_model_cost_zero helper function."""

    def test_zero_cost_model_in_router(self, mock_router_with_zero_cost_model):
        """Test that a zero-cost model in router is correctly identified."""
        result = is_model_cost_zero(model="on-prem-model", llm_router=mock_router_with_zero_cost_model)
        assert result is True

    def test_paid_model_in_router(self, mock_router_with_zero_cost_model):
        """Test that a paid model is correctly identified as non-zero cost."""
        with patch("litellm.get_model_info") as mock_get_model_info:
            # Mock the return value for gpt-3.5-turbo
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            result = is_model_cost_zero(model="cloud-model", llm_router=mock_router_with_zero_cost_model)
            assert result is False

    def test_none_model(self, mock_router_with_zero_cost_model):
        """Test that None model returns False."""
        result = is_model_cost_zero(model=None, llm_router=mock_router_with_zero_cost_model)
        assert result is False

    def test_none_router(self):
        """Test that None router returns False."""
        result = is_model_cost_zero(model="some-model", llm_router=None)
        assert result is False

    def test_list_of_zero_cost_models(self, mock_router_with_zero_cost_model):
        """Test that a list of zero-cost models returns True."""
        result = is_model_cost_zero(model=["on-prem-model"], llm_router=mock_router_with_zero_cost_model)
        assert result is True

    def test_mixed_cost_models(self, mock_router_with_zero_cost_model):
        """Test that a list with mixed cost models returns False."""
        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            result = is_model_cost_zero(
                model=["on-prem-model", "cloud-model"],
                llm_router=mock_router_with_zero_cost_model,
            )
            assert result is False


class TestUserBudgetBypass:
    """Tests for user budget bypass with zero-cost models."""

    @pytest.mark.asyncio
    async def test_user_over_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that user over budget can still use zero-cost models."""
        user_object = LiteLLM_UserTable(
            user_id="test-user",
            spend=100.0,
            max_budget=50.0,
        )

        request_body = {"model": "on-prem-model"}

        # Should not raise BudgetExceededError
        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=user_object,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(
                token="test-token",
                user_id="test-user",
            ),
            request=MagicMock(),
            skip_budget_checks=True,  # This is set by user_api_key_auth for zero-cost models
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_user_over_budget_with_paid_model_blocked(self, mock_router_with_zero_cost_model, mock_proxy_logging):
        """Test that user over budget cannot use paid models."""
        user_object = LiteLLM_UserTable(
            user_id="test-user",
            spend=100.0,
            max_budget=50.0,
        )

        request_body = {"model": "cloud-model"}

        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await common_checks(
                    request_body=request_body,
                    team_object=None,
                    user_object=user_object,
                    end_user_object=None,
                    global_proxy_spend=None,
                    general_settings={},
                    route="/v1/chat/completions",
                    llm_router=mock_router_with_zero_cost_model,
                    proxy_logging_obj=mock_proxy_logging,
                    valid_token=UserAPIKeyAuth(
                        token="test-token",
                        user_id="test-user",
                    ),
                    request=MagicMock(),
                )

            assert exc_info.value.current_cost == 100.0
            assert exc_info.value.max_budget == 50.0
            assert "test-user" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_user_zero_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that user with budget=0.0 and spend=0.0 can use zero-cost models (issue #53812)."""
        user_object = LiteLLM_UserTable(
            user_id="zero-budget-user",
            spend=0.0,
            max_budget=0.0,
        )

        request_body = {"model": "on-prem-model"}

        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=user_object,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(
                token="test-token",
                user_id="zero-budget-user",
            ),
            request=MagicMock(),
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_user_zero_budget_calling_backend_model_name_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that user with budget=0.0 calling backend model name directly succeeds (issue #53812)."""
        user_object = LiteLLM_UserTable(
            user_id="zero-budget-user",
            spend=0.0,
            max_budget=0.0,
        )

        # "ollama/llama2" is the litellm_params.model of on-prem-model
        request_body = {"model": "ollama/llama2"}

        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=user_object,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(
                token="test-token",
                user_id="zero-budget-user",
            ),
            request=MagicMock(),
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_user_zero_budget_with_paid_model_blocked(self, mock_router_with_zero_cost_model, mock_proxy_logging):
        """Test that user with budget=0.0 cannot use paid models."""
        user_object = LiteLLM_UserTable(
            user_id="zero-budget-user",
            spend=0.0,
            max_budget=0.0,
        )

        request_body = {"model": "cloud-model"}

        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await common_checks(
                    request_body=request_body,
                    team_object=None,
                    user_object=user_object,
                    end_user_object=None,
                    global_proxy_spend=None,
                    general_settings={},
                    route="/v1/chat/completions",
                    llm_router=mock_router_with_zero_cost_model,
                    proxy_logging_obj=mock_proxy_logging,
                    valid_token=UserAPIKeyAuth(
                        token="test-token",
                        user_id="zero-budget-user",
                    ),
                    request=MagicMock(),
                )

            assert exc_info.value.current_cost == 0.0
            assert exc_info.value.max_budget == 0.0
            assert "zero-budget-user" in str(exc_info.value)


class TestEndUserBudgetBypass:
    """Tests for end user budget bypass with zero-cost models."""

    @pytest.mark.asyncio
    async def test_end_user_over_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that end user over budget can still use zero-cost models."""
        end_user_budget = LiteLLM_BudgetTable(max_budget=20.0)
        end_user_object = LiteLLM_EndUserTable(
            user_id="end-user-123",
            spend=50.0,
            litellm_budget_table=end_user_budget,
            blocked=False,
        )

        request_body = {"model": "on-prem-model", "user": "end-user-123"}

        # In the real flow, skip_budget_checks would be set to True for zero-cost models
        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=None,
            end_user_object=end_user_object,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(
                token="test-token",
            ),
            request=MagicMock(),
            skip_budget_checks=True,  # This is set by user_api_key_auth for zero-cost models
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_end_user_over_budget_with_paid_model_blocked(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that end user over budget cannot use paid models."""
        end_user_budget = LiteLLM_BudgetTable(max_budget=20.0)
        end_user_object = LiteLLM_EndUserTable(
            user_id="end-user-123",
            spend=50.0,
            litellm_budget_table=end_user_budget,
            blocked=False,
        )

        request_body = {"model": "cloud-model", "user": "end-user-123"}

        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await common_checks(
                    request_body=request_body,
                    team_object=None,
                    user_object=None,
                    end_user_object=end_user_object,
                    global_proxy_spend=None,
                    general_settings={},
                    route="/v1/chat/completions",
                    llm_router=mock_router_with_zero_cost_model,
                    proxy_logging_obj=mock_proxy_logging,
                    valid_token=UserAPIKeyAuth(
                        token="test-token",
                    ),
                    request=MagicMock(),
                )

            assert exc_info.value.current_cost == 50.0
            assert exc_info.value.max_budget == 20.0
            assert "end-user-123" in str(exc_info.value)


class TestTeamBudgetBypass:
    """Tests for team budget bypass with zero-cost models."""

    @pytest.mark.asyncio
    async def test_team_over_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that team over budget can still use zero-cost models."""
        team_object = LiteLLM_TeamTable(
            team_id="test-team",
            spend=150.0,
            max_budget=100.0,
        )

        valid_token = UserAPIKeyAuth(
            token="test-token",
            team_id="test-team",
        )

        request_body = {"model": "on-prem-model"}

        # In the real flow, skip_budget_checks would be set to True for zero-cost models
        result = await common_checks(
            request_body=request_body,
            team_object=team_object,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=valid_token,
            request=MagicMock(),
            skip_budget_checks=True,  # This is set by user_api_key_auth for zero-cost models
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_team_over_budget_with_paid_model_blocked(self, mock_router_with_zero_cost_model, mock_proxy_logging):
        """Test that team over budget cannot use paid models."""
        team_object = LiteLLM_TeamTable(
            team_id="test-team",
            spend=150.0,
            max_budget=100.0,
        )

        valid_token = UserAPIKeyAuth(
            token="test-token",
            team_id="test-team",
        )

        request_body = {"model": "cloud-model"}

        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await common_checks(
                    request_body=request_body,
                    team_object=team_object,
                    user_object=None,
                    end_user_object=None,
                    global_proxy_spend=None,
                    general_settings={},
                    route="/v1/chat/completions",
                    llm_router=mock_router_with_zero_cost_model,
                    proxy_logging_obj=mock_proxy_logging,
                    valid_token=valid_token,
                    request=MagicMock(),
                )

            assert exc_info.value.current_cost == 150.0
            assert exc_info.value.max_budget == 100.0
            assert "test-team" in str(exc_info.value)


class TestTeamMemberBudgetBypass:
    """Tests for team member budget bypass with zero-cost models."""

    @pytest.mark.asyncio
    async def test_team_member_over_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that team member over budget can still use zero-cost models."""
        team_object = LiteLLM_TeamTable(
            team_id="test-team",
        )

        user_object = LiteLLM_UserTable(
            user_id="test-user",
        )

        valid_token = UserAPIKeyAuth(
            token="test-token",
            user_id="test-user",
            team_id="test-team",
        )

        member_budget = LiteLLM_BudgetTable(max_budget=30.0)
        team_membership = LiteLLM_TeamMembership(
            user_id="test-user",
            team_id="test-team",
            spend=60.0,
            litellm_budget_table=member_budget,
        )

        request_body = {"model": "on-prem-model"}

        # Mock get_team_membership
        with patch("litellm.proxy.auth.auth_checks.get_team_membership") as mock_get_membership:
            mock_get_membership.return_value = team_membership

            # In the real flow, skip_budget_checks would be set to True for zero-cost models
            result = await common_checks(
                request_body=request_body,
                team_object=team_object,
                user_object=user_object,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=mock_router_with_zero_cost_model,
                proxy_logging_obj=mock_proxy_logging,
                valid_token=valid_token,
                request=MagicMock(),
                skip_budget_checks=True,  # This is set by user_api_key_auth for zero-cost models
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_team_member_over_budget_with_paid_model_blocked(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that team member over budget cannot use paid models."""
        team_object = LiteLLM_TeamTable(
            team_id="test-team",
        )

        user_object = LiteLLM_UserTable(
            user_id="test-user",
        )

        valid_token = UserAPIKeyAuth(
            token="test-token",
            user_id="test-user",
            team_id="test-team",
        )

        member_budget = LiteLLM_BudgetTable(max_budget=30.0)
        team_membership = LiteLLM_TeamMembership(
            user_id="test-user",
            team_id="test-team",
            spend=60.0,
            litellm_budget_table=member_budget,
        )

        request_body = {"model": "cloud-model"}

        with patch("litellm.proxy.auth.auth_checks.get_team_membership") as mock_get_membership:
            mock_get_membership.return_value = team_membership

            with patch("litellm.get_model_info") as mock_get_model_info:
                mock_get_model_info.return_value = {
                    "input_cost_per_token": 0.0000015,
                    "output_cost_per_token": 0.000002,
                }
                with pytest.raises(litellm.BudgetExceededError) as exc_info:
                    await common_checks(
                        request_body=request_body,
                        team_object=team_object,
                        user_object=user_object,
                        end_user_object=None,
                        global_proxy_spend=None,
                        general_settings={},
                        route="/v1/chat/completions",
                        llm_router=mock_router_with_zero_cost_model,
                        proxy_logging_obj=mock_proxy_logging,
                        valid_token=valid_token,
                        request=MagicMock(),
                    )

                assert exc_info.value.current_cost == 60.0
                assert exc_info.value.max_budget == 30.0
                assert "test-user" in str(exc_info.value)
                assert "test-team" in str(exc_info.value)


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_model_not_in_router(self, mock_router_with_zero_cost_model):
        """Test behavior when model is not found in router."""
        with patch("litellm.get_model_info") as mock_get_model_info:
            # Simulate model not found
            mock_get_model_info.side_effect = Exception("Model not found")
            result = is_model_cost_zero(model="nonexistent-model", llm_router=mock_router_with_zero_cost_model)
            # Should return False (conservative approach)
            assert result is False

    @pytest.mark.asyncio
    async def test_user_under_budget_with_paid_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that user under budget can use paid models normally."""
        user_object = LiteLLM_UserTable(
            user_id="test-user",
            spend=30.0,
            max_budget=100.0,
        )

        request_body = {"model": "cloud-model"}

        with patch("litellm.get_model_info") as mock_get_model_info:
            mock_get_model_info.return_value = {
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000002,
            }
            # Should not raise BudgetExceededError
            result = await common_checks(
                request_body=request_body,
                team_object=None,
                user_object=user_object,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=mock_router_with_zero_cost_model,
                proxy_logging_obj=mock_proxy_logging,
                valid_token=UserAPIKeyAuth(
                    token="test-token",
                    user_id="test-user",
                ),
                request=MagicMock(),
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_user_under_budget_with_zero_cost_model_allowed(
        self, mock_router_with_zero_cost_model, mock_proxy_logging
    ):
        """Test that user under budget can use zero-cost models normally."""
        user_object = LiteLLM_UserTable(
            user_id="test-user",
            spend=30.0,
            max_budget=100.0,
        )

        request_body = {"model": "on-prem-model"}

        # Should not raise BudgetExceededError
        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=user_object,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=mock_router_with_zero_cost_model,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(
                token="test-token",
                user_id="test-user",
            ),
            request=MagicMock(),
        )
        assert result is True


class TestOverBudgetRequestThroughModelGroupAlias:
    """The whole path a request takes, not just the predicate.

    `user_api_key_auth._should_skip_budget_checks()` derives the exemption from the requested
    model name and `common_checks()` enforces the budgets with it, so a break anywhere between
    alias resolution and enforcement shows up here. See
    https://github.com/BerriAI/litellm/issues/35369.
    """

    ROUTE = "/v1/chat/completions"

    @staticmethod
    def _router() -> Router:
        return Router(
            model_list=[
                {
                    "model_name": "free-model",
                    "litellm_params": {
                        "model": "ollama/llama2",
                        "api_base": "http://localhost:11434",
                        "input_cost_per_token": 0.0,
                        "output_cost_per_token": 0.0,
                    },
                    "model_info": {"id": "free-model-id"},
                },
                {
                    "model_name": "paid-model",
                    "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "sk-test"},
                    "model_info": {"id": "paid-model-id"},
                },
            ],
            model_group_alias={"free-model-alias": "free-model", "paid-model-alias": "paid-model"},
        )

    async def _request(self, model: str, proxy_logging) -> bool:
        """Run one over-budget request for `model`, deriving the exemption the way auth does."""
        from litellm.proxy.auth.user_api_key_auth import _should_skip_budget_checks

        router = self._router()
        request_data = {"model": model}
        skip_budget_checks = await _should_skip_budget_checks(
            request_data=request_data, route=self.ROUTE, request=None, llm_router=router, valid_token=UserAPIKeyAuth()
        )
        return await common_checks(
            request_body=request_data,
            team_object=None,
            user_object=LiteLLM_UserTable(user_id="test-user", spend=100.0, max_budget=50.0),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=self.ROUTE,
            llm_router=router,
            proxy_logging_obj=proxy_logging,
            valid_token=UserAPIKeyAuth(token="test-token", user_id="test-user"),
            request=MagicMock(),
            skip_budget_checks=skip_budget_checks,
        )

    @pytest.mark.asyncio
    async def test_over_budget_request_for_aliased_free_model_is_allowed(self, mock_proxy_logging):
        assert await self._request("free-model-alias", mock_proxy_logging) is True

    @pytest.mark.asyncio
    async def test_over_budget_request_for_free_model_is_allowed(self, mock_proxy_logging):
        """The same deployment under its own name, so the alias is the only difference above."""
        assert await self._request("free-model", mock_proxy_logging) is True

    @pytest.mark.asyncio
    async def test_over_budget_request_for_aliased_paid_model_is_blocked(self, mock_proxy_logging):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await self._request("paid-model-alias", mock_proxy_logging)

        assert exc_info.value.current_cost == 100.0
        assert exc_info.value.max_budget == 50.0

    @pytest.mark.asyncio
    async def test_over_budget_request_for_paid_model_is_blocked(self, mock_proxy_logging):
        with pytest.raises(litellm.BudgetExceededError):
            await self._request("paid-model", mock_proxy_logging)


_CHAT: Final = "/v1/chat/completions"
_PERSISTENT_CHAT: Final = "/v1/litellm-chat/vercel-ai/chat"


def _routed_request(
    template: str | None = _CHAT, query: bytes = b"", router_aliases_applied: bool = True
) -> StarletteRequest:
    scope: Final[dict[str, object]] = {  # mutable-ok: ASGI scope literal
        "type": "http",
        "method": "POST",
        "path": template or _CHAT,
        "headers": [],
        "query_string": query,
        MODEL_GROUP_ALIAS_RESOLVED_SCOPE_KEY: router_aliases_applied,
    }
    if template is not None:
        scope["route"] = Route(template, endpoint=lambda request: None)
    return StarletteRequest(scope)


_KEY_FREE: Final = {"aliases": {"free-key": "free-model"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body_model", "token_fields", "request_kwargs", "settings", "expected_skip"),
    [
        pytest.param("free-key", _KEY_FREE, {}, {}, True, id="key-alias-to-free"),
        pytest.param("free-team", {"team_model_aliases": {"free-team": "free-model"}}, {}, {}, True, id="team-to-free"),
        pytest.param("free-model", {"aliases": {"free-model": "paid-model"}}, {}, {}, False, id="key-alias-to-paid"),
        pytest.param(
            "free-model",
            {"aliases": {"free-model": "paid-model"}},
            {"template": _PERSISTENT_CHAT},
            {},
            False,
            id="persistent-chat-key-alias-to-paid",
        ),
        pytest.param(
            "free-model",
            {"team_model_aliases": {"free-model": "paid-model"}},
            {"template": _PERSISTENT_CHAT},
            {},
            False,
            id="persistent-chat-team-alias-to-paid",
        ),
        pytest.param(
            "free-model",
            {"router_settings": {"model_group_alias": {"free-model": "paid-model"}}},
            {"template": _PERSISTENT_CHAT},
            {},
            False,
            id="persistent-chat-router-alias-to-paid",
        ),
        pytest.param(
            "free-model",
            {},
            {"template": _PERSISTENT_CHAT, "router_aliases_applied": False},
            {"completion_model": "paid-model"},
            False,
            id="persistent-chat-completion-model-override",
        ),
        pytest.param(
            "free-model", {"team_model_aliases": {"free-model": "paid-model"}}, {}, {}, False, id="team-alias-to-paid"
        ),
        pytest.param(
            "free-team",
            {"team_model_aliases": {"free-team": "free-model"}, "aliases": {"free-model": "paid-model"}},
            {},
            {},
            False,
            id="team-then-key",
        ),
        pytest.param(
            "free-team",
            {
                "team_model_aliases": {"free-team": "free-model"},
                "router_settings": {"model_group_alias": {"free-model": "paid-model"}},
            },
            {},
            {},
            False,
            id="router-alias-after-team",
        ),
        pytest.param(["free-key"], _KEY_FREE, {}, {}, False, id="list-body"),
        pytest.param("free-key", _KEY_FREE, {"query": b"model=free-key"}, {}, False, id="query-model"),
        pytest.param(
            "free-key", _KEY_FREE, {"template": "/engines/{model:path}/chat/completions"}, {}, False, id="path"
        ),
        pytest.param("free-key", _KEY_FREE, {"template": None}, {}, False, id="request-built-inside-the-proxy"),
        pytest.param("free-key", _KEY_FREE, {"router_aliases_applied": False}, {}, False, id="before-router-alias"),
        pytest.param("free-key", _KEY_FREE, {}, {"completion_model": "free-model"}, False, id="completion-model-set"),
    ],
)
async def test_budget_waiver_judges_the_model_request_preparation_serves(
    body_model: str | list[str],
    token_fields: dict[str, object],
    request_kwargs: dict[str, object],
    settings: dict[str, object],
    expected_skip: bool,
    free_and_paid_router: Router,
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _should_skip_budget_checks

    with patch("litellm.proxy.proxy_server.general_settings", settings):
        skip: Final = await _should_skip_budget_checks(
            request_data={"model": body_model},
            route=request_kwargs.get("template") or _CHAT,
            request=_routed_request(**request_kwargs),
            llm_router=free_and_paid_router,
            valid_token=UserAPIKeyAuth(token="t", **token_fields),
        )

    assert skip is expected_skip


@pytest.mark.asyncio
async def test_sub_call_is_judged_by_its_own_model_not_the_callers_aliases(free_and_paid_router: Router) -> None:
    from litellm.proxy.auth.user_api_key_auth import _should_skip_budget_checks

    assert (
        await _should_skip_budget_checks(
            request_data={"model": "paid-model"},
            route=_CHAT,
            request=_routed_request(),
            llm_router=free_and_paid_router,
            valid_token=UserAPIKeyAuth(token="t", aliases={"paid-model": "free-model"}),
            sub_call=True,
        )
        is False
    )


@pytest.mark.asyncio
async def test_common_checks_honours_the_callers_decision_not_to_skip_budgets(
    mock_proxy_logging: ProxyLogging, free_and_paid_router: Router
) -> None:
    with pytest.raises(litellm.BudgetExceededError):
        await common_checks(
            request_body={"model": "free-model"},
            team_object=None,
            user_object=LiteLLM_UserTable(user_id="test-user", spend=100.0, max_budget=50.0),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=_CHAT,
            llm_router=free_and_paid_router,
            proxy_logging_obj=mock_proxy_logging,
            valid_token=UserAPIKeyAuth(token="t", aliases={"free-model": "paid-model"}),
            request=MagicMock(),
            skip_budget_checks=False,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("bypass_flag", "expected_skip"), [("false", True), ("true", False)])
async def test_waiver_skips_a_stale_team_alias_exactly_when_dispatch_does(
    monkeypatch: pytest.MonkeyPatch, bypass_flag: str, expected_skip: bool
) -> None:
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils
    from litellm.proxy.auth.user_api_key_auth import _should_skip_budget_checks

    monkeypatch.setenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", bypass_flag)
    monkeypatch.setattr(pre_call_utils, "_ENABLE_TEAM_STALE_ALIAS_BYPASS", None)
    team_deployment: Final = {"api_key": "sk-fixture", "output_cost_per_token": 0.0}
    router: Final = Router(
        model_list=[
            {
                "model_name": "model_name_team-1_legacy",
                "litellm_params": {"model": "openai/free-backend", "input_cost_per_token": 0.0, **team_deployment},
                "model_info": {"team_id": "team-1", "team_public_model_name": "legacy"},
            },
            {
                "model_name": "model_name_team-1_current",
                "litellm_params": {"model": "openai/paid-backend", "input_cost_per_token": 1e-6, **team_deployment},
                "model_info": {"team_id": "team-1", "team_public_model_name": "team-model"},
            },
        ]
    )

    assert (
        await _should_skip_budget_checks(
            request_data={"model": "team-model"},
            route=_CHAT,
            request=_routed_request(),
            llm_router=router,
            valid_token=UserAPIKeyAuth(
                token="t", team_id="team-1", team_model_aliases={"team-model": "model_name_team-1_legacy"}
            ),
        )
        is expected_skip
    )


def test_backend_model_shared_between_free_and_paid_groups_rejects_waiver() -> None:
    """When a backend model is shared across free and paid groups, zero-cost waiver is rejected."""
    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-free",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "paid-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-paid",
                },
            },
        ]
    )

    # Calling free group directly succeeds
    assert is_model_cost_zero("free-group", router) is True
    # Calling backend model name rejects ambiguous / paid candidate match
    assert is_model_cost_zero("openai/gpt-4o-mini", router) is False


def test_backend_model_shared_between_multiple_free_groups_rejects_ambiguous_waiver() -> None:
    """When a backend model matches multiple groups, ambiguous match is rejected."""
    router = Router(
        model_list=[
            {
                "model_name": "free-group-1",
                "litellm_params": {
                    "model": "ollama/llama2",
                    "api_base": "http://localhost:11434",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-1-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "free-group-2",
                "litellm_params": {
                    "model": "ollama/llama2",
                    "api_base": "http://localhost:11435",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-2-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        ]
    )

    assert is_model_cost_zero("free-group-1", router) is True
    assert is_model_cost_zero("free-group-2", router) is True
    # Calling backend model matching multiple groups is rejected
    assert is_model_cost_zero("ollama/llama2", router) is False


def test_unmapped_deployment_without_pricing_not_explicitly_configured() -> None:
    """A group backed by unmapped deployment without pricing must not be counted as explicitly configured."""
    from litellm.proxy.auth.auth_checks import _deployments_served_for, _is_cost_explicitly_configured

    router = Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {
                    "model": "azure/my-prod-deployment",
                    "api_key": "sk-test",
                },
            }
        ]
    )

    deployments = _deployments_served_for("gpt-4o", router)
    assert _is_cost_explicitly_configured(deployments) is False
    assert is_model_cost_zero("gpt-4o", router) is False


def test_backend_model_waiver_rejected_when_pass_through_all_models_enabled() -> None:
    """When pass_through_all_models is enabled, unmapped backend names take direct dispatch and retain budget enforcement."""
    from litellm.types.router import RouterGeneralSettings

    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-test",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            }
        ],
        router_general_settings=RouterGeneralSettings(pass_through_all_models=True),
    )

    # Configured group still gets zero-cost waiver
    assert is_model_cost_zero("free-group", router) is True
    # Unmapped backend name routes directly to provider with pass_through_all_models, so waiver is rejected
    assert is_model_cost_zero("openai/gpt-4o-mini", router) is False


def test_backend_model_waiver_rejected_when_team_public_route_exists() -> None:
    """When a model name matches a team_public_model_name, team routing takes precedence and the backend waiver is rejected."""
    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-test",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "team-paid-group",
                "litellm_params": {
                    "model": "azure/paid-deployment",
                    "api_key": "sk-test",
                },
                "model_info": {
                    "id": "team-paid-id",
                    "team_id": "team-1",
                    "team_public_model_name": "openai/gpt-4o-mini",
                },
            },
        ]
    )

    # Configured free group still gets zero-cost waiver
    assert is_model_cost_zero("free-group", router) is True
    # openai/gpt-4o-mini is claimed by a team_public_model_name, so backend waiver is rejected
    assert is_model_cost_zero("openai/gpt-4o-mini", router) is False


def test_backend_model_waiver_rejected_when_matching_registered_deployment_id() -> None:
    """When a model string is a registered deployment ID, backend waiver must not match another group."""
    from litellm.proxy.auth.auth_checks import _deployments_served_for

    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-free",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "paid-group",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "sk-paid",
                    "input_cost_per_token": 0.00001,
                    "output_cost_per_token": 0.00003,
                },
                "model_info": {
                    "id": "openai/gpt-4o-mini",
                },
            },
        ]
    )

    assert is_model_cost_zero("free-group", router) is True
    assert is_model_cost_zero("openai/gpt-4o-mini", router) is False
    assert _deployments_served_for("openai/gpt-4o-mini", router) == ()


def test_backend_model_waiver_rejected_when_default_deployment_is_set() -> None:
    """When default_deployment is configured, unmapped backend names route to default_deployment and keep budget checks."""
    from litellm.proxy.auth.auth_checks import _deployments_served_for

    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-free",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
                "model_info": {
                    "id": "free-group-id",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        ]
    )
    router.default_deployment = {
        "model_name": "paid-default",
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_key": "sk-paid",
            "input_cost_per_token": 0.00001,
            "output_cost_per_token": 0.00003,
        },
        "model_info": {
            "id": "paid-default-id",
        },
    }

    assert is_model_cost_zero("free-group", router) is True
    assert is_model_cost_zero("openai/gpt-4o-mini", router) is False
    assert _deployments_served_for("openai/gpt-4o-mini", router) == ()
