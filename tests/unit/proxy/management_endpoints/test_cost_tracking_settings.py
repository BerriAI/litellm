"""
Tests for cost tracking settings management endpoints.

Tests the GET and PATCH endpoints for managing cost discount configuration.
"""

import asyncio
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError


import litellm
from litellm._internal_context import pinned_billing_time
from litellm.proxy._types import CostEstimateRequest, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.cost_tracking_settings import (
    BlockUnpricedModelsRequest,
    get_cost_margin_config,
    router,
    update_block_requests_for_models_without_pricing,
    update_cost_discount_config,
    update_cost_margin_config,
)
from litellm.proxy.proxy_server import app
from tests.unit.proxy.fake_config_table import ConfigRows, FirstSaveHangs

client = TestClient(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("config_owned", (True, False))
async def test_get_margin_reports_effective_config_ownership(config_owned: bool, tmp_path: Path) -> None:
    from litellm.proxy import proxy_server

    config: Final = proxy_server.ProxyConfig()
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "litellm_settings:\n  cost_margin_config: {openai: 0.1}\n" if config_owned else "litellm_settings: {}\n"
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_config", config),
        patch("litellm.proxy.proxy_server.store_model_in_db", False),
        patch("litellm.proxy.proxy_server.user_config_file_path", str(config_file)),
    ):
        response: Final = await get_cost_margin_config()

    assert response == {
        "values": {"openai": 0.1} if config_owned else {},
        "source": "config" if config_owned else "unset",
        "editable": not config_owned,
    }


class TestCostTrackingSettings:
    """Test suite for cost tracking settings endpoints"""

    @pytest.mark.asyncio
    async def test_get_cost_discount_config_success(self):
        """
        Test GET /config/cost_discount_config endpoint successfully retrieves configuration.
        """
        # Mock the proxy_config to return a config with cost_discount_config
        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(
            return_value={
                "litellm_settings": {
                    "cost_discount_config": {
                        "vertex_ai": 0.05,
                        "gemini": 0.05,
                        "openai": 0.01,
                    }
                }
            }
        )

        mock_prisma_client = MagicMock()

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
        ):
            # Make request
            response = client.get(
                "/config/cost_discount_config",
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response
            assert response.status_code == 200
            response_data = response.json()

            assert "values" in response_data
            assert response_data["values"]["vertex_ai"] == 0.05
            assert response_data["values"]["gemini"] == 0.05
            assert response_data["values"]["openai"] == 0.01

            # Verify get_config was called
            mock_proxy_config.get_config.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_cost_discount_config_empty(self):
        """
        Test GET /config/cost_discount_config endpoint returns empty config when not set.
        """
        # Mock the proxy_config to return a config without cost_discount_config
        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {}})

        mock_prisma_client = MagicMock()

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
        ):
            # Make request
            response = client.get(
                "/config/cost_discount_config",
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response
            assert response.status_code == 200
            response_data = response.json()

            assert "values" in response_data
            assert response_data["values"] == {}

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_success(self):
        """
        Test PATCH /config/cost_discount_config endpoint successfully updates configuration.
        """
        # Mock the proxy_config
        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {}})
        mock_proxy_config.save_config = AsyncMock()

        mock_prisma_client = MagicMock()
        mock_store_model_in_db = True

        # Test data
        test_discount_config = {
            "vertex_ai": 0.05,
            "gemini": 0.05,
            "openai": 0.01,
        }

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
            patch(
                "litellm.proxy.proxy_server.store_model_in_db",
                mock_store_model_in_db,
            ),
            patch.object(litellm, "cost_discount_config", {}),
        ):
            # Make request
            response = client.patch(
                "/config/cost_discount_config",
                json=test_discount_config,
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response
            assert response.status_code == 200
            response_data = response.json()

            assert response_data["status"] == "success"
            assert "message" in response_data
            assert "values" in response_data
            assert response_data["values"]["vertex_ai"] == 0.05
            assert response_data["values"]["gemini"] == 0.05
            assert response_data["values"]["openai"] == 0.01

            # Verify config was saved
            mock_proxy_config.save_config.assert_called_once()

            # Verify litellm.cost_discount_config was updated
            assert litellm.cost_discount_config == test_discount_config

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_model_pattern_key(self):
        """
        Test PATCH /config/cost_discount_config accepts <provider>/<model-pattern> keys.
        """
        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {}})
        mock_proxy_config.save_config = AsyncMock()

        mock_prisma_client = MagicMock()

        test_discount_config = {"vertex_ai/claude-*": 0.2}

        with (
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
            patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
            patch("litellm.proxy.proxy_server.store_model_in_db", True),
            patch.object(litellm, "cost_discount_config", {}),
        ):
            response = client.patch(
                "/config/cost_discount_config",
                json=test_discount_config,
                headers={"Authorization": "Bearer sk-9876"},
            )

            assert response.status_code == 200
            assert response.json()["values"]["vertex_ai/claude-*"] == 0.2
            mock_proxy_config.save_config.assert_called_once()
            assert litellm.cost_discount_config == test_discount_config

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_invalid_provider_with_pattern(self):
        """
        Test PATCH /config/cost_discount_config rejects invalid providers in pattern keys.
        """
        mock_proxy_config = AsyncMock()
        mock_prisma_client = MagicMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
            patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
            patch("litellm.proxy.proxy_server.store_model_in_db", True),
        ):
            response = client.patch(
                "/config/cost_discount_config",
                json={"notaprovider/claude-*": 0.2},
                headers={"Authorization": "Bearer sk-9876"},
            )

            assert response.status_code == 400
            assert "notaprovider" in response.json()["detail"]["error"]

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_empty_model_pattern(self):
        """
        Test PATCH /config/cost_discount_config rejects a key ending in a bare slash.
        """
        mock_proxy_config = AsyncMock()
        mock_prisma_client = MagicMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
            patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
            patch("litellm.proxy.proxy_server.store_model_in_db", True),
        ):
            response = client.patch(
                "/config/cost_discount_config",
                json={"vertex_ai/": 0.2},
                headers={"Authorization": "Bearer sk-9876"},
            )

            assert response.status_code == 400
            assert "cannot be empty" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_invalid_provider(self):
        """
        Test PATCH /config/cost_discount_config endpoint rejects invalid provider names.
        """
        mock_proxy_config = AsyncMock()
        mock_prisma_client = MagicMock()
        mock_store_model_in_db = True

        # Test data with invalid provider
        test_discount_config = {
            "invalid_provider": 0.05,
            "openai": 0.01,
        }

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
            patch(
                "litellm.proxy.proxy_server.store_model_in_db",
                mock_store_model_in_db,
            ),
        ):
            # Make request
            response = client.patch(
                "/config/cost_discount_config",
                json=test_discount_config,
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response - should fail with 400
            assert response.status_code == 400
            response_data = response.json()
            assert "error" in response_data["detail"]
            assert "invalid_provider" in response_data["detail"]["error"]

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_invalid_discount_value(self):
        """
        Test PATCH /config/cost_discount_config endpoint rejects discount values outside 0-1 range.
        """
        mock_proxy_config = AsyncMock()
        mock_prisma_client = MagicMock()
        mock_store_model_in_db = True

        # Test data with invalid discount value (> 1)
        test_discount_config = {
            "openai": 1.5,  # Invalid: greater than 1
        }

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
            patch(
                "litellm.proxy.proxy_server.store_model_in_db",
                mock_store_model_in_db,
            ),
        ):
            # Make request
            response = client.patch(
                "/config/cost_discount_config",
                json=test_discount_config,
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response - should fail with 400
            assert response.status_code == 400
            response_data = response.json()
            assert "detail" in response_data
            assert "between 0 and 1" in response_data["detail"]

    @pytest.mark.asyncio
    async def test_update_cost_discount_config_no_store_model_in_db(self):
        """
        Test PATCH /config/cost_discount_config endpoint fails when STORE_MODEL_IN_DB is not enabled.
        """
        mock_proxy_config = AsyncMock()
        mock_prisma_client = MagicMock()
        mock_store_model_in_db = False  # Not enabled

        test_discount_config = {
            "openai": 0.05,
        }

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                mock_prisma_client,
            ),
            patch(
                "litellm.proxy.proxy_server.proxy_config",
                mock_proxy_config,
            ),
            patch(
                "litellm.proxy.proxy_server.store_model_in_db",
                mock_store_model_in_db,
            ),
        ):
            # Make request
            response = client.patch(
                "/config/cost_discount_config",
                json=test_discount_config,
                headers={"Authorization": "Bearer sk-9876"},
            )

            # Verify response - should fail with 500
            assert response.status_code == 500
            response_data = response.json()
            assert "error" in response_data["detail"]
            assert "STORE_MODEL_IN_DB" in response_data["detail"]["error"]


class TestResolveModelForCostLookup:
    """Tests for _resolve_model_for_cost_lookup base_model resolution."""

    def test_resolves_base_model_for_azure_deployment(self):
        """
        When a model group has base_model set in model_info,
        _resolve_model_for_cost_lookup should return the base_model
        instead of the raw litellm_params.model (Azure deployment name).
        """
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "gpt-5.3-codex",
                "litellm_params": {
                    "model": "azure/openai/gpt-5.3-codex",
                    "api_base": "https://fake.openai.azure.com/",
                    "api_key": "fake-key",
                },
                "model_info": {
                    "id": "test-id",
                    "base_model": "azure/gpt-4o",
                },
            }
        ]

        with patch(
            "litellm.proxy.proxy_server.llm_router",
            mock_router,
        ):
            resolved = _resolve_model_for_cost_lookup("gpt-5.3-codex")

        assert resolved.model == "azure/gpt-4o"
        mock_router.registry.return_value.deployments.assert_called_once_with("gpt-5.3-codex")

    def test_falls_back_to_litellm_params_model_when_no_base_model(self):
        """
        When no base_model is set, should fall back to litellm_params.model.
        """
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "openai/gpt-4",
                },
                "model_info": {
                    "id": "test-id",
                },
            }
        ]

        with patch(
            "litellm.proxy.proxy_server.llm_router",
            mock_router,
        ):
            resolved = _resolve_model_for_cost_lookup("gpt-4")

        assert resolved.model == "openai/gpt-4"

    def test_resolves_base_model_from_litellm_params(self):
        """
        When base_model is in litellm_params (not model_info),
        it should still be resolved.
        """
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "my-azure-model",
                "litellm_params": {
                    "model": "azure/my-custom-deployment",
                    "base_model": "azure/gpt-4o-mini",
                },
                "model_info": {
                    "id": "test-id",
                },
            }
        ]

        with patch(
            "litellm.proxy.proxy_server.llm_router",
            mock_router,
        ):
            resolved = _resolve_model_for_cost_lookup("my-azure-model")

        assert resolved.model == "azure/gpt-4o-mini"

    def test_returns_original_model_when_no_router(self):
        """
        When no router is available, should return the original model name.
        """
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        with patch(
            "litellm.proxy.proxy_server.llm_router",
            None,
        ):
            resolved = _resolve_model_for_cost_lookup("azure/openai/gpt-5.3-codex")

        assert resolved.model == "azure/openai/gpt-5.3-codex"
        assert resolved.provider is None

    def test_returns_custom_llm_provider_on_base_model_path(self):
        """base_model path: the custom_llm_provider from litellm_params is
        returned as the second tuple element, unchanged."""
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "my-azure-model",
                "litellm_params": {
                    "model": "azure/my-deployment",
                    "base_model": "azure/gpt-4o",
                    "custom_llm_provider": "azure",
                },
                "model_info": {"id": "test-id"},
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            resolved = _resolve_model_for_cost_lookup("my-azure-model")

        assert resolved.model == "azure/gpt-4o"
        assert resolved.provider == "azure"

    def test_returns_custom_llm_provider_on_resolved_model_path(self):
        """resolved-model path (no base_model): the custom_llm_provider from
        litellm_params is returned alongside litellm_params.model."""
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "openai/gpt-4",
                    "custom_llm_provider": "openai",
                },
                "model_info": {"id": "test-id"},
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            resolved = _resolve_model_for_cost_lookup("gpt-4")

        assert resolved.model == "openai/gpt-4"
        assert resolved.provider == "openai"

    def test_resolves_base_model_when_deployment_has_no_litellm_params(self):
        """A deployment can omit litellm_params entirely; base_model from
        model_info must still resolve (the .get default must be {} not None,
        else the later litellm_params.get(...) raises and resolution is lost)."""
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "my-azure-model",
                "model_info": {"base_model": "azure/gpt-4o"},
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            resolved = _resolve_model_for_cost_lookup("my-azure-model")

        assert resolved.model == "azure/gpt-4o"
        assert resolved.provider is None

    def test_resolves_model_when_deployment_has_no_model_info(self):
        """A deployment can omit model_info entirely; litellm_params.model must
        still resolve (the .get default must be {} not None, else the earlier
        model_info.get(...) raises and resolution is lost)."""
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            _resolve_model_for_cost_lookup,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "openai/gpt-4"},
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            resolved = _resolve_model_for_cost_lookup("gpt-4")

        assert resolved.model == "openai/gpt-4"
        assert resolved.provider is None


class TestEstimateCostOnPremProvider:
    """Regression tests for LIT-5210: /cost/estimate on on-prem deployment aliases."""

    @pytest.mark.asyncio
    async def test_estimate_cost_onprem_model_without_pricing(self):
        """
        On-prem deployments (custom_llm_provider set, model absent from the cost map)
        must not 500 with "LLM Provider NOT provided". The resolved provider has to be
        forwarded to completion_cost so provider inference doesn't run on the bare model.

        completion_cost is intentionally NOT mocked.
        """
        from litellm.proxy._types import CostEstimateRequest
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            estimate_cost,
        )

        request = CostEstimateRequest(
            model="nvidia/zai-org/glm-5.2",
            input_tokens=1000,
            output_tokens=500,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "nvidia/zai-org/glm-5.2",
                "litellm_params": {
                    "model": "zai-org/GLM-5.2",
                    "custom_llm_provider": "openai",
                },
                "model_info": {},
            }
        ]

        saved_model_cost = dict(litellm.model_cost)
        litellm.register_model(
            {
                "openai/zai-org/GLM-5.2": {
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "litellm_provider": "openai",
                    "mode": "chat",
                }
            }
        )
        try:
            with patch("litellm.proxy.proxy_server.llm_router", mock_router):
                response = await estimate_cost(request=request, user_api_key_dict=MagicMock())
        finally:
            litellm.model_cost = saved_model_cost

        assert response.model == "nvidia/zai-org/glm-5.2"
        assert response.provider == "openai"
        assert response.cost_per_request == 0.0

    @pytest.mark.asyncio
    async def test_estimate_cost_onprem_model_with_configured_pricing(self):
        """
        On-prem deployments with input/output_cost_per_token configured must estimate a
        real cost using that pricing, not fall back to 0.0.

        completion_cost is intentionally NOT mocked.
        """
        from litellm.proxy._types import CostEstimateRequest
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            estimate_cost,
        )

        request = CostEstimateRequest(
            model="nvidia/zai-org/glm-5.2",
            input_tokens=1000,
            output_tokens=500,
            num_requests_per_day=100,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "nvidia/zai-org/glm-5.2",
                "litellm_params": {
                    "model": "zai-org/GLM-5.2",
                    "custom_llm_provider": "openai",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                },
                "model_info": {},
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            response = await estimate_cost(request=request, user_api_key_dict=MagicMock())

        assert response.provider == "openai"
        assert response.cost_per_request == pytest.approx(0.002)
        assert response.input_cost_per_request == pytest.approx(0.001)
        assert response.output_cost_per_request == pytest.approx(0.001)
        assert response.daily_cost == pytest.approx(0.2)
        assert response.input_cost_per_token == pytest.approx(0.000001)
        assert response.output_cost_per_token == pytest.approx(0.000002)

    @pytest.mark.asyncio
    async def test_estimate_cost_onprem_model_with_model_info_pricing(self):
        """
        Custom pricing configured under model_info (how DB / Admin UI added
        deployments store it) must be honored, not just litellm_params pricing.

        completion_cost is intentionally NOT mocked.
        """
        from litellm.proxy._types import CostEstimateRequest
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            estimate_cost,
        )

        request = CostEstimateRequest(
            model="nvidia/zai-org/glm-5.2",
            input_tokens=1000,
            output_tokens=500,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "nvidia/zai-org/glm-5.2",
                "litellm_params": {
                    "model": "zai-org/GLM-5.2",
                    "custom_llm_provider": "openai",
                },
                "model_info": {
                    "input_cost_per_token": 0.000003,
                    "output_cost_per_token": 0.000004,
                },
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            response = await estimate_cost(request=request, user_api_key_dict=MagicMock())

        assert response.provider == "openai"
        assert response.cost_per_request == pytest.approx(0.005)
        assert response.input_cost_per_token == pytest.approx(0.000003)
        assert response.output_cost_per_token == pytest.approx(0.000004)

    @pytest.mark.asyncio
    async def test_estimate_cost_litellm_params_pricing_overrides_model_info(self):
        """
        When pricing is set in both places, litellm_params wins, matching the
        router's cost-map registration precedence.
        """
        from litellm.proxy._types import CostEstimateRequest
        from litellm.proxy.management_endpoints.cost_tracking_settings import (
            estimate_cost,
        )

        request = CostEstimateRequest(
            model="nvidia/zai-org/glm-5.2",
            input_tokens=1000,
            output_tokens=500,
        )

        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "nvidia/zai-org/glm-5.2",
                "litellm_params": {
                    "model": "zai-org/GLM-5.2",
                    "custom_llm_provider": "openai",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                },
                "model_info": {
                    "input_cost_per_token": 0.000003,
                    "output_cost_per_token": 0.000004,
                },
            }
        ]

        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            response = await estimate_cost(request=request, user_api_key_dict=MagicMock())

        assert response.cost_per_request == pytest.approx(0.002)
        assert response.input_cost_per_token == pytest.approx(0.000001)
        assert response.output_cost_per_token == pytest.approx(0.000002)




class TestCostSettingsPatchAgainstConfigReload:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("setting", "update", "stale", "fresh"),
        [
            (
                "cost_margin_config",
                update_cost_margin_config,
                {"openai": {"percentage": 0.1, "fixed_amount": 0.001}},
                {"global": 1},
            ),
            ("cost_discount_config", update_cost_discount_config, {"openai": 0.05}, {}),
        ],
    )
    async def test_patch_is_not_undone_by_a_reload_that_read_the_previous_row(self, setting, update, stale, fresh):
        from litellm.proxy import proxy_server

        reload_has_read_the_row = asyncio.Event()
        release_reload = asyncio.Event()

        async def reload_holding_the_previous_row() -> None:
            async with proxy_server.DB_RECONCILE_LOCK:
                reload_has_read_the_row.set()
                await release_reload.wait()
                proxy_server.ProxyConfig()._apply_litellm_settings_db_values({setting: stale})

        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {setting: stale}})
        mock_proxy_config.save_config = AsyncMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
            patch("litellm.proxy.proxy_server.store_model_in_db", True),
            patch("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock()),
            patch.object(litellm, setting, stale),
        ):
            reload = asyncio.create_task(reload_holding_the_previous_row())
            await reload_has_read_the_row.wait()
            patched = asyncio.create_task(update(fresh, user_api_key_dict=MagicMock()))
            for _ in range(20):
                await asyncio.sleep(0)
            release_reload.set()
            await asyncio.gather(reload, patched)

            assert patched.result()["values"] == fresh
            assert getattr(litellm, setting) == fresh


class TestBlockRequestsForModelsWithoutPricing:
    """Test suite for the block_requests_for_models_without_pricing toggle endpoints"""

    @pytest.mark.asyncio
    async def test_get_reflects_in_memory_flag(self):
        with patch.object(litellm, "block_requests_for_models_without_pricing", True):
            response = client.get(
                "/config/block_requests_for_models_without_pricing",
                headers={"Authorization": "Bearer sk-9876"},
            )

        assert response.status_code == 200
        assert response.json() == {"enabled": True}

    @pytest.mark.asyncio
    async def test_patch_persists_and_updates_flag(self):
        mock_proxy_config = AsyncMock()
        mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {}})
        mock_proxy_config.save_config = AsyncMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
            patch("litellm.proxy.proxy_server.store_model_in_db", True),
            patch.object(litellm, "block_requests_for_models_without_pricing", False),
        ):
            response = client.patch(
                "/config/block_requests_for_models_without_pricing",
                headers={"Authorization": "Bearer sk-9876"},
                json={"enabled": True},
            )

            assert response.status_code == 200
            assert response.json() == {"enabled": True}
            assert litellm.block_requests_for_models_without_pricing is True

        saved_config = mock_proxy_config.save_config.call_args.kwargs["new_config"]
        assert saved_config["litellm_settings"]["block_requests_for_models_without_pricing"] is True

    def test_peer_workers_pick_up_persisted_flag_on_config_reload(self):
        """A PATCH only mutates the flag on the worker that served it; peer workers must pick the
        persisted value up when they reload litellm_settings from the DB."""
        from litellm.proxy.proxy_server import ProxyConfig

        with patch.object(litellm, "block_requests_for_models_without_pricing", False):
            proxy_config = ProxyConfig()
            db_values = proxy_config._prepared_db_settings_values(
                "litellm_settings", {"block_requests_for_models_without_pricing": True}
            )
            proxy_config._apply_litellm_settings_db_values(db_values)

            assert litellm.block_requests_for_models_without_pricing is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("loads_config_overrides", [True, False])
    async def test_periodic_db_sync_applies_flag_to_peer_worker(self, loads_config_overrides):
        """The ~10s reconcile loop runs _init_non_llm_objects_in_db on every worker; it must apply
        the persisted flag so peers converge without a restart, including when supported_db_objects
        leaves config_overrides out."""
        from types import SimpleNamespace

        from litellm.proxy.proxy_server import ProxyConfig

        config_record = SimpleNamespace(
            param_value={"block_requests_for_models_without_pricing": True, "unsafe_key": "x"}
        )
        with (
            patch.object(litellm, "block_requests_for_models_without_pricing", False),
            patch.object(
                ProxyConfig,
                "_should_load_db_object",
                side_effect=lambda object_type: loads_config_overrides and object_type == "config_overrides",
            ),
            patch.object(ProxyConfig, "_init_hashicorp_vault_config_override", AsyncMock()),
            patch("litellm.proxy.proxy_server.get_config_param", AsyncMock(return_value=config_record)),
        ):
            await ProxyConfig()._init_non_llm_objects_in_db(prisma_client=MagicMock())

            assert litellm.block_requests_for_models_without_pricing is True
            assert not hasattr(litellm, "unsafe_key")

    @pytest.mark.asyncio
    async def test_patch_requires_store_model_in_db(self):
        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_config", AsyncMock()),
            patch("litellm.proxy.proxy_server.store_model_in_db", False),
        ):
            response = client.patch(
                "/config/block_requests_for_models_without_pricing",
                headers={"Authorization": "Bearer sk-9876"},
                json={"enabled": True},
            )

        assert response.status_code == 500
        assert "error" in response.json()["detail"]


AN_ALIAS = "onprem/alias"
AN_UNDERLYING_MODEL = "vendor/model"
A_MAPPED_MODEL = "openai/mapped-only-model"
INPUT_TOKENS = 1000
OUTPUT_TOKENS = 500


def _router_pricing(model: str = AN_UNDERLYING_MODEL, **pricing: float) -> MagicMock:
    mock_router = MagicMock()
    mock_router.registry.return_value.deployments.return_value = [
        {
            "model_name": AN_ALIAS,
            "litellm_params": {
                "model": model,
                "custom_llm_provider": "openai",
                **pricing,
            },
            "model_info": {},
        }
    ]
    return mock_router


async def _estimate(mock_router: MagicMock | None, model: str = AN_ALIAS, **overrides: int):
    from litellm.proxy._types import CostEstimateRequest
    from litellm.proxy.management_endpoints.cost_tracking_settings import estimate_cost

    request = CostEstimateRequest(
        model=model,
        **{"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS, **overrides},
    )
    with patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        "litellm.proxy.proxy_server.llm_router", mock_router
    ):
        return await estimate_cost(request=request, user_api_key_dict=MagicMock())


class TestEstimateCostPartiallyPricedDeployments:
    @pytest.mark.asyncio
    async def test_a_deployment_that_prices_only_input_bills_output_at_zero(self):
        response = await _estimate(_router_pricing(input_cost_per_token=0.000001))

        assert response.input_cost_per_token == pytest.approx(0.000001)
        assert response.output_cost_per_token == 0.0
        assert response.cost_per_request == pytest.approx(0.001)

    @pytest.mark.asyncio
    async def test_a_deployment_that_prices_only_output_bills_input_at_zero(self):
        response = await _estimate(_router_pricing(output_cost_per_token=0.000002))

        assert response.input_cost_per_token == 0.0
        assert response.output_cost_per_token == pytest.approx(0.000002)
        assert response.cost_per_request == pytest.approx(0.001)

    @pytest.mark.asyncio
    async def test_a_model_priced_only_by_the_cost_map_reports_that_price_and_provider(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 0.000005,
                "output_cost_per_token": 0.000006,
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        response = await _estimate(None, model=A_MAPPED_MODEL)

        assert response.input_cost_per_token == pytest.approx(0.000005)
        assert response.output_cost_per_token == pytest.approx(0.000006)
        assert response.provider == "openai"


class TestEstimateCostPeriodTotals:
    @pytest.mark.asyncio
    async def test_zero_requests_a_day_reports_no_daily_cost_rather_than_zero(self):
        response = await _estimate(
            _router_pricing(input_cost_per_token=0.000001, output_cost_per_token=0.000002),
            num_requests_per_day=0,
        )

        assert response.daily_cost is None
        assert response.daily_input_cost is None
        assert response.daily_output_cost is None

    @pytest.mark.asyncio
    async def test_daily_totals_scale_every_component_by_the_request_count(self):
        response = await _estimate(
            _router_pricing(input_cost_per_token=0.000001, output_cost_per_token=0.000002),
            num_requests_per_day=100,
        )

        assert response.input_cost_per_request == pytest.approx(0.001)
        assert response.output_cost_per_request == pytest.approx(0.001)
        assert response.daily_input_cost == pytest.approx(0.1)
        assert response.daily_output_cost == pytest.approx(0.1)
        assert response.daily_cost == pytest.approx(0.2)

    @pytest.mark.asyncio
    async def test_a_month_and_a_day_are_totalled_from_their_own_request_counts(self):
        response = await _estimate(
            _router_pricing(input_cost_per_token=0.000001, output_cost_per_token=0.000002),
            num_requests_per_day=100,
            num_requests_per_month=3000,
        )

        assert response.daily_cost == pytest.approx(0.2)
        assert response.monthly_cost == pytest.approx(6.0)
        assert response.monthly_input_cost == pytest.approx(3.0)
        assert response.monthly_output_cost == pytest.approx(3.0)

    @pytest.mark.asyncio
    async def test_a_configured_margin_is_totalled_per_period_like_the_other_components(self, monkeypatch):
        monkeypatch.setattr(litellm, "cost_margin_config", {"openai": 0.10})

        response = await _estimate(
            _router_pricing(input_cost_per_token=0.000001, output_cost_per_token=0.000002),
            num_requests_per_day=100,
        )

        assert response.margin_cost_per_request == pytest.approx(0.0002)
        assert response.cost_per_request == pytest.approx(0.0022)
        assert response.daily_margin_cost == pytest.approx(0.02)
        assert response.daily_cost == pytest.approx(0.22)


A_SERVED_BEDROCK_MODEL = "anthropic.estimate-profile-test"
A_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/estimate-profile-test"


class TestEstimateCostBedrockProfileBaseModel:
    @pytest.mark.asyncio
    async def test_a_bedrock_profile_base_model_without_prices_estimates_at_the_served_model_rates(self, monkeypatch):
        from litellm import Router

        model = "anthropic.estimate-unpriced-profile-test"
        profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/estimate-test"
        monkeypatch.setattr(
            litellm,
            "model_cost",
            {
                **litellm.model_cost,
                model: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.03,
                    "output_cost_per_token": 0.04,
                },
            },
        )
        llm_router = Router(
            model_list=[
                {"model_name": "by-arn", "litellm_params": {"model": f"bedrock/{profile}"}},
                {
                    "model_name": AN_ALIAS,
                    "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                    "model_info": {"base_model": f"bedrock/{profile}"},
                },
            ]
        )

        response = await _estimate(llm_router)

        assert response.input_cost_per_token == pytest.approx(0.03)
        assert response.output_cost_per_token == pytest.approx(0.04)
        assert response.cost_per_request == pytest.approx(INPUT_TOKENS * 0.03 + OUTPUT_TOKENS * 0.04)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("profile_row", "row_cost"),
        (
            ({"cache_read_input_token_cost": 0.0005}, 800 * 0.0005),
            (
                {"input_cost_per_token": 0.003, "output_cost_per_token": 0.015, "cache_read_input_token_cost": 0.0003},
                (INPUT_TOKENS - 800) * 0.003 + 800 * 0.0003 + OUTPUT_TOKENS * 0.015,
            ),
        ),
        ids=("cache-only-row", "full-row"),
    )
    async def test_a_bedrock_prefixed_profile_base_model_estimates_and_bills_at_its_row_prices(
        self, monkeypatch: pytest.MonkeyPatch, profile_row: dict[str, float], row_cost: float
    ) -> None:
        from litellm.cost.entry import completion_cost
        from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

        served: Final = f"bedrock/converse/{A_SERVED_BEDROCK_MODEL}"
        base_model: Final = f"bedrock/{A_PROFILE_ARN}"
        monkeypatch.setattr(
            litellm,
            "model_cost",
            {
                **litellm.model_cost,
                A_SERVED_BEDROCK_MODEL: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    "cache_read_input_token_cost": 0.0001,
                },
                A_PROFILE_ARN: {"litellm_provider": "bedrock", "mode": "chat", **profile_row},
            },
        )
        mock_router: Final = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": AN_ALIAS,
                "litellm_params": {"model": served, "aws_region_name": "us-east-1"},
                "model_info": {"id": "estimate-profile-deployment", "base_model": base_model},
            }
        ]
        usage: Final = Usage(
            prompt_tokens=INPUT_TOKENS,
            completion_tokens=OUTPUT_TOKENS,
            total_tokens=INPUT_TOKENS + OUTPUT_TOKENS,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800),
        )
        billed: Final = completion_cost(
            completion_response=ModelResponse(model=served, usage=usage), model=served, base_model=base_model
        )

        response: Final = await _estimate(mock_router, cache_read_input_tokens=800)

        assert billed == pytest.approx(row_cost)
        assert response.cost_per_request == pytest.approx(row_cost)


CACHE_READ_TOKENS = 800
CACHE_CREATION_TOKENS = 100
REASONING_TOKENS = 200
TEXT_INPUT_TOKENS = INPUT_TOKENS - CACHE_READ_TOKENS - CACHE_CREATION_TOKENS
TEXT_OUTPUT_TOKENS = OUTPUT_TOKENS - REASONING_TOKENS


async def _estimate_with_cache_and_reasoning(mock_router: MagicMock | None, model: str = AN_ALIAS, **overrides: int):
    return await _estimate(
        mock_router,
        model=model,
        cache_read_input_tokens=CACHE_READ_TOKENS,
        cache_creation_input_tokens=CACHE_CREATION_TOKENS,
        reasoning_tokens=REASONING_TOKENS,
        **overrides,
    )


class TestEstimateCostCacheAndReasoningTokens:
    @pytest.mark.asyncio
    async def test_a_mapped_model_bills_cache_and_reasoning_tokens_at_their_own_rates(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "cache_read_input_token_cost": 3e-7,
                "cache_creation_input_token_cost": 3.75e-6,
                "output_cost_per_reasoning_token": 1e-5,
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        response = await _estimate_with_cache_and_reasoning(None, model=A_MAPPED_MODEL, num_requests_per_day=10)

        assert response.cache_read_cost_per_request == pytest.approx(CACHE_READ_TOKENS * 3e-7)
        assert response.cache_creation_cost_per_request == pytest.approx(CACHE_CREATION_TOKENS * 3.75e-6)
        assert response.reasoning_cost_per_request == pytest.approx(REASONING_TOKENS * 1e-5)
        assert response.input_cost_per_request == pytest.approx(
            TEXT_INPUT_TOKENS * 3e-6 + CACHE_READ_TOKENS * 3e-7 + CACHE_CREATION_TOKENS * 3.75e-6
        )
        assert response.output_cost_per_request == pytest.approx(TEXT_OUTPUT_TOKENS * 15e-6 + REASONING_TOKENS * 1e-5)
        assert response.cost_per_request == pytest.approx(
            response.input_cost_per_request + response.output_cost_per_request
        )
        assert response.daily_cache_read_cost == pytest.approx(10 * CACHE_READ_TOKENS * 3e-7)
        assert response.daily_cache_creation_cost == pytest.approx(10 * CACHE_CREATION_TOKENS * 3.75e-6)
        assert response.daily_reasoning_cost == pytest.approx(10 * REASONING_TOKENS * 1e-5)
        assert response.monthly_cache_read_cost is None
        assert response.cache_read_input_token_cost == pytest.approx(3e-7)
        assert response.cache_creation_input_token_cost == pytest.approx(3.75e-6)
        assert response.output_cost_per_reasoning_token == pytest.approx(1e-5)
        assert (
            response.cache_read_input_tokens,
            response.cache_creation_input_tokens,
            response.reasoning_tokens,
        ) == (CACHE_READ_TOKENS, CACHE_CREATION_TOKENS, REASONING_TOKENS)

    @pytest.mark.asyncio
    async def test_a_model_without_cache_or_reasoning_prices_estimates_what_the_proxy_bills(self, monkeypatch):
        """The cost calculator bills cache reads and writes of a cost-map model without cache prices
        at the input rate, and its reasoning tokens at the output rate. The estimate reports those
        effective rates."""
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {"input_cost_per_token": 5e-6, "output_cost_per_token": 6e-6, "litellm_provider": "openai", "mode": "chat"},
        )

        response = await _estimate_with_cache_and_reasoning(None, model=A_MAPPED_MODEL)

        assert response.cache_read_cost_per_request == pytest.approx(CACHE_READ_TOKENS * 5e-6)
        assert response.cache_creation_cost_per_request == pytest.approx(CACHE_CREATION_TOKENS * 5e-6)
        assert response.reasoning_cost_per_request == pytest.approx(REASONING_TOKENS * 6e-6)
        assert response.input_cost_per_request == pytest.approx(INPUT_TOKENS * 5e-6)
        assert response.cost_per_request == pytest.approx(INPUT_TOKENS * 5e-6 + OUTPUT_TOKENS * 6e-6)
        assert response.cache_read_input_token_cost == pytest.approx(5e-6)
        assert response.cache_creation_input_token_cost == pytest.approx(5e-6)
        assert response.output_cost_per_reasoning_token == pytest.approx(6e-6)

    @pytest.mark.asyncio
    async def test_a_request_without_cache_or_reasoning_tokens_estimates_as_before(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "cache_read_input_token_cost": 3e-7,
                "cache_creation_input_token_cost": 3.75e-6,
                "output_cost_per_reasoning_token": 1e-5,
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        response = await _estimate(None, model=A_MAPPED_MODEL, num_requests_per_day=10)

        assert response.cost_per_request == pytest.approx(INPUT_TOKENS * 3e-6 + OUTPUT_TOKENS * 15e-6)
        assert response.cache_read_cost_per_request == 0.0
        assert response.cache_creation_cost_per_request == 0.0
        assert response.reasoning_cost_per_request == 0.0
        assert response.daily_cache_read_cost == 0.0
        assert response.daily_reasoning_cost == 0.0

    @pytest.mark.asyncio
    async def test_a_custom_priced_deployment_bills_cache_and_reasoning_tokens_from_its_flat_rates(self):
        response = await _estimate_with_cache_and_reasoning(
            _router_pricing(input_cost_per_token=1e-6, output_cost_per_token=2e-6, cache_read_input_token_cost=1e-7)
        )

        assert response.cache_read_cost_per_request == pytest.approx(CACHE_READ_TOKENS * 1e-7)
        assert response.cache_creation_cost_per_request == pytest.approx(CACHE_CREATION_TOKENS * 1e-6)
        assert response.reasoning_cost_per_request == pytest.approx(REASONING_TOKENS * 2e-6)
        assert response.cost_per_request == pytest.approx(
            TEXT_INPUT_TOKENS * 1e-6 + CACHE_READ_TOKENS * 1e-7 + CACHE_CREATION_TOKENS * 1e-6 + OUTPUT_TOKENS * 2e-6
        )
        assert response.cache_read_input_token_cost == pytest.approx(1e-7)
        assert response.cache_creation_input_token_cost == pytest.approx(1e-6)
        assert response.output_cost_per_reasoning_token == pytest.approx(2e-6)

    @pytest.mark.asyncio
    async def test_a_custom_priced_deployment_of_a_mapped_model_inherits_its_built_in_cache_rates(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 5e-6,
                "output_cost_per_token": 6e-6,
                "cache_read_input_token_cost": 5e-7,
                "cache_creation_input_token_cost": 6.25e-6,
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        response = await _estimate_with_cache_and_reasoning(
            _router_pricing(model=A_MAPPED_MODEL, input_cost_per_token=1e-6, output_cost_per_token=2e-6)
        )

        assert response.cache_read_cost_per_request == pytest.approx(CACHE_READ_TOKENS * 5e-7)
        assert response.cache_creation_cost_per_request == pytest.approx(CACHE_CREATION_TOKENS * 6.25e-6)
        assert response.input_cost_per_request == pytest.approx(
            TEXT_INPUT_TOKENS * 1e-6 + CACHE_READ_TOKENS * 5e-7 + CACHE_CREATION_TOKENS * 6.25e-6
        )
        assert response.cache_read_input_token_cost == pytest.approx(5e-7)
        assert response.cache_creation_input_token_cost == pytest.approx(6.25e-6)

    @pytest.mark.asyncio
    async def test_a_tiered_model_reports_the_rates_its_lines_were_billed_at(self, monkeypatch):
        """Above a token tier the calculator bills every line at the tier's rate, so the reported
        rates must be the tier's too: each line equals its token count times the rate next to it."""
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "cache_read_input_token_cost": 3e-7,
                "cache_creation_input_token_cost": 3.75e-6,
                "input_cost_per_token_above_200k_tokens": 6e-6,
                "output_cost_per_token_above_200k_tokens": 3e-5,
                "cache_read_input_token_cost_above_200k_tokens": 6e-7,
                "cache_creation_input_token_cost_above_200k_tokens": 7.5e-6,
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        response = await _estimate(
            None,
            model=A_MAPPED_MODEL,
            input_tokens=250_000,
            cache_read_input_tokens=200_000,
            cache_creation_input_tokens=10_000,
            output_tokens=1_000,
            reasoning_tokens=200,
        )

        assert response.input_cost_per_token == pytest.approx(6e-6)
        assert response.output_cost_per_token == pytest.approx(3e-5)
        assert response.cache_read_input_token_cost == pytest.approx(6e-7)
        assert response.cache_creation_input_token_cost == pytest.approx(7.5e-6)
        assert response.output_cost_per_reasoning_token == pytest.approx(3e-5)
        assert response.cache_read_cost_per_request == pytest.approx(200_000 * response.cache_read_input_token_cost)
        assert response.cache_creation_cost_per_request == pytest.approx(
            10_000 * response.cache_creation_input_token_cost
        )
        assert response.reasoning_cost_per_request == pytest.approx(200 * response.output_cost_per_reasoning_token)
        assert response.input_cost_per_request == pytest.approx(
            40_000 * response.input_cost_per_token
            + response.cache_read_cost_per_request
            + response.cache_creation_cost_per_request
        )
        assert response.output_cost_per_request == pytest.approx(1_000 * response.output_cost_per_token)

    @pytest.mark.asyncio
    async def test_a_quote_prices_its_totals_and_its_rates_at_the_same_moment(self, monkeypatch):
        """The totals and the reported rates resolve off-peak pricing on separate paths. A quote
        taken as a window opens must not bill on one side of it and report rates from the other."""
        monkeypatch.setitem(
            litellm.model_cost,
            A_MAPPED_MODEL,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "off_peak_pricing": {
                    "hours_utc": "02:00-03:00",
                    "input_cost_per_token": 1e-6,
                    "output_cost_per_token": 5e-6,
                },
                "litellm_provider": "openai",
                "mode": "chat",
            },
        )

        with pinned_billing_time(datetime(2026, 1, 1, 2, 30, tzinfo=timezone.utc)):
            response = await _estimate(None, model=A_MAPPED_MODEL)

        assert response.input_cost_per_token == pytest.approx(1e-6)
        assert response.output_cost_per_token == pytest.approx(5e-6)
        assert response.input_cost_per_request == pytest.approx(INPUT_TOKENS * response.input_cost_per_token)
        assert response.output_cost_per_request == pytest.approx(OUTPUT_TOKENS * response.output_cost_per_token)


    @pytest.mark.asyncio
    async def test_an_unrouted_model_reports_the_rates_of_the_provider_the_calculator_inferred(self, monkeypatch):
        """The cost calculator infers a provider this endpoint never resolved, and the provider decides
        whether a tier threshold is inclusive. xai bills a request sitting exactly on the 200k threshold
        at the tier rate, so the reported rates have to be the tier's rather than the sub-tier base."""
        an_xai_model = "xai/tiered-model"
        monkeypatch.setitem(
            litellm.model_cost,
            an_xai_model,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 15e-6,
                "cache_read_input_token_cost": 3e-7,
                "input_cost_per_token_above_200k_tokens": 6e-6,
                "output_cost_per_token_above_200k_tokens": 3e-5,
                "cache_read_input_token_cost_above_200k_tokens": 6e-7,
                "litellm_provider": "xai",
                "mode": "chat",
            },
        )

        response = await _estimate(
            None,
            model=an_xai_model,
            input_tokens=200_000,
            cache_read_input_tokens=100_000,
            output_tokens=1_000,
        )

        assert response.input_cost_per_token == pytest.approx(6e-6)
        assert response.output_cost_per_token == pytest.approx(3e-5)
        assert response.cache_read_input_token_cost == pytest.approx(6e-7)
        assert response.cache_read_cost_per_request == pytest.approx(100_000 * response.cache_read_input_token_cost)
        assert response.input_cost_per_request == pytest.approx(
            100_000 * response.input_cost_per_token + response.cache_read_cost_per_request
        )
        assert response.output_cost_per_request == pytest.approx(1_000 * response.output_cost_per_token)


class TestCostEstimateRequestTokenSubsets:
    def test_cache_tokens_beyond_the_input_tokens_are_rejected(self):
        with pytest.raises(ValidationError, match="cannot exceed input_tokens"):
            CostEstimateRequest(
                model=AN_ALIAS,
                input_tokens=INPUT_TOKENS,
                output_tokens=OUTPUT_TOKENS,
                cache_read_input_tokens=INPUT_TOKENS,
                cache_creation_input_tokens=1,
            )

    def test_reasoning_tokens_beyond_the_output_tokens_are_rejected(self):
        with pytest.raises(ValidationError, match="cannot exceed output_tokens"):
            CostEstimateRequest(
                model=AN_ALIAS,
                input_tokens=INPUT_TOKENS,
                output_tokens=OUTPUT_TOKENS,
                reasoning_tokens=OUTPUT_TOKENS + 1,
            )

    def test_the_endpoint_answers_422_when_cache_tokens_exceed_input_tokens(self):
        response = client.post(
            "/cost/estimate",
            headers={"Authorization": "Bearer sk-9876"},
            json={"model": AN_ALIAS, "input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 8000},
        )

        assert response.status_code == 422
        assert "cannot exceed input_tokens" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("save", "setting", "unchanged"),
    [
        (
            partial(
                update_cost_discount_config,
                {"openai": 0.01},
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            ),
            "cost_discount_config",
            {},
        ),
        (
            partial(update_block_requests_for_models_without_pricing, BlockUnpricedModelsRequest(enabled=True)),
            "block_requests_for_models_without_pricing",
            False,
        ),
    ],
    ids=["cost-discount", "block-unpriced-models"],
)
async def test_a_settings_save_the_proxy_is_too_busy_for_answers_a_retryable_503(
    monkeypatch, save, setting, unchanged
):
    from litellm.proxy import proxy_server

    rows: Final = ConfigRows({"litellm_settings": {}})
    stalled: Final = FirstSaveHangs(rows)
    proxy_config: Final = proxy_server.ProxyConfig()
    monkeypatch.setattr(proxy_server, "prisma_client", stalled)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_config)
    monkeypatch.setattr(proxy_server, "_SECTION_SAVE_QUEUE_SECONDS", 0.05)
    monkeypatch.setattr(litellm, setting, unchanged)

    first: Final = asyncio.create_task(proxy_config.save_config({"litellm_settings": {"num_retries": 3}}))
    await stalled.first_save_entered.wait()
    with pytest.raises(HTTPException) as busy:
        await asyncio.wait_for(save(), timeout=5)
    stalled.let_first_save_finish.set()
    await first

    assert (busy.value.status_code, busy.value.headers) == (503, {"Retry-After": "1"})
    assert getattr(litellm, setting) == unchanged
    assert rows.stored("litellm_settings") == {"num_retries": 3}
