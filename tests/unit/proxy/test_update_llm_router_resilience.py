"""
Test that _update_llm_router and _delete_deployment are resilient to
config loading failures (e.g. database timeouts).

This addresses a bug where httpcore.ReadTimeout from the Prisma client
during get_config() would prevent ALL DB models from loading into the
router, because the exception propagated up and was caught by the
catch-all handler in _update_llm_router.
"""

import logging
from typing import Final

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from litellm import Router
from litellm.proxy.proxy_server import ProxyConfig
from tests._master_key import MASTER_KEY
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

pytestmark = pytest.mark.usefixtures("row_stores")


def _make_db_model(model_name: str, model_id: str):
    """Helper to create a mock DB model record."""
    record = MagicMock()
    record.model_id = model_id
    record.model_name = model_name
    record.litellm_params = {"model": model_name}
    record.model_info = {"id": model_id}
    record.created_by = "default_user_id"
    record.created_at = None
    record.updated_at = None
    record.updated_by = None
    return record


class TestUpdateLlmRouterResilience:
    """Test _update_llm_router handles get_config failures gracefully."""

    @pytest.mark.asyncio
    async def test_models_loaded_when_get_config_times_out(self):
        """DB models should still be added to the router when get_config() raises a timeout."""
        proxy_config = ProxyConfig()

        db_models = [_make_db_model("gpt-5.1", "db-id-1")]

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.get_model_list.return_value = []
        mock_router.get_model_ids.return_value = []

        mock_proxy_logging = MagicMock()

        with (
            patch.object(
                proxy_config,
                "get_config",
                new_callable=AsyncMock,
                side_effect=Exception("httpcore.ReadTimeout"),
            ),
            patch.object(proxy_config, "_add_deployment", return_value=1) as mock_add,
            patch.object(
                proxy_config,
                "_delete_deployment",
                new_callable=AsyncMock,
                return_value=0,
            ),
            patch("litellm.proxy.proxy_server.llm_router", mock_router),
            patch("litellm.proxy.proxy_server.master_key", MASTER_KEY),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.general_settings", {}),
        ):
            await proxy_config._update_llm_router(
                new_models=db_models,
                proxy_logging_obj=mock_proxy_logging,
            )

            # _add_deployment should still have been called despite get_config failure
            mock_add.assert_called_once_with(db_models=db_models)

    @pytest.mark.asyncio
    async def test_get_config_success_still_works(self):
        """Normal flow should still work when get_config succeeds."""
        proxy_config = ProxyConfig()

        db_models = [_make_db_model("gpt-5.1", "db-id-1")]

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.get_model_list.return_value = []
        mock_router.get_model_ids.return_value = []

        mock_proxy_logging = MagicMock()

        with (
            patch.object(
                proxy_config,
                "get_config",
                new_callable=AsyncMock,
                return_value={"model_list": []},
            ),
            patch.object(proxy_config, "_add_deployment", return_value=1) as mock_add,
            patch.object(
                proxy_config,
                "_delete_deployment",
                new_callable=AsyncMock,
                return_value=0,
            ),
            patch("litellm.proxy.proxy_server.llm_router", mock_router),
            patch("litellm.proxy.proxy_server.master_key", MASTER_KEY),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.general_settings", {}),
        ):
            await proxy_config._update_llm_router(
                new_models=db_models,
                proxy_logging_obj=mock_proxy_logging,
            )

            mock_add.assert_called_once_with(db_models=db_models)

    @pytest.mark.asyncio
    async def test_bad_stored_router_setting_lets_the_db_sync_continue(self, caplog: pytest.LogCaptureFixture) -> None:
        proxy_config: Final = ProxyConfig()
        stored_router_settings: Final = MagicMock()
        stored_router_settings.param_value = {"routing_strategy": "nope"}
        prisma: Final = MagicMock()
        prisma.db.litellm_config.find_first = AsyncMock(return_value=stored_router_settings)

        from litellm.proxy import proxy_server

        with (
            patch("litellm.proxy.proxy_server.user_config_file_path", None),
            patch("litellm.proxy.proxy_server.llm_router", Router(model_list=[])),
            patch("litellm.proxy.proxy_server.prisma_client", prisma),
            patch("litellm.proxy.proxy_server.master_key", MASTER_KEY),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.general_settings", {}),
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            still_desired: Final = await proxy_config._update_llm_router(
                new_models=[],
                proxy_logging_obj=proxy_server.proxy_logging_obj,
            )

        assert still_desired == frozenset()
        assert any("router_settings" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_bad_stored_routing_strategy_still_applies_content_policy_fallbacks(self) -> None:
        proxy_config: Final = ProxyConfig()
        stored_router_settings: Final = MagicMock()
        stored_router_settings.param_value = {
            "routing_strategy": "nope",
            "content_policy_fallbacks": [{"primary": ["backup"]}],
        }
        prisma: Final = MagicMock()
        prisma.db.litellm_config.find_first = AsyncMock(return_value=stored_router_settings)
        router: Final = Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": f"openai/{name}", "api_key": "<API_KEY>"}}
                for name in ("primary", "backup")
            ]
        )

        await proxy_config._add_router_settings_from_db_config(llm_router=router, prisma_client=prisma)

        assert router.settings().content_policy_fallbacks == [{"primary": ["backup"]}]

    @pytest.mark.asyncio
    async def test_bad_stored_routing_strategy_still_applies_the_router_settings_saved_after_it(self) -> None:
        proxy_config: Final = ProxyConfig()
        stored_router_settings: Final = MagicMock()
        stored_router_settings.param_value = {
            "routing_strategy": "nope",
            "model_group_alias": {"house-model": "primary"},
        }
        prisma: Final = MagicMock()
        prisma.db.litellm_config.find_first = AsyncMock(return_value=stored_router_settings)
        router: Final = Router(
            model_list=[
                {"model_name": "primary", "litellm_params": {"model": "openai/primary", "api_key": "<API_KEY>"}}
            ]
        )

        await proxy_config._add_router_settings_from_db_config(llm_router=router, prisma_client=prisma)

        assert len(router.get_model_list(model_name="house-model")) == 1

    @pytest.mark.asyncio
    async def test_bad_stored_router_setting_keeps_the_strategy_args_saved_beside_it(self) -> None:
        proxy_config: Final = ProxyConfig()
        strategy_args: Final = {"ttl": 7, "lowest_latency_buffer": 0.5}
        stored_router_settings: Final = MagicMock()
        stored_router_settings.param_value = {
            "num_retries": "three",
            "routing_strategy": "latency-based-routing",
            "routing_strategy_args": strategy_args,
        }
        prisma: Final = MagicMock()
        prisma.db.litellm_config.find_first = AsyncMock(return_value=stored_router_settings)
        router: Final = Router(
            model_list=[
                {"model_name": "primary", "litellm_params": {"model": "openai/primary", "api_key": "<API_KEY>"}}
            ],
            routing_strategy_args=strategy_args,
        )

        await proxy_config._add_router_settings_from_db_config(llm_router=router, prisma_client=prisma)

        settings: Final = router.settings().as_dict()
        assert settings["routing_strategy"] == "latency-based-routing"
        assert settings["routing_strategy_args"]["ttl"] == 7
        assert settings["routing_strategy_args"]["lowest_latency_buffer"] == 0.5


class TestDeleteDeploymentResilience:
    """Test _delete_deployment handles get_config failures gracefully."""

    @pytest.mark.asyncio
    async def test_returns_none_when_get_config_times_out(self):
        """Should return None (no reconcile ran, desired set unknown) when get_config
        fails, not raise. A caller judging its own reload must not read that as "the db
        wants nothing" and blame the reload for every model it serves."""
        proxy_config = ProxyConfig()

        db_models = [_make_db_model("gpt-5.1", "db-id-1")]

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.get_model_ids.return_value = ["db-id-1", "config-id-1"]

        with (
            patch.object(
                proxy_config,
                "get_config",
                new_callable=AsyncMock,
                side_effect=Exception("httpcore.ReadTimeout"),
            ),
            patch("litellm.proxy.proxy_server.llm_router", mock_router),
            patch("litellm.proxy.proxy_server.premium_user", False),
        ):
            result = await proxy_config._delete_deployment(db_models=db_models)

            # Should safely return None instead of raising
            assert result is None
            # Should NOT have deleted any deployments
            mock_router.delete_deployment.assert_not_called()

    @pytest.mark.asyncio
    async def test_normal_delete_still_works(self):
        """Normal deletion should work when get_config succeeds."""
        proxy_config = ProxyConfig()

        db_models = [_make_db_model("gpt-5.1", "db-id-1")]

        mock_router = route_entry_points_to_stubs(MagicMock())
        # Router has a model ID that's not in DB or config -> should be deleted
        mock_router.get_model_ids.return_value = ["db-id-1", "stale-id"]
        mock_router.delete_deployment.return_value = True
        mock_router.generate_model_id = MagicMock(return_value="config-id-1")

        with (
            patch.object(
                proxy_config,
                "get_config",
                new_callable=AsyncMock,
                return_value={
                    "model_list": [
                        {
                            "model_name": "gpt-4",
                            "litellm_params": {"model": "gpt-4"},
                            "model_info": {"id": "config-id-1"},
                        }
                    ]
                },
            ),
            patch("litellm.proxy.proxy_server.llm_router", mock_router),
            patch("litellm.proxy.proxy_server.premium_user", False),
        ):
            result = await proxy_config._delete_deployment(db_models=db_models)

            # "stale-id" should have been deleted (not in db_models or config)
            mock_router.delete_deployment.assert_called_once_with(id="stale-id")
            assert result == frozenset({"db-id-1", "config-id-1"}), (
                "the returned set must be what the db + config still want, so a caller can "
                f"tell that eviction apart from a deployment that went missing; got {result}"
            )


class TestDeleteDeploymentKeepsPluginConfigModels:
    """Regression: _delete_deployment re-reads the raw config and hashes litellm_params to
    compute the ids the config wants served. The Router used to derive plugin-bearing
    deployment ids from the RESOLVED params (dotted paths swapped for live instances), so
    the reconcile computed different ids and evicted every plugin-bearing auto-router one
    sync after startup. load_config now pins model_info.id from the raw params before
    resolution, so both sides hash the same input and the reconcile needs no resolution."""

    @staticmethod
    def _write_plugin_module(tmp_path):
        (tmp_path / "rig_classifier.py").write_text(
            "class _Classifier:\n"
            "    async def classify(self, context):\n"
            "        return 'SIMPLE'\n"
            "\n"
            "class _Narrower:\n"
            "    async def run(self, context):\n"
            "        return context\n"
            "\n"
            "classifier_instance = _Classifier()\n"
            "narrower_instance = _Narrower()\n"
        )

    @staticmethod
    def _raw_model_entry():
        return {
            "model_name": "smart-router",
            "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_default_model": "gpt-4o-mini",
                "complexity_router_config": {
                    "classifier_type": "custom",
                    "classifier_plugin": "rig_classifier.classifier_instance",
                    "plugins": ["rig_classifier.narrower_instance"],
                    "tiers": {"SIMPLE": "gpt-4o-mini"},
                },
            },
        }

    @pytest.mark.asyncio
    async def test_plugin_bearing_config_model_survives_reconcile_and_stale_ids_still_evict(self, tmp_path):
        import copy

        from litellm import Router
        from litellm.proxy.proxy_server import (
            pin_complexity_router_model_id,
            resolve_complexity_router_plugins,
        )

        self._write_plugin_module(tmp_path)
        config_file_path = str(tmp_path / "config.yaml")

        resolved_entry = copy.deepcopy(self._raw_model_entry())
        pin_complexity_router_model_id(resolved_entry)
        resolve_complexity_router_plugins(
            model_name="smart-router",
            complexity_router_config=resolved_entry["litellm_params"]["complexity_router_config"],
            config_file_path=config_file_path,
        )
        router = Router(
            model_list=[
                {"model_name": "gpt-4o-mini", "litellm_params": {"model": "gpt-4o-mini"}},
                resolved_entry,
                {
                    "model_name": "stale-model",
                    "litellm_params": {"model": "gpt-4o"},
                    "model_info": {"id": "stale-id"},
                },
            ]
        )
        assert "smart-router" in router.model_names
        assert "stale-model" in router.model_names

        raw_config = {
            "model_list": [
                {"model_name": "gpt-4o-mini", "litellm_params": {"model": "gpt-4o-mini"}},
                self._raw_model_entry(),
            ]
        }
        proxy_config = ProxyConfig()
        with (
            patch.object(proxy_config, "get_config", new_callable=AsyncMock, return_value=raw_config),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.user_config_file_path", config_file_path),
            patch("litellm.proxy.proxy_server.premium_user", False),
        ):
            result = await proxy_config._delete_deployment(db_models=[])

        assert result is not None
        assert "smart-router" in router.model_names
        assert "stale-model" not in router.model_names

    def test_pin_respects_an_explicit_model_id(self):
        from litellm.proxy.proxy_server import pin_complexity_router_model_id

        entry = self._raw_model_entry()
        entry["model_info"] = {"id": "operator-pinned"}
        pin_complexity_router_model_id(entry)
        assert entry["model_info"]["id"] == "operator-pinned"

    def test_pin_is_a_noop_without_a_complexity_router_config(self):
        from litellm.proxy.proxy_server import pin_complexity_router_model_id

        entry = {"model_name": "gpt-4o-mini", "litellm_params": {"model": "gpt-4o-mini"}}
        pin_complexity_router_model_id(entry)
        assert "model_info" not in entry


class TestDeleteDeploymentKeepsConfigModelsOnEmptyConfigRead:
    """Regression: a config read that succeeds but returns no model_list (e.g. a
    partially written file) must not evict config-sourced deployments, because
    nothing re-adds config models at runtime. DB-sourced deployments missing from
    db_models must still be evicted."""

    @staticmethod
    def _router(model_list):
        from litellm import Router
        from litellm.types.router import RouterGeneralSettings

        return Router(
            model_list=model_list,
            router_general_settings=RouterGeneralSettings(async_only_mode=True),
        )

    @pytest.mark.asyncio
    async def test_delete_deployment_keeps_config_models_when_config_read_has_no_model_list(self, tmp_path):
        config_file_path = str(tmp_path / "config.yaml")
        (tmp_path / "config.yaml").write_text(f"general_settings:\n  master_key: {MASTER_KEY}\n")

        router = self._router(
            [
                {
                    "model_name": "config-model",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"id": "config-model-1"},
                },
                {
                    "model_name": "db-model",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"id": "db-model-1", "db_model": True},
                },
            ]
        )
        proxy_config = ProxyConfig()
        with (
            patch("litellm.proxy.proxy_server.llm_router", router),  # test-quality-ok: reads module global
            patch(  # test-quality-ok: reads module global
                "litellm.proxy.proxy_server.user_config_file_path",
                config_file_path,
            ),
        ):
            result = await proxy_config._delete_deployment(db_models=[])

        model_ids = router.get_model_ids()
        assert "config-model-1" in model_ids
        assert "db-model-1" not in model_ids
        assert result is not None
        assert "config-model-1" in result

    @pytest.mark.asyncio
    async def test_delete_deployment_still_evicts_config_model_removed_from_non_empty_model_list(self, tmp_path):
        config_file_path = str(tmp_path / "config.yaml")
        (tmp_path / "config.yaml").write_text(
            "model_list:\n"
            "  - model_name: model-a\n"
            "    litellm_params:\n"
            "      model: gpt-4o-mini\n"
            "    model_info:\n"
            "      id: model-a-id\n"
        )

        router = self._router(
            [
                {
                    "model_name": "model-a",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"id": "model-a-id"},
                },
                {
                    "model_name": "model-b",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"id": "model-b-id"},
                },
            ]
        )
        proxy_config = ProxyConfig()
        with (
            patch("litellm.proxy.proxy_server.llm_router", router),  # test-quality-ok: reads module global
            patch(  # test-quality-ok: reads module global
                "litellm.proxy.proxy_server.user_config_file_path",
                config_file_path,
            ),
        ):
            result = await proxy_config._delete_deployment(db_models=[])

        model_ids = router.get_model_ids()
        assert "model-a-id" in model_ids
        assert "model-b-id" not in model_ids
        assert result == frozenset({"model-a-id"})

    @pytest.mark.asyncio
    async def test_delete_deployment_evicts_config_models_on_explicit_empty_model_list(self, tmp_path):
        config_file_path = str(tmp_path / "config.yaml")
        (tmp_path / "config.yaml").write_text("model_list: []\n")

        router = self._router(
            [
                {
                    "model_name": "config-model",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"id": "config-model-1"},
                },
            ]
        )
        proxy_config = ProxyConfig()
        with (
            patch("litellm.proxy.proxy_server.llm_router", router),  # test-quality-ok: reads module global
            patch(  # test-quality-ok: reads module global
                "litellm.proxy.proxy_server.user_config_file_path",
                config_file_path,
            ),
        ):
            result = await proxy_config._delete_deployment(db_models=[])

        assert router.get_model_ids() == []
        assert result == frozenset()
