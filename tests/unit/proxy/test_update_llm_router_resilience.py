"""
Test that _update_llm_router and _delete_deployment are resilient to
config loading failures (e.g. database timeouts).

This addresses a bug where httpcore.ReadTimeout from the Prisma client
during get_config() would prevent ALL DB models from loading into the
router, because the exception propagated up and was caught by the
catch-all handler in _update_llm_router.
"""

import asyncio
import json
import logging
import time
import zlib
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
import yaml
from prisma.models import LiteLLM_CredentialsTable
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
from litellm import Router
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.models.model import LiteLLM_ProxyModelTable
from litellm.proxy import proxy_server
from litellm.proxy._types import ModelRoutesReload
from litellm.proxy.proxy_server import ProxyConfig
from litellm.router_api import ApplyResult, ChangeSet
from tests._master_key import MASTER_KEY
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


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


_OLD_ROUTE: Final = "runwayml/gen4.5"
_NEW_ROUTE: Final = "vertex_ai/gemini-3.8-flash"


def _db_row(
    model_id: str, route: str, api_key: str | None = None, team_info: Mapping[str, str] | None = None
) -> LiteLLM_ProxyModelTable:
    return LiteLLM_ProxyModelTable(
        model_id=model_id,
        model_name=model_id,
        litellm_params={"model": route} if api_key is None else {"model": route, "api_key": api_key},
        model_info={"id": model_id, "db_model": True, **(team_info or {})},
    )


def _router_with(*deployments: tuple[str, str, bool]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": model_id,
                "litellm_params": {"model": route},
                "model_info": {"id": model_id, "db_model": db_model},
            }
            for model_id, route, db_model in deployments
        ]
    )


_MEDIA_TEAM: Final = {"team_id": "media-team", "team_public_model_name": "clip-studio"}


def _proxy_built_router(*model_list: Mapping[str, object]) -> litellm.Router:
    return litellm.Router(model_list=list(model_list), ignore_invalid_deployments=True)


def _pass_through_row(model_id: str, team_info: Mapping[str, str] | None = None) -> LiteLLM_ProxyModelTable:
    return LiteLLM_ProxyModelTable(
        model_id=model_id,
        model_name=model_id,
        litellm_params={"model": _NEW_ROUTE, "use_in_pass_through": True},
        model_info={"id": model_id, "db_model": True, **(team_info or {})},
    )


class TestModelRoutesReloadForQuotaChecks:
    async def _reload(
        self,
        monkeypatch: pytest.MonkeyPatch,
        router: litellm.Router | None,
        db_models: Sequence[LiteLLM_ProxyModelTable],
        read_router_settings: AsyncMock | None = None,
        schedule_model_info_refresh: Callable[[], None] = lambda: None,
        proxy_config: ProxyConfig | None = None,
    ) -> ModelRoutesReload:
        monkeypatch.delenv("QA_UNSET_OIDC_TOKEN", raising=False)
        reloading: Final = proxy_config or ProxyConfig(schedule_model_info_refresh=schedule_model_info_refresh)
        monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        return await _reconcile(reloading, read_router_settings, db_models)

    @pytest.mark.asyncio
    async def test_a_reload_fetches_only_the_model_rows_that_changed_since_the_last_one(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        proxy_config: Final = ProxyConfig()
        router: Final = _router_with(("db-kept", _OLD_ROUTE, True), ("db-moved", _OLD_ROUTE, True))
        monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        before_the_move: Final = _prisma_client(
            db_models=[_db_row("db-kept", _OLD_ROUTE), _db_row("db-moved", _OLD_ROUTE)]
        )
        await proxy_config.reconcile_db_models(
            prisma_client=before_the_move, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )
        after_the_move: Final = _prisma_client(
            db_models=[_db_row("db-kept", _OLD_ROUTE), _db_row("db-moved", _NEW_ROUTE)]
        )

        await proxy_config.reconcile_db_models(
            prisma_client=after_the_move, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )

        fetched: Final = after_the_move.db.litellm_proxymodeltable.find_many.await_args
        assert fetched is not None and list(fetched.kwargs["where"]["model_id"]["in"]) == ["db-moved"]
        moved: Final = router.registry().deployment("db-moved")
        assert moved is not None and moved.litellm_params.model == _NEW_ROUTE

    @pytest.mark.asyncio
    async def test_a_reload_that_finds_a_model_already_served_unchanged_skips_it_next_time(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
        monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        stored: Final = [_db_row("db-kept", _OLD_ROUTE)]
        await ProxyConfig().reconcile_db_models(
            prisma_client=_prisma_client(db_models=stored), proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )
        other_worker: Final = ProxyConfig()
        await other_worker.reconcile_db_models(
            prisma_client=_prisma_client(db_models=stored), proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )
        next_read: Final = _prisma_client(db_models=stored)

        await other_worker.reconcile_db_models(
            prisma_client=next_read, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )

        fetched: Final = next_read.db.litellm_proxymodeltable.find_many.await_args
        assert fetched is None or list(fetched.kwargs["where"]["model_id"]["in"]) == []

    @pytest.mark.asyncio
    async def test_a_reload_after_a_model_moves_in_the_database_serves_its_new_route(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        proxy_config: Final = ProxyConfig()
        router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
        await self._reload(monkeypatch, router, [_db_row("db-kept", _OLD_ROUTE)], proxy_config=proxy_config)

        await self._reload(monkeypatch, router, [_db_row("db-kept", _NEW_ROUTE)], proxy_config=proxy_config)

        served: Final = router.registry().deployment("db-kept")
        assert served is not None and served.litellm_params.model == _NEW_ROUTE

    @pytest.mark.asyncio
    async def test_a_reload_into_a_rebuilt_router_loads_every_model_from_the_database(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        proxy_config: Final = ProxyConfig()
        first: Final = _router_with(("db-kept", _OLD_ROUTE, True))
        await self._reload(monkeypatch, first, [_db_row("db-kept", _OLD_ROUTE)], proxy_config=proxy_config)
        rebuilt: Final = _router_with(("db-kept", _NEW_ROUTE, True))

        await self._reload(monkeypatch, rebuilt, [_db_row("db-kept", _OLD_ROUTE)], proxy_config=proxy_config)

        served: Final = rebuilt.registry().deployment("db-kept")
        assert served is not None and served.litellm_params.model == _OLD_ROUTE

    @pytest.mark.asyncio
    async def test_a_moved_model_the_router_rejects_keeps_its_old_route_serving(self, monkeypatch: pytest.MonkeyPatch):
        router: Final = _proxy_built_router(
            {
                "model_name": "clip-token",
                "litellm_params": {"model": _OLD_ROUTE},
                "model_info": {"id": "clip-token", "db_model": True, **_MEDIA_TEAM},
            }
        )

        outcome: Final = await self._reload(monkeypatch, router, [_pass_through_row("clip-token", _MEDIA_TEAM)])

        assert outcome == ModelRoutesReload(routes_current=True)
        served: Final = router.registry().deployment("clip-token")
        assert served is not None and served.litellm_params.model == _OLD_ROUTE

    @pytest.mark.asyncio
    async def test_a_worker_building_its_first_router_loads_the_rows_the_router_accepts(
        self, monkeypatch: pytest.MonkeyPatch
    ):

        outcome: Final = await self._reload(
            monkeypatch, None, [_db_row("clip-moved", _NEW_ROUTE), _pass_through_row("clip-token")]
        )

        built: Final = proxy_server.llm_router
        assert outcome == ModelRoutesReload(routes_current=True)
        assert built is not None and built.registry().deployment("clip-moved") is not None

    @pytest.mark.asyncio
    async def test_the_reload_routes_names_by_the_model_group_aliases_the_db_writer_holds_before_the_replica(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(("clip-strict", _NEW_ROUTE, True))
        stored_settings: Final = SimpleNamespace(
            param_name="router_settings", param_value={"model_group_alias": {"clip-studio": "clip-strict"}}
        )

        outcome: Final = await self._reload(
            monkeypatch, router, [_db_row("clip-strict", _NEW_ROUTE)], AsyncMock(return_value=stored_settings)
        )

        assert outcome == ModelRoutesReload(routes_current=True)
        assert router.registry().resolve("clip-studio") == "clip-strict"

    @pytest.mark.asyncio
    async def test_the_reload_cannot_confirm_routes_while_the_router_settings_cannot_be_read(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(("clip-strict", _NEW_ROUTE, True))

        outcome: Final = await self._reload(
            monkeypatch,
            router,
            [_db_row("clip-strict", _NEW_ROUTE)],
            AsyncMock(side_effect=httpx.ConnectError("db unreachable")),
        )

        assert outcome == ModelRoutesReload(routes_current=False)

    @pytest.mark.asyncio
    async def test_a_model_whose_secret_cannot_load_keeps_its_route_while_the_other_models_reload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(("clip-token", _OLD_ROUTE, True), ("clip-moved", _OLD_ROUTE, True))
        broken: Final = _db_row(
            "clip-token",
            _NEW_ROUTE,
            api_key="os.environ/oidc/env/QA_UNSET_OIDC_TOKEN",
            team_info={"team_id": "media-team", "team_public_model_name": "clip-studio"},
        )

        outcome: Final = await self._reload(monkeypatch, router, [broken, _db_row("clip-moved", _NEW_ROUTE)])

        assert outcome == ModelRoutesReload(routes_current=True)
        moved: Final = router.registry().deployment("clip-moved")
        kept: Final = router.registry().deployment("clip-token")
        assert moved is not None and moved.litellm_params.model == _NEW_ROUTE
        assert kept is not None and kept.litellm_params.model == _OLD_ROUTE

    @pytest.mark.asyncio
    async def test_a_moved_model_whose_secret_could_not_load_moves_once_its_secret_loads(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("QA_UNSET_OIDC_TOKEN", raising=False)
        proxy_config: Final = ProxyConfig()
        router: Final = _router_with(("clip-token", _OLD_ROUTE, True))
        monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        moved: Final = [_db_row("clip-token", _NEW_ROUTE, api_key="os.environ/oidc/env/QA_UNSET_OIDC_TOKEN")]
        await proxy_config.reconcile_db_models(
            prisma_client=_prisma_client(db_models=moved), proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )
        monkeypatch.setenv("QA_UNSET_OIDC_TOKEN", "token-readable-now")

        await proxy_config.reconcile_db_models(
            prisma_client=_prisma_client(db_models=moved), proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
        )

        served: Final = router.registry().deployment("clip-token")
        assert served is not None and served.litellm_params.model == _NEW_ROUTE

    @pytest.mark.asyncio
    async def test_a_worker_building_its_first_router_routes_names_by_the_aliases_the_db_writer_holds(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        stored_settings: Final = SimpleNamespace(
            param_name="router_settings", param_value={"model_group_alias": {"clip-studio": "clip-strict"}}
        )

        outcome: Final = await self._reload(
            monkeypatch, None, [_db_row("clip-strict", _NEW_ROUTE)], AsyncMock(return_value=stored_settings)
        )

        built: Final = proxy_server.llm_router
        assert outcome == ModelRoutesReload(routes_current=True)
        assert built is not None
        assert built.registry().resolve("clip-studio") == "clip-strict"

    @pytest.mark.asyncio
    async def test_a_worker_building_its_first_router_cannot_confirm_routes_while_the_writer_settings_cannot_be_read(
        self, monkeypatch: pytest.MonkeyPatch
    ):

        outcome: Final = await self._reload(
            monkeypatch,
            None,
            [_db_row("clip-strict", _NEW_ROUTE)],
            AsyncMock(side_effect=httpx.ConnectError("db unreachable")),
        )

        assert outcome == ModelRoutesReload(routes_current=False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("db_models", "routes_current"),
        [
            ((), True),
            ((_db_row("clip-moved", _NEW_ROUTE),), True),
            (
                (
                    _db_row("clip-moved", _NEW_ROUTE),
                    _db_row("clip-token", _OLD_ROUTE, api_key="os.environ/oidc/env/QA_UNSET_OIDC_TOKEN"),
                ),
                False,
            ),
        ],
        ids=["no-db-models", "router-built", "router-build-failed"],
    )
    async def test_a_worker_with_no_router_confirms_routes_only_once_its_first_router_builds(
        self, monkeypatch: pytest.MonkeyPatch, db_models: Sequence[LiteLLM_ProxyModelTable], routes_current: bool
    ):

        assert await self._reload(monkeypatch, None, db_models) == ModelRoutesReload(routes_current=routes_current)

    @pytest.mark.asyncio
    async def test_reload_drops_models_deleted_from_the_db_and_keeps_config_models(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(
            ("config-model", _OLD_ROUTE, False), ("db-deleted", _OLD_ROUTE, True), ("db-kept", _OLD_ROUTE, True)
        )

        outcome: Final = await self._reload(monkeypatch, router, [_db_row("db-kept", _NEW_ROUTE)])

        assert outcome == ModelRoutesReload(routes_current=True)
        assert sorted(router.registry().names(kind="ids")) == ["config-model", "db-kept"]

    @pytest.mark.asyncio
    async def test_reload_keeps_a_config_file_model_whose_model_info_says_db_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        config_file: Final = tmp_path / "config.yaml"
        _ = config_file.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": "cfg-flagged",
                            "litellm_params": {"model": _OLD_ROUTE},
                            "model_info": {"id": "cfg-flagged", "db_model": True},
                        }
                    ]
                }
            )
        )
        proxy_config: Final = ProxyConfig()
        router, _, _ = await proxy_config.load_config(router=None, config_file_path=str(config_file))

        outcome: Final = await self._reload(
            monkeypatch, router, [_db_row("db-kept", _OLD_ROUTE)], proxy_config=proxy_config
        )

        assert outcome == ModelRoutesReload(routes_current=True)
        assert sorted(router.registry().names(kind="ids")) == ["cfg-flagged", "db-kept"]

    @pytest.mark.asyncio
    async def test_a_quota_reload_applies_unchanged_router_settings_to_the_router_only_once(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
        settings_applied: Final[list[Mapping[str, object]]] = []  # mutable-ok: records each settings apply, the count is the behavior
        real_apply: Final = router.apply

        def recording_apply(changes: ChangeSet) -> ApplyResult:
            if changes.settings:
                settings_applied.append(dict(changes.settings))
            return real_apply(changes)

        monkeypatch.setattr(router, "apply", recording_apply)
        stored_settings: Final = SimpleNamespace(
            param_name="router_settings", param_value={"routing_strategy": "simple-shuffle"}
        )
        proxy_config: Final = ProxyConfig()
        rows: Final = [_db_row("db-kept", _OLD_ROUTE)]
        await self._reload(monkeypatch, router, rows, AsyncMock(return_value=stored_settings), proxy_config=proxy_config)
        applied_by_the_first_reload: Final = len(settings_applied)

        await self._reload(monkeypatch, router, rows, AsyncMock(return_value=stored_settings), proxy_config=proxy_config)

        assert applied_by_the_first_reload > 0
        assert len(settings_applied) == applied_by_the_first_reload

    @pytest.mark.asyncio
    async def test_quota_reloads_that_move_models_leave_one_model_info_refresh_to_the_periodic_reload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        refresh: Final = MagicMock()
        proxy_config: Final = ProxyConfig(schedule_model_info_refresh=refresh)
        router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
        await self._reload(monkeypatch, router, [_db_row("db-kept", _OLD_ROUTE)], proxy_config=proxy_config)
        proxy_config.add_deployments_and_refresh_model_info(db_models=[])
        refresh.reset_mock()

        await self._reload(monkeypatch, router, [_db_row("db-kept", _NEW_ROUTE)], proxy_config=proxy_config)
        await self._reload(
            monkeypatch,
            router,
            [_db_row("db-kept", _OLD_ROUTE), _db_row("db-added", _OLD_ROUTE)],
            proxy_config=proxy_config,
        )
        refreshes_during_quota_reloads: Final = refresh.call_count
        proxy_config.add_deployments_and_refresh_model_info(db_models=[])
        proxy_config.add_deployments_and_refresh_model_info(db_models=[])

        assert (refreshes_during_quota_reloads, refresh.call_count) == (0, 1)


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


def _count_model_reads(
    monkeypatch: pytest.MonkeyPatch, proxy_config: ProxyConfig, first_read_held_until: asyncio.Event | None
) -> AsyncMock:
    first_read_started: Final = asyncio.Event()

    async def read_model_versions(db: object, query: str) -> list[Mapping[str, object]]:
        if first_read_held_until is not None and not first_read_started.is_set():
            first_read_started.set()
            await first_read_held_until.wait()
        return []

    read_models_mock: Final = AsyncMock(side_effect=read_model_versions)
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.query_raw_rows", read_models_mock)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", litellm.Router(model_list=[]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
    return read_models_mock


def _stored_version(row: LiteLLM_ProxyModelTable) -> datetime:
    return datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=zlib.crc32(row.model_dump_json().encode()))


def _prisma_client(
    read_router_settings: AsyncMock | None = None, db_models: Sequence[LiteLLM_ProxyModelTable] = ()
) -> MagicMock:
    stored: Final = tuple(row.model_copy(deep=True) for row in db_models)

    async def find_models(
        where: Mapping[str, Mapping[str, Sequence[str]]] | None = None, **_: object
    ) -> list[LiteLLM_ProxyModelTable]:
        wanted: Final = None if where is None else frozenset(where["model_id"]["in"])
        return [row.model_copy(deep=True) for row in stored if wanted is None or row.model_id in wanted]

    prisma_client: Final = MagicMock()
    prisma_client.writer_db.litellm_config.find_first = read_router_settings or AsyncMock(return_value=None)
    prisma_client.writer_db.litellm_config.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_config.find_first = AsyncMock(return_value=None)
    prisma_client.db.query_raw = AsyncMock(
        return_value=[{"model_id": row.model_id, "updated_at": _stored_version(row)} for row in stored]
    )
    prisma_client.db.litellm_proxymodeltable.find_many = AsyncMock(side_effect=find_models)
    return prisma_client


async def _reconcile(
    proxy_config: ProxyConfig,
    read_router_settings: AsyncMock | None = None,
    db_models: Sequence[LiteLLM_ProxyModelTable] = (),
) -> ModelRoutesReload:
    return await proxy_config.reconcile_db_models(
        prisma_client=_prisma_client(read_router_settings, db_models),
        proxy_logging_obj=MagicMock(),
        requested_at=time.monotonic(),
    )


async def _reload_with_db_credential(
    monkeypatch: pytest.MonkeyPatch, credential_values: Mapping[str, str]
) -> ModelRoutesReload:
    proxy_config: Final = ProxyConfig()
    prisma_client: Final = _prisma_client(db_models=[_db_row("db-clip", _NEW_ROUTE)])
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[
            {"credential_name": "media-cred", "credential_values": dict(credential_values), "credential_info": {}}
        ]
    )
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", litellm.Router(model_list=[]))
    monkeypatch.setattr(proxy_config, "get_config", AsyncMock(side_effect=TimeoutError("config bucket unreachable")))
    return await proxy_config.reconcile_db_models(
        prisma_client=prisma_client, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
    )


@pytest.mark.asyncio
async def test_quota_reload_installs_a_new_db_credential_while_the_config_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome: Final = await _reload_with_db_credential(monkeypatch, {"vertex_project": "media-project"})

    assert outcome == ModelRoutesReload(routes_current=True)
    assert CredentialAccessor.get_credential_values("media-cred") == {"vertex_project": "media-project"}


def _stored_credential(
    name: str, credential_values: Mapping[str, str], credential_info: Mapping[str, str] | None
) -> LiteLLM_CredentialsTable:
    stored_at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return LiteLLM_CredentialsTable.model_validate(
        {
            "credential_id": name,
            "credential_name": name,
            "credential_values": json.dumps(dict(credential_values)),
            "credential_info": None if credential_info is None else json.dumps(dict(credential_info)),
            "created_at": stored_at,
            "created_by": "admin",
            "updated_at": stored_at,
            "updated_by": "admin",
        }
    )


@pytest.mark.asyncio
async def test_quota_reload_installs_the_other_db_credentials_when_one_row_does_not_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_config: Final = ProxyConfig()
    prisma_client: Final = _prisma_client(db_models=[_db_row("db-clip", _NEW_ROUTE)])
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[
            _stored_credential("broken-cred", {"vertex_project": "broken-project"}, credential_info=None),
            _stored_credential("media-cred", {"vertex_project": "media-project"}, credential_info={}),
        ]
    )
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", litellm.Router(model_list=[]))

    outcome: Final = await proxy_config.reconcile_db_models(
        prisma_client=prisma_client, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
    )

    assert outcome == ModelRoutesReload(routes_current=True)
    assert CredentialAccessor.get_credential_values("media-cred") == {"vertex_project": "media-project"}


@pytest.mark.asyncio
async def test_quota_reload_installs_a_db_credential_with_its_environment_reference_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDIA_VERTEX_PROJECT", "media-project")

    await _reload_with_db_credential(monkeypatch, {"vertex_project": "os.environ/MEDIA_VERTEX_PROJECT"})

    assert CredentialAccessor.get_credential_values("media-cred") == {"vertex_project": "media-project"}


def _quota_reload_proxy(monkeypatch: pytest.MonkeyPatch, router: litellm.Router) -> ProxyConfig:
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", MASTER_KEY)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    monkeypatch.setattr(litellm, "credential_list", [])
    return ProxyConfig()


async def _quota_reload(proxy_config: ProxyConfig, prisma_client: MagicMock) -> ModelRoutesReload:
    return await proxy_config.reconcile_db_models(
        prisma_client=prisma_client, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
    )


@pytest.mark.asyncio
async def test_quota_reload_reads_the_database_environment_variable_a_changed_model_now_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QA_MOVED_MODEL_KEY", "removed-below")
    monkeypatch.delenv("QA_MOVED_MODEL_KEY")
    router: Final = _router_with(("db-kept", "openai/gpt-x", True))
    proxy_config: Final = _quota_reload_proxy(monkeypatch, router)
    prisma_client: Final = _prisma_client(
        db_models=[_db_row("db-kept", "openai/gpt-x", api_key="os.environ/QA_MOVED_MODEL_KEY")]
    )
    prisma_client.writer_db.litellm_config.find_unique = AsyncMock(
        return_value=SimpleNamespace(
            param_name="environment_variables",
            param_value={"QA_MOVED_MODEL_KEY": "key-saved-in-the-database"},
            reload_revision=None,
        )
    )

    outcome: Final = await _quota_reload(proxy_config, prisma_client)

    served: Final = router.registry().deployment("db-kept")
    assert outcome == ModelRoutesReload(routes_current=True)
    assert served is not None and served.litellm_params.api_key == "key-saved-in-the-database"


@pytest.mark.asyncio
async def test_quota_reload_reads_no_credentials_when_no_model_row_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
    proxy_config: Final = _quota_reload_proxy(monkeypatch, router)
    await _quota_reload(proxy_config, _prisma_client(db_models=[_db_row("db-kept", _OLD_ROUTE)]))
    unchanged: Final = _prisma_client(db_models=[_db_row("db-kept", _OLD_ROUTE)])

    await _quota_reload(proxy_config, unchanged)

    assert unchanged.db.litellm_credentialstable.find_many.await_count == 0


@pytest.mark.asyncio
async def test_quota_reload_reads_the_secret_of_a_stored_credential_only_after_its_row_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QA_MEDIA_PROJECT", "media-project-one")
    router: Final = _router_with(("db-kept", _OLD_ROUTE, True))
    proxy_config: Final = _quota_reload_proxy(monkeypatch, router)
    stored: Final = _stored_credential(
        "media-cred", {"vertex_project": "os.environ/QA_MEDIA_PROJECT"}, credential_info={}
    )

    async def reload_after_a_model_move(route: str, credential: LiteLLM_CredentialsTable) -> None:
        prisma_client: Final = _prisma_client(db_models=[_db_row("db-kept", route)])
        prisma_client.db.litellm_credentialstable.find_many = AsyncMock(return_value=[credential])
        await _quota_reload(proxy_config, prisma_client)

    await reload_after_a_model_move(_NEW_ROUTE, stored)
    monkeypatch.setenv("QA_MEDIA_PROJECT", "media-project-two")
    await reload_after_a_model_move(_OLD_ROUTE, stored)
    unchanged_row_value: Final = CredentialAccessor.get_credential_values("media-cred")
    edited: Final = stored.model_copy(update={"updated_at": stored.updated_at + timedelta(seconds=1)})
    await reload_after_a_model_move(_NEW_ROUTE, edited)

    assert unchanged_row_value == {"vertex_project": "media-project-one"}
    assert CredentialAccessor.get_credential_values("media-cred") == {"vertex_project": "media-project-two"}


@pytest.mark.asyncio
async def test_quota_reload_cannot_confirm_routes_while_the_model_rows_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_config: Final = ProxyConfig()
    prisma_client: Final = _prisma_client(db_models=[_db_row("db-clip", _NEW_ROUTE)])
    prisma_client.db.query_raw = AsyncMock(side_effect=httpx.ConnectError("db unreachable"))
    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    outcome: Final = await proxy_config.reconcile_db_models(
        prisma_client=prisma_client, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
    )

    assert outcome == ModelRoutesReload(routes_current=False)
    assert router.registry().deployment("db-clip") is None


@pytest.mark.asyncio
async def test_quota_reload_cannot_confirm_routes_while_the_credentials_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_config: Final = ProxyConfig()
    prisma_client: Final = _prisma_client(db_models=[_db_row("db-clip", _NEW_ROUTE)])
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(side_effect=httpx.ConnectError("db unreachable"))
    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    outcome: Final = await proxy_config.reconcile_db_models(
        prisma_client=prisma_client, proxy_logging_obj=MagicMock(), requested_at=time.monotonic()
    )

    assert outcome == ModelRoutesReload(routes_current=False)
    assert router.get_deployment(model_id="db-clip") is None


@pytest.mark.asyncio
async def test_quota_checks_queued_behind_a_model_reload_share_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy_config: Final = ProxyConfig()
    release_first_read: Final = asyncio.Event()
    read_models: Final = _count_model_reads(monkeypatch, proxy_config, release_first_read)

    in_flight: Final = asyncio.ensure_future(_reconcile(proxy_config))
    await asyncio.sleep(0)
    queued: Final = tuple(asyncio.ensure_future(_reconcile(proxy_config)) for _ in range(4))
    await asyncio.sleep(0)
    release_first_read.set()
    outcomes: Final = await asyncio.gather(in_flight, *queued)

    assert read_models.await_count == 2
    assert all(outcome.routes_current for outcome in outcomes)


@pytest.mark.asyncio
async def test_quota_check_after_a_finished_model_reload_reads_the_models_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_config: Final = ProxyConfig()
    read_models: Final = _count_model_reads(monkeypatch, proxy_config, first_read_held_until=None)

    _ = await _reconcile(proxy_config)
    _ = await _reconcile(proxy_config)

    assert read_models.await_count == 2
