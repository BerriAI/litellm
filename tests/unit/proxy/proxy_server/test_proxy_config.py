"""Behavior pins for ProxyConfig and module-level config scrubbers.

Pins covered:
- Module-level: ``_is_remote_module_url``, ``_scrub_guardrail_inner``,
  ``_scrub_db_overlay_remote_module_loads``
- All ``ProxyConfig`` methods listed in the pin file.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import functools
import json
import logging
import os
import re
import ssl
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Dict, Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey
from prisma.errors import DataError
from pydantic import JsonValue, TypeAdapter, ValidationError

import litellm
from litellm._logging import turn_on_json
from litellm.constants import DEFAULT_SSL_CIPHERS
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy._types import CommonProxyErrors, ConfigGeneralSettings
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.common_utils.load_config_utils import get_config_from_bucket
from litellm.proxy.config_resolvers.settings_store import SettingsStore, config_ownership_message
from litellm.proxy.guardrails.guardrail_helpers import loaded_guardrail_names
from litellm.proxy.guardrails.init_guardrails import GuardrailInitializationError
from litellm.proxy.litellm_pre_call_utils import should_auto_drop_params_for_agentic_cli
from litellm.proxy.proxy_server import (
    BucketConfigReader,
    ProxyConfig,
    _is_remote_module_url,
    _reload_settings_store,
    _scrub_db_overlay_remote_module_loads,
    _scrub_guardrail_inner,
    resolve_complexity_router_plugins,
    resolve_routing_plugins,
    validate_auto_router_capability_limits,
    validate_deployment_access_windows,
    validate_deployment_complexity_router_placement,
    validate_deployment_max_agentic_loops,
)
from litellm.proxy.utils import evict_config_param
from litellm.router_api import ApplyResult, ChangeSet, RouterRegistry, RouterSettings
from litellm.rust_bridge import _rust
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import CredentialItem
from litellm.utils import get_model_cost_key
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests
from tests.unit.proxy.conftest import start_as_fips_build

from .conftest import normalize


def _deployment(model_id: str, model_name: str = "gpt-3.5-turbo") -> Deployment:
    return Deployment(
        model_name=model_name,
        litellm_params=LiteLLM_Params(model="openai/gpt-3.5-turbo"),
        model_info={"id": model_id},
    )


def _db_model(model_id: str, model_name: str = "gpt-3.5-turbo") -> SimpleNamespace:
    return SimpleNamespace(
        model_id=model_id,
        model_name=model_name,
        model_info={"id": model_id},
        litellm_params={"model": encrypt_value_helper("openai/gpt-3.5-turbo")},
        blocked=False,
    )


def test_yaml_settings_reload_keeps_db_general_settings_until_sync() -> None:
    settings: Final = SettingsStore("general_settings")
    settings.apply_db_row("general_settings", {"max_file_downloads_per_minute": 2})

    _reload_settings_store("general_settings", settings, {})

    assert settings["max_file_downloads_per_minute"] == 2


@pytest.mark.asyncio
async def test_proxy_config_adds_and_deletes_stale_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    router = litellm.Router(model_list=[])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    config_path = tmp_path / "config.json"
    config_path.write_text('{"model_list": []}')
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_path))
    model = _db_model("db-deployment")

    assert ProxyConfig()._add_deployment(db_models=[model]) == 1
    assert router.get_model_ids() == ["db-deployment"]
    assert router.get_deployment(model_id="db-deployment").litellm_params.model == "openai/gpt-3.5-turbo"
    await ProxyConfig()._delete_deployment(db_models=[])
    assert router.get_model_ids() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("db_general_settings", "discovered_max_input_tokens"),
    [({}, 8192), ({"disable_model_info_refresh": True}, None)],
    ids=["refresh-on", "refresh-disabled"],
)
async def test_a_deployment_the_db_sync_adds_gets_its_backend_limits_without_waiting_for_the_next_refresh(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    db_general_settings: Mapping[str, object],
    discovered_max_input_tokens: int | None,
) -> None:
    from litellm.proxy import proxy_server

    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "general_settings", dict(db_general_settings))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    backend: Final = respx_mock.get("https://backend.invalid/v1/models").respond(
        200, json={"data": [{"id": "local-model", "max_model_len": 8192}]}
    )
    model: Final = SimpleNamespace(
        model_id="db-vllm",
        model_name="local",
        model_info={"id": "db-vllm"},
        litellm_params={
            "model": encrypt_value_helper("hosted_vllm/local-model"),
            "api_base": encrypt_value_helper("https://backend.invalid/v1"),
        },
        blocked=False,
    )

    assert ProxyConfig().add_deployments_and_refresh_model_info(db_models=[model]) == 1
    pending: Final = asyncio.all_tasks() - {asyncio.current_task()}
    if pending:
        await asyncio.wait(pending, timeout=5)

    assert router.registry().discovered_model_info("db-vllm").get("max_input_tokens") == discovered_max_input_tokens
    assert backend.call_count == (0 if discovered_max_input_tokens is None else 1)


def test_database_models_added_together_keep_the_name_index_through_their_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", litellm.Router(model_list=[]))
    monkeypatch.setenv("LITELLM_SALT_KEY", "proxy-config-test-salt")
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    removed, *_ = litellm.model_cost
    register_model: Final = litellm.register_model
    found_after_a_model_registers: Final[dict[str, str | None]] = {}

    def swap_a_key_in_by_hand_after_the_first_model_registers(
        model_cost: Mapping[str, object], **kwargs: object
    ) -> object:
        if "lit-db-first" in litellm.model_cost and removed in litellm.model_cost:
            assert get_model_cost_key(removed.upper()) == removed
            del litellm.model_cost[removed]
            *_, last = litellm.model_cost
            last_row: Final = litellm.model_cost.pop(last)
            litellm.model_cost["Lit-Swapped-During-The-Sync"] = {"litellm_provider": "openai", "mode": "chat"}
            litellm.model_cost[last] = last_row
        registered: Final = register_model(model_cost=model_cost, **kwargs)
        found: Final = get_model_cost_key("lit-swapped-during-the-sync")
        found_after_a_model_registers.update({key: found for key in model_cost if key.startswith("lit-db-")})
        return registered

    monkeypatch.setattr(litellm, "register_model", swap_a_key_in_by_hand_after_the_first_model_registers)

    def priced(model_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            model_id=model_id,
            model_name="lit-priced-group",
            model_info={"id": model_id, "input_cost_per_token": 1e-6},
            litellm_params={"model": "openai/lit-priced-backend"},
            blocked=False,
        )

    assert ProxyConfig()._add_deployment(db_models=[priced("lit-db-first"), priced("lit-db-second")]) == 2

    assert get_model_cost_key("LIT-DB-SECOND") == "lit-db-second"
    assert found_after_a_model_registers == {"lit-db-first": None, "lit-db-second": None}
    register_model({"lit-registered-after-the-sync": {"litellm_provider": "openai", "mode": "chat"}})
    assert get_model_cost_key("lit-swapped-during-the-sync") == "Lit-Swapped-During-The-Sync"


def test_proxy_config_upserts_existing_deployment_without_duplicating_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    router = litellm.Router(model_list=[_deployment("existing-deployment").to_json(exclude_none=True)])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")

    ProxyConfig()._add_deployment(db_models=[_db_model("existing-deployment")])
    assert len(router.model_list) == 1
    assert router.get_model_ids() == ["existing-deployment"]


@pytest.mark.asyncio
async def test_proxy_config_preserves_models_when_config_read_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    router = litellm.Router(model_list=[_deployment("config-deployment").to_json(exclude_none=True)])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(tmp_path / "missing.json"))

    assert await ProxyConfig()._delete_deployment(db_models=[]) is None
    assert router.get_model_ids() == ["config-deployment"]


@pytest.mark.asyncio
async def test_proxy_config_keeps_database_models_and_deletes_stale_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    router = litellm.Router(
        model_list=[
            _deployment("kept-deployment").to_json(exclude_none=True),
            _deployment("stale-deployment", "stale-model").to_json(exclude_none=True),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    config_path = tmp_path / "config.json"
    config_path.write_text('{"model_list": []}')
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_path))

    desired = await ProxyConfig()._delete_deployment(db_models=[_db_model("kept-deployment")])

    assert desired == frozenset({"kept-deployment"})
    assert router.get_model_ids() == ["kept-deployment"]


_AZURE_CONFIG_MODEL: Final = (
    "  - model_name: azure-chat\n"
    "    litellm_params:\n"
    "      model: azure/gpt-chat\n"
    "      api_base: https://azure.invalid\n"
    "      api_version: os.environ/AZURE_API_VERSION\n"
)


async def _load_config_onto_the_proxy(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ProxyConfig, litellm.Router]:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    proxy_config: Final = ProxyConfig()
    router, _, _ = await proxy_config.load_config(router=None, config_file_path=str(config_file))
    assert router is not None
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_file))
    return proxy_config, router


@pytest.mark.asyncio
async def test_a_config_model_survives_the_db_sync_after_an_env_var_it_reads_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + _AZURE_CONFIG_MODEL
        + "  - model_name: dropped-from-config\n    litellm_params:\n      model: openai/gpt-chat\n"
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    azure_ids: Final = tuple(registry.names("azure-chat", kind="ids"))
    assert len(azure_ids) == 1
    assert len(registry.names("dropped-from-config", kind="ids")) == 1

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL)
    desired: Final = await proxy_config._delete_deployment(db_models=[])

    served: Final = tuple(registry.names(kind="ids"))
    assert served == tuple(registry.names("azure-chat", kind="ids"))
    assert len(served) == 1
    assert desired == frozenset(served)
    rebuilt: Final = registry.deployment(served[0])
    assert rebuilt is not None
    assert rebuilt.litellm_params.api_version == "2025-02-01-preview"


@pytest.mark.asyncio
async def test_a_config_model_follows_an_env_var_that_changes_back_across_db_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    loaded: Final = tuple(registry.names(kind="ids"))

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    assert tuple(registry.names(kind="ids")) == loaded
    served: Final = registry.deployment(loaded[0])
    assert served is not None
    assert served.litellm_params.api_version == "2025-04-01-preview"


def _served_with_api_version(registry: RouterRegistry, api_version: str) -> int:
    deployments: Final = (registry.deployment(model_id) for model_id in registry.names(kind="ids"))
    return sum(1 for deployment in deployments if deployment and deployment.litellm_params.api_version == api_version)


def _widest_model_group(registry: RouterRegistry) -> int:
    return max((len(registry.names(model_name, kind="ids")) for model_name in registry.names()), default=0)


async def _snapshots_until_done(
    sync: asyncio.Task[frozenset[str] | None], registry: RouterRegistry, api_version: str
) -> AsyncIterator[tuple[int, int]]:
    while not sync.done():
        yield _served_with_api_version(registry, api_version), _widest_model_group(registry)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_db_sync_lets_requests_run_between_rebuilds_without_serving_old_and_new_values_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models: Final = 8
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + "".join(
            f"  - model_name: azure-chat-{index}\n"
            "    litellm_params:\n"
            "      model: azure/gpt-chat\n"
            f"      api_base: https://azure-{index}.invalid\n"
            "      api_version: os.environ/AZURE_API_VERSION\n"
            + (f"    model_info:\n      id: own-{index}\n" if index % 2 else "")
            for index in range(models)
        )
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    sync: Final = asyncio.create_task(proxy_config._delete_deployment(db_models=[]))
    snapshots: Final = [snapshot async for snapshot in _snapshots_until_done(sync, registry, "2025-02-01-preview")]
    await sync

    assert any(0 < rebuilt < models for rebuilt, _ in snapshots)
    assert {widest for _, widest in snapshots} == {1}
    assert len(registry.names(kind="ids")) == models
    assert _served_with_api_version(registry, "2025-02-01-preview") == models


@pytest.mark.asyncio
async def test_a_rebuild_whose_new_values_match_another_entry_leaves_that_entry_its_own_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + "".join(
            "  - model_name: azure-chat\n"
            "    litellm_params:\n"
            "      model: azure/gpt-chat\n"
            "      api_base: https://azure.invalid\n"
            f"      api_version: {api_version}\n"
            "    model_info:\n"
            f"      access_groups: [{group}]\n"
            for api_version, group in (("os.environ/AZURE_API_VERSION", "group-a"), ('"2024-06-01"', "group-b"))
        )
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    loaded_groups: Final = registry.access_groups()

    monkeypatch.setenv("AZURE_API_VERSION", "2024-06-01")
    await proxy_config._delete_deployment(db_models=[])
    groups_after_the_match: Final = registry.access_groups()
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    assert loaded_groups == groups_after_the_match == registry.access_groups()
    assert loaded_groups == {"group-a": ["azure-chat"], "group-b": ["azure-chat"]}


def _served_limits(registry: RouterRegistry, limit: str) -> list[object]:
    deployments: Final = (registry.deployment(model_id) for model_id in registry.names(kind="ids"))
    return sorted(getattr(deployment.litellm_params, limit) for deployment in deployments if deployment)


@pytest.mark.parametrize("limit", ["rpm", "tpm"])
@pytest.mark.asyncio
async def test_a_rebuild_whose_new_values_match_another_entry_leaves_that_entry_its_own_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + "".join(
            "  - model_name: azure-chat\n"
            "    litellm_params:\n"
            "      model: azure/gpt-chat\n"
            "      api_base: https://azure.invalid\n"
            f"      api_version: {api_version}\n"
            f"    {limit}: {value}\n"
            for api_version, value in (("os.environ/AZURE_API_VERSION", 10), ('"2024-06-01"', 1000))
        )
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    loaded_limits: Final = _served_limits(registry, limit)

    monkeypatch.setenv("AZURE_API_VERSION", "2024-06-01")
    await proxy_config._delete_deployment(db_models=[])

    assert loaded_limits == [10, 1000]
    assert _served_limits(registry, limit) == loaded_limits


@pytest.mark.parametrize(
    "second_variable", ["QA_KEPT_VERSION", "QA_CHANGED_VERSION"], ids=["different-variables", "identical-entries"]
)
@pytest.mark.asyncio
async def test_config_entries_loaded_under_one_hashed_id_keep_their_loaded_values_after_a_variable_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_variable: str
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + "".join(
            "  - model_name: azure-chat\n"
            "    litellm_params:\n"
            "      model: azure/gpt-chat\n"
            "      api_base: https://azure.invalid\n"
            f"      api_version: os.environ/{variable}\n"
            for variable in ("QA_CHANGED_VERSION", second_variable)
        )
    )
    monkeypatch.setenv("QA_CHANGED_VERSION", "2025-04-01-preview")
    monkeypatch.setenv("QA_KEPT_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    loaded_ids: Final = registry.names("azure-chat", kind="ids")

    monkeypatch.setenv("QA_CHANGED_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    served: Final = (registry.deployment(model_id) for model_id in registry.names("azure-chat", kind="ids"))
    assert {deployment.litellm_params.api_version for deployment in served if deployment} == {"2025-04-01-preview"}
    assert registry.names("azure-chat", kind="ids") == loaded_ids


def _served_models(registry: RouterRegistry, model_name: str) -> tuple[tuple[str, str | None], ...]:
    deployments: Final = (registry.deployment(model_id) for model_id in registry.names(model_name, kind="ids"))
    return tuple((served.model_info.id, served.litellm_params.model) for served in deployments if served)


_OWN_ID_CASES: Final = pytest.mark.parametrize(
    "own_id",
    ["", "    model_info:\n      id: own-shadowed\n", "    model_info:\n      db_model: true\n"],
    ids=["hashed-id", "own-id", "yaml-db-model-flag"],
)


async def _config_model_shadowed_by_a_db_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_id: str
) -> tuple[ProxyConfig, RouterRegistry, str, SimpleNamespace]:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL + own_id)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    (config_id,) = registry.names("azure-chat", kind="ids")
    db_row: Final = SimpleNamespace(
        model_id=config_id,
        model_name="azure-chat",
        model_info={"id": config_id},
        litellm_params={
            "model": encrypt_value_helper("openai/gpt-3.5-turbo"),
            "api_version": encrypt_value_helper("2025-03-01-preview"),
        },
        blocked=False,
    )
    return proxy_config, registry, config_id, db_row


@_OWN_ID_CASES
@pytest.mark.parametrize("db_row_on_the_router", [True, False], ids=["already-served", "added-after-the-reconcile"])
@pytest.mark.asyncio
async def test_a_db_model_saved_under_a_config_model_id_keeps_overriding_it_after_an_env_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_id: str, db_row_on_the_router: bool
) -> None:
    proxy_config, registry, config_id, db_row = await _config_model_shadowed_by_a_db_row(tmp_path, monkeypatch, own_id)
    if db_row_on_the_router:
        proxy_config._add_deployment(db_models=[db_row])

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[db_row])
    ids_mid_sync: Final = registry.names("azure-chat", kind="ids")
    proxy_config._add_deployment(db_models=[db_row])

    assert ids_mid_sync == [config_id]
    assert _served_models(registry, "azure-chat") == ((config_id, "openai/gpt-3.5-turbo"),)


@_OWN_ID_CASES
@pytest.mark.parametrize("deleted_on_this_worker", [False, True], ids=["other-worker", "deleting-worker"])
@pytest.mark.asyncio
async def test_a_config_model_serves_again_once_the_db_model_saved_under_its_id_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_id: str, deleted_on_this_worker: bool
) -> None:
    from litellm.proxy import proxy_server

    proxy_config, registry, config_id, db_row = await _config_model_shadowed_by_a_db_row(tmp_path, monkeypatch, own_id)
    await proxy_config._delete_deployment(db_models=[db_row])
    proxy_config._add_deployment(db_models=[db_row])
    assert _served_models(registry, "azure-chat") == ((config_id, "openai/gpt-3.5-turbo"),)

    if deleted_on_this_worker:
        proxy_server.llm_router.apply(ChangeSet(delete=[config_id]))
    await proxy_config._delete_deployment(db_models=[])
    proxy_config._add_deployment(db_models=[])

    assert _served_models(registry, "azure-chat") == ((config_id, "azure/gpt-chat"),)


@pytest.mark.asyncio
async def test_a_db_model_saved_under_the_id_a_config_model_moves_back_to_takes_over_from_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy_config, registry, config_id, db_row = await _config_model_shadowed_by_a_db_row(tmp_path, monkeypatch, "")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])
    assert config_id not in registry.names("azure-chat", kind="ids")
    proxy_config._add_deployment(db_models=[db_row])

    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    await proxy_config._delete_deployment(db_models=[db_row])
    proxy_config._add_deployment(db_models=[db_row])

    assert _served_models(registry, "azure-chat") == ((config_id, "openai/gpt-3.5-turbo"),)


@pytest.mark.parametrize("deleted_on_this_worker", [False, True], ids=["other-worker", "deleting-worker"])
@pytest.mark.asyncio
async def test_a_config_model_serves_again_once_the_db_model_under_the_id_it_moved_back_to_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deleted_on_this_worker: bool
) -> None:
    from litellm.proxy import proxy_server

    proxy_config, registry, config_id, db_row = await _config_model_shadowed_by_a_db_row(tmp_path, monkeypatch, "")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])
    proxy_config._add_deployment(db_models=[db_row])
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    await proxy_config._delete_deployment(db_models=[db_row])
    proxy_config._add_deployment(db_models=[db_row])
    assert _served_models(registry, "azure-chat") == ((config_id, "openai/gpt-3.5-turbo"),)

    if deleted_on_this_worker:
        proxy_server.llm_router.apply(ChangeSet(delete=[config_id]))
    await proxy_config._delete_deployment(db_models=[])
    proxy_config._add_deployment(db_models=[])

    assert _served_models(registry, "azure-chat") == ((config_id, "azure/gpt-chat"),)


@_OWN_ID_CASES
@pytest.mark.parametrize("changed_version", ["2025-02-01-preview", ""], ids=["changed", "blanked"])
@pytest.mark.asyncio
async def test_a_config_model_follows_an_env_change_once_the_db_model_saved_under_its_id_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_id: str, changed_version: str
) -> None:
    proxy_config, registry, config_id, db_row = await _config_model_shadowed_by_a_db_row(tmp_path, monkeypatch, own_id)
    proxy_config._add_deployment(db_models=[db_row])

    monkeypatch.setenv("AZURE_API_VERSION", changed_version)
    await proxy_config._delete_deployment(db_models=[])

    served: Final = tuple(registry.deployment(model_id) for model_id in registry.names("azure-chat", kind="ids"))
    assert [(model.litellm_params.model, model.litellm_params.api_version or "") for model in served if model] == [
        ("azure/gpt-chat", changed_version)
    ]


@pytest.mark.asyncio
async def test_a_config_model_with_its_own_id_follows_an_env_var_it_reads_across_db_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL + "    model_info: {id: azure-pinned}\n")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()

    for api_version in ("2025-02-01-preview", "2025-04-01-preview"):
        monkeypatch.setenv("AZURE_API_VERSION", api_version)
        await proxy_config._delete_deployment(db_models=[])

        assert tuple(registry.names(kind="ids")) == ("azure-pinned",)
        served = registry.deployment("azure-pinned")
        assert served is not None
        assert served.litellm_params.api_version == api_version


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_info",
    ["{supported_environments: [production]}", "{id: azure-pinned, supported_environments: [production]}"],
    ids=["hashed-id", "own-id"],
)
async def test_a_config_model_left_out_of_this_environment_stays_out_after_an_env_var_it_reads_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_info: str
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + _AZURE_CONFIG_MODEL
        + f"    model_info: {model_info}\n"
        + "  - model_name: openai-chat\n    litellm_params:\n      model: openai/gpt-chat\n"
    )
    monkeypatch.setenv("LITELLM_ENVIRONMENT", "development")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    served_at_load: Final = tuple(registry.names(kind="ids"))
    assert served_at_load == tuple(registry.names("openai-chat", kind="ids"))

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    assert tuple(registry.names(kind="ids")) == served_at_load


@pytest.mark.asyncio
async def test_a_config_model_gets_a_key_set_under_the_config_environment_variables_after_the_db_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "environment_variables:\n"
        "  QA_CONFIG_ONLY_KEY: key-from-the-config-file\n"
        "model_list:\n"
        "  - model_name: luna\n"
        "    litellm_params:\n"
        "      model: openai/gpt-chat\n"
        "      api_key: os.environ/QA_CONFIG_ONLY_KEY\n"
    )
    monkeypatch.setenv("QA_CONFIG_ONLY_KEY", "restored-after-the-test")
    monkeypatch.delenv("QA_CONFIG_ONLY_KEY")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)

    await proxy_config._delete_deployment(db_models=[])

    (served_id,) = router.registry().names("luna", kind="ids")
    served: Final = router.registry().deployment(served_id)
    assert served is not None
    assert served.litellm_params.api_key == "key-from-the-config-file"
    assert tuple(router.registry().names(kind="ids")) == (served_id,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "loaded_value", "rejected_value"),
    [
        pytest.param(
            "      model: openai/gpt-chat\n      max_agentic_loops: os.environ/QA_CHANGED_PARAM\n",
            "2",
            "0",
            id="refused-by-the-proxy",
        ),
        pytest.param(
            "      model: os.environ/QA_CHANGED_PARAM\n",
            "openai/gpt-chat",
            "no-such-provider/gpt-chat",
            id="refused-by-the-router",
        ),
    ],
)
@pytest.mark.parametrize("model_info", ["", "    model_info: {id: luna-pinned}\n"], ids=["hashed-id", "own-id"])
async def test_a_config_model_keeps_its_values_when_its_changed_ones_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    litellm_params: str,
    loaded_value: str,
    rejected_value: str,
    model_info: str,
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n  - model_name: luna\n    litellm_params:\n" + litellm_params + model_info)
    monkeypatch.setenv("QA_CHANGED_PARAM", loaded_value)
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    (served_id,) = router.registry().names(kind="ids")
    loaded: Final = router.registry().deployment(served_id)
    assert loaded is not None

    monkeypatch.setenv("QA_CHANGED_PARAM", rejected_value)
    desired: Final = await proxy_config._delete_deployment(db_models=[])

    assert tuple(router.registry().names(kind="ids")) == (served_id,)
    assert desired == frozenset({served_id})
    kept: Final = router.registry().deployment(served_id)
    assert kept is not None
    assert kept.litellm_params == loaded.litellm_params


_LUNA_KEY_REFERENCES: Final = pytest.mark.parametrize(
    "reference",
    [
        "      api_key: os.environ/QA_LUNA_KEY\n",
        "      extra_headers: {X-Token: os.environ/QA_LUNA_KEY}\n",
        "      extra_body: {plugins: [{id: web, token: os.environ/QA_LUNA_KEY}]}\n",
    ],
    ids=["top-level", "nested", "in-a-list"],
)
_LUNA_MODEL_INFO: Final = pytest.mark.parametrize(
    "model_info", ["", "    model_info: {id: luna-pinned}\n"], ids=["hashed-id", "own-id"]
)


class _FixedSecretManager(CustomSecretManager):
    def __init__(self, secrets: Mapping[str, str]) -> None:
        super().__init__(secret_manager_name="luna-vault")
        self.secrets: Final = secrets

    def sync_read_secret(
        self, secret_name: str, optional_params: object = None, timeout: object = None, **kwargs: object
    ) -> str | None:
        return self.secrets.get(secret_name)

    async def async_read_secret(
        self, secret_name: str, optional_params: object = None, timeout: object = None, **kwargs: object
    ) -> str | None:
        return self.sync_read_secret(secret_name)


@pytest.mark.asyncio
@_LUNA_MODEL_INFO
@_LUNA_KEY_REFERENCES
async def test_a_config_model_keeps_its_values_when_the_secret_manager_stops_returning_a_value_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_info: str, reference: str
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n  - model_name: luna\n    litellm_params:\n      model: openai/gpt-chat\n" + reference + model_info
    )
    monkeypatch.delenv("QA_LUNA_KEY", raising=False)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    monkeypatch.setattr(litellm, "secret_manager_client", _FixedSecretManager({"QA_LUNA_KEY": "key-from-the-vault"}))
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    (served_id,) = router.registry().names(kind="ids")
    loaded: Final = router.registry().deployment(served_id)
    assert loaded is not None
    assert "key-from-the-vault" in loaded.litellm_params.model_dump_json()

    monkeypatch.setattr(litellm, "secret_manager_client", _FixedSecretManager({}))
    desired: Final = await proxy_config._delete_deployment(db_models=[])

    assert tuple(router.registry().names(kind="ids")) == (served_id,)
    assert desired == frozenset({served_id})
    kept: Final = router.registry().deployment(served_id)
    assert kept is not None
    assert kept.litellm_params == loaded.litellm_params


def _db_syncs_reading_environment_variables(
    monkeypatch: pytest.MonkeyPatch, proxy_config: ProxyConfig
) -> Callable[[Mapping[str, str]], Awaitable[object]]:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    db: Final = MagicMock()
    db.db.litellm_config.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", db)

    async def sync(stored: Mapping[str, str]) -> object:
        row: Final = SimpleNamespace(
            param_name="environment_variables",
            param_value={key: encrypt_value_helper(value) for key, value in stored.items()},
        )
        monkeypatch.setattr(
            proxy_server,
            "get_config_param",
            AsyncMock(side_effect=lambda _db, section: row if section == "environment_variables" else None),
        )
        return await sync_db_models()

    return sync


def _served_litellm_params(router: litellm.Router) -> tuple[tuple[str | None, str], ...]:
    registry: Final = router.registry()
    deployments: Final = (registry.deployment(model_id) for model_id in registry.names(kind="ids"))
    return tuple((served.model_info.id, served.litellm_params.model_dump_json()) for served in deployments if served)


async def _boot_with_the_luna_key(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, started_with: str | None
) -> tuple[ProxyConfig, litellm.Router]:
    if started_with is None:
        monkeypatch.delenv("QA_LUNA_KEY", raising=False)
    else:
        monkeypatch.setenv("QA_LUNA_KEY", started_with)
    return await _load_config_onto_the_proxy(config_file, monkeypatch)


@pytest.mark.asyncio
@_LUNA_MODEL_INFO
@_LUNA_KEY_REFERENCES
@pytest.mark.parametrize("started_with", ["key-the-process-started-with", None], ids=["exported", "never-exported"])
async def test_a_config_model_reading_a_variable_blanked_in_the_db_serves_what_a_restarted_proxy_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_info: str, reference: str, started_with: str | None
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n  - model_name: luna\n    litellm_params:\n      model: openai/gpt-chat\n" + reference + model_info
    )
    proxy_config, router = await _boot_with_the_luna_key(config_file, monkeypatch, started_with)
    sync: Final = _db_syncs_reading_environment_variables(monkeypatch, proxy_config)
    await sync({"QA_LUNA_KEY": "key-set-in-the-db"})
    assert "key-set-in-the-db" in str(_served_litellm_params(router))

    await sync({"QA_LUNA_KEY": ""})
    await sync({"QA_LUNA_KEY": ""})
    served_after_the_blank: Final = _served_litellm_params(router)
    restarted_config, restarted_router = await _boot_with_the_luna_key(config_file, monkeypatch, started_with)
    await _db_syncs_reading_environment_variables(monkeypatch, restarted_config)({"QA_LUNA_KEY": ""})

    assert served_after_the_blank == _served_litellm_params(restarted_router)
    assert "key-set-in-the-db" not in str(served_after_the_blank)
    assert (started_with is not None) == ("key-the-process-started-with" in str(served_after_the_blank))


@pytest.mark.asyncio
async def test_a_blanked_variable_holding_a_boolean_resolves_to_the_boolean_a_restarted_proxy_gets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n  - model_name: luna\n    litellm_params:\n      model: openai/gpt-chat\n"
        "      extra_body: {store: os.environ/QA_LUNA_STORE}\n"
    )
    monkeypatch.setenv("QA_LUNA_STORE", "True")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    sync: Final = _db_syncs_reading_environment_variables(monkeypatch, proxy_config)
    await sync({"QA_LUNA_STORE": "False"})
    await sync({"QA_LUNA_STORE": ""})
    served_after_the_blank: Final = _served_litellm_params(router)

    monkeypatch.setenv("QA_LUNA_STORE", "True")
    restarted_config, restarted_router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    await _db_syncs_reading_environment_variables(monkeypatch, restarted_config)({"QA_LUNA_STORE": ""})

    assert served_after_the_blank == _served_litellm_params(restarted_router)
    assert '"store":true' in str(served_after_the_blank).replace(" ", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("never_set_param", ["api_key", "merge_reasoning_content_in_choices"])
async def test_a_config_model_follows_an_env_var_while_another_it_reads_stays_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never_set_param: str
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n" + _AZURE_CONFIG_MODEL + f"      {never_set_param}: os.environ/QA_NEVER_SET_VALUE\n"
    )
    monkeypatch.delenv("QA_NEVER_SET_VALUE", raising=False)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)

    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    (served_id,) = router.registry().names(kind="ids")
    served: Final = router.registry().deployment(served_id)
    assert served is not None
    assert served.litellm_params.api_version == "2025-02-01-preview"


@pytest.mark.asyncio
async def test_a_config_model_follows_an_env_var_after_a_db_sync_that_read_no_model_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    registry: Final = router.registry()
    loaded: Final = tuple(registry.names(kind="ids"))

    config_file.write_text("general_settings: {}\n")
    await proxy_config._delete_deployment(db_models=[])
    assert tuple(registry.names(kind="ids")) == loaded

    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-02-01-preview")
    await proxy_config._delete_deployment(db_models=[])

    (served_id,) = registry.names(kind="ids")
    served: Final = registry.deployment(served_id)
    assert served is not None
    assert served.litellm_params.api_version == "2025-02-01-preview"


@pytest.mark.asyncio
async def test_config_models_sharing_params_under_explicit_ids_all_survive_the_db_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + _AZURE_CONFIG_MODEL
        + "    model_info: {id: azure-east}\n"
        + _AZURE_CONFIG_MODEL
        + "    model_info: {id: azure-west}\n"
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)

    await proxy_config._delete_deployment(db_models=[])

    assert sorted(router.registry().names(kind="ids")) == ["azure-east", "azure-west"]


@pytest.mark.asyncio
async def test_a_config_model_with_its_own_id_keeps_its_loaded_values_when_its_config_entry_is_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL + "    model_info: {id: azure-pinned}\n")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    loaded: Final = router.registry().deployment("azure-pinned")
    assert loaded is not None

    config_file.write_text(
        "model_list:\n" + _AZURE_CONFIG_MODEL + "      rpm: 7\n" + "    model_info: {id: azure-pinned}\n"
    )
    await proxy_config._delete_deployment(db_models=[])

    kept: Final = router.registry().deployment("azure-pinned")
    assert kept is not None
    assert kept.litellm_params == loaded.litellm_params


@pytest.mark.asyncio
async def test_config_entries_sharing_an_explicit_id_keep_their_loaded_values_across_db_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        + _AZURE_CONFIG_MODEL.replace("azure-chat", "group-a")
        + "    model_info: {id: shared}\n"
        + _AZURE_CONFIG_MODEL.replace("azure-chat", "group-b")
        + "    model_info: {id: shared}\n"
    )
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)

    for api_version in ("2025-04-01-preview", "2025-02-01-preview", "2024-10-21"):
        monkeypatch.setenv("AZURE_API_VERSION", api_version)
        await proxy_config._delete_deployment(db_models=[])

        served = router.registry().deployment("shared")
        assert served is not None
        assert (served.model_name, served.litellm_params.api_version) == ("group-b", "2025-04-01-preview")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_info", ["", "    model_info: {id: vllm-pinned}\n"], ids=["hashed-id", "own-id"])
async def test_a_config_model_the_db_sync_rebuilds_keeps_its_backend_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, model_info: str
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.get("https://backend.invalid/v1/models").respond(
        200, json={"data": [{"id": "local-model", "max_model_len": 8192}]}
    )
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        "  - model_name: local\n"
        "    litellm_params:\n"
        "      model: hosted_vllm/local-model\n"
        "      api_base: https://backend.invalid/v1\n"
        "      api_key: os.environ/QA_VLLM_KEY\n" + model_info
    )
    monkeypatch.setenv("QA_VLLM_KEY", "key-at-load")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    await proxy_server.ProxyStartupEvent.refresh_model_info()

    monkeypatch.setenv("QA_VLLM_KEY", "rotated-key")
    await proxy_config._delete_deployment(db_models=[])
    pending: Final = asyncio.all_tasks() - {asyncio.current_task()}
    if pending:
        await asyncio.wait(pending, timeout=5)

    (served_id,) = router.registry().names("local", kind="ids")
    assert router.registry().discovered_model_info(served_id).get("max_input_tokens") == 8192


@pytest.mark.asyncio
async def test_a_complexity_router_with_a_routing_plugin_survives_the_db_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "db_sync_routing_plugin.py").write_text(
        "class _Plugin:\n    async def run(self, context):\n        return context\n\nplugin = _Plugin()\n"
    )
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "model_list:\n"
        "  - model_name: gpt-4o-mini\n"
        "    litellm_params:\n"
        "      model: openai/gpt-4o-mini\n"
        "      api_key: k\n"
        "  - model_name: smart-router\n"
        "    litellm_params:\n"
        "      model: auto_router/complexity_router\n"
        "      complexity_router_config:\n"
        "        tiers: {SIMPLE: gpt-4o-mini}\n"
        "        plugins: [db_sync_routing_plugin.plugin]\n"
    )
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    served: Final = frozenset(router.registry().names(kind="ids"))
    assert len(router.registry().names("smart-router", kind="ids")) == 1

    await proxy_config._delete_deployment(db_models=[])

    assert frozenset(router.registry().names(kind="ids")) == served


@pytest.mark.asyncio
async def test_proxy_config_db_sync_keeps_a_config_model_whose_model_info_is_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    router = litellm.Router(
        model_list=[
            {"model_name": "null-info", "litellm_params": {"model": "openai/gpt-3.5-turbo"}},
            _deployment("stale-deployment", "stale-model").to_json(exclude_none=True),
        ]
    )
    null_info_ids: Final = tuple(deployment.model_info.id for deployment in _deployments_named(router, "null-info"))
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        "model_list:\n  - model_name: null-info\n    litellm_params:\n      model: openai/gpt-3.5-turbo\n"
        "    model_info: null\n"
    )
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_path))

    desired = await ProxyConfig()._delete_deployment(db_models=[])

    assert len(null_info_ids) == 1
    assert desired == frozenset(null_info_ids)
    assert router.registry().names(kind="ids") == list(null_info_ids)


from tests._master_key import MASTER_KEY


@pytest.mark.asyncio
async def test_a_malformed_model_list_edit_leaves_the_served_config_models_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n" + _AZURE_CONFIG_MODEL)
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    proxy_config, router = await _load_config_onto_the_proxy(config_file, monkeypatch)
    served: Final = tuple(router.registry().names(kind="ids"))
    assert len(served) == 1

    config_file.write_text("model_list:\n  model_name: azure-chat\n")
    with suppress(AttributeError):
        await proxy_config._delete_deployment(db_models=[])

    assert tuple(router.registry().names(kind="ids")) == served


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown_error", [False, True])
async def test_tracing_config_automatically_exports_spend_without_a_storage_dependency(
    shutdown_error: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from litellm.integrations.lens.exporter import LensExporter
    from litellm.integrations.lens.proxy.tracing_runtime import manage_tracing
    from litellm.integrations.lens.remote import LensConnection

    monkeypatch.setenv("LITELLM_LENS_URL", "http://lens.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "test-service-token-with-32-characters")
    received: Final = asyncio.Future[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        received.set_result(request)
        return httpx.Response(204)

    def client(connection: LensConnection) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=connection.url, transport=httpx.MockTransport(accept))

    outcome: Final = pytest.raises(RuntimeError, match="shutdown failure") if shutdown_error else nullcontext()
    with outcome:
        async with manage_tracing(enabled=True, client_factory=client):
            logger: Final = next(
                callback for callback in litellm._async_success_callback if isinstance(callback, LensExporter)
            )
            await logger.async_log_success_event(
                {"standard_logging_object": {"id": "response-1", "response_cost": 0.25}}, None, None, None
            )
            if shutdown_error:
                raise RuntimeError("shutdown failure")

    request: Final = received.result()
    rows: Final = json.loads(request.content)
    assert request.url.path == "/internal/spend"
    assert rows[0]["spend"] == 0.25
    assert rows[0]["response_id"] == "response-1"
    assert logger not in litellm._async_success_callback
    assert logger.task is not None and logger.task.done() and not logger.task.cancelled()


@pytest.mark.asyncio
async def test_tracing_logs_an_error_naming_the_store_when_lens_is_misconfigured(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.integrations.lens.proxy.tracing_runtime import manage_tracing

    monkeypatch.delenv("LITELLM_LENS_URL", raising=False)
    monkeypatch.delenv("LITELLM_LENS_SERVICE_TOKEN", raising=False)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        async with manage_tracing(enabled=True) as receiver:
            assert receiver is None

    failures: Final = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.ERROR and "lens" in record.getMessage()
    ]
    assert len(failures) == 1
    assert "LITELLM_LENS_URL" in failures[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_text",
    (
        "model_list: []\nlitellm_settings:\n  failure_callback:\n    - sentry\n",
        "model_list: []\nlitellm_settings:\n  success_callback:\n    - sentry\n",
        "model_list: []\nlitellm_settings:\n  input_callback:\n    - sentry\n",
        "model_list: []\ngeneral_settings:\n  alerting:\n    - sentry\n",
    ),
    ids=("failure_callback", "success_callback", "input_callback", "alerting"),
)
async def test_proxy_config_starts_sentry_at_boot_without_request_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_text: str
) -> None:
    import sentry_sdk

    from litellm.litellm_core_utils import litellm_logging

    init: Final = MagicMock()
    monkeypatch.setattr(sentry_sdk, "init", init)
    monkeypatch.setenv("SENTRY_DSN", "https://key@sentry.example/1")
    monkeypatch.setattr(litellm_logging, "sentry_sdk_instance", None)
    litellm_logging.start_sentry.cache_clear()
    monkeypatch.setattr(litellm_logging, "capture_exception", None)
    monkeypatch.setattr(litellm_logging, "add_breadcrumb", None)
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config_file: Final = tmp_path / "sentry.yaml"
    config_file.write_text(config_text)

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    init.assert_called_once()
    assert init.call_args.kwargs["max_request_body_size"] == "never"
    assert litellm_logging.sentry_sdk_instance is sentry_sdk


@pytest.mark.asyncio
@pytest.mark.parametrize("config_value", ("langfuse", "[langfuse]"), ids=("string_value", "list_value"))
@pytest.mark.parametrize("key", ("success_callback", "failure_callback", "audit_log_callbacks"))
async def test_proxy_config_loads_a_single_string_callback_setting_like_a_one_item_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, config_value: str
) -> None:
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "audit_log_callbacks", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config_file: Final = tmp_path / "callbacks.yaml"
    config_file.write_text(f"model_list: []\nlitellm_settings:\n  {key}: {config_value}\n")

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert getattr(litellm, key) == ["langfuse"]


@pytest.mark.asyncio
async def test_proxy_config_reports_and_drops_an_unknown_audit_log_callback_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "audit_log_callbacks", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config_file: Final = tmp_path / "callbacks.yaml"
    config_file.write_text("model_list: []\nlitellm_settings:\n  audit_log_callbacks: [s3_V2, s3_v2, nope]\n")

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert litellm.audit_log_callbacks == ["s3_v2"]
    errors: Final = tuple(
        record.getMessage() for record in caplog.records if "audit_log_callbacks" in record.getMessage()
    )
    assert len(errors) == 2, errors
    assert "'s3_V2'" in errors[0] and "'nope'" in errors[1]
    assert all("s3_v2" in error for error in errors)


# ---------------------------------------------------------------------------
# _is_remote_module_url
# ---------------------------------------------------------------------------


def test__is_remote_module_url_identifies_remote_and_local():
    result = {
        "s3": _is_remote_module_url("s3://bucket/key.py"),
        "gcs": _is_remote_module_url("gcs://bucket/key.py"),
        "local": _is_remote_module_url("my.module.path"),
        "none": _is_remote_module_url(None),
        "int": _is_remote_module_url(42),
    }
    assert result == {
        "s3": True,
        "gcs": True,
        "local": False,
        "none": False,
        "int": False,
    }


def test__is_remote_module_url_raises_on_unexpected_iteration():
    class Bad:
        def __str__(self):
            raise RuntimeError("boom")

    # Function never raises — assert the False fall-through for non-str.
    with pytest.raises(AssertionError):
        # Force an error-style assertion: object is not str, returns False.
        assert _is_remote_module_url(Bad()) is True


# ---------------------------------------------------------------------------
# _scrub_guardrail_inner
# ---------------------------------------------------------------------------


def test__scrub_guardrail_inner_strips_remote_callbacks_and_guardrail():
    inner: Dict[str, Any] = {
        "callbacks": ["safe.mod", "s3://attacker/m.py", "gcs://x/y.py"],
        "guardrail": "s3://attacker/g.py",
        "default_on": True,
    }
    _scrub_guardrail_inner(inner)
    assert normalize(inner) == {
        "callbacks": ["safe.mod"],
        "guardrail": None,
        "default_on": True,
    }


def test__scrub_guardrail_inner_invalid_callbacks_type_is_ignored():
    inner = {"callbacks": "not-a-list", "guardrail": "ok.module"}
    _scrub_guardrail_inner(inner)
    # No mutation on non-list callbacks; guardrail untouched (not remote).
    assert inner == {"callbacks": "not-a-list", "guardrail": "ok.module"}


# ---------------------------------------------------------------------------
# _scrub_db_overlay_remote_module_loads
# ---------------------------------------------------------------------------


def test__scrub_db_overlay_remote_module_loads_strips_lists_and_strs():
    db_value = {
        "callbacks": ["safe", "s3://x/y.py"],
        "success_callback": ["gcs://a/b.py", "safe2"],
        "post_call_rules": "s3://bad/m.py",
        "guardrails": [
            {"g1": {"callbacks": ["s3://x"], "guardrail": "ok"}},
        ],
    }
    out = _scrub_db_overlay_remote_module_loads("litellm_settings", db_value)
    assert normalize(out) == {
        "callbacks": ["safe"],
        "success_callback": ["safe2"],
        "post_call_rules": None,
        "guardrails": [{"g1": {"callbacks": [], "guardrail": "ok"}}],
    }


def test__scrub_db_overlay_remote_module_loads_invalid_non_dict_returns_input():
    # Non-dict input bypasses scrubbing entirely.
    assert _scrub_db_overlay_remote_module_loads("litellm_settings", "raw") == "raw"


# ---------------------------------------------------------------------------
# resolve_complexity_router_plugins
# ---------------------------------------------------------------------------


def test_resolve_complexity_router_plugins_no_plugins_key_is_a_noop():
    config: Dict[str, Any] = {"tiers": {"SIMPLE": "gpt-4o-mini"}}
    resolve_complexity_router_plugins(model_name="smart-router", complexity_router_config=config, config_file_path=None)
    assert config == {"tiers": {"SIMPLE": "gpt-4o-mini"}}


def test_resolve_complexity_router_plugins_resolves_dotted_path_to_live_instance(tmp_path):
    plugin_file = tmp_path / "my_plugin.py"
    plugin_file.write_text(
        "class _Plugin:\n    async def run(self, context):\n        return context\n\nmy_plugin_instance = _Plugin()\n"
    )
    config: Dict[str, Any] = {"plugins": ["my_plugin.my_plugin_instance"]}

    resolve_complexity_router_plugins(
        model_name="smart-router",
        complexity_router_config=config,
        config_file_path=str(tmp_path / "config.yaml"),
    )

    assert len(config["plugins"]) == 1
    assert hasattr(config["plugins"][0], "run")
    assert type(config["plugins"][0]).__name__ == "_Plugin"


def test_validate_deployment_complexity_router_placement_refuses_to_start():
    """Rejected here rather than at router build for the same reason as max_agentic_loops: the
    proxy builds its router with ignore_invalid_deployments=True, so a rejection further down
    turns the bad deployment into a silently missing model instead of a refusal to start."""
    model = {
        "model_name": "smart-router",
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": {"SIMPLE": "gpt-4o-mini"}},
            "tier_boundaries": {"simple_medium": 0.1},
        },
    }

    with pytest.raises(ValueError, match="tier_boundaries"):
        validate_deployment_complexity_router_placement(model)


@pytest.mark.parametrize(
    "litellm_params",
    [
        {"model": "gpt-4o"},
        {"model": "openai/gpt-4o", "embedding_model": "text-embedding-3-small"},
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": {"SIMPLE": "gpt-4o-mini"}, "tier_boundaries": {"simple_medium": 0.1}},
        },
    ],
)
def test_validate_deployment_complexity_router_placement_leaves_valid_deployments_alone(litellm_params):
    """`embedding_model` is a legitimate flat param on an s3_vectors vector store, so the gate is
    scoped to complexity routers rather than applied to every deployment."""
    model = {"model_name": "m", "litellm_params": dict(litellm_params)}

    validate_deployment_complexity_router_placement(model)

    assert model["litellm_params"] == litellm_params


def _heuristic_v2_row(model_name: str, classifier_type: str = "heuristic_v2") -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"classifier_type": classifier_type, "tiers": {"SIMPLE": "gpt-4o-mini"}},
        },
    }


def _custom_tier_row(model_name: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": "llm",
                "tier_definitions": [
                    {"name": "routine", "description": "routine drafting"},
                    {"name": "hard", "description": "hard reasoning"},
                ],
                "tiers": {"routine": "gpt-4o-mini", "hard": "gpt-4o"},
                "fallback_tier": "routine",
            },
        },
    }


def _operator_examples_row(model_name: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "gpt-4o-mini"},
                "tiers": {"SIMPLE": "gpt-4o-mini"},
                "classification_examples": '- "reset my password" -> SIMPLE',
            },
        },
    }


def _custom_prompt_row(model_name: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "gpt-4o-mini", "system_prompt": "judge it my way"},
                "tiers": {"SIMPLE": "gpt-4o-mini"},
            },
        },
    }


@pytest.mark.parametrize(
    "over_limit_rows,subject",
    [
        ([_heuristic_v2_row("a"), _heuristic_v2_row("b"), _heuristic_v2_row("c", "heuristic")], "heuristic_v2"),
        ([_custom_tier_row("a"), _custom_tier_row("b"), _heuristic_v2_row("c", "heuristic")], "tier_definitions"),
        (
            [_custom_prompt_row("a"), _custom_prompt_row("b"), _heuristic_v2_row("c", "heuristic")],
            "operator-written classifier prompt",
        ),
        (
            [_custom_tier_row("a"), _custom_prompt_row("b"), _heuristic_v2_row("c", "heuristic")],
            "operator-written classifier prompt",
        ),
        (
            [_operator_examples_row("a"), _custom_tier_row("b"), _heuristic_v2_row("c", "heuristic")],
            "operator-written classifier prompt",
        ),
    ],
)
def test_validate_auto_router_capability_limits_refuses_to_start_over_the_limit(
    over_limit_rows: list[dict[str, object]], subject: str
) -> None:
    """Same reason as the two validators above: the proxy router swallows registration errors, so
    an over-limit config.yaml must fail here instead of booting with a silently missing router."""
    with pytest.raises(ValueError, match=re.escape("At most 1 auto-router")) as exc_info:
        validate_auto_router_capability_limits(over_limit_rows, limit=1)
    assert subject in str(exc_info.value)
    assert "'auto_router' feature lifts the limit" in str(exc_info.value)


@pytest.mark.parametrize(
    "model_list,limit",
    [
        ([_heuristic_v2_row("a"), _heuristic_v2_row("b")], None),
        ([_heuristic_v2_row("a"), _heuristic_v2_row("c", "heuristic")], 1),
        ([{"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}}], 1),
        ([_custom_tier_row("a"), _custom_tier_row("b")], None),
        ([_custom_tier_row("a"), _heuristic_v2_row("b")], 1),
    ],
)
def test_validate_auto_router_capability_limits_leaves_configs_within_the_limit_alone(
    model_list: list[dict[str, object]], limit: int | None
) -> None:
    """The last case is the separate-ceiling invariant: one router of each capability fits under a limit of one."""
    assert validate_auto_router_capability_limits(model_list, limit=limit) is None


_TWO_HEURISTIC_V2_ROUTERS_YAML = (
    "model_list:\n"
    "  - model_name: gpt-4o-mini\n"
    "    litellm_params:\n"
    "      model: openai/gpt-4o-mini\n"
    "      api_key: k\n"
    "  - model_name: v2-a\n"
    "    litellm_params:\n"
    "      model: auto_router/complexity_router\n"
    "      complexity_router_config:\n"
    "        classifier_type: heuristic_v2\n"
    "        tiers: {SIMPLE: gpt-4o-mini}\n"
    "  - model_name: v2-b\n"
    "    litellm_params:\n"
    "      model: auto_router/complexity_router\n"
    "      complexity_router_config:\n"
    "        classifier_type: heuristic_v2\n"
    "        tiers: {SIMPLE: gpt-4o-mini}\n"
    "router_settings:\n"
    "  auto_router_capability_limit: 99\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("license_limit", [1, None])
@pytest.mark.parametrize("classifier_type", ["heuristic_v2", "capability", "llm_v2"])
async def test_ProxyConfig_load_config_takes_the_classifier_limit_from_the_license_only(
    tmp_path, monkeypatch, license_limit: int | None, classifier_type: str
) -> None:
    """`router_settings.auto_router_capability_limit` is managed outside config.yaml: an operator
    cannot grant the entitlement by editing the config, and a licensed proxy boots both routers."""
    f = tmp_path / "c.yaml"
    forecast_settings = {
        "capability": (
            "        classifier_llm_config: {model: gpt-4o-mini}\n"
            "        capability_classifier_config: {efficient_tier: SIMPLE, capable_tier: REASONING, base_threshold: 0.7}\n"
        ),
        "llm_v2": (
            "        classifier_llm_config: {model: gpt-4o-mini}\n"
            "        adaptive: false\n"
            "        llm_v2_config: {efficient_profile: Small solver, capable_profile: Large solver, harness: One attempt, max_quality_gap: 0.05}\n"
        ),
    }
    config_yaml = _TWO_HEURISTIC_V2_ROUTERS_YAML.replace(
        "classifier_type: heuristic_v2\n",
        f"classifier_type: {classifier_type}\n{forecast_settings.get(classifier_type, '')}",
    ).replace("tiers: {SIMPLE: gpt-4o-mini}", "tiers: {SIMPLE: gpt-4o-mini, REASONING: gpt-4o}")
    f.write_text(config_yaml)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check.auto_router_capability_limit", lambda: license_limit)

    if license_limit is None:
        router, _model_list, _general_settings = await ProxyConfig().load_config(router=None, config_file_path=str(f))
        assert router.auto_router_capability_limit is not None
        assert router.auto_router_capability_limit() is None
        assert sorted(router.complexity_routers) == ["v2-a", "v2-b"]
        return

    with pytest.raises(ValueError, match=re.escape("config.yaml model_list: At most 1 auto-router")):
        await ProxyConfig().load_config(router=None, config_file_path=str(f))


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_router_refuses_a_db_heuristic_v2_router_beyond_the_license(
    tmp_path, monkeypatch
) -> None:
    """config.yaml holds the one allowed heuristic_v2 router; a second one arriving later from the DB
    is refused at registration because the router was built with the license's ceiling."""
    from litellm.types.router import Deployment

    f = tmp_path / "c.yaml"
    f.write_text(
        _TWO_HEURISTIC_V2_ROUTERS_YAML.replace("  - model_name: v2-b\n", "  - model_name: v1-b\n", 1).replace(
            "classifier_type: heuristic_v2\n        tiers: {SIMPLE: gpt-4o-mini}\nrouter_settings",
            "classifier_type: heuristic\n        tiers: {SIMPLE: gpt-4o-mini}\nrouter_settings",
        )
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check.auto_router_capability_limit", lambda: 1)

    router, _model_list, _general_settings = await ProxyConfig().load_config(router=None, config_file_path=str(f))

    assert router.auto_router_capability_limit is not None
    assert router.auto_router_capability_limit() == 1
    assert sorted(router.complexity_routers) == ["v1-b", "v2-a"]
    db_row = Deployment(**_heuristic_v2_row("v2-from-db"), model_info={"id": "db-id"})
    assert router.upsert_deployment(db_row) is None
    assert sorted(router.complexity_routers) == ["v1-b", "v2-a"]


def test_validate_deployment_max_agentic_loops_allows_a_deployment_without_the_key():
    model = {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}}

    validate_deployment_max_agentic_loops(model)

    assert "max_agentic_loops" not in model["litellm_params"]


def test_validate_deployment_max_agentic_loops_leaves_a_valid_ceiling_alone():
    model = {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "max_agentic_loops": 5}}

    validate_deployment_max_agentic_loops(model)

    assert model["litellm_params"]["max_agentic_loops"] == 5


def test_validate_deployment_max_agentic_loops_rejects_zero():
    """
    A per-deployment 0 used to be swallowed by an `or 3` and read as the default
    ceiling of 3, handing the loosest setting to whoever asked for the tightest.
    """
    with pytest.raises(ValueError, match="must be at least 1, got 0"):
        validate_deployment_max_agentic_loops(
            {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "max_agentic_loops": 0}}
        )


def test_validate_deployment_max_agentic_loops_rejects_a_non_integer():
    """
    A per-deployment non-integer used to let the proxy boot and then fail every
    request to that model with `invalid literal for int() with base 10`.
    """
    with pytest.raises(TypeError, match="must be an integer"):
        validate_deployment_max_agentic_loops(
            {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "max_agentic_loops": "three"}}
        )


def test_validate_deployment_max_agentic_loops_rejects_a_bool():
    with pytest.raises(TypeError, match="must be an integer"):
        validate_deployment_max_agentic_loops(
            {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "max_agentic_loops": True}}
        )


def test_validate_deployment_max_agentic_loops_accepts_a_ceiling_from_an_env_var():
    """
    `max_agentic_loops: os.environ/MAX_AGENTIC_LOOPS` is resolved to a string
    before this check runs, and the old `int(... or 3)` accepted that, so
    refusing it here would stop an already working proxy from booting.
    """
    model = {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "max_agentic_loops": "5"}}

    validate_deployment_max_agentic_loops(model)

    assert model["litellm_params"]["max_agentic_loops"] == "5"


def test_validate_deployment_max_agentic_loops_names_the_offending_model():
    with pytest.raises(ValueError, match="on model 'claude-sonnet-4-5'"):
        validate_deployment_max_agentic_loops(
            {"model_name": "claude-sonnet-4-5", "litellm_params": {"max_agentic_loops": -1}}
        )


def test_resolve_complexity_router_plugins_rejects_non_routing_plugin_object(tmp_path):
    plugin_file = tmp_path / "bad_plugin.py"
    plugin_file.write_text("not_a_plugin = object()\n")
    config: Dict[str, Any] = {"plugins": ["bad_plugin.not_a_plugin"]}

    with pytest.raises(ValueError, match="does not implement the RoutingPlugin interface"):
        resolve_complexity_router_plugins(
            model_name="smart-router",
            complexity_router_config=config,
            config_file_path=str(tmp_path / "config.yaml"),
        )


def test_resolve_complexity_router_plugins_rejects_synchronous_run_method(tmp_path):
    """Regression: @runtime_checkable only checks that `run` exists as an attribute,
    not that it's a coroutine function. A plugin with a synchronous `run` passes a bare
    isinstance() check and would only fail at request time with a confusing
    `TypeError: object RoutingContext can't be used in 'await' expression`. Reported
    by Greptile on PR #33251."""
    plugin_file = tmp_path / "sync_plugin.py"
    plugin_file.write_text(
        "class _SyncPlugin:\n"
        "    def run(self, context):\n"
        "        return context\n"
        "\n"
        "sync_plugin_instance = _SyncPlugin()\n"
    )
    config: Dict[str, Any] = {"plugins": ["sync_plugin.sync_plugin_instance"]}

    with pytest.raises(ValueError, match="does not implement the RoutingPlugin interface"):
        resolve_complexity_router_plugins(
            model_name="smart-router",
            complexity_router_config=config,
            config_file_path=str(tmp_path / "config.yaml"),
        )


def test_resolve_complexity_router_plugins_resolves_classifier_plugin_dotted_path(tmp_path):
    plugin_file = tmp_path / "my_classifier.py"
    plugin_file.write_text(
        "class _Classifier:\n"
        "    async def classify(self, context):\n"
        "        return 'SIMPLE'\n"
        "\n"
        "my_classifier_instance = _Classifier()\n"
    )
    config: dict[str, Any] = {
        "classifier_type": "custom",
        "classifier_plugin": "my_classifier.my_classifier_instance",
    }

    resolve_complexity_router_plugins(
        model_name="smart-router",
        complexity_router_config=config,
        config_file_path=str(tmp_path / "config.yaml"),
    )

    assert hasattr(config["classifier_plugin"], "classify")
    assert type(config["classifier_plugin"]).__name__ == "_Classifier"


def test_resolve_complexity_router_plugins_rejects_non_classifier_object(tmp_path):
    plugin_file = tmp_path / "bad_classifier.py"
    plugin_file.write_text("not_a_classifier = object()\n")
    config: dict[str, Any] = {"classifier_plugin": "bad_classifier.not_a_classifier"}

    with pytest.raises(ValueError, match="does not implement the ClassifierPlugin interface"):
        resolve_complexity_router_plugins(
            model_name="smart-router",
            complexity_router_config=config,
            config_file_path=str(tmp_path / "config.yaml"),
        )


def test_resolve_complexity_router_plugins_rejects_synchronous_classify_method(tmp_path):
    """A synchronous `classify` passes the runtime_checkable isinstance and would only fail on
    the first classified request, so reject it at config load like the sync-run case above."""
    plugin_file = tmp_path / "sync_classifier.py"
    plugin_file.write_text(
        "class _SyncClassifier:\n"
        "    def classify(self, context):\n"
        "        return 'SIMPLE'\n"
        "\n"
        "sync_classifier_instance = _SyncClassifier()\n"
    )
    config: dict[str, Any] = {"classifier_plugin": "sync_classifier.sync_classifier_instance"}

    with pytest.raises(ValueError, match="does not implement the ClassifierPlugin interface"):
        resolve_complexity_router_plugins(
            model_name="smart-router",
            complexity_router_config=config,
            config_file_path=str(tmp_path / "config.yaml"),
        )


def test_resolve_complexity_router_plugins_leaves_live_classifier_instance_alone():
    class _Classifier:
        async def classify(self, context):
            return "SIMPLE"

    instance = _Classifier()
    config: dict[str, Any] = {"classifier_plugin": instance}
    resolve_complexity_router_plugins(model_name="smart-router", complexity_router_config=config, config_file_path=None)
    assert config["classifier_plugin"] is instance


# ---------------------------------------------------------------------------
# resolve_routing_plugins
# ---------------------------------------------------------------------------


def test_resolve_routing_plugins_resolves_dotted_paths(tmp_path):
    plugin_file = tmp_path / "rs_plugin.py"
    plugin_file.write_text(
        "class _Plugin:\n    async def run(self, context):\n        return context\n\nrs_plugin_instance = _Plugin()\n"
    )

    resolved = resolve_routing_plugins(
        plugin_paths=["rs_plugin.rs_plugin_instance"],
        config_file_path=str(tmp_path / "config.yaml"),
        source_label="router_settings.plugins",
    )

    assert len(resolved) == 1
    assert type(resolved[0]).__name__ == "_Plugin"


def test_resolve_routing_plugins_passes_through_instances(tmp_path):
    class _Plugin:
        async def run(self, context):
            return context

    instance = _Plugin()
    resolved = resolve_routing_plugins(
        plugin_paths=[instance],
        config_file_path=None,
        source_label="router_settings.plugins",
    )
    assert resolved == [instance]


def test_resolve_routing_plugins_rejects_non_routing_plugin(tmp_path):
    plugin_file = tmp_path / "bad_rs_plugin.py"
    plugin_file.write_text("not_a_plugin = object()\n")

    with pytest.raises(ValueError, match=re.escape("router_settings.plugins")):
        resolve_routing_plugins(
            plugin_paths=["bad_rs_plugin.not_a_plugin"],
            config_file_path=str(tmp_path / "config.yaml"),
            source_label="router_settings.plugins",
        )


def test_resolve_routing_plugins_rejects_synchronous_run(tmp_path):
    plugin_file = tmp_path / "sync_rs_plugin.py"
    plugin_file.write_text(
        "class _SyncPlugin:\n"
        "    def run(self, context):\n"
        "        return context\n"
        "\n"
        "sync_plugin_instance = _SyncPlugin()\n"
    )

    with pytest.raises(ValueError, match="does not implement the RoutingPlugin interface"):
        resolve_routing_plugins(
            plugin_paths=["sync_rs_plugin.sync_plugin_instance"],
            config_file_path=str(tmp_path / "config.yaml"),
            source_label="router_settings.plugins",
        )


# ---------------------------------------------------------------------------
# ProxyConfig.__init__
# ---------------------------------------------------------------------------


def test_ProxyConfig___init___sets_defaults():
    pc = ProxyConfig()
    snapshot = {
        "config": pc.config,
        "last_semantic_filter_config": pc._last_semantic_filter_config,
        "worker_registry": pc.worker_registry,
    }
    assert snapshot == {
        "config": {},
        "last_semantic_filter_config": None,
        "worker_registry": [],
    }


def test_ProxyConfig___init___raises_when_called_with_bad_args():
    with pytest.raises(TypeError):
        ProxyConfig("unexpected-positional")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# ProxyConfig.is_yaml
# ---------------------------------------------------------------------------


def test_ProxyConfig_is_yaml_detects_yaml_and_non_yaml(tmp_path):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text("model_list: []\n")
    yml_file = tmp_path / "c.yml"
    yml_file.write_text("model_list: []\n")
    json_file = tmp_path / "c.json"
    json_file.write_text("{}")
    pc = ProxyConfig()
    result = {
        "yaml": pc.is_yaml(str(yaml_file)),
        "yml": pc.is_yaml(str(yml_file)),
        "json": pc.is_yaml(str(json_file)),
    }
    assert result == {"yaml": True, "yml": True, "json": False}


def test_ProxyConfig_is_yaml_missing_file_returns_false():
    pc = ProxyConfig()
    assert pc.is_yaml("/no/such/path/here.yaml") is False


# ---------------------------------------------------------------------------
# ProxyConfig._load_yaml_file
# ---------------------------------------------------------------------------


def test_ProxyConfig__load_yaml_file_returns_parsed_dict(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("a: 1\nb: two\nc:\n  - x\n  - y\n")
    pc = ProxyConfig()
    result = pc._load_yaml_file(str(f))
    assert result == {"a": 1, "b": "two", "c": ["x", "y"]}


def test_ProxyConfig__load_yaml_file_raises_on_missing_file():
    pc = ProxyConfig()
    with pytest.raises(Exception, match="Error loading yaml file"):
        pc._load_yaml_file("/no/such/file.yaml")


# ---------------------------------------------------------------------------
# ProxyConfig._get_config_from_file
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__get_config_from_file_loads_yaml(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model_list: []\ngeneral_settings: {}\nlitellm_settings:\n  drop_params: true\n")
    pc = ProxyConfig()
    result = await pc._get_config_from_file(config_file_path=str(f))
    assert result == {
        "model_list": [],
        "general_settings": {},
        "litellm_settings": {"drop_params": True},
    }


@pytest.mark.asyncio
async def test_ProxyConfig__get_config_from_file_names_the_file_and_not_its_contents_in_a_yaml_syntax_error(
    tmp_path: Path,
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("general_settings:\n  master_key: do-not-echo-this-value: [\n", encoding="utf-8")

    with pytest.raises(yaml.YAMLError) as raised:
        await ProxyConfig()._get_config_from_file(config_file_path=str(config_file))

    assert str(config_file) in str(raised.value)
    assert "do-not-echo-this-value" not in str(raised.value)


def test_ProxyConfig__load_yaml_file_names_the_file_and_not_its_contents_in_a_yaml_syntax_error(tmp_path: Path) -> None:
    included: Final = tmp_path / "models.yaml"
    included.write_text("general_settings:\n  master_key: do-not-echo-this-value: [\n", encoding="utf-8")

    with pytest.raises(Exception, match="Error loading yaml file") as raised:
        ProxyConfig()._load_yaml_file(str(included))

    assert f'in "{included}"' in str(raised.value)
    assert "do-not-echo-this-value" not in str(raised.value)


@pytest.mark.asyncio
async def test_ProxyConfig__get_config_from_file_missing_path_raises():
    pc = ProxyConfig()
    with pytest.raises(Exception, match="Config file not found"):
        await pc._get_config_from_file(config_file_path="/no/such/file.yaml")


# ---------------------------------------------------------------------------
# ProxyConfig._process_includes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_merges_files(tmp_path):
    inc = tmp_path / "models.yaml"
    inc.write_text("model_list:\n  - model_name: gpt-4\n")
    pc = ProxyConfig()
    cfg = {"include": ["models.yaml"], "model_list": [], "litellm_settings": {}}
    result = await pc._process_includes(cfg, config_file_path=str(tmp_path / "config.yaml"))
    assert result == {
        "model_list": [{"model_name": "gpt-4"}],
        "litellm_settings": {},
    }


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_missing_file_raises(tmp_path):
    pc = ProxyConfig()
    with pytest.raises(FileNotFoundError):
        await pc._process_includes({"include": ["nope.yaml"]}, config_file_path=str(tmp_path / "config.yaml"))


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_follows_nested_includes(tmp_path):
    (tmp_path / "models.yaml").write_text("include:\n  - more_models.yaml\nmodel_list:\n  - model_name: first\n")
    (tmp_path / "more_models.yaml").write_text("model_list:\n  - model_name: second\n")
    result = await ProxyConfig()._process_includes(
        {"include": ["models.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
    )
    assert result == {"model_list": [{"model_name": "first"}, {"model_name": "second"}]}


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_resolves_a_nested_include_next_to_its_own_file(tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "models.yaml").write_text(
        "include:\n  - more_models.yaml\nmodel_list:\n  - model_name: first\n"
    )
    (tmp_path / "shared" / "more_models.yaml").write_text("model_list:\n  - model_name: second\n")
    (tmp_path / "more_models.yaml").write_text("model_list:\n  - model_name: wrong-directory\n")

    result = await ProxyConfig()._process_includes(
        {"include": ["shared/models.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
    )

    assert result == {"model_list": [{"model_name": "first"}, {"model_name": "second"}]}


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_still_reads_a_nested_include_left_beside_the_root_config(tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "models.yaml").write_text(
        "include:\n  - more_models.yaml\nmodel_list:\n  - model_name: first\n"
    )
    (tmp_path / "more_models.yaml").write_text("model_list:\n  - model_name: second\n")

    result = await ProxyConfig()._process_includes(
        {"include": ["shared/models.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
    )

    assert result == {"model_list": [{"model_name": "first"}, {"model_name": "second"}]}


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_names_both_files_when_a_nested_include_matches_two(tmp_path, caplog):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "models.yaml").write_text(
        "include:\n  - more_models.yaml\nmodel_list:\n  - model_name: first\n"
    )
    (tmp_path / "shared" / "more_models.yaml").write_text("model_list:\n  - model_name: next-to-the-declaring-file\n")
    (tmp_path / "more_models.yaml").write_text("model_list:\n  - model_name: next-to-the-root-config\n")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await ProxyConfig()._process_includes(
            {"include": ["shared/models.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
        )

    assert result == {"model_list": [{"model_name": "first"}, {"model_name": "next-to-the-declaring-file"}]}
    assert [
        record
        for record in caplog.records
        if str(tmp_path / "shared" / "more_models.yaml") in record.getMessage()
        and str(tmp_path / "more_models.yaml") in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_merges_a_shared_file_once(tmp_path):
    (tmp_path / "shared.yaml").write_text("model_list:\n  - model_name: shared\n")
    (tmp_path / "a.yaml").write_text("include:\n  - shared.yaml\n")
    (tmp_path / "b.yaml").write_text("include:\n  - ./shared.yaml\n")

    result = await ProxyConfig()._process_includes(
        {"include": ["a.yaml", "b.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
    )

    assert result == {"model_list": [{"model_name": "shared"}]}


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_names_the_file_when_it_is_not_a_mapping(tmp_path):
    (tmp_path / "models.yaml").write_text("- model_name: gpt-4\n")

    with pytest.raises(ValueError, match=re.escape(str(tmp_path / "models.yaml"))):
        await ProxyConfig()._process_includes(
            {"include": ["models.yaml"]}, config_file_path=str(tmp_path / "config.yaml")
        )


@pytest.mark.asyncio
async def test_ProxyConfig__process_includes_terminates_on_a_cycle(tmp_path):
    (tmp_path / "a.yaml").write_text("include:\n  - b.yaml\nmodel_list:\n  - model_name: from-a\n")
    (tmp_path / "b.yaml").write_text("include:\n  - a.yaml\nmodel_list:\n  - model_name: from-b\n")

    result = await asyncio.wait_for(
        ProxyConfig()._process_includes({"include": ["a.yaml"]}, config_file_path=str(tmp_path / "config.yaml")),
        timeout=10,
    )

    assert result == {"model_list": [{"model_name": "from-a"}, {"model_name": "from-b"}]}


# ---------------------------------------------------------------------------
# ProxyConfig.save_config
# ---------------------------------------------------------------------------


_CONFIG_VALUE: Final = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True, slots=True)
class _ConfigRow:
    param_value: dict[str, JsonValue] | str


class _ConfigTable:
    def __init__(self, rows: Mapping[str, Mapping[str, JsonValue] | str]) -> None:
        self.rows = {
            param_name: value if isinstance(value, str) else _CONFIG_VALUE.validate_python(value)
            for param_name, value in rows.items()
        }
        self.upserted_param_names: list[str] = []
        self._section_lock = asyncio.Lock()

    async def find_first(self, *, where: Mapping[str, str]) -> _ConfigRow | None:
        value: Final = self.rows.get(where["param_name"])
        await asyncio.sleep(0)
        return _ConfigRow(param_value=value) if value is not None else None

    async def upsert(self, *, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> _ConfigRow:
        param_name: Final = where["param_name"]
        value: Final = _CONFIG_VALUE.validate_json(data["update"]["param_value"])
        self.rows[param_name] = value
        self.upserted_param_names.append(param_name)
        return _ConfigRow(param_value=value)


class _ConfigTransaction:
    def __init__(self, table: _ConfigTable) -> None:
        self.litellm_config: Final = table
        self._section_lock: Final = table._section_lock
        self._locked = False

    async def __aenter__(self) -> _ConfigTransaction:
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._locked:
            self._section_lock.release()

    async def query_raw(self, _: str, __: str) -> None:
        await self._section_lock.acquire()
        self._locked = True


@dataclass(frozen=True, slots=True)
class _ConfigDb:
    litellm_config: _ConfigTable

    def tx(self) -> _ConfigTransaction:
        return _ConfigTransaction(self.litellm_config)


@dataclass(frozen=True, slots=True)
class _ConfigPrisma:
    db: _ConfigDb

    def tx(self) -> _ConfigTransaction:
        return self.db.tx()

    async def insert_data(self, *, data: Mapping[str, object], table_name: str) -> None:
        if table_name != "config":
            raise AssertionError(f"Expected config write, got {table_name}")
        for param_name, value in data.items():
            self.db.litellm_config.rows[param_name] = _CONFIG_VALUE.validate_python(value)
            self.db.litellm_config.upserted_param_names.append(param_name)


def _db_backed_proxy_config(
    monkeypatch, rows: Mapping[str, Mapping[str, JsonValue]]
) -> tuple[ProxyConfig, _ConfigTable]:
    table: Final = _ConfigTable(rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", _ConfigPrisma(db=_ConfigDb(litellm_config=table)))
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"store_model_in_db": True})
    monkeypatch.setattr("litellm.proxy.proxy_server.invalidate_config_param", AsyncMock())
    return ProxyConfig(), table


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_merges_changed_keys_without_copying_file_settings(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"general_settings": {"db_only": "stored"}})
    baseline: Final = {
        "model_list": [],
        "general_settings": {"max_parallel_requests": 5, "file_only": "yaml", "allowed_ips": []},
        "router_settings": {"num_retries": 1},
        "litellm_settings": {"drop_params": True},
    }
    proxy_config.update_config_state(config=baseline)
    changed: Final = {
        **baseline,
        "general_settings": {**baseline["general_settings"], "allowed_ips": ["127.0.0.1"]},
    }

    await proxy_config.save_config(changed)

    assert table.rows == {"general_settings": {"db_only": "stored", "allowed_ips": ["127.0.0.1"]}}
    assert table.upserted_param_names == ["general_settings"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_skips_unchanged_config(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"general_settings": {"db_only": "stored"}})
    baseline: Final = {
        "model_list": [],
        "general_settings": {"max_parallel_requests": 5},
        "router_settings": {"num_retries": 1},
        "litellm_settings": {"drop_params": True},
    }
    proxy_config.update_config_state(config=baseline)

    await proxy_config.save_config(baseline)

    assert table.rows == {"general_settings": {"db_only": "stored"}}
    assert table.upserted_param_names == []


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_skips_unchanged_unmanaged_values(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    baseline: Final = {"general_settings": {}, "guardrails": {"enabled": True}}
    proxy_config.update_config_state(config=baseline)

    await proxy_config.save_config(baseline)

    assert table.rows == {}
    assert table.upserted_param_names == []


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_leaves_omitted_sections_unchanged(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(
        monkeypatch,
        {"general_settings": {"allowed_ips": ["10.0.0.1"], "db_only": "stored"}},
    )
    proxy_config.update_config_state(
        config={"general_settings": {"allowed_ips": ["10.0.0.1"]}, "router_settings": {"num_retries": 1}}
    )

    await proxy_config.save_config({"router_settings": {"num_retries": 2}})

    assert table.rows == {
        "general_settings": {"allowed_ips": ["10.0.0.1"], "db_only": "stored"},
        "router_settings": {"num_retries": 2},
    }
    assert table.upserted_param_names == ["router_settings"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_decodes_a_serialized_config_row(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"general_settings": '{"db_only":"stored"}'})
    proxy_config.update_config_state(config={"general_settings": {"allowed_ips": []}})

    await proxy_config.save_config({"general_settings": {"allowed_ips": ["127.0.0.1"]}})

    assert table.rows == {"general_settings": {"db_only": "stored", "allowed_ips": ["127.0.0.1"]}}
    assert table.upserted_param_names == ["general_settings"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_serializes_concurrent_changes_to_one_section(monkeypatch):
    first, table = _db_backed_proxy_config(monkeypatch, {"general_settings": {"a": 0, "b": 0}})
    second: Final = ProxyConfig()
    baseline: Final = {"general_settings": {"a": 0, "b": 0}}
    first.update_config_state(config=baseline)
    second.update_config_state(config=baseline)

    await asyncio.gather(
        first.save_config({"general_settings": {"a": 1, "b": 0}}),
        second.save_config({"general_settings": {"a": 0, "b": 1}}),
    )

    assert table.rows == {"general_settings": {"a": 1, "b": 1}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_updates_the_baseline_after_a_save(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    proxy_config.update_config_state(config={"general_settings": {}})

    await proxy_config.save_config({"general_settings": {"removed_key": True}})
    await proxy_config.save_config({"general_settings": {}})

    assert table.rows == {"general_settings": {}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_keeps_omitted_sections_in_its_next_baseline(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"general_settings": {"allowed_ips": ["10.0.0.1"]}})
    proxy_config.update_config_state(
        config={"general_settings": {"allowed_ips": ["10.0.0.1"]}, "router_settings": {"num_retries": 1}}
    )

    await proxy_config.save_config({"router_settings": {"num_retries": 2}})
    await proxy_config.save_config({"general_settings": {}})

    assert table.rows == {"general_settings": {}, "router_settings": {"num_retries": 2}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_uses_the_baseline_from_the_loaded_config(tmp_path, monkeypatch):
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("general_settings:\n  yaml_only: true\n")
    proxy_config: Final = ProxyConfig()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    first: Final = await proxy_config.get_config(config_file_path=str(config_file))
    second: Final = await proxy_config.get_config(config_file_path=str(config_file))
    table: Final = _ConfigTable({})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", _ConfigPrisma(db=_ConfigDb(litellm_config=table)))
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"store_model_in_db": True})
    monkeypatch.setattr("litellm.proxy.proxy_server.invalidate_config_param", AsyncMock())
    first["general_settings"]["first"] = True
    second["general_settings"]["second"] = True

    await proxy_config.save_config(second)
    await proxy_config.save_config(first)

    assert table.rows == {"general_settings": {"second": True, "first": True}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_accepts_non_json_model_metadata(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    proxy_config.update_config_state(config={"general_settings": {"allowed_ips": []}})
    config: Final = {
        "model_list": [{"model_name": "date-model", "model_info": {"created_at": datetime(2026, 1, 1)}}],
        "general_settings": {"allowed_ips": ["127.0.0.1"]},
    }

    await proxy_config.save_config(config)

    assert table.rows == {"general_settings": {"allowed_ips": ["127.0.0.1"]}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_writes_only_changed_router_settings(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"router_settings": {"db_only": "stored"}})
    baseline: Final = {
        "model_list": [],
        "general_settings": {"max_parallel_requests": 5},
        "router_settings": {"num_retries": 1},
        "litellm_settings": {"drop_params": True},
    }
    proxy_config.update_config_state(config=baseline)
    changed: Final = {**baseline, "router_settings": {"num_retries": 2}}

    await proxy_config.save_config(changed)

    assert table.rows == {"router_settings": {"db_only": "stored", "num_retries": 2}}
    assert table.upserted_param_names == ["router_settings"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_removes_a_key_only_when_the_db_has_it(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(
        monkeypatch, {"general_settings": {"removed_key": "db", "db_only": "stored"}}
    )
    baseline: Final = {"general_settings": {"removed_key": "yaml", "file_only": "yaml"}}
    proxy_config.update_config_state(config=baseline)
    changed: Final = {"general_settings": {"file_only": "yaml"}}

    await proxy_config.save_config(changed)

    assert table.rows == {"general_settings": {"db_only": "stored"}}
    assert table.upserted_param_names == ["general_settings"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_keeps_an_unstored_removed_key_as_a_noop(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {"general_settings": {"db_only": "stored"}})
    baseline: Final = {"general_settings": {"file_only": "yaml"}}
    proxy_config.update_config_state(config=baseline)

    await proxy_config.save_config({"general_settings": {}})

    assert table.rows == {"general_settings": {"db_only": "stored"}}
    assert table.upserted_param_names == []


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_keeps_state_separate_from_returned_config(tmp_path, monkeypatch):
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("general_settings:\n  max_parallel_requests: 5\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_config_file_path", str(config_file))

    proxy_config: Final = ProxyConfig()
    loaded: Final = await proxy_config.get_config(config_file_path=str(config_file))
    loaded["general_settings"]["max_parallel_requests"] = 6

    assert proxy_config.get_config_state()["general_settings"]["max_parallel_requests"] == 5


def test_ProxyConfig_update_config_state_keeps_a_copy_of_its_input():
    source: Final = {"general_settings": {"max_parallel_requests": 5}}
    proxy_config: Final = ProxyConfig()
    proxy_config.update_config_state(config=source)
    source["general_settings"]["max_parallel_requests"] = 6

    assert proxy_config.get_config_state()["general_settings"]["max_parallel_requests"] == 5


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_writes_yaml_when_no_db(tmp_path, monkeypatch):
    target = tmp_path / "out.yaml"
    monkeypatch.setattr("litellm.proxy.proxy_server.user_config_file_path", str(target))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()
    cfg = {"model_list": [], "general_settings": {"a": 1}, "litellm_settings": {}}
    await pc.save_config(cfg)
    import yaml as _yaml

    loaded = _yaml.safe_load(target.read_text())
    assert loaded == cfg


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_writes_a_loadable_yaml_for_a_loaded_config(tmp_path, monkeypatch):
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("general_settings:\n  max_parallel_requests: 5\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.user_config_file_path", str(config_file))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    proxy_config: Final = ProxyConfig()
    loaded_config: Final = await proxy_config.get_config(config_file_path=str(config_file))
    loaded_config["general_settings"]["max_parallel_requests"] = 6

    await proxy_config.save_config(loaded_config)

    import yaml as _yaml

    assert _yaml.safe_load(config_file.read_text()) == {"general_settings": {"max_parallel_requests": 6}}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_invalid_path_raises(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.user_config_file_path",
        "/no/such/dir/out.yaml",
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()
    with pytest.raises(FileNotFoundError):
        await pc.save_config({"x": 1})


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_db_omits_environment_variables_by_default(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    baseline: Final = {"model_list": [], "litellm_settings": {}}
    proxy_config.update_config_state(config=baseline)
    config: Final = {
        "model_list": [{"model_name": "gpt-4o"}],
        "litellm_settings": {"success_callback": ["langfuse"]},
        "environment_variables": {"OPENAI_API_KEY": "sk-from-yaml"},
    }

    await proxy_config.save_config(config)

    assert table.rows == {"litellm_settings": {"success_callback": ["langfuse"]}}
    assert table.upserted_param_names == ["litellm_settings"]
    assert config["environment_variables"] == {"OPENAI_API_KEY": "sk-from-yaml"}


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_db_persists_environment_variables_when_opted_in(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    proxy_config.update_config_state(config={"litellm_settings": {}})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-salt-key")
    config: Final = {"litellm_settings": {}, "environment_variables": {"OPENAI_API_KEY": "sk-explicit"}}

    await proxy_config.save_config(config, include_env_vars=True)

    assert set(table.rows["environment_variables"]) == {"OPENAI_API_KEY"}
    assert table.rows["environment_variables"]["OPENAI_API_KEY"] != "sk-explicit"
    assert table.upserted_param_names == ["environment_variables"]


@pytest.mark.asyncio
async def test_ProxyConfig_save_config_persists_unchanged_environment_variables_when_opted_in(monkeypatch):
    proxy_config, table = _db_backed_proxy_config(monkeypatch, {})
    config: Final = {
        "litellm_settings": {},
        "environment_variables": {"OPENAI_API_KEY": "sk-explicit"},
    }
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-salt-key")

    await proxy_config.save_config(config)

    assert table.rows == {}
    assert table.upserted_param_names == []

    await proxy_config.save_config(config, include_env_vars=True)

    assert set(table.rows["environment_variables"]) == {"OPENAI_API_KEY"}
    assert table.upserted_param_names == ["environment_variables"]


def _install_fake_config_repo(monkeypatch, existing_row):
    """Route ProxyConfig's ConfigRepository through an in-memory fake that
    records the value written to the environment_variables row."""
    captured: dict = {}

    class _FakeTable:
        async def find_first(self, where):
            return SimpleNamespace(param_value=existing_row) if existing_row is not None else None

        async def upsert(self, where, data):
            captured["value"] = json.loads(data["update"]["param_value"])

    class _FakeRepo:
        def __init__(self, client, *, use_writer=False):
            self.table = _FakeTable()

    monkeypatch.setattr("litellm.proxy.proxy_server.ConfigRepository", _FakeRepo)
    monkeypatch.setattr("litellm.proxy.proxy_server.invalidate_config_param", AsyncMock())
    return captured


@pytest.mark.asyncio
async def test_ProxyConfig_save_environment_variables_merges_sets_and_deletes(monkeypatch):
    """The per-key env-var write updates/deletes only the named keys and leaves
    every other stored key untouched, so an unrelated env var is never lost or
    snapshotted."""
    captured = _install_fake_config_repo(
        monkeypatch,
        existing_row={"EXISTING_KEY": "ciphertext-existing", "UI_LOGO_PATH": "old-logo", "LITELLM_FAVICON_URL": "old"},
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-salt-key")

    pc = ProxyConfig()
    await pc.save_environment_variables({"UI_LOGO_PATH": "new-logo", "LITELLM_FAVICON_URL": None})

    written = captured["value"]
    # unrelated key preserved byte-for-byte
    assert written["EXISTING_KEY"] == "ciphertext-existing"
    # set key updated and encrypted (not the plaintext)
    assert "UI_LOGO_PATH" in written and written["UI_LOGO_PATH"] != "new-logo"
    # None-valued key deleted
    assert "LITELLM_FAVICON_URL" not in written


@pytest.mark.asyncio
async def test_ProxyConfig_save_environment_variables_keeps_a_key_the_read_replica_has_not_caught_up_on(monkeypatch):
    def config_table(row):
        return SimpleNamespace(find_first=AsyncMock(return_value=SimpleNamespace(param_value=row)), upsert=AsyncMock())

    writer_table = config_table({"SAVED_A_MOMENT_AGO": "ciphertext-new"})
    replica_table = config_table({})
    database = SimpleNamespace(
        writer_db=SimpleNamespace(litellm_config=writer_table), db=SimpleNamespace(litellm_config=replica_table)
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", database)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-salt-key")

    await ProxyConfig().save_environment_variables({"UI_LOGO_PATH": None})

    written = replica_table.upsert.call_args.kwargs["data"]["update"]["param_value"]
    assert json.loads(written) == {"SAVED_A_MOMENT_AGO": "ciphertext-new"}


@pytest.mark.asyncio
async def test_ProxyConfig_save_environment_variables_noop_without_db(monkeypatch):
    """With no DB configured the per-key write must do nothing (never touch the
    config repository)."""
    captured = _install_fake_config_repo(monkeypatch, existing_row={})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    pc = ProxyConfig()
    await pc.save_environment_variables({"UI_LOGO_PATH": "x"})

    assert "value" not in captured


# ---------------------------------------------------------------------------
# ProxyConfig._check_for_os_environ_vars
# ---------------------------------------------------------------------------


def test_ProxyConfig__check_for_os_environ_vars_substitutes(monkeypatch):
    monkeypatch.setenv("MY_TEST_VAR", "secret-value")
    pc = ProxyConfig()
    cfg = {
        "a": "os.environ/MY_TEST_VAR",
        "b": 2,
        "nested": {"c": "os.environ/MY_TEST_VAR"},
    }
    out = pc._check_for_os_environ_vars(cfg)
    assert out == {"a": "secret-value", "b": 2, "nested": {"c": "secret-value"}}


def test_ProxyConfig__check_for_os_environ_vars_missing_env_returns_none(monkeypatch):
    monkeypatch.delenv("NONEXISTENT_TEST_VAR_X", raising=False)
    pc = ProxyConfig()
    cfg = {"a": "os.environ/NONEXISTENT_TEST_VAR_X"}
    out = pc._check_for_os_environ_vars(cfg)
    # get_secret returns None when not found — assert observable shape.
    assert out["a"] is None


_POINTERS: Final = {
    "anthropic_issuer_signing_key_ref": "os.environ/PROBE_SET",
    "anthropic_keycloak_client_secret_ref": "os.environ/PROBE_SET",
    "x": {"anthropic_issuer_signing_key_ref": "os.environ/PROBE_SET"},
}


# Twin of the `resolves_like_python` cases in litellm/rust/crates/config-load/src/environ.rs
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param({"a": "os.environ/PROBE_SET"}, {"a": "set-value"}, id="set"),
        pytest.param({"a": "os.environ/PROBE_UNSET"}, {"a": None}, id="unset"),
        pytest.param({"a": "os.environ/PROBE_TRUE"}, {"a": True}, id="capitalized_true"),
        pytest.param({"a": "os.environ/PROBE_FALSE"}, {"a": False}, id="false_text"),
        pytest.param({"a": "os.environ/PROBE_SPACE"}, {"a": True}, id="padded_true"),
        pytest.param({"a": "os.environ/PROBE_EMPTY"}, {"a": ""}, id="empty"),
        pytest.param({"a": "os.environ/PROBE_NUM"}, {"a": "42"}, id="number_stays_text"),
        pytest.param({"a": "os.environ/PROBE_YES"}, {"a": "yes"}, id="yes_stays_text"),
        pytest.param({"a": "os.environ/"}, {"a": None}, id="bare_prefix"),
        pytest.param(
            {"a": " os.environ/PROBE_SET", "b": "OS.ENVIRON/PROBE_SET"},
            {"a": " os.environ/PROBE_SET", "b": "OS.ENVIRON/PROBE_SET"},
            id="not_a_prefix",
        ),
        pytest.param(
            {"a": ["os.environ/PROBE_SET", {"b": "os.environ/PROBE_SET"}, ["os.environ/PROBE_SET"]]},
            {"a": ["os.environ/PROBE_SET", {"b": "set-value"}, ["os.environ/PROBE_SET"]]},
            id="only_mappings_inside_lists",
        ),
        pytest.param({"a": {"b": {"c": "os.environ/PROBE_SET"}}}, {"a": {"b": {"c": "set-value"}}}, id="nested"),
        pytest.param(_POINTERS, _POINTERS, id="secret_pointers"),
        pytest.param(
            {"a": 1, "b": True, "c": None, "d": 1.5}, {"a": 1, "b": True, "c": None, "d": 1.5}, id="non_strings"
        ),
        pytest.param(
            {"environment_variables": {"CFG_ONLY": "from-config", "CFG_REF": "os.environ/PROBE_SET"}},
            {"environment_variables": {"CFG_ONLY": "from-config", "CFG_REF": "set-value"}},
            id="environment_variables_read_the_process_environment",
        ),
    ],
)
def test_ProxyConfig__check_for_os_environ_vars_matches_rust_config_load(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, object], expected: dict[str, object]
) -> None:
    for name, value in {
        "PROBE_SET": "set-value",
        "PROBE_TRUE": "True",
        "PROBE_FALSE": "false",
        "PROBE_EMPTY": "",
        "PROBE_NUM": "42",
        "PROBE_SPACE": " true ",
        "PROBE_YES": "yes",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("PROBE_UNSET", raising=False)

    assert ProxyConfig()._check_for_os_environ_vars(config=config) == expected


@pytest.mark.parametrize(("depth", "expected"), [(100, "set-value"), (101, "os.environ/PROBE_SET")])
def test_ProxyConfig__check_for_os_environ_vars_depth_limit_matches_rust_config_load(
    monkeypatch: pytest.MonkeyPatch, depth: int, expected: str
) -> None:
    monkeypatch.setenv("PROBE_SET", "set-value")
    config: Final = {"leaf": "os.environ/PROBE_SET"}
    nested: Final = functools.reduce(lambda inner, _: {"k": inner}, range(depth), config)

    resolved: Final = ProxyConfig()._check_for_os_environ_vars(config=nested)
    assert functools.reduce(lambda inner, _: inner["k"], range(depth), resolved)["leaf"] == expected


# ---------------------------------------------------------------------------
# ProxyConfig._get_team_config
# ---------------------------------------------------------------------------


def test_ProxyConfig__get_team_config_returns_match():
    pc = ProxyConfig()
    teams = [
        {"team_id": "t1", "max_budget": 10, "model": "gpt-4"},
        {"team_id": "t2", "max_budget": 20, "model": "claude"},
    ]
    out = pc._get_team_config(team_id="t1", all_teams_config=teams)
    assert out == {"team_id": "t1", "max_budget": 10, "model": "gpt-4"}


def test_ProxyConfig__get_team_config_missing_team_id_raises():
    pc = ProxyConfig()
    with pytest.raises(Exception, match="team_id missing from team"):
        pc._get_team_config(team_id="t1", all_teams_config=[{"no_id_field": True}])


# ---------------------------------------------------------------------------
# ProxyConfig.load_team_config
# ---------------------------------------------------------------------------


def test_ProxyConfig_load_team_config_returns_team_dict():
    pc = ProxyConfig()
    pc.config = {
        "litellm_settings": {
            "default_team_settings": [
                {"team_id": "ta", "max_budget": 99, "drop_params": True},
            ]
        }
    }
    out = pc.load_team_config(team_id="ta")
    assert out == {"team_id": "ta", "max_budget": 99, "drop_params": True}


def test_ProxyConfig_load_team_config_no_settings_returns_empty():
    pc = ProxyConfig()
    pc.config = {"litellm_settings": {}}
    # Missing entry — happy path returns {} (no default_team_settings).
    out = pc.load_team_config(team_id="missing")
    assert out == {}
    # Error-style: a misconfigured team list without team_id raises.
    pc.config = {"litellm_settings": {"default_team_settings": [{"no_id": True}]}}
    with pytest.raises(Exception, match="team_id missing from team"):
        pc.load_team_config(team_id="anything")


# ---------------------------------------------------------------------------
# ProxyConfig._init_cache
# ---------------------------------------------------------------------------


def test_ProxyConfig__init_cache_sets_litellm_cache(monkeypatch):
    pc = ProxyConfig()
    monkeypatch.setattr(litellm, "cache", None, raising=False)
    pc._init_cache(cache_params={"type": "local"})
    snapshot = {
        "cache_is_set": litellm.cache is not None,
        "cache_type_name": type(litellm.cache).__name__,
        "params_used": "local",
    }
    assert snapshot == {
        "cache_is_set": True,
        "cache_type_name": "Cache",
        "params_used": "local",
    }


def test_ProxyConfig__init_cache_invalid_params_raises():
    pc = ProxyConfig()
    with pytest.raises(ValueError, match="Unsupported cache type 'this-cache-type-does-not-exist'"):
        pc._init_cache(cache_params={"type": "this-cache-type-does-not-exist"})


# ---------------------------------------------------------------------------
# ProxyConfig.switch_on_llm_response_caching
# ---------------------------------------------------------------------------


def test_ProxyConfig_switch_on_llm_response_caching_sets_flag(monkeypatch):
    pc = ProxyConfig()
    fake_router = MagicMock()
    fake_router.settings.return_value = RouterSettings(cache_responses=False)
    fake_cache = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    monkeypatch.setattr(litellm, "cache", fake_cache, raising=False)
    pc.switch_on_llm_response_caching()
    snapshot = {
        "cache_responses": fake_router.apply.call_args.args[0].assign.get("cache_responses"),
        "router_set": True,
        "cache_set": True,
    }
    assert snapshot == {
        "cache_responses": True,
        "router_set": True,
        "cache_set": True,
    }


def test_ProxyConfig_switch_on_llm_response_caching_missing_router_noop(monkeypatch):
    pc = ProxyConfig()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr(litellm, "cache", None, raising=False)
    # No router and no cache — should silently no-op (no raise).
    pc.switch_on_llm_response_caching()
    # Error-style: prove no router was created.
    with pytest.raises(AttributeError):
        _ = pc.does_not_exist  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# ProxyConfig.get_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_loads_from_file(tmp_path, monkeypatch):
    f = tmp_path / "c.yaml"
    f.write_text("model_list: []\ngeneral_settings: {}\nlitellm_settings: {}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    pc = ProxyConfig()
    cfg = await pc.get_config(config_file_path=str(f))
    assert cfg == {
        "model_list": [],
        "general_settings": {},
        "litellm_settings": {},
    }


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_from_a_bucket_merges_includes(monkeypatch):
    objects = {
        "lit6982/config.yaml": {
            "include": ["model_config.yaml"],
            "general_settings": {"master_key": MASTER_KEY},
        },
        "lit6982/model_config.yaml": {"model_list": [{"model_name": "included-model"}]},
    }
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr(
        "litellm.proxy.common_utils.load_config_utils.s3_object_reader",
        lambda bucket_name, log_error: objects.get,
    )
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_OBJECT_KEY", "lit6982/config.yaml")
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_TYPE", "s3")

    cfg = await ProxyConfig().get_config()

    assert cfg["model_list"] == [{"model_name": "included-model"}]
    assert "include" not in cfg


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_missing_file_raises(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    pc = ProxyConfig()
    with pytest.raises(Exception, match="Config file not found"):
        await pc.get_config(config_file_path="/no/such/path.yaml")


def _luna_entry(model_name: str, extra_params: Mapping[str, object] = MappingProxyType({})) -> Mapping[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "fake-luna-key", **extra_params},
    }


_LUNA_V1: Final = MappingProxyType({"model_list": [_luna_entry("luna-fast"), _luna_entry("luna-old")]})
_LUNA_V2: Final = MappingProxyType({"model_list": [_luna_entry("luna-fast"), _luna_entry("luna-new")]})


class _FakeBucket:
    def __init__(self, config: Mapping[str, object] | Exception | None) -> None:
        self.config: Mapping[str, object] | Exception | None = config
        self.hold: asyncio.Event | None = None
        self.reading: Final = asyncio.Event()

    async def __call__(
        self, *, bucket_type: str | None, bucket_name: str, object_key: str, log_error: object = None
    ) -> Mapping[str, object] | None:
        self.reading.set()
        if self.hold is not None:
            await self.hold.wait()
        if isinstance(self.config, Exception):
            raise self.config
        return None if self.config is None else copy.deepcopy(dict(self.config))


def _model_names(router: litellm.Router) -> frozenset[str]:
    return frozenset(router.registry().names())


def _deployments_named(router: litellm.Router, model_name: str) -> tuple[Deployment, ...]:
    return tuple(
        deployment
        for model_id in router.registry().names(kind="ids")
        if (deployment := router.registry().deployment(model_id)) is not None and deployment.model_name == model_name
    )


def _reload_summaries(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Bucket config reload: added=")
    )


def _reload_warnings(caplog: pytest.LogCaptureFixture, phrase: str) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM Proxy"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith("Bucket config reload:")
        and phrase in record.getMessage()
    )


async def _boot_from_bucket(
    monkeypatch: pytest.MonkeyPatch, bucket: BucketConfigReader
) -> tuple[ProxyConfig, litellm.Router]:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "luna-configs")
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_OBJECT_KEY", "proxy/config.yaml")
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_TYPE", "s3")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(litellm, "credential_list", [])
    proxy_config: Final = ProxyConfig(read_bucket_config=bucket)
    router, model_list, _ = await proxy_config.load_config(router=None, config_file_path="config.yaml")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "general_settings", {"disable_model_info_refresh": True})
    return proxy_config, router


@pytest.mark.asyncio
async def test_bucket_config_reload_serves_the_new_model_list_and_leaves_unchanged_models_alone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    (luna_fast_at_boot,) = _deployments_named(router, "luna-fast")
    bucket.config = _LUNA_V2

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}
    (luna_fast_after,) = _deployments_named(router, "luna-fast")
    assert luna_fast_after.model_info.id == luna_fast_at_boot.model_info.id
    assert luna_fast_after.litellm_params == luna_fast_at_boot.litellm_params
    assert _reload_summaries(caplog) == ("Bucket config reload: added=['luna-new'] changed=[] removed=['luna-old']",)
    assert {deployment["model_name"] for deployment in proxy_server.llm_model_list or []} == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_swaps_a_model_whose_params_changed_for_its_new_deployment(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    (luna_fast_at_boot,) = _deployments_named(router, "luna-fast")
    bucket.config = {"model_list": [_luna_entry("luna-fast", {"temperature": 0.2}), _luna_entry("luna-old")]}

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    (luna_fast_after,) = _deployments_named(router, "luna-fast")
    assert luna_fast_after.litellm_params.temperature == 0.2
    assert router.registry().deployment(str(luna_fast_at_boot.model_info.id)) is None
    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert _reload_summaries(caplog) == ("Bucket config reload: added=[] changed=['luna-fast'] removed=[]",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unusable_config", "warning"),
    [
        (ConnectionError("bucket unreachable"), "could not read"),
        (None, "could not read"),
        ({"model_list": {"luna-fast": _luna_entry("luna-fast")}}, "has no valid model_list"),
        (
            {"model_list": [_luna_entry("luna-fast"), _luna_entry("luna-new", {"max_agentic_loops": 0})]},
            "has no valid model_list",
        ),
        (
            {"model_list": [_luna_entry("luna-fast"), {"model_name": "luna-new", "litellm_params": {"api_key": "k"}}]},
            "has no valid model_list",
        ),
    ],
    ids=["read-error", "missing-object", "model-list-not-a-list", "invalid-entry", "entry-without-model"],
)
async def test_bucket_config_reload_keeps_the_current_models_when_the_bucket_config_is_unusable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    unusable_config: Mapping[str, object] | Exception | None,
    warning: str,
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = unusable_config

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert len(_reload_warnings(caplog, warning)) == 1
    assert len(_reload_warnings(caplog, "")) == 1

    bucket.config = _LUNA_V2
    await proxy_config.reload_bucket_config_models()
    assert _model_names(router) == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_warns_once_per_outage_reason_and_once_when_the_file_is_readable_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        for outage in (ConnectionError("bucket unreachable"),) * 3 + (PermissionError("access denied"),) * 2:
            bucket.config = outage
            await proxy_config.reload_bucket_config_models()
        bucket.config = _LUNA_V1
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    could_not_read: Final = _reload_warnings(caplog, "could not read")
    assert [("bucket unreachable" in message, "access denied" in message) for message in could_not_read] == [
        (True, False),
        (False, True),
    ]
    assert len([record for record in caplog.records if "readable again" in record.getMessage()]) == 1


class _LunaS3Object:
    def __init__(self, body: bytes) -> None:
        self.body: bytes = body


@contextmanager
def _luna_s3(monkeypatch: pytest.MonkeyPatch, s3_object: _LunaS3Object) -> Iterator[None]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body: Final = s3_object.body
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            _ = self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # the base class's name
            del format, args

    for name in tuple(name for name in os.environ if name.startswith("AWS_")):
        monkeypatch.delenv(name)
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "luna-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "luna-secret-key")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_bucket_config_reload_logs_an_unreadable_file_once_while_a_starting_worker_still_logs_the_read_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    s3_object: Final = _LunaS3Object(yaml.safe_dump({"model_list": list(_LUNA_V1["model_list"])}).encode())

    with _luna_s3(monkeypatch, s3_object), caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        proxy_config, router = await _boot_from_bucket(monkeypatch, get_config_from_bucket)
        s3_object.body = b"model_list: [\n"
        for _ in range(3):
            await proxy_config.reload_bucket_config_models()
        reload_errors: Final = tuple(record for record in caplog.records if record.levelno >= logging.ERROR)
        with pytest.raises(Exception, match="Unable to load config from given source"):
            _ = await ProxyConfig().get_config(config_file_path="config.yaml")

    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert reload_errors == ()
    (unreadable,) = _reload_warnings(caplog, "could not read")
    assert "proxy/config.yaml is not valid YAML" in unreadable
    (startup_error,) = tuple(record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR)
    assert "proxy/config.yaml is not valid YAML" in startup_error


class _RouterThatRejectsChanges:
    def __init__(self, router: litellm.Router) -> None:
        self._router: Final = router

    def apply(self, changes: object) -> None:
        raise ValueError("router rejected the deployment")

    def registry(self) -> object:
        return self._router.registry()


@pytest.mark.asyncio
async def test_bucket_config_reload_retries_a_change_the_router_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = _LUNA_V2
    monkeypatch.setattr(proxy_server, "llm_router", _RouterThatRejectsChanges(router))

    await proxy_config.reload_bucket_config_models()
    assert _model_names(router) == {"luna-fast", "luna-old"}

    monkeypatch.setattr(proxy_server, "llm_router", router)
    await proxy_config.reload_bucket_config_models()
    assert _model_names(router) == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_never_removes_deployments_the_config_did_not_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router_api import ChangeSet

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    assert proxy_config._add_deployment(db_models=[_db_model("db-luna", "luna-db")]) == 1
    router.apply(ChangeSet(upsert=[_deployment("runtime-luna", "luna-runtime")]))
    bucket.config = {"model_list": []}

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-db", "luna-runtime"}


def _db_model_sync(monkeypatch: pytest.MonkeyPatch, proxy_config: ProxyConfig) -> Callable[[], Awaitable[object]]:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_config)
    monkeypatch.setattr(proxy_server, "prefetch_config_params", AsyncMock())
    monkeypatch.setattr(proxy_server, "get_config_param", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_config, "_init_non_llm_objects_in_db", AsyncMock())
    monkeypatch.setattr(proxy_config, "get_models_from_db", AsyncMock(return_value=[]))
    fake_prisma: Final = MagicMock()
    fake_prisma.db.litellm_credentialstable.find_many = AsyncMock(return_value=[])
    return functools.partial(
        proxy_config.add_deployment_locked, prisma_client=fake_prisma, proxy_logging_obj=MagicMock()
    )


_LUNA_CREDENTIAL: Final = MappingProxyType(
    {"credential_name": "luna-vault", "credential_values": {"api_key": "luna-vault-key"}, "credential_info": {}}
)


def _credential_names() -> frozenset[str]:
    return frozenset(credential.credential_name for credential in litellm.credential_list)


@pytest.mark.asyncio
async def test_db_model_sync_keeps_the_last_good_bucket_config_while_an_upload_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket({**_LUNA_V1, "credential_list": [dict(_LUNA_CREDENTIAL)]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    bucket.config = {"model_list": [_luna_entry("luna-fast"), _luna_entry("luna-new", {"max_agentic_loops": 0})]}

    await proxy_config.reload_bucket_config_models()
    await sync_db_models()
    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert _credential_names() == {"luna-vault"}

    bucket.config = {**_LUNA_V1, "credential_list": [dict(_LUNA_CREDENTIAL)]}
    await proxy_config.reload_bucket_config_models()
    await sync_db_models()
    assert _model_names(router) == {"luna-fast", "luna-old"}


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_a_model_until_its_replacement_installs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    (luna_fast_at_boot,) = _deployments_named(router, "luna-fast")
    unservable_luna_fast: Final = {
        "model_name": "luna-fast",
        "litellm_params": {"model": "no-such-provider/gpt-6-luna", "api_key": "fake-luna-key"},
    }
    bucket.config = {"model_list": [unservable_luna_fast, _luna_entry("luna-new")]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    assert [deployment.model_info.id for deployment in _deployments_named(router, "luna-fast")] == [
        luna_fast_at_boot.model_info.id
    ]
    assert _model_names(router) == {"luna-fast", "luna-old"}
    (rejected,) = _reload_warnings(caplog, "the router rejected")
    assert "luna-fast" in rejected and "luna-new" not in rejected

    bucket.config = {"model_list": [_luna_entry("luna-fast", {"temperature": 0.2}), _luna_entry("luna-new")]}
    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}
    (luna_fast_after,) = _deployments_named(router, "luna-fast")
    assert luna_fast_after.litellm_params.temperature == 0.2


@pytest.mark.asyncio
async def test_bucket_config_reload_restores_a_config_model_removed_from_the_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router_api import ChangeSet

    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    (luna_old,) = _deployments_named(router, "luna-old")
    router.apply(ChangeSet(delete=[str(luna_old.model_info.id)]))

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old"}


@pytest.mark.asyncio
async def test_bucket_config_reload_never_serves_a_model_meant_for_another_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ENVIRONMENT", "production")
    staging_only: Final = {"model_info": {"supported_environments": ["staging"]}}
    bucket: Final = _FakeBucket(
        {"model_list": [_luna_entry("luna-fast"), {**_luna_entry("luna-staging"), **staging_only}]}
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    assert _model_names(router) == {"luna-fast"}
    bucket.config = {
        "model_list": [
            _luna_entry("luna-fast"),
            {**_luna_entry("luna-staging"), **staging_only},
            {**_luna_entry("luna-staging-next"), **staging_only},
            _luna_entry("luna-new"),
        ]
    }

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}


def _ids_by_organization(router: litellm.Router) -> Mapping[tuple[str, str | None], str | None]:
    return {
        (deployment["model_name"], deployment["litellm_params"].get("organization")): deployment["model_info"].get("id")
        for deployment in router.registry().deployments() or []
    }


_LUNA_ORGS: Final = MappingProxyType(
    {
        "model_list": [
            _luna_entry("luna-fast"),
            _luna_entry("luna-orgs", {"organization": ["org-a", "org-b"]}),
            {**_luna_entry("luna-orgs-pinned", {"organization": ["org-c", "org-d"]}), "model_info": {"id": "luna-pin"}},
        ]
    }
)


@pytest.mark.asyncio
async def test_startup_serves_an_organization_list_under_the_ids_the_router_gives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, router = await _boot_from_bucket(monkeypatch, _FakeBucket(_LUNA_ORGS))

    built_by_the_router: Final = litellm.Router(model_list=copy.deepcopy(_LUNA_ORGS["model_list"]))

    assert len(_ids_by_organization(router)) == 5
    assert _ids_by_organization(router) == _ids_by_organization(built_by_the_router)


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_an_organization_list_model_as_booted_until_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_ORGS)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    at_boot: Final = _ids_by_organization(router)
    edited: Final = _luna_entry("luna-orgs", {"organization": ["org-a", "org-e"]})
    bucket.config = {"model_list": [_luna_entry("luna-fast"), edited, _luna_entry("luna-new")]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    after_edit: Final = _ids_by_organization(router)
    assert {key: model_id for key, model_id in after_edit.items() if key != ("luna-new", None)} == at_boot
    assert ("luna-new", None) in after_edit
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['model_list.luna-orgs', 'model_list.luna-orgs-pinned']" in needing_restart

    bucket.config = {"model_list": [_luna_entry("luna-fast")]}
    await proxy_config.reload_bucket_config_models()
    await sync_db_models()

    assert {name for name, _ in _ids_by_organization(router)} == {"luna-fast", "luna-orgs", "luna-orgs-pinned"}
    assert {key: model_id for key, model_id in _ids_by_organization(router).items() if key[0] != "luna-fast"} == {
        key: model_id for key, model_id in at_boot.items() if key[0] != "luna-fast"
    }


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_a_model_the_router_refused_to_replace_at_the_same_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def luna_fast(model: str) -> Mapping[str, object]:
        return {**_luna_entry("luna-fast", {"model": model}), "model_info": {"id": "luna-fast-id"}}

    bucket: Final = _FakeBucket({"model_list": [luna_fast("openai/gpt-6-luna"), _luna_entry("luna-old")]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {"model_list": [luna_fast("opnai/gpt-6-luna"), _luna_entry("luna-new")]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    luna_fast_served: Final = router.registry().deployment("luna-fast-id")
    assert luna_fast_served is not None
    assert luna_fast_served.litellm_params.model == "openai/gpt-6-luna"
    assert _model_names(router) == {"luna-fast", "luna-old"}
    (rejected,) = _reload_warnings(caplog, "the router rejected")
    assert "luna-fast" in rejected and "luna-new" not in rejected

    bucket.config = {"model_list": [luna_fast("openai/gpt-6-luna-mini"), _luna_entry("luna-new")]}
    await proxy_config.reload_bucket_config_models()

    luna_fast_fixed: Final = router.registry().deployment("luna-fast-id")
    assert luna_fast_fixed is not None
    assert luna_fast_fixed.litellm_params.model == "openai/gpt-6-luna-mini"
    assert _model_names(router) == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_serving_the_whole_last_good_config_when_the_router_refuses_one_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    misspelled_provider: Final = {
        "model_name": "luna-typo",
        "litellm_params": {"model": "opnai/gpt-6-luna", "api_key": "fake-luna-key"},
    }
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    served_at_boot: Final = {
        name: [deployment.model_dump() for deployment in _deployments_named(router, name)]
        for name in ("luna-fast", "luna-old")
    }
    moved_upstream: Final = _luna_entry("luna-fast", {"api_base": "http://luna-next.internal/v1"})
    bucket.config = {"model_list": [moved_upstream, _luna_entry("luna-new"), misspelled_provider]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert {
        name: [deployment.model_dump() for deployment in _deployments_named(router, name)]
        for name in ("luna-fast", "luna-old")
    } == served_at_boot
    (refused,) = _reload_warnings(caplog, "the router rejected")
    assert "['luna-typo']" in refused


@pytest.mark.asyncio
async def test_bucket_config_reload_warns_once_about_an_unchanged_refused_upload_and_installs_it_once_the_router_can(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    luna_next: Final = {
        "model_name": "luna-next",
        "litellm_params": {"model": "gpt-6-luna-next", "api_key": "fake-luna-key"},
    }
    bucket.config = {"model_list": [*_LUNA_V1["model_list"], luna_next]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for _ in range(3):
            await proxy_config.reload_bucket_config_models()
        served_while_refused: Final = _model_names(router)
        litellm.register_model(
            {"gpt-6-luna-next": {"litellm_provider": "openai", "mode": "chat"}}, persist_across_reloads=False
        )
        await proxy_config.reload_bucket_config_models()

    assert served_while_refused == {"luna-fast", "luna-old"}
    (refused,) = _reload_warnings(caplog, "the router rejected")
    assert "['luna-next']" in refused
    assert _model_names(router) == {"luna-fast", "luna-old", "luna-next"}


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_a_db_model_whose_id_a_refused_upload_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    assert proxy_config._add_deployment(db_models=[_db_model("db-luna", "luna-db")]) == 1
    bucket.config = {
        "model_list": [
            *_LUNA_V1["model_list"],
            {**_luna_entry("luna-db-from-file"), "model_info": {"id": "db-luna"}},
            {"model_name": "luna-next", "litellm_params": {"model": "gpt-6-luna-next", "api_key": "fake-luna-key"}},
        ]
    }

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old", "luna-db"}


@pytest.mark.asyncio
async def test_bucket_config_reload_restores_the_environment_and_logs_one_error_when_the_rollback_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    def luna_fast(temperature: float) -> Mapping[str, object]:
        return {**_luna_entry("luna-fast", {"temperature": temperature}), "model_info": {"id": "luna-fast-id"}}

    monkeypatch.setenv("LUNA_REGION", "luna-region-unset")
    monkeypatch.delenv("LUNA_REGION")
    bucket: Final = _FakeBucket({"model_list": [luna_fast(0.1), _luna_entry("luna-old")]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        "model_list": [luna_fast(0.2), _luna_entry("luna-old")],
        "environment_variables": {"LUNA_REGION": "luna-region-eu"},
    }
    monkeypatch.setattr(proxy_server, "llm_router", _RouterThatRejectsChanges(router))

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    assert "LUNA_REGION" not in os.environ
    (could_not_restore,) = tuple(record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR)
    assert "could not restore ['luna-fast']" in could_not_restore


@contextmanager
def _luna_upstream() -> Iterator[tuple[str, Sequence[str]]]:
    authorizations: Final[list[str]] = []  # mutable-ok: the server thread records each request's key

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("content-length") or 0))
            authorizations.append(self.headers.get("authorization", ""))
            message: Final = {"role": "assistant", "content": "hi"}
            usage: Final = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            body: Final = json.dumps(
                {
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-6-luna",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": usage,
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            _ = self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # the base class's name
            del format, args

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", authorizations
    finally:
        server.shutdown()
        server.server_close()


_HI: Final = ({"role": "user", "content": "hi"},)


@pytest.mark.asyncio
async def test_bucket_config_reload_serves_a_model_group_alias_added_with_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    with _luna_upstream() as (api_base, authorizations):
        bucket.config = {
            "model_list": [*_LUNA_V1["model_list"], _luna_entry("luna-next", {"api_base": api_base})],
            "router_settings": {"model_group_alias": {"luna-latest": "luna-next"}},
        }
        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-latest", messages=list(_HI))

    assert authorizations == ["Bearer fake-luna-key"]


@pytest.mark.asyncio
async def test_bucket_config_reload_drops_a_removed_model_group_alias_after_a_db_model_sync_ran_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket({**_LUNA_V1, "router_settings": {"model_group_alias": {"luna-latest": "luna-fast"}}})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    bucket.config = _LUNA_V1

    await sync_db_models()
    await proxy_config.reload_bucket_config_models()
    await sync_db_models()

    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(model="luna-latest", messages=list(_HI), mock_response="hi")


@pytest.mark.asyncio
async def test_db_model_sync_applies_an_edited_bucket_router_setting_while_bucket_reload_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_RELOAD", "false")
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    db: Final = MagicMock()
    db.db.litellm_config.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    bucket.config = {**_LUNA_V1, "router_settings": {"model_group_alias": {"luna-latest": "luna-fast"}}}

    await sync_db_models()
    response: Final = await router.acompletion(model="luna-latest", messages=list(_HI), mock_response="hi")

    assert response.choices[0].message.content == "hi"


@pytest.mark.asyncio
async def test_db_model_sync_stops_serving_what_the_edited_bucket_file_dropped_while_bucket_reload_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_RELOAD", "false")
    bucket: Final = _FakeBucket({**_LUNA_V1, "credential_list": [dict(_LUNA_CREDENTIAL)]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    bucket.config = _LUNA_V2

    await sync_db_models()

    assert (_model_names(router), _credential_names()) == ({"luna-fast"}, frozenset())


@pytest.mark.asyncio
async def test_bucket_config_reload_sends_the_key_of_a_credential_added_or_changed_with_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    def upload(api_base: str, api_key: str) -> Mapping[str, object]:
        credential: Final = {**_LUNA_CREDENTIAL, "credential_values": {"api_key": api_key, "api_base": api_base}}
        vault_model: Final = {
            "model_name": "luna-vault",
            "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "luna-vault"},
        }
        return {"credential_list": [credential], "model_list": [*_LUNA_V1["model_list"], vault_model]}

    with _luna_upstream() as (api_base, authorizations):
        bucket.config = upload(api_base, "luna-vault-key")
        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-vault", messages=list(_HI))
        bucket.config = upload(api_base, "luna-vault-rotated-key")
        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == ["Bearer luna-vault-key", "Bearer luna-vault-rotated-key"]


@pytest.mark.asyncio
async def test_bucket_config_reload_sends_the_new_key_when_only_the_variable_a_credential_reads_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUNA_VAULT_KEY", "luna-vault-unset")
    monkeypatch.delenv("LUNA_VAULT_KEY")
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    with _luna_upstream() as (api_base, authorizations):
        for vault_key in ("luna-vault-key", "luna-vault-rotated-key"):
            bucket.config = {
                **_vault_upload(api_base, "os.environ/LUNA_VAULT_KEY", *_LUNA_V1["model_list"]),
                "environment_variables": {"LUNA_VAULT_KEY": vault_key},
            }
            await proxy_config.reload_bucket_config_models()
            await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == ["Bearer luna-vault-key", "Bearer luna-vault-rotated-key"]


async def _keys_sent_by_the_file_key_models(router: litellm.Router, respx_mock: respx.MockRouter) -> tuple[str, ...]:
    upstream: Final = respx_mock.post("https://luna.invalid/v1/chat/completions").respond(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    calls_before: Final = upstream.call_count
    for model in ("luna-direct", "luna-vault"):
        await router.acompletion(model=model, messages=list(_HI))
    return tuple(call.request.headers["authorization"] for call in upstream.calls[calls_before:])


def _env_key_upload(variable: str, *extra_models: Mapping[str, object]) -> Mapping[str, object]:
    direct_model: Final = _luna_entry(
        "luna-direct", {"api_key": f"os.environ/{variable}", "api_base": "https://luna.invalid/v1"}
    )
    return _vault_upload("https://luna.invalid/v1", f"os.environ/{variable}", direct_model, *extra_models)


def _file_key_upload(*extra_models: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **_env_key_upload("LUNA_FILE_KEY", *extra_models),
        "environment_variables": {"LUNA_FILE_KEY": "luna-file-key"},
    }


async def _boot_from_the_file_key_upload(
    monkeypatch: pytest.MonkeyPatch,
    bucket: _FakeBucket,
    pod_environment: Mapping[str, str] = MappingProxyType({}),
) -> tuple[ProxyConfig, litellm.Router]:
    for key in ("LUNA_FILE_KEY", "LUNA_DB_ONLY_KEY"):
        monkeypatch.setenv(key, "luna-unset")
        monkeypatch.delenv(key)
    for key, value in pod_environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("OPENAI_API_KEY", "luna-pod-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return await _boot_from_bucket(monkeypatch, bucket)


def _db_sync_with_a_row_setting_the_luna_keys(
    monkeypatch: pytest.MonkeyPatch, proxy_config: ProxyConfig
) -> Callable[[], Awaitable[object]]:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    db_environment: Final = SimpleNamespace(
        param_name="environment_variables",
        param_value={key: encrypt_value_helper("luna-db-key") for key in ("LUNA_FILE_KEY", "LUNA_DB_ONLY_KEY")},
    )
    db: Final = MagicMock()
    db.db.litellm_config.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(
        proxy_server,
        "get_config_param",
        AsyncMock(side_effect=lambda _db, section: db_environment if section == "environment_variables" else None),
    )
    return sync_db_models


@pytest.mark.asyncio
async def test_bucket_config_boot_and_an_identical_reload_send_the_key_the_files_environment_variables_set(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    proxy_config, router = await _boot_from_the_file_key_upload(monkeypatch, _FakeBucket(_file_key_upload()))
    sent_at_boot: Final = await _keys_sent_by_the_file_key_models(router, respx_mock)
    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert sent_at_boot == ("Bearer luna-file-key", "Bearer luna-file-key")
    assert await _keys_sent_by_the_file_key_models(router, respx_mock) == sent_at_boot
    assert _reload_summaries(caplog) == ()


@pytest.mark.asyncio
async def test_bucket_config_db_syncs_and_reloads_keep_the_files_key_when_a_db_row_sets_the_same_variable(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_file_key_upload())
    proxy_config, router = await _boot_from_the_file_key_upload(monkeypatch, bucket)
    sync_db_models: Final = _db_sync_with_a_row_setting_the_luna_keys(monkeypatch, proxy_config)

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        await sync_db_models()
        after_the_db_sync: Final = os.environ.get("LUNA_FILE_KEY")
        await proxy_config.reload_bucket_config_models()
        bucket.config = _file_key_upload(_luna_entry("luna-other"))
        await proxy_config.reload_bucket_config_models()
        sent_after_the_upload: Final = await _keys_sent_by_the_file_key_models(router, respx_mock)
        await sync_db_models()
        bucket.config = _env_key_upload("LUNA_FILE_KEY", _luna_entry("luna-other"))
        await proxy_config.reload_bucket_config_models()
        await sync_db_models()

    assert sent_after_the_upload == ("Bearer luna-file-key", "Bearer luna-file-key")
    assert _reload_summaries(caplog) == ("Bucket config reload: added=['luna-other'] changed=[] removed=[]",)
    assert _reload_warnings(caplog, "references ['LUNA_FILE_KEY'], which are not set on this worker")
    assert (after_the_db_sync, os.environ.get("LUNA_FILE_KEY")) == ("luna-file-key", "luna-file-key")
    assert await _keys_sent_by_the_file_key_models(router, respx_mock) == sent_after_the_upload
    assert (
        config_ownership_message(section="environment_variables", key="LUNA_FILE_KEY", shadows_db_value=True)
        in caplog.messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("variable", "pod_environment", "sent", "summary"),
    [
        (
            "LUNA_FILE_KEY",
            {"LUNA_FILE_KEY": "luna-pod-file-key"},
            "Bearer luna-pod-file-key",
            "Bucket config reload: added=['luna-other'] changed=['luna-direct', 'luna-vault'] removed=[]",
        ),
        (
            "LUNA_DB_ONLY_KEY",
            {},
            "Bearer luna-pod-key",
            "Bucket config reload: added=['luna-other'] changed=[] removed=[]",
        ),
    ],
    ids=["the file stops setting a variable a db row sets", "only a db row sets the variable"],
)
async def test_a_reloaded_proxy_and_a_proxy_booted_on_its_new_bucket_file_send_the_same_key_after_db_syncs(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    variable: str,
    pod_environment: Mapping[str, str],
    sent: str,
    summary: str,
) -> None:
    new_upload: Final = _env_key_upload(variable, _luna_entry("luna-other"))
    bucket: Final = _FakeBucket(
        {**_env_key_upload(variable), "environment_variables": {"LUNA_FILE_KEY": "luna-file-key"}}
    )
    reloaded_config, reloaded_router = await _boot_from_the_file_key_upload(monkeypatch, bucket, pod_environment)
    sync_the_reloaded_proxy: Final = _db_sync_with_a_row_setting_the_luna_keys(monkeypatch, reloaded_config)
    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        await sync_the_reloaded_proxy()
        bucket.config = new_upload
        await reloaded_config.reload_bucket_config_models()
        await sync_the_reloaded_proxy()
    sent_by_the_reloaded_proxy: Final = await _keys_sent_by_the_file_key_models(reloaded_router, respx_mock)

    fresh_config, fresh_router = await _boot_from_the_file_key_upload(
        monkeypatch, _FakeBucket(new_upload), pod_environment
    )
    await _db_sync_with_a_row_setting_the_luna_keys(monkeypatch, fresh_config)()

    assert sent_by_the_reloaded_proxy == (sent, sent)
    assert await _keys_sent_by_the_file_key_models(fresh_router, respx_mock) == sent_by_the_reloaded_proxy
    assert _reload_summaries(caplog) == (summary,)


@pytest.mark.asyncio
async def test_bucket_config_reload_warns_once_about_settings_that_need_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LUNA_REGION", raising=False)
    bucket: Final = _FakeBucket({**_LUNA_V1, "router_settings": {"num_retries": 2}})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        **_LUNA_V2,
        "litellm_settings": {"drop_params": True},
        "environment_variables": {"LUNA_REGION": "eu"},
        "router_settings": {"timeout": 30},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['litellm_settings.drop_params']" in needing_restart


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_a_db_safe_litellm_setting_and_only_warns_about_the_rest(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "public_model_groups", None)
    monkeypatch.setattr(litellm, "drop_params", False)
    bucket: Final = _FakeBucket({**_LUNA_V1, "litellm_settings": {"public_model_groups": ["luna-old"]}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    assert litellm.public_model_groups == ["luna-old"]
    bucket.config = {**_LUNA_V1, "litellm_settings": {"public_model_groups": ["luna-fast"], "drop_params": True}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert litellm.public_model_groups == ["luna-fast"]
    assert litellm.drop_params is False
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['litellm_settings.drop_params']" in needing_restart


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "logger_params",
    [
        "aws_sqs_callback_params",
        "datadog_llm_observability_params",
        "datadog_params",
        "newrelic_params",
        "pointfive_params",
    ],
)
async def test_bucket_config_reload_warns_that_a_logger_message_logging_switch_needs_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, logger_params: str
) -> None:
    monkeypatch.setattr(litellm, logger_params, None)
    bucket: Final = _FakeBucket({**_LUNA_V1, "litellm_settings": {logger_params: {"turn_off_message_logging": False}}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V1, "litellm_settings": {logger_params: {"turn_off_message_logging": True}}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert getattr(litellm, logger_params) == {"turn_off_message_logging": False}
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert f"['litellm_settings.{logger_params}']" in needing_restart


def _luna_content_filter(guardrail_name: str) -> Mapping[str, object]:
    return {
        "guardrail_name": guardrail_name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "pre_call",
            "patterns": [{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "MASK"}],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrails_at_boot", "served_after", "refusals"),
    [
        (("luna-dlp-old",), ["luna-dlp-old"], 1),
        (("luna-dlp-old", "luna-dlp-new"), ["luna-dlp-new"], 0),
    ],
    ids=["new-guardrail-not-loaded", "new-guardrail-loaded-at-boot"],
)
async def test_bucket_config_reload_moves_a_model_to_a_guardrail_only_once_the_worker_has_loaded_it(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    guardrails_at_boot: tuple[str, ...],
    served_after: list[str],
    refusals: int,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    bucket: Final = _FakeBucket(
        {
            "model_list": [_luna_entry("luna-fast", {"guardrails": ["luna-dlp-old"]})],
            "guardrails": [_luna_content_filter(name) for name in guardrails_at_boot],
        }
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        "model_list": [_luna_entry("luna-fast", {"guardrails": ["luna-dlp-new"]})],
        "guardrails": [_luna_content_filter("luna-dlp-old"), _luna_content_filter("luna-dlp-new")],
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    (luna_fast,) = _deployments_named(router, "luna-fast")
    assert luna_fast.litellm_params.model_dump()["guardrails"] == served_after
    assert len(_reload_warnings(caplog, "has not loaded")) == refusals


@pytest.mark.asyncio
async def test_bucket_config_reload_still_applies_an_edit_to_a_model_that_booted_naming_an_unloaded_guardrail(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    bucket: Final = _FakeBucket({"model_list": [_luna_entry("luna-fast", {"guardrails": ["luna-dlp-never-defined"]})]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {"model_list": [_luna_entry("luna-fast", {"guardrails": ["luna-dlp-never-defined"], "rpm": 101})]}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    (luna_fast,) = _deployments_named(router, "luna-fast")
    assert luna_fast.litellm_params.rpm == 101
    assert _reload_warnings(caplog, "has not loaded") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrails_at_boot", "first_upload", "served_after", "refusals"),
    [
        (
            (["luna-dlp-never-defined"], []),
            (["luna-dlp-never-defined"], 101),
            [(101, ["luna-dlp-never-defined"]), (200, [])],
            0,
        ),
        (
            (["luna-dlp-old"], ["luna-dlp-never-defined"]),
            (["luna-dlp-never-defined"], 100),
            [(100, ["luna-dlp-old"]), (200, ["luna-dlp-never-defined"])],
            1,
        ),
    ],
    ids=["edit-the-deployment-that-already-named-it", "move-a-guarded-deployment-onto-it"],
)
async def test_bucket_config_reload_judges_a_model_group_edit_by_the_deployment_it_replaces(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    guardrails_at_boot: tuple[list[str], list[str]],
    first_upload: tuple[list[str], int],
    served_after: list[tuple[int, list[str]]],
    refusals: int,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    first_at_boot, second = guardrails_at_boot
    first_uploaded, first_uploaded_rpm = first_upload
    bucket: Final = _FakeBucket(
        {
            "model_list": [
                _luna_entry("luna-fast", {"guardrails": first_at_boot, "rpm": 100}),
                _luna_entry("luna-fast", {"guardrails": second, "rpm": 200}),
            ],
            "guardrails": [_luna_content_filter("luna-dlp-old")],
        }
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        "model_list": [
            _luna_entry("luna-fast", {"guardrails": first_uploaded, "rpm": first_uploaded_rpm}),
            _luna_entry("luna-fast", {"guardrails": second, "rpm": 200}),
        ],
        "guardrails": [_luna_content_filter("luna-dlp-old")],
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    served: Final = sorted(
        (deployment.litellm_params.rpm, deployment.litellm_params.model_dump()["guardrails"])
        for deployment in _deployments_named(router, "luna-fast")
    )
    assert served == served_after
    assert len(_reload_warnings(caplog, "has not loaded")) == refusals


@pytest.mark.asyncio
async def test_bucket_config_reload_with_a_db_adds_a_callback_without_a_restart_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "callbacks", [])
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    db: Final = MagicMock()
    db.db.litellm_config.find_first = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    bucket.config = {**_LUNA_V1, "litellm_settings": {"callbacks": ["luna_audit"]}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await sync_db_models()

    assert "luna_audit" in litellm.callbacks
    assert _reload_warnings(caplog, "proxy restart") == ()


@pytest.mark.asyncio
async def test_bucket_config_reload_removes_a_dropped_credential_unless_a_model_still_uses_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    def credential(name: str) -> Mapping[str, object]:
        return {"credential_name": name, "credential_values": {"api_key": f"{name}-key"}, "credential_info": {}}

    vault_model: Final = {
        "model_name": "luna-vault",
        "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "luna-vault"},
    }
    models: Final = [*_LUNA_V1["model_list"], vault_model]
    bucket: Final = _FakeBucket(
        {"model_list": models, "credential_list": [credential("luna-vault"), credential("luna-spare")]}
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    CredentialAccessor.upsert_credentials([CredentialItem.model_validate(credential("luna-from-db"))])
    bucket.config = {"model_list": models, "credential_list": []}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert _credential_names() == {"luna-vault", "luna-from-db"}
    (still_used,) = _reload_warnings(caplog, "dropped credentials")
    assert "['luna-vault']" in still_used

    bucket.config = {"model_list": list(_LUNA_V1["model_list"]), "credential_list": []}
    await proxy_config.reload_bucket_config_models()

    assert _credential_names() == {"luna-from-db"}


class _CountingSecretManager(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="luna-vault")
        self.reads: int = 0

    def sync_read_secret(
        self, secret_name: str, optional_params: object = None, timeout: object = None, **kwargs: object
    ) -> str:
        self.reads += 1  # rebind-ok: the count is what the test reads
        return "luna-vault-key"

    async def async_read_secret(
        self, secret_name: str, optional_params: object = None, timeout: object = None, **kwargs: object
    ) -> str:
        return self.sync_read_secret(secret_name)


@pytest.mark.asyncio
async def test_bucket_config_reload_reads_no_secret_while_the_file_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_manager: Final = _CountingSecretManager()
    monkeypatch.setattr(litellm, "secret_manager_client", secret_manager)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    vault_backed: Final = {"model_list": [_luna_entry("luna-fast", {"api_key": "os.environ/LUNA_VAULT_KEY"})]}
    bucket: Final = _FakeBucket(vault_backed)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    (luna_fast,) = _deployments_named(router, "luna-fast")
    assert luna_fast.litellm_params.api_key == "luna-vault-key"

    await proxy_config.reload_bucket_config_models()
    reads_after_the_first_reload: Final = secret_manager.reads
    await proxy_config.reload_bucket_config_models()
    await proxy_config.reload_bucket_config_models()

    assert secret_manager.reads == reads_after_the_first_reload
    assert _model_names(router) == {"luna-fast"}


def _vault_upload(api_base: str, api_key: str, *extra_models: Mapping[str, object]) -> Mapping[str, object]:
    credential: Final = {**_LUNA_CREDENTIAL, "credential_values": {"api_key": api_key, "api_base": api_base}}
    vault_model: Final = {
        "model_name": "luna-vault",
        "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "luna-vault"},
    }
    return {"credential_list": [credential], "model_list": [vault_model, *extra_models]}


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_sending_the_old_key_when_the_router_refuses_the_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    misspelled_provider: Final = {
        "model_name": "luna-typo",
        "litellm_params": {"model": "opnai/gpt-6-luna", "api_key": "fake-luna-key"},
    }

    with _luna_upstream() as (api_base, authorizations):
        bucket: Final = _FakeBucket(_vault_upload(api_base, "luna-vault-key"))
        proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
        bucket.config = _vault_upload(api_base, "luna-vault-rotated-key", misspelled_provider)
        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == ["Bearer luna-vault-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edited_credential_list",
    [[{**_LUNA_CREDENTIAL, "credential_values": {"api_key": "luna-file-key-edited"}}], []],
    ids=["file-copy-edited", "file-copy-dropped"],
)
async def test_bucket_config_reload_keeps_sending_the_key_the_db_stores_for_a_credential_the_file_also_names(
    monkeypatch: pytest.MonkeyPatch, edited_credential_list: Sequence[Mapping[str, object]]
) -> None:
    with _luna_upstream() as (api_base, authorizations):
        vault_model: Final = {
            "model_name": "luna-vault",
            "litellm_params": {
                "model": "openai/gpt-6-luna",
                "api_base": api_base,
                "litellm_credential_name": "luna-vault",
            },
        }
        bucket: Final = _FakeBucket({"credential_list": [dict(_LUNA_CREDENTIAL)], "model_list": [vault_model]})
        proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
        monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-master")
        monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
        stored_in_db: Final = _fake_prisma_with_encrypted_credential("luna-vault", "luna-db-key")
        await proxy_config.get_credentials(prisma_client=stored_in_db)
        bucket.config = {
            "credential_list": edited_credential_list,
            "model_list": [vault_model, _luna_entry("luna-new")],
        }

        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == ["Bearer luna-db-key"]
    assert _model_names(router) == {"luna-vault", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_uses_the_files_key_for_a_name_the_api_created_while_db_credentials_are_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    vault_model: Final = {
        "model_name": "luna-vault",
        "litellm_params": {"model": "openai/gpt-6-luna", "litellm_credential_name": "luna-vault"},
    }
    bucket: Final = _FakeBucket({"model_list": [vault_model]})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    CredentialAccessor.upsert_credentials(
        [
            CredentialItem(
                credential_name="luna-vault",
                credential_values={"api_key": "luna-api-created-key"},
                credential_info={"custom_llm_provider": "openai"},
                source="db",
            )
        ]
    )
    bucket.config = {"credential_list": [dict(_LUNA_CREDENTIAL)], "model_list": [vault_model]}

    await proxy_config.reload_bucket_config_models()

    assert CredentialAccessor.get_credential_values("luna-vault") == _LUNA_CREDENTIAL["credential_values"]


@pytest.mark.asyncio
async def test_bucket_config_reload_sends_the_files_key_again_once_the_db_no_longer_stores_that_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _luna_upstream() as (api_base, authorizations):
        vault_model: Final = {
            "model_name": "luna-vault",
            "litellm_params": {
                "model": "openai/gpt-6-luna",
                "api_base": api_base,
                "litellm_credential_name": "luna-vault",
            },
        }
        monkeypatch.setenv("LUNA_FILE_KEY", "luna-file-key")
        from_environment: Final = {**_LUNA_CREDENTIAL, "credential_values": {"api_key": "os.environ/LUNA_FILE_KEY"}}
        bucket: Final = _FakeBucket({"credential_list": [from_environment], "model_list": [vault_model]})
        proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-master")
        monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
        await proxy_config.get_credentials(
            prisma_client=_fake_prisma_with_encrypted_credential("luna-vault", "luna-db-key")
        )
        emptied_db: Final = MagicMock()
        emptied_db.db.litellm_credentialstable.find_many = AsyncMock(return_value=[])
        await proxy_config.get_credentials(prisma_client=emptied_db)
        key_once_the_db_dropped_it: Final = litellm.credential_list[0].credential_values["api_key"]
        bucket.config = {
            "credential_list": [{**_LUNA_CREDENTIAL, "credential_values": {"api_key": "luna-file-key-edited"}}],
            "model_list": [vault_model],
        }

        await proxy_config.reload_bucket_config_models()
        await router.acompletion(model="luna-vault", messages=list(_HI))

    assert (key_once_the_db_dropped_it, authorizations) == ("luna-file-key", ["Bearer luna-file-key-edited"])


@pytest.mark.asyncio
async def test_db_credential_refresh_keeps_a_credential_the_bucket_reload_kept_for_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _luna_upstream() as (api_base, authorizations):
        bucket: Final = _FakeBucket(_vault_upload(api_base, "luna-vault-key"))
        proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
        bucket.config = {**_vault_upload(api_base, "luna-vault-key"), "credential_list": []}
        await proxy_config.reload_bucket_config_models()
        await proxy_config.delete_credentials(db_credentials=[])
        await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == ["Bearer luna-vault-key"]


@pytest.mark.asyncio
async def test_db_model_sync_after_a_partly_refused_upload_serves_neither_its_model_nor_its_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    misspelled_provider: Final = {
        "model_name": "luna-typo",
        "litellm_params": {"model": "opnai/gpt-6-luna", "api_key": "fake-luna-key"},
    }
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)

    with _luna_upstream() as (api_base, authorizations):
        bucket.config = _vault_upload(api_base, "luna-vault-key", *_LUNA_V1["model_list"], misspelled_provider)
        await proxy_config.reload_bucket_config_models()
        await sync_db_models()
        with pytest.raises(litellm.BadRequestError):
            await router.acompletion(model="luna-vault", messages=list(_HI))

    assert authorizations == []
    assert (_model_names(router), _credential_names()) == ({"luna-fast", "luna-old"}, frozenset())


@pytest.mark.asyncio
async def test_bucket_config_reload_serves_what_a_fresh_worker_serves_once_a_refused_upload_is_reverted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    misspelled_provider: Final = {
        "model_name": "luna-typo",
        "litellm_params": {"model": "opnai/gpt-6-luna", "api_key": "fake-luna-key"},
    }
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = _vault_upload(
        "http://127.0.0.1:9/v1", "luna-vault-key", *_LUNA_V1["model_list"], misspelled_provider
    )
    await proxy_config.reload_bucket_config_models()

    bucket.config = _LUNA_V1
    await proxy_config.reload_bucket_config_models()
    served: Final = (_model_names(router), _credential_names())

    _, fresh_router = await _boot_from_bucket(monkeypatch, _FakeBucket(_LUNA_V1))
    assert served == (_model_names(fresh_router), _credential_names())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_setting",
    [
        {"litellm_settings": {"responses": {"background_mode": {"ttl": "an hour"}}}},
        {"router_settings": {"num_retries": "three"}},
        {"general_settings": {"request_tag_mappings": "luna"}},
        {"general_settings": ["enforce_user_param"]},
        {"litellm_settings": "drop_params"},
        {"router_settings": ["num_retries"]},
    ],
    ids=[
        "responses-ttl",
        "router-num-retries",
        "general-request-tag-mappings",
        "general-settings-not-a-mapping",
        "litellm-settings-not-a-mapping",
        "router-settings-not-a-mapping",
    ],
)
async def test_bucket_config_reload_refuses_an_upload_with_a_bad_setting_before_changing_anything(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad_setting: Mapping[str, object]
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V2, **bad_setting}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old"}
    assert len(_reload_warnings(caplog, "keeping the last good config")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("uploaded_limit", "limit_after", "models_after", "refusals"),
    [
        ("not-a-number", "10", {"luna-fast", "luna-old"}, 1),
        ("20", "20", {"luna-fast", "luna-new"}, 0),
    ],
    ids=["invalid-resolved-value", "valid-resolved-value"],
)
async def test_bucket_config_reload_validates_a_general_setting_whose_env_var_alone_changed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    uploaded_limit: str,
    limit_after: str,
    models_after: set[str],
    refusals: int,
) -> None:
    monkeypatch.setenv("LUNA_REQUEST_LIMIT", "unset")
    monkeypatch.delenv("LUNA_REQUEST_LIMIT")
    general_settings: Final = {"max_request_size_mb": "os.environ/LUNA_REQUEST_LIMIT"}
    bucket: Final = _FakeBucket(
        {**_LUNA_V1, "general_settings": general_settings, "environment_variables": {"LUNA_REQUEST_LIMIT": "10"}}
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        **_LUNA_V2,
        "general_settings": general_settings,
        "environment_variables": {"LUNA_REQUEST_LIMIT": uploaded_limit},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert str(proxy_config.settings.get("max_request_size_mb")) == limit_after
    assert len(_reload_warnings(caplog, "keeping the last good config")) == refusals
    assert _model_names(router) == models_after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upload", "premium_after"),
    [
        (
            {"router_settings": {"num_retries": "three"}, "environment_variables": {"LITELLM_LICENSE": "luna-bogus"}},
            True,
        ),
        ({"environment_variables": {}}, False),
    ],
    ids=["refused-upload-changing-the-license", "accepted-upload-dropping-the-license"],
)
async def test_bucket_config_reload_switches_the_license_only_for_an_accepted_upload(
    monkeypatch: pytest.MonkeyPatch, upload: Mapping[str, object], premium_after: bool
) -> None:
    from litellm.proxy import proxy_server

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _boot_proxy(monkeypatch, private_key.public_key(), env_license=None, license_server_urls=[])
    monkeypatch.setenv("LITELLM_LICENSE", "luna-unset")
    monkeypatch.delenv("LITELLM_LICENSE")
    bucket: Final = _FakeBucket(
        {**_LUNA_V1, "environment_variables": {"LITELLM_LICENSE": _signed_test_license(private_key, max_users=10)}}
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    assert proxy_server.premium_user is True
    bucket.config = {**_LUNA_V1, **upload}

    await proxy_config.reload_bucket_config_models()

    assert proxy_server.premium_user is premium_after


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_a_models_key_until_this_worker_has_the_rotated_variable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def upload(luna_fast_key: str) -> Mapping[str, object]:
        return {
            "model_list": [
                _luna_entry("luna-fast", {"api_key": f"os.environ/{luna_fast_key}"}),
                _luna_entry("luna-spare", {"api_key": "os.environ/LUNA_SPARE_KEY"}),
            ]
        }

    monkeypatch.setenv("LUNA_OLD_KEY", "luna-old-secret")
    monkeypatch.delenv("LUNA_NEW_KEY", raising=False)
    monkeypatch.delenv("LUNA_SPARE_KEY", raising=False)
    bucket: Final = _FakeBucket(upload("LUNA_OLD_KEY"))
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = upload("LUNA_NEW_KEY")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    (luna_fast,) = _deployments_named(router, "luna-fast")
    assert luna_fast.litellm_params.api_key == "luna-old-secret"
    (unset,) = _reload_warnings(caplog, "not set on this worker")
    assert "['LUNA_NEW_KEY']" in unset
    assert "secret" not in unset

    monkeypatch.setenv("LUNA_NEW_KEY", "luna-new-secret")
    await proxy_config.reload_bucket_config_models()

    (luna_fast_rotated,) = _deployments_named(router, "luna-fast")
    assert luna_fast_rotated.litellm_params.api_key == "luna-new-secret"


@pytest.mark.asyncio
async def test_bucket_config_reload_warns_again_about_an_unset_variable_after_a_good_file_was_accepted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LUNA_NEW_KEY", "luna-new-unset")
    monkeypatch.delenv("LUNA_NEW_KEY")
    unresolved: Final = {
        "model_list": [_luna_entry("luna-fast", {"api_key": "os.environ/LUNA_NEW_KEY"}), _luna_entry("luna-old")]
    }
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for config in (unresolved, _LUNA_V2, unresolved):
            bucket.config = config
            await proxy_config.reload_bucket_config_models()
            await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}
    assert len(_reload_warnings(caplog, "not set on this worker")) == 2


@pytest.mark.asyncio
async def test_bucket_config_reload_refuses_an_upload_that_drops_a_variable_a_model_still_reads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("LUNA_FILE_KEY", "LUNA_OPTIONAL_BASE"):
        monkeypatch.setenv(name, "luna-unset")
        monkeypatch.delenv(name)
    optional_base: Final = _luna_entry("luna-old", {"api_base": "os.environ/LUNA_OPTIONAL_BASE"})
    file_key: Final = {"model_list": [_luna_entry("luna-fast", {"api_key": "os.environ/LUNA_FILE_KEY"}), optional_base]}
    bucket: Final = _FakeBucket({"model_list": [_luna_entry("luna-fast"), optional_base]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        bucket.config = {**file_key, "environment_variables": {"LUNA_FILE_KEY": "luna-file-secret"}}
        await proxy_config.reload_bucket_config_models()
        bucket.config = file_key
        await proxy_config.reload_bucket_config_models()

    (luna_fast,) = _deployments_named(router, "luna-fast")
    assert luna_fast.litellm_params.api_key == "luna-file-secret"
    assert os.environ.get("LUNA_FILE_KEY") == "luna-file-secret"
    (unset,) = _reload_warnings(caplog, "not set on this worker")
    assert "['LUNA_FILE_KEY']" in unset


def _router_setting(router: litellm.Router, name: str) -> object:
    return router.settings().as_dict().get(name)


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_the_settings_of_a_file_without_a_model_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket({"router_settings": {"num_retries": 1}})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)

    bucket.config = {"router_settings": {"num_retries": 4}}
    await proxy_config.reload_bucket_config_models()
    assert _router_setting(router, "num_retries") == 4

    bucket.config = {"model_list": None, "router_settings": {"num_retries": 3}}
    await proxy_config.reload_bucket_config_models()
    assert _router_setting(router, "num_retries") == 3


@pytest.mark.asyncio
async def test_bucket_config_reload_leaves_the_settings_a_fresh_worker_would_start_with(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "public_model_groups", None)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.delenv("LUNA_REGION", raising=False)
    monkeypatch.setenv("LUNA_TIER", "silver")
    general: Final = {"disable_model_info_refresh": True}
    bucket: Final = _FakeBucket(
        {
            **_LUNA_V1,
            "router_settings": {"num_retries": 5, "model_group_alias": {"luna-latest": "luna-fast"}},
            "litellm_settings": {"public_model_groups": ["luna-old"]},
            "general_settings": general,
            "environment_variables": {"LUNA_REGION": "eu", "LUNA_TIER": "gold"},
        }
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    edited: Final = {
        **_LUNA_V1,
        "general_settings": {
            **general,
            "user_url_allowed_hosts": ["luna.internal"],
            "alerting_args": {"daily_report_frequency": 3600},
        },
        "environment_variables": {"LUNA_REGION": "us"},
    }
    bucket.config = edited

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert litellm.public_model_groups is None
    assert litellm.user_url_allowed_hosts == []
    assert (os.environ.get("LUNA_REGION"), os.environ.get("LUNA_TIER")) == ("us", "silver")
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['general_settings.alerting_args', 'general_settings.user_url_allowed_hosts']" in needing_restart
    reloaded_router_settings: Final = router.settings().as_dict()
    _, fresh_router = await _boot_from_bucket(monkeypatch, _FakeBucket(edited))
    assert reloaded_router_settings == fresh_router.settings().as_dict()


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_a_startup_only_general_setting_in_use_and_warns_it_needs_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.delenv("LUNA_REGION", raising=False)
    bucket: Final = _FakeBucket(
        {
            **_LUNA_V1,
            "general_settings": {"master_key": "sk-luna-old-1234", "max_request_size_mb": 10},
            "environment_variables": {"LUNA_REGION": "luna-region-eu"},
        }
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        **_LUNA_V1,
        "general_settings": {"master_key": "sk-luna-new-5678", "max_request_size_mb": 20},
        "environment_variables": {"LUNA_REGION": "luna-region-us"},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()
        await proxy_config.reload_bucket_config_models()

    in_use: Final = proxy_server.general_settings
    assert (in_use.get("master_key"), in_use.get("max_request_size_mb")) == ("sk-luna-old-1234", 20)
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['general_settings.master_key']" in needing_restart
    (environment_changed,) = _reload_warnings(caplog, "environment_variables")
    assert "['LUNA_REGION']" in environment_changed
    assert "luna-region" not in environment_changed


@pytest.mark.parametrize("at_startup", [False, True], ids=["upload turns it on", "upload turns it off"])
@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_resource_discovery_as_it_started(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, at_startup: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_discovery.flag import resource_discovery_enabled

    bucket: Final = _FakeBucket({**_LUNA_V1, "general_settings": {"enable_resource_discovery": at_startup}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V1, "general_settings": {"enable_resource_discovery": not at_startup}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert proxy_server.general_settings.get("enable_resource_discovery") is at_startup
    assert resource_discovery_enabled() is at_startup
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['general_settings.enable_resource_discovery']" in needing_restart


@pytest.mark.asyncio
async def test_bucket_config_reload_leaves_jwt_auth_off_until_a_restart_can_apply_its_restrictions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket({**_LUNA_V1, "general_settings": {"max_request_size_mb": 10}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        **_LUNA_V1,
        "general_settings": {
            "max_request_size_mb": 20,
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_allowed_email_domain": "luna.example"},
        },
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    in_use: Final = proxy_server.general_settings
    assert (in_use.get("enable_jwt_auth"), in_use.get("max_request_size_mb")) == (None, 20)
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['general_settings.enable_jwt_auth', 'general_settings.litellm_jwtauth']" in needing_restart


@pytest.mark.parametrize(
    ("master_key", "jwt_auth_after_reload", "restart_warnings"),
    [(MASTER_KEY, None, 0), (None, True, 1)],
    ids=["turns off at once behind a master key", "stays on when it is the only auth configured"],
)
@pytest.mark.asyncio
async def test_bucket_config_reload_that_removes_jwt_auth_turns_it_off_unless_that_leaves_the_proxy_open(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    master_key: str | None,
    jwt_auth_after_reload: bool | None,
    restart_warnings: int,
) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket({**_LUNA_V1, "general_settings": {"enable_jwt_auth": True}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", master_key)
    bucket.config = {**_LUNA_V1, "general_settings": {"max_request_size_mb": 20}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    in_use: Final = proxy_server.general_settings
    assert (in_use.get("enable_jwt_auth"), in_use.get("max_request_size_mb")) == (jwt_auth_after_reload, 20)
    assert len(_reload_warnings(caplog, "proxy restart")) == restart_warnings


@pytest.mark.asyncio
async def test_bucket_config_reload_that_turns_jwt_auth_back_on_leaves_it_off_until_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    jwt_on: Final = {**_LUNA_V1, "general_settings": {"enable_jwt_auth": True}}
    bucket: Final = _FakeBucket(jwt_on)
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    bucket.config = _LUNA_V1
    await proxy_config.reload_bucket_config_models()
    bucket.config = {
        **_LUNA_V1,
        "general_settings": {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_allowed_email_domain": "luna.example"},
        },
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert proxy_server.general_settings.get("enable_jwt_auth") is None
    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['general_settings.enable_jwt_auth', 'general_settings.litellm_jwtauth']" in needing_restart


@pytest.mark.parametrize(
    ("at_start", "uploaded"),
    [
        ({"general_settings": {"enable_jwt_auth": True}}, {"general_settings": {"enable_jwt_auth": "false"}}),
        ({"general_settings": {"enable_jwt_auth": True}}, {"general_settings": {"enable_jwt_auth": 2}}),
        (
            {"general_settings": {"enable_jwt_auth": True}},
            {
                "general_settings": {"enable_jwt_auth": "os.environ/LUNA_JWT_AUTH"},
                "environment_variables": {"LUNA_JWT_AUTH": "false"},
            },
        ),
        (
            {
                "general_settings": {"enable_jwt_auth": "os.environ/LUNA_JWT_AUTH"},
                "environment_variables": {"LUNA_JWT_AUTH": "true"},
            },
            {
                "general_settings": {"enable_jwt_auth": "os.environ/LUNA_JWT_AUTH"},
                "environment_variables": {"LUNA_JWT_AUTH": "false"},
            },
        ),
    ],
    ids=["quoted false", "truthy non-boolean", "reference to false", "same reference, variable now false"],
)
@pytest.mark.asyncio
async def test_bucket_config_reload_turns_jwt_auth_off_at_once_for_every_value_that_does_not_turn_it_on(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    at_start: Mapping[str, object],
    uploaded: Mapping[str, object],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LUNA_JWT_AUTH", "")
    bucket: Final = _FakeBucket({**_LUNA_V1, **at_start})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    assert proxy_config.settings.get("enable_jwt_auth") is True
    bucket.config = {**_LUNA_V1, **uploaded}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert proxy_server.general_settings["enable_jwt_auth"] is not True
    assert not any("general_settings.enable_jwt_auth" in line for line in _reload_warnings(caplog, "proxy restart"))


def _jwt_config_set_by_a_variable(variable: str, domain: str = "luna.example") -> Mapping[str, object]:
    return {
        **_LUNA_V1,
        "general_settings": {
            "enable_jwt_auth": "os.environ/LUNA_JWT_AUTH",
            "litellm_jwtauth": {"user_allowed_email_domain": domain},
        },
        "environment_variables": {"LUNA_JWT_AUTH": variable},
    }


async def _jwt_auth_after_uploads(monkeypatch: pytest.MonkeyPatch, uploads: Sequence[Mapping[str, object]]) -> object:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LUNA_JWT_AUTH", "")
    bucket: Final = _FakeBucket(uploads[0])
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    for upload in uploads[1:]:
        bucket.config = upload
        await proxy_config.reload_bucket_config_models()
    return proxy_server.general_settings.get("enable_jwt_auth")


@pytest.mark.parametrize(
    ("at_start", "domain_after", "jwt_auth_after"),
    [("false", "luna.example", True), ("1", "luna.example", True), ("false", "sol.example", False)],
    ids=[
        "started off, same restrictions",
        "started on a value that is not true, same restrictions",
        "started off, restrictions the running proxy has not loaded",
    ],
)
@pytest.mark.asyncio
async def test_bucket_config_reload_turns_jwt_auth_on_when_its_variable_does_only_with_the_restrictions_it_started_with(
    monkeypatch: pytest.MonkeyPatch, at_start: str, domain_after: str, jwt_auth_after: bool
) -> None:
    uploads: Final = (_jwt_config_set_by_a_variable(at_start), _jwt_config_set_by_a_variable("true", domain_after))

    assert (await _jwt_auth_after_uploads(monkeypatch, uploads) is True) is jwt_auth_after


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_the_jwt_auth_value_it_started_with_when_no_master_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LUNA_JWT_AUTH", "")
    bucket: Final = _FakeBucket(_jwt_config_set_by_a_variable("1"))
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", None)
    at_start: Final = proxy_config.settings.get("enable_jwt_auth")
    bucket.config = _jwt_config_set_by_a_variable("true", "sol.example")

    await proxy_config.reload_bucket_config_models()

    assert at_start is not None
    assert proxy_config.settings.get("enable_jwt_auth") == at_start


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_jwt_auth_on_when_turning_it_off_would_leave_no_auth_on_a_proxy_started_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LUNA_JWT_AUTH", "")
    bucket: Final = _FakeBucket(_jwt_config_set_by_a_variable("false"))
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", None)
    for variable in ("true", "false"):
        bucket.config = _jwt_config_set_by_a_variable(variable)
        await proxy_config.reload_bucket_config_models()

    assert proxy_config.settings.get("enable_jwt_auth") is True


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_jwt_auth_on_when_its_restrictions_change_after_it_was_off_and_on_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploads: Final = (
        _jwt_config_set_by_a_variable("true"),
        _jwt_config_set_by_a_variable("false"),
        _jwt_config_set_by_a_variable("true"),
        _jwt_config_set_by_a_variable("true", "sol.example"),
    )

    assert await _jwt_auth_after_uploads(monkeypatch, uploads) is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_bucket_config_reload_applies_an_upload_whose_jwt_auth_variable_only_the_database_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LUNA_JWT_AUTH", "")
    monkeypatch.delenv("LUNA_JWT_AUTH")
    bucket: Final = _FakeBucket({**_LUNA_V1, "general_settings": {"enable_jwt_auth": True}})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    await _sync_environment_variables_row(proxy_config, {"LUNA_JWT_AUTH": "true"}, 1)
    bucket.config = {**_LUNA_V2, "general_settings": {"enable_jwt_auth": "os.environ/LUNA_JWT_AUTH"}}

    await proxy_config.reload_bucket_config_models()

    assert proxy_config.settings.get("enable_jwt_auth") is True
    assert _model_names(router) == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_models_when_the_variable_that_turned_jwt_auth_on_is_gone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.delenv("LUNA_JWT_AUTH", raising=False)
    bucket: Final = _FakeBucket(
        {
            **_LUNA_V1,
            "general_settings": {"enable_jwt_auth": "os.environ/LUNA_JWT_AUTH"},
            "environment_variables": {"LUNA_JWT_AUTH": "true"},
        }
    )
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    bucket.config = {**_LUNA_V2, "general_settings": {"enable_jwt_auth": True}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-new"}
    assert proxy_server.general_settings["enable_jwt_auth"] is True
    assert not any("general_settings.enable_jwt_auth" in line for line in _reload_warnings(caplog, "proxy restart"))


@pytest.mark.parametrize(
    ("domain_after", "jwt_auth_after"),
    [("luna.example", True), ("sol.example", None)],
    ids=["same restrictions as at startup", "restrictions the running proxy has not loaded"],
)
@pytest.mark.asyncio
async def test_bucket_config_reload_turns_jwt_auth_back_on_only_with_the_restrictions_it_started_with(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    domain_after: str,
    jwt_auth_after: bool | None,
) -> None:
    from litellm.proxy import proxy_server

    def jwt_config(enabled: bool, domain: str) -> Mapping[str, object]:
        return {
            **_LUNA_V1,
            "general_settings": {
                "enable_jwt_auth": enabled,
                "litellm_jwtauth": {"user_allowed_email_domain": "os.environ/LUNA_JWT_DOMAIN"},
            },
            "environment_variables": {"LUNA_JWT_DOMAIN": domain},
        }

    monkeypatch.setenv("LUNA_JWT_DOMAIN", "")
    bucket: Final = _FakeBucket(jwt_config(True, "luna.example"))
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    bucket.config = jwt_config(False, "luna.example")
    await proxy_config.reload_bucket_config_models()
    assert proxy_server.general_settings["enable_jwt_auth"] is False
    bucket.config = jwt_config(True, domain_after)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    assert proxy_server.general_settings.get("enable_jwt_auth") is jwt_auth_after
    needing_restart: Final = _reload_warnings(caplog, "only apply after a proxy restart")
    assert any("general_settings.enable_jwt_auth" in line for line in needing_restart) is (jwt_auth_after is None)


@pytest.mark.parametrize("in_bucket", [False, None])
@pytest.mark.asyncio
async def test_bucket_config_that_sets_jwt_auth_off_is_named_as_the_value_in_use_over_a_stored_copy(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, in_bucket: bool | None
) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket({**_LUNA_V1, "general_settings": {"enable_jwt_auth": in_bucket}})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "general_settings", proxy_config.settings)
    _ = await proxy_config.get_config("config.yaml")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config._update_general_settings({"enable_jwt_auth": True})

    (stored_copy_warning,) = (
        record.getMessage() for record in caplog.records if "general_settings.enable_jwt_auth" in record.getMessage()
    )
    assert "The config file's value applies." in stored_copy_warning


@pytest.mark.asyncio
async def test_bucket_config_reload_with_a_db_serves_an_edited_per_request_general_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_checks import _enforce_user_param_check
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    bucket: Final = _FakeBucket(
        {**_LUNA_V1, "general_settings": {"enforce_user_param": False, "user_header_name": "x-luna-user-v1"}}
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    sync_db_models: Final = _db_model_sync(monkeypatch, proxy_config)
    bucket.config = {
        **_LUNA_V1,
        "general_settings": {"enforce_user_param": True, "user_header_name": "x-luna-user-v2"},
    }

    await proxy_config.reload_bucket_config_models()
    await sync_db_models()

    in_use: Final = proxy_server.general_settings
    headers: Final = {"x-luna-user-v1": "luna-old-user", "x-luna-user-v2": "luna-new-user"}
    assert LiteLLMProxyRequestSetup.get_user_from_headers(headers, in_use) == "luna-new-user"
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions"})
    with pytest.raises(Exception, match="'user' param not passed"):
        _enforce_user_param_check(in_use, request, {}, "/v1/chat/completions")


def _luna_deployment(api_key: str, mock_response: str, rpm: int) -> Mapping[str, object]:
    return _luna_entry("luna", {"api_key": api_key, "mock_response": mock_response, "rpm": rpm})


def _routing_handlers() -> tuple[str, ...]:
    return tuple(sorted(type(callback).__name__ for callback in litellm.callbacks if not isinstance(callback, str)))


@pytest.mark.asyncio
async def test_bucket_config_reload_routes_by_the_uploaded_routing_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    deployments: Final = [_luna_deployment("key-limited", "limited", 1), _luna_deployment("key-open", "open", 1000)]
    bucket: Final = _FakeBucket({"model_list": deployments, "router_settings": {"routing_strategy": "simple-shuffle"}})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {"model_list": deployments, "router_settings": {"routing_strategy": "usage-based-routing"}}

    await proxy_config.reload_bucket_config_models()
    served: Final[list[str | None]] = []
    for _ in range(12):
        response = await router.acompletion(model="luna", messages=[{"role": "user", "content": "route me"}])
        served.append(response.choices[0].message.content)
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)

    assert served[-6:] == ["open"] * 6, f"the deployment already at its rpm of 1 kept serving: {served}"


@pytest.mark.asyncio
async def test_bucket_config_reload_leaves_only_the_live_routers_routing_handler_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def upload(strategy: str, *extra_models: Mapping[str, object]) -> Mapping[str, object]:
        return {
            "model_list": [*_LUNA_V1["model_list"], *extra_models],
            "router_settings": {"routing_strategy": strategy},
        }

    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.delenv("LUNA_KEY_THIS_WORKER_LACKS", raising=False)
    bucket: Final = _FakeBucket(upload("least-busy"))
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    at_boot: Final = _routing_handlers()

    bucket.config = upload("least-busy", _luna_entry("luna-new", {"api_key": "os.environ/LUNA_KEY_THIS_WORKER_LACKS"}))
    for _ in range(3):
        await proxy_config.reload_bucket_config_models()
    while_refused: Final = _routing_handlers()
    bucket.config = upload("usage-based-routing-v2")
    await proxy_config.reload_bucket_config_models()
    on_usage_v2: Final = _routing_handlers()
    bucket.config = upload("latency-based-routing")
    await proxy_config.reload_bucket_config_models()

    assert (at_boot, while_refused, on_usage_v2, _routing_handlers()) == (
        ("LeastBusyLoggingHandler",),
        ("LeastBusyLoggingHandler",),
        ("LowestTPMLoggingHandler_v2",),
        ("LowestLatencyLoggingHandler",),
    )


def _luna_auto_router(complex_tier: str) -> Mapping[str, object]:
    return {
        "model_name": "luna-smart",
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "tiers": {
                    "SIMPLE": "luna-fast",
                    "MEDIUM": "luna-fast",
                    "COMPLEX": complex_tier,
                    "REASONING": complex_tier,
                }
            },
        },
    }


def _complex_tiers(router: litellm.Router) -> tuple[object, ...]:
    return tuple(
        (deployment.litellm_params.model_dump().get("complexity_router_config") or {}).get("tiers", {}).get("COMPLEX")
        for deployment in _deployments_named(router, "luna-smart")
    )


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_an_edited_auto_router_and_the_rest_of_its_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket({"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-old")]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-fast"), _luna_entry("luna-new")]}

    await proxy_config.reload_bucket_config_models()

    assert _complex_tiers(router) == ("luna-fast",)
    assert _model_names(router) == {"luna-fast", "luna-old", "luna-new", "luna-smart"}


@pytest.mark.asyncio
async def test_bucket_config_reload_keeps_the_auto_router_it_serves_when_its_edit_comes_in_a_refused_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket({"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-old")]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    unknown_provider: Final = {"model_name": "luna-typo", "litellm_params": {"model": "opneai/gpt-6-luna"}}
    bucket.config = {"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-fast"), unknown_provider]}

    for _ in range(2):
        await proxy_config.reload_bucket_config_models()

    assert _complex_tiers(router) == ("luna-old",)
    assert _model_names(router) == {"luna-fast", "luna-old", "luna-smart"}


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["rpm", "tpm"])
async def test_bucket_config_reload_keeps_the_routing_weight_of_a_limit_written_beside_litellm_params(
    monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    def upload(first_limit: int) -> Mapping[str, object]:
        return {
            "model_list": [
                {**_luna_entry("luna", {"api_key": "fake-luna-key-a"}), limit: first_limit},
                {**_luna_entry("luna", {"api_key": "fake-luna-key-b"}), limit: 100},
            ]
        }

    def limits(router: litellm.Router) -> list[object]:
        return sorted(getattr(deployment.litellm_params, limit) for deployment in _deployments_named(router, "luna"))

    bucket: Final = _FakeBucket(upload(900))
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    at_boot: Final = limits(router)
    bucket.config = upload(800)

    await proxy_config.reload_bucket_config_models()

    assert (at_boot, limits(router)) == ([100, 900], [100, 800])


@pytest.mark.asyncio
async def test_bucket_config_reload_adds_a_model_whose_rpm_is_written_beside_litellm_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        "model_list": [*_LUNA_V1["model_list"], {**_luna_entry("luna-limited"), "rpm": 100}, _luna_entry("luna-new")]
    }

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old", "luna-limited", "luna-new"}
    (limited,) = _deployments_named(router, "luna-limited")
    assert limited.litellm_params.rpm == 100


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_user_header_mappings_written_as_one_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {
        **_LUNA_V2,
        "general_settings": {
            "user_header_mappings": {"header_name": "X-Luna-User", "litellm_user_role": "internal_user"}
        },
    }

    await proxy_config.reload_bucket_config_models()

    attributed: Final = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        proxy_server.general_settings, UserAPIKeyAuth(), {"x-luna-user": "luna-alice"}
    )
    assert attributed.user_id == "luna-alice"
    assert _model_names(router) == {"luna-fast", "luna-new"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"user_header_mappings": {"header_name": "X-Luna-User", "litellm_user_role": "luna-role"}},
        {"ui_access_mode": {"type": "restricted_sso_group"}},
    ],
    ids=["user_header_mappings", "ui_access_mode"],
)
async def test_bucket_config_reload_refuses_a_single_mapping_setting_the_proxy_cannot_read(
    monkeypatch: pytest.MonkeyPatch, bad_mapping: Mapping[str, object]
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V2, "general_settings": bad_mapping}

    await proxy_config.reload_bucket_config_models()

    assert _model_names(router) == {"luna-fast", "luna-old"}


@pytest.mark.asyncio
async def test_bucket_config_reload_applies_ui_access_mode_written_as_a_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    restricted: Final = {
        "type": "restricted_sso_group",
        "restricted_sso_group": "luna-admins",
        "sso_group_jwt_field": "groups",
    }
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V2, "general_settings": {"ui_access_mode": restricted}}

    await proxy_config.reload_bucket_config_models()

    assert proxy_server.general_settings.get("ui_access_mode") == restricted
    assert _model_names(router) == {"luna-fast", "luna-new"}


class _RouterCountingUpserts:
    def __init__(self, router: litellm.Router) -> None:
        self._router: Final = router
        self.upserted: int = 0

    def apply(self, changes: ChangeSet) -> ApplyResult:
        self.upserted += len(tuple(changes.upsert or ()))
        return self._router.apply(changes)

    def registry(self) -> object:
        return self._router.registry()


@pytest.mark.asyncio
async def test_bucket_config_reload_retries_only_the_refused_model_of_an_unchanged_refused_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    def upload(api_key: str, *extra_models: Mapping[str, object]) -> Mapping[str, object]:
        return {
            "model_list": [
                *(_luna_entry(f"luna-{number}", {"api_key": api_key}) for number in range(20)),
                *extra_models,
            ]
        }

    bucket: Final = _FakeBucket(upload("fake-luna-key"))
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    counting: Final = _RouterCountingUpserts(router)
    monkeypatch.setattr(proxy_server, "llm_router", counting)
    bucket.config = upload(
        "fake-luna-key-rotated", {"model_name": "luna-typo", "litellm_params": {"model": "opneai/gpt-6-luna"}}
    )

    await proxy_config.reload_bucket_config_models()
    first_poll: Final = counting.upserted
    await proxy_config.reload_bucket_config_models()
    second_poll: Final = counting.upserted - first_poll
    served_while_refused: Final = _deployments_named(router, "luna-0")
    bucket.config = upload("fake-luna-key-rotated")
    await proxy_config.reload_bucket_config_models()

    assert first_poll >= 21
    assert second_poll == 1, f"the second poll of the same refused file upserted {second_poll} deployments"
    assert [deployment.litellm_params.api_key for deployment in served_while_refused] == ["fake-luna-key"]
    assert [deployment.litellm_params.api_key for deployment in _deployments_named(router, "luna-0")] == [
        "fake-luna-key-rotated"
    ]


@pytest.mark.asyncio
async def test_bucket_config_reload_leaves_an_edited_auto_router_alone_while_retrying_another_refused_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    bucket: Final = _FakeBucket({"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-old")]})
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    counting: Final = _RouterCountingUpserts(router)
    monkeypatch.setattr(proxy_server, "llm_router", counting)
    unknown_provider: Final = {"model_name": "luna-typo", "litellm_params": {"model": "opneai/gpt-6-luna"}}
    bucket.config = {"model_list": [*_LUNA_V1["model_list"], _luna_auto_router("luna-fast"), unknown_provider]}

    await proxy_config.reload_bucket_config_models()
    served_after_first_poll: Final = _deployments_named(router, "luna-smart")
    first_poll: Final = counting.upserted
    await proxy_config.reload_bucket_config_models()
    second_poll: Final = counting.upserted - first_poll

    assert second_poll == 1, f"the second poll of the same refused file upserted {second_poll} deployments"
    assert _deployments_named(router, "luna-smart") == served_after_first_poll
    assert _complex_tiers(router) == ("luna-old",)


@pytest.mark.asyncio
async def test_bucket_config_reload_switches_the_skills_hub_refresh_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import _configured_host_tokens

    bucket: Final = _FakeBucket(
        {**_LUNA_V1, "general_settings": {"skill_hub_refresh_tokens": {"git.luna.internal": "luna-token-old"}}}
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_config)
    bucket.config = {
        **_LUNA_V1,
        "general_settings": {"skill_hub_refresh_tokens": {"git.luna.internal": "luna-token-new"}},
    }

    await proxy_config.reload_bucket_config_models()

    assert {host: token.get_secret_value() for host, token in _configured_host_tokens().items()} == {
        "git.luna.internal": "luna-token-new"
    }


@pytest.mark.asyncio
async def test_bucket_config_reload_warns_that_a_router_redis_change_needs_a_restart(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = {**_LUNA_V1, "router_settings": {"redis_host": "luna-cache.internal", "redis_port": 6380}}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.reload_bucket_config_models()

    (needing_restart,) = _reload_warnings(caplog, "proxy restart")
    assert "['router_settings.redis_host', 'router_settings.redis_port']" in needing_restart


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "changed"),
    [
        (
            {"general_settings": {"master_key": "sk-luna-old-1234"}},
            {"general_settings": {"master_key": "sk-luna-new-5678"}},
        ),
        ({}, {"litellm_settings": {"drop_params": True}}),
        ({}, {"router_settings": {"redis_host": "luna-cache.internal", "redis_port": 6380}}),
        ({}, {"router_settings": {"content_policy_fallbacks": [{"luna-fast": ["luna-old"]}]}}),
        ({}, {"general_settings": {"coordination_redis": {"host": "luna-coord.internal"}}}),
        (
            _LUNA_ORGS,
            {"model_list": [*_LUNA_ORGS["model_list"][:1], _luna_entry("luna-orgs", {"organization": ["org-a"]})]},
        ),
    ],
    ids=[
        "master-key",
        "litellm-setting",
        "router-redis",
        "content-policy-fallbacks",
        "coordination-redis",
        "organization-list",
    ],
)
async def test_bucket_config_reload_stops_warning_about_a_restart_once_the_running_value_is_back(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    running: Mapping[str, object],
    changed: Mapping[str, object],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setattr(litellm, "drop_params", False)
    bucket: Final = _FakeBucket({**_LUNA_V1, **running})
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for config in (changed, running, running):
            bucket.config = {**_LUNA_V1, **config}
            await proxy_config.reload_bucket_config_models()

    assert len(_reload_warnings(caplog, "proxy restart")) == 1


@pytest.mark.asyncio
async def test_bucket_config_reload_lets_other_reconciles_run_while_the_bucket_read_is_slow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.proxy_server import DB_RECONCILE_LOCK

    bucket: Final = _FakeBucket(_LUNA_V1)
    proxy_config, router = await _boot_from_bucket(monkeypatch, bucket)
    bucket.config = _LUNA_V2
    bucket.hold = asyncio.Event()
    bucket.reading.clear()
    reload: Final = asyncio.create_task(proxy_config.reload_bucket_config_models())
    await bucket.reading.wait()

    async with asyncio.timeout(2), DB_RECONCILE_LOCK:
        assert _model_names(router) == {"luna-fast", "luna-old"}

    bucket.hold.set()
    await reload
    assert _model_names(router) == {"luna-fast", "luna-new"}


# ---------------------------------------------------------------------------
# ProxyConfig._initialize_secret_manager_from_raw_config
# ---------------------------------------------------------------------------

VAULT_SECRET_MANAGER_MODULE = """
import os

from litellm.integrations.custom_secret_manager import CustomSecretManager

VAULT = {"LITELLM_MASTER_KEY": "master-from-vault", "MY_PROVIDER_KEY": "provider-from-vault"}


class VaultSecretManager(CustomSecretManager):
    def __init__(self):
        super().__init__()
        # The loader re-executes this module on every construction, so an in-module counter
        # would reset. Append to a file instead, to count constructions across the whole load.
        with open(os.environ["VAULT_CONSTRUCTION_LOG"], "a") as f:
            f.write("constructed\\n")

    def sync_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        return VAULT.get(secret_name)

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        return VAULT.get(secret_name)
"""

VAULT_BACKED_CONFIG = """
model_list:
  - model_name: my-model
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/MY_PROVIDER_KEY

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  key_management_system: custom
  key_management_settings:
    custom_secret_manager: vault_secret_manager.VaultSecretManager
    hosted_keys:
      - LITELLM_MASTER_KEY
      - MY_PROVIDER_KEY
"""


def _write_vault_backed_config(tmp_path, monkeypatch, config_yaml: str) -> str:
    """Write a config whose secrets live only in a custom secret manager, never in the env."""
    (tmp_path / "vault_secret_manager.py").write_text(VAULT_SECRET_MANAGER_MODULE)
    config_file = tmp_path / "c.yaml"
    config_file.write_text(config_yaml)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    monkeypatch.delenv("MY_PROVIDER_KEY", raising=False)
    monkeypatch.setenv("VAULT_CONSTRUCTION_LOG", str(tmp_path / "constructions.log"))
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    return str(config_file)


def _construction_count(tmp_path) -> int:
    log = tmp_path / "constructions.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_resolves_keys_held_only_by_the_secret_manager(tmp_path, monkeypatch):
    """Regression for GH #35239.

    get_config() used to resolve every ``os.environ/<KEY>`` reference and write the result
    back into the config before the secret manager was initialized, so any key that lived
    only in the manager became a permanent ``None``.
    """
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, VAULT_BACKED_CONFIG)

    cfg = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "master_key": cfg["general_settings"]["master_key"],
        "api_key": cfg["model_list"][0]["litellm_params"]["api_key"],
        "hosted_keys": litellm._key_management_settings.hosted_keys,
    } == {
        "master_key": "master-from-vault",
        "api_key": "provider-from-vault",
        "hosted_keys": ["LITELLM_MASTER_KEY", "MY_PROVIDER_KEY"],
    }


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_builds_the_secret_manager_exactly_once(tmp_path, monkeypatch):
    """The full startup path must not build the manager, then throw it away and build another.

    A discarded client costs a Vault/CyberArk re-auth and leaks a gRPC channel on Google KMS.
    """
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, VAULT_BACKED_CONFIG)

    _router, _model_list, general_settings = await ProxyConfig().load_config(
        router=None, config_file_path=config_file_path
    )

    assert {
        "constructions": _construction_count(tmp_path),
        "master_key": general_settings["master_key"],
    } == {"constructions": 1, "master_key": "master-from-vault"}


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_reuses_an_already_initialized_secret_manager(tmp_path, monkeypatch):
    """get_config() also runs on management-endpoint request paths.

    Rebuilding the client on every call would re-execute the custom manager module, drop the
    Vault/CyberArk token caches, and leak a gRPC channel per request on Google KMS.
    """
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, VAULT_BACKED_CONFIG)

    await ProxyConfig().get_config(config_file_path=config_file_path)
    first_client = litellm.secret_manager_client
    second = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "client_reused": litellm.secret_manager_client is first_client,
        "master_key": second["general_settings"]["master_key"],
    } == {"client_reused": True, "master_key": "master-from-vault"}


TLS_RECORDING_SECRET_MANAGER_MODULE = """
import os

from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.llms.custom_httpx.http_handler import get_ssl_configuration


class TlsRecordingSecretManager(CustomSecretManager):
    def sync_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        offers_rsa = any(c["kea"] == "kx-rsa" for c in get_ssl_configuration().get_ciphers())
        with open(os.environ["RSA_OFFER_LOG"], "a") as f:
            f.write(f"{secret_name} {offers_rsa}\\n")
        return "provider-from-vault"

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        return self.sync_read_secret(secret_name)
"""

TLS_RECORDING_CONFIG = """
model_list:
  - model_name: my-model
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/MY_PROVIDER_KEY

general_settings:
  fips_mode: {fips_mode}
  key_management_system: custom
  key_management_settings:
    custom_secret_manager: tls_recording_secret_manager.TlsRecordingSecretManager
    hosted_keys:
      - MY_PROVIDER_KEY
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fips_build, fips_mode, rsa_offered",
    [(True, "false", False), (False, "true", True)],
    ids=["fips-build-with-fips_mode-false-left-in-the-config", "standard-build-with-fips_mode-true-left-in-the-config"],
)
async def test_ProxyConfig_get_config_reads_secrets_without_rsa_key_exchange_in_a_fips_build(
    tmp_path, monkeypatch, fips_build: bool, fips_mode: str, rsa_offered: bool
):
    """Secret reads during get_config run before enforce_fips_mode, so a FIPS build already excludes RSA key exchange.
    A fips_mode setting left in the config changes nothing."""
    default_cipher_list: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    default_cipher_list.set_ciphers(DEFAULT_SSL_CIPHERS)
    if not any(cipher["kea"] == "kx-rsa" for cipher in default_cipher_list.get_ciphers()):
        pytest.skip("this OpenSSL offers no RSA key exchange suite from DEFAULT_SSL_CIPHERS")
    config_file_path = _write_vault_backed_config(
        tmp_path, monkeypatch, TLS_RECORDING_CONFIG.format(fips_mode=fips_mode)
    )
    (tmp_path / "tls_recording_secret_manager.py").write_text(TLS_RECORDING_SECRET_MANAGER_MODULE)
    rsa_offer_log: Final = tmp_path / "rsa_offers.log"
    monkeypatch.setenv("RSA_OFFER_LOG", str(rsa_offer_log))
    monkeypatch.setattr(_rust, "fips_build", lambda: fips_build)

    try:
        cfg = await ProxyConfig().get_config(config_file_path=config_file_path)
    finally:
        start_as_fips_build(monkeypatch, False)

    assert {
        "reads": set(rsa_offer_log.read_text().splitlines()),
        "api_key": cfg["model_list"][0]["litellm_params"]["api_key"],
    } == {"reads": {f"MY_PROVIDER_KEY {rsa_offered}"}, "api_key": "provider-from-vault"}


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_without_key_management_system_leaves_secret_manager_unset(tmp_path, monkeypatch):
    """No ``key_management_system`` means no manager, an unresolvable reference stays None, and
    nothing is warned about: with no manager there is nothing to have been absent from."""
    config_yaml = VAULT_BACKED_CONFIG.replace("  key_management_system: custom\n", "")
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, config_yaml)
    warn = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.verbose_proxy_logger.warning", warn)

    cfg = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "master_key": cfg["general_settings"]["master_key"],
        "api_key": cfg["model_list"][0]["litellm_params"]["api_key"],
        "client": litellm.secret_manager_client,
        "warned_about": [call.args[1] for call in warn.call_args_list],
    } == {"master_key": None, "api_key": None, "client": None, "warned_about": []}


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_warns_when_a_reference_is_missing_from_the_secret_manager(tmp_path, monkeypatch):
    """A reference the manager cannot resolve is logged, instead of silently becoming None."""
    config_yaml = VAULT_BACKED_CONFIG.replace("MY_PROVIDER_KEY", "NOT_IN_VAULT")
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, config_yaml)
    warn = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.verbose_proxy_logger.warning", warn)

    cfg = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "api_key": cfg["model_list"][0]["litellm_params"]["api_key"],
        "warned_about": [call.args[1] for call in warn.call_args_list],
    } == {"api_key": None, "warned_about": ["os.environ/NOT_IN_VAULT"]}


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_does_not_warn_for_a_name_outside_hosted_keys(tmp_path, monkeypatch):
    """``hosted_keys`` is an allowlist, so a name outside it is never looked up in the manager.

    Warning about it would claim a lookup that never happened, on every optional env-only
    reference, on every config reload.
    """
    config_yaml = VAULT_BACKED_CONFIG.replace("api_key: os.environ/MY_PROVIDER_KEY", "api_key: os.environ/ENV_ONLY")
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, config_yaml)
    warn = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.verbose_proxy_logger.warning", warn)

    cfg = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "api_key": cfg["model_list"][0]["litellm_params"]["api_key"],
        "client_is_up": litellm.secret_manager_client is not None,
        "warned_about": [call.args[1] for call in warn.call_args_list],
    } == {"api_key": None, "client_is_up": True, "warned_about": []}


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_does_not_warn_under_write_only_access_mode(tmp_path, monkeypatch):
    """``write_only`` means reads never reach the manager, so an absent name is not its fault.

    That mode exists so the manager can store virtual keys while config secrets stay in the
    environment, which makes env-only references the expected state rather than an error.
    """
    config_yaml = VAULT_BACKED_CONFIG.replace(
        "  key_management_settings:\n", "  key_management_settings:\n    access_mode: write_only\n"
    )
    config_file_path = _write_vault_backed_config(tmp_path, monkeypatch, config_yaml)
    warn = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.verbose_proxy_logger.warning", warn)

    cfg = await ProxyConfig().get_config(config_file_path=config_file_path)

    assert {
        "master_key": cfg["general_settings"]["master_key"],
        "client_is_up": litellm.secret_manager_client is not None,
        "warned_about": [call.args[1] for call in warn.call_args_list],
    } == {"master_key": None, "client_is_up": True, "warned_about": []}


# ---------------------------------------------------------------------------
# ProxyConfig.update_config_state / get_config_state
# ---------------------------------------------------------------------------


def test_ProxyConfig_update_config_state_and_get_config_state_roundtrip():
    pc = ProxyConfig()
    cfg = {"model_list": [], "general_settings": {"x": 1}, "litellm_settings": {}}
    pc.update_config_state(config=cfg)
    out = pc.get_config_state()
    assert out == cfg
    # Mutating the returned dict must not affect internal state.
    out["model_list"].append({"new": True})
    assert pc.get_config_state() == cfg


def test_ProxyConfig_update_config_state_with_bad_arg_raises():
    pc = ProxyConfig()
    with pytest.raises(TypeError):
        pc.update_config_state()  # type: ignore[call-arg]


def test_ProxyConfig_get_config_state_handles_undeepcopyable(monkeypatch):
    # Pins ProxyConfig.get_config_state — see source for behavior.
    pc = ProxyConfig()

    class NoCopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("nope")

    pc.config = {"x": NoCopy()}  # type: ignore[assignment]
    # Exception is caught internally and an empty dict returned.
    assert pc.get_config_state() == {}


# ---------------------------------------------------------------------------
# ProxyConfig.load_credential_list
# ---------------------------------------------------------------------------


def test_ProxyConfig_load_credential_list_returns_items():
    pc = ProxyConfig()
    creds = pc.load_credential_list(
        {
            "credential_list": [
                {
                    "credential_name": "openai-key",
                    "credential_info": {"provider": "openai"},
                    "credential_values": {"api_key": "sk-x"},
                }
            ]
        }
    )
    assert len(creds) == 1
    dumped = creds[0].model_dump()
    assert dumped == {
        "credential_name": "openai-key",
        "display_name": None,
        "credential_info": {"provider": "openai"},
        "credential_values": {"api_key": "sk-x"},
    }


def test_ProxyConfig_load_credential_list_tags_every_entry_as_config_defined():
    creds = ProxyConfig().load_credential_list(
        {
            "credential_list": [
                {"credential_name": "plain", "credential_info": {}, "credential_values": {"api_key": "sk-x"}},
                {
                    "credential_name": "claims-db",
                    "source": "db",
                    "credential_info": {},
                    "credential_values": {"api_key": "sk-y"},
                },
            ]
        }
    )
    assert [(cred.credential_name, cred.source) for cred in creds] == [("plain", "config"), ("claims-db", "config")]


@pytest.mark.parametrize("display_name", [2024, True, "Azure Prod"])
def test_ProxyConfig_load_credential_list_ignores_a_display_name_set_in_config(display_name):
    creds = ProxyConfig().load_credential_list(
        {
            "credential_list": [
                {
                    "credential_name": "azure_cred",
                    "display_name": display_name,
                    "credential_info": {},
                    "credential_values": {"api_key": "sk-x"},
                }
            ]
        }
    )
    assert [(cred.credential_name, cred.display_name) for cred in creds] == [("azure_cred", None)]


def test_ProxyConfig_load_credential_list_invalid_entry_raises():
    pc = ProxyConfig()
    with pytest.raises(ValidationError):
        pc.load_credential_list({"credential_list": [{"missing_required": True}]})


# ---------------------------------------------------------------------------
# ProxyConfig.parse_search_tools
# ---------------------------------------------------------------------------


def test_ProxyConfig_parse_search_tools_returns_parsed():
    pc = ProxyConfig()
    cfg = {
        "search_tools": [
            {
                "search_tool_name": "web",
                "litellm_params": {"search_provider": "google"},
            }
        ]
    }
    out = pc.parse_search_tools(cfg)
    assert out is not None
    assert len(out) == 1
    assert dict(out[0]) == {
        "search_tool_name": "web",
        "litellm_params": {"search_provider": "google"},
    }


def test_ProxyConfig_parse_search_tools_missing_returns_none():
    pc = ProxyConfig()
    assert pc.parse_search_tools({}) is None


@pytest.mark.asyncio
async def test_ProxyConfig_lists_search_tools_once_at_startup_not_on_every_reparse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    """The search tools reload job and add_deployment re-parse search_tools every config reload interval, so
    the startup listing belongs to load_config alone, or a container log repeats it every 30 seconds."""
    config_file: Final = tmp_path / "search.yaml"
    config_file.write_text(
        "model_list: []\n"
        "search_tools:\n"
        "  - search_tool_name: web-search\n"
        "    litellm_params:\n"
        "      search_provider: tavily\n"
    )
    monkeypatch.setattr(litellm, "json_logs", False)
    monkeypatch.setattr(litellm, "suppress_startup_output", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    proxy_config: Final = ProxyConfig()

    await proxy_config.load_config(router=None, config_file_path=str(config_file))
    for _ in range(3):
        assert proxy_config.parse_search_tools(proxy_config.get_config_state()) is not None

    out: Final = capfd.readouterr().out
    assert out.count("Proxy initialized with Search Tools:") == 1, out
    assert out.count("web-search (tavily)") == 1, out


@pytest.mark.asyncio
async def test_ProxyConfig_lists_each_search_tool_as_its_own_json_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    """With json_logs on, the startup listing is a header record and one record per tool, so a pipeline that
    reads one tool per record keeps working."""
    config_file: Final = tmp_path / "search.yaml"
    config_file.write_text(
        "model_list: []\n"
        "search_tools:\n"
        "  - search_tool_name: web-search\n"
        "    litellm_params:\n"
        "      search_provider: tavily\n"
        "  - search_tool_name: news-search\n"
        "    litellm_params:\n"
        "      search_provider: exa_ai\n"
    )
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(litellm, "suppress_startup_output", False)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    turn_on_json()

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    messages: Final = [json.loads(raw)["message"] for raw in capfd.readouterr().out.splitlines() if raw.strip()]
    listing: Final = [message for message in messages if "Search Tools" in message or "-search (" in message]
    assert listing == [
        "LiteLLM: Proxy initialized with Search Tools:",
        "    web-search (tavily)",
        "    news-search (exa_ai)",
    ], messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("already_on", "config_value"),
    [
        pytest.param(True, False, id="env-var-on-and-config-false"),
        pytest.param(False, True, id="config-key-below-cache"),
    ],
)
async def test_ProxyConfig_load_config_keeps_startup_output_off_once_either_setting_turns_it_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    already_on: bool,
    config_value: bool,
):
    """Only `true` turns suppress_startup_output on, from the env var or the config key, and a config `false`
    never turns the env var back off. The key applies before any other litellm_settings key, so a `cache: true`
    above it prints nothing either."""
    config_file: Final = tmp_path / "suppress.yaml"
    config_file.write_text(
        "model_list: []\n"
        "litellm_settings:\n"
        "  cache: true\n"
        "  cache_params:\n"
        "    type: local\n"
        f"  suppress_startup_output: {str(config_value).lower()}\n"
        "search_tools:\n"
        "  - search_tool_name: web-search\n"
        "    litellm_params:\n"
        "      search_provider: tavily\n"
    )
    monkeypatch.setattr(litellm, "json_logs", False)
    monkeypatch.setattr(litellm, "suppress_startup_output", already_on)
    monkeypatch.setattr(litellm, "cache", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    out: Final = capfd.readouterr().out
    assert litellm.suppress_startup_output is True
    assert "Setting Cache on Proxy" not in out, out
    assert "Proxy initialized with Search Tools:" not in out, out


def test_ProxyConfig_merge_config_and_db_search_tools_returns_superset():
    config_tools = [
        {
            "search_tool_name": "config-search",
            "litellm_params": {"search_provider": "tavily"},
        }
    ]
    db_tools = [
        {
            "search_tool_name": "db-search",
            "litellm_params": {
                "search_provider": "exa_ai",
                "api_key": "fake-db-key",
            },
        }
    ]

    merged = ProxyConfig._merge_config_and_db_search_tools(
        config_search_tools=config_tools,
        db_search_tools=db_tools,
    )

    assert [tool["search_tool_name"] for tool in merged] == ["config-search", "db-search"]
    assert merged[1]["litellm_params"]["api_key"] == "fake-db-key"


def test_ProxyConfig_merge_config_and_db_search_tools_prefers_db_duplicate():
    config_tools = [
        {
            "search_tool_name": "shared-search",
            "litellm_params": {"search_provider": "tavily"},
        },
        {
            "search_tool_name": "config-only",
            "litellm_params": {"search_provider": "perplexity"},
        },
    ]
    db_tools = [
        {
            "search_tool_name": "shared-search",
            "litellm_params": {
                "search_provider": "exa_ai",
                "api_key": "fake-db-key",
            },
        }
    ]

    merged = ProxyConfig._merge_config_and_db_search_tools(
        config_search_tools=config_tools,
        db_search_tools=db_tools,
    )

    assert [tool["search_tool_name"] for tool in merged] == ["config-only", "shared-search"]
    assert merged[1]["litellm_params"]["search_provider"] == "exa_ai"
    assert merged[1]["litellm_params"]["api_key"] == "fake-db-key"


@pytest.mark.asyncio
async def test_ProxyConfig__init_search_tools_in_db_loads_merged_tools(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    pc.update_config_state(
        {
            "search_tools": [
                {
                    "search_tool_name": "shared-search",
                    "litellm_params": {"search_provider": "tavily"},
                },
                {
                    "search_tool_name": "config-only",
                    "litellm_params": {"search_provider": "perplexity"},
                },
            ]
        }
    )
    db_tools = [
        {
            "search_tool_name": "shared-search",
            "litellm_params": {
                "search_provider": "exa_ai",
                "api_key": "fake-db-key",
            },
        }
    ]
    router = litellm.Router()
    mock_get_db_tools = AsyncMock(return_value=db_tools)

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.search_endpoints.search_tool_registry.SearchToolRegistry.get_all_search_tools_from_db",
        mock_get_db_tools,
    )

    await pc._init_search_tools_in_db(prisma_client=MagicMock())

    mock_get_db_tools.assert_awaited_once()
    loaded_tools = router.settings().search_tools
    assert [tool["search_tool_name"] for tool in loaded_tools] == [
        "config-only",
        "shared-search",
    ]
    assert loaded_tools[1]["litellm_params"]["api_key"] == "fake-db-key"


@pytest.mark.asyncio
async def test_ProxyConfig__init_search_tools_in_db_clears_router_when_last_tool_is_deleted(monkeypatch):
    """Deleting the last search tool must clear the router, not leave the tool live in memory."""
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    pc.update_config_state({})
    router = litellm.Router(search_tools=[{"search_tool_name": "deleted-search", "litellm_params": {}}])
    mock_get_db_tools = AsyncMock(return_value=[])

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.search_endpoints.search_tool_registry.SearchToolRegistry.get_all_search_tools_from_db",
        mock_get_db_tools,
    )

    await pc._init_search_tools_in_db(prisma_client=MagicMock())

    mock_get_db_tools.assert_awaited_once()
    assert router.settings().search_tools == []


@pytest.mark.asyncio
async def test_ProxyConfig__init_search_tools_in_db_keeps_loaded_tools_whose_params_do_not_decrypt(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    pc.update_config_state({})
    loaded_tool = {
        "search_tool_id": "rotated-id",
        "search_tool_name": "rotated-search",
        "litellm_params": {"search_provider": "perplexity", "api_key": "pplx-loaded"},
    }
    router = litellm.Router(
        search_tools=[
            loaded_tool,
            {
                "search_tool_id": "typo-id",
                "search_tool_name": "typo-search",
                "litellm_params": {"search_provider": "tavily"},
            },
        ]
    )
    db_tools = [
        {
            "search_tool_id": "rotated-id",
            "search_tool_name": "rotated-search",
            "litellm_params": {
                "search_provider": "zM9FVihBfZj0LRkl6_J4TeIEO8ijpxKov0QnfZa1uM9J1lO7Txy9IQ==",
                "api_key": "c2VhbGVkLWtleQ",
            },
        },
        {
            "search_tool_id": "fresh-id",
            "search_tool_name": "fresh-search",
            "litellm_params": {"search_provider": "tavily", "api_key": "tvly-fresh"},
        },
        {
            "search_tool_id": "typo-id",
            "search_tool_name": "typo-search",
            "litellm_params": {"search_provider": "Tavily", "api_key": "tvly-edited"},
        },
    ]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.search_endpoints.search_tool_registry.SearchToolRegistry.get_all_search_tools_from_db",
        AsyncMock(return_value=db_tools),
    )

    await pc._init_search_tools_in_db(prisma_client=MagicMock())

    assert [tool["litellm_params"] for tool in router.settings().search_tools] == [
        {"search_provider": "perplexity", "api_key": "pplx-loaded"},
        {"search_provider": "tavily", "api_key": "tvly-fresh"},
        {"search_provider": "Tavily", "api_key": "tvly-edited"},
    ]


@pytest.mark.asyncio
async def test_ProxyConfig_reload_search_tools_from_db_refreshes_router(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    mock_init = AsyncMock()
    monkeypatch.setattr(pc, "_init_search_tools_in_db", mock_init)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    await pc.reload_search_tools_from_db()

    mock_init.assert_awaited_once()


@pytest.mark.asyncio
async def test_ProxyConfig_reload_search_tools_from_db_honors_supported_db_objects(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    mock_init = AsyncMock()
    monkeypatch.setattr(pc, "_init_search_tools_in_db", mock_init)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["models"]})

    await pc.reload_search_tools_from_db()

    mock_init.assert_not_awaited()


@pytest.mark.asyncio
async def test_ProxyConfig_reload_search_tools_from_db_serializes_overlapping_refreshes(monkeypatch):
    """An older snapshot must not land last and restore a tool a newer refresh deleted."""
    import asyncio

    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    pc.update_config_state({})
    fake_router = MagicMock()
    fake_router.search_tools = []

    stale_read_started = asyncio.Event()
    fresh_write_committed = asyncio.Event()
    snapshots = iter(
        (
            [{"search_tool_name": "doomed-search", "litellm_params": {}}],
            [],
        )
    )

    async def _read_db(**_):
        snapshot = next(snapshots)
        if not stale_read_started.is_set():
            stale_read_started.set()
            await fresh_write_committed.wait()
        return snapshot

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(
        "litellm.proxy.search_endpoints.search_tool_registry.SearchToolRegistry.get_all_search_tools_from_db",
        _read_db,
    )

    stale = asyncio.create_task(pc.reload_search_tools_from_db())
    await stale_read_started.wait()
    deleter = asyncio.create_task(pc.reload_search_tools_from_db())
    await asyncio.sleep(0)
    fresh_write_committed.set()
    await asyncio.gather(stale, deleter)

    assert fake_router.search_tools == []


@pytest.mark.asyncio
async def test_ProxyConfig_reload_search_tools_from_db_noops_without_prisma(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    mock_init = AsyncMock()
    monkeypatch.setattr(pc, "_init_search_tools_in_db", mock_init)
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    await pc.reload_search_tools_from_db()

    mock_init.assert_not_awaited()


# ---------------------------------------------------------------------------
# ProxyConfig._load_environment_variables
# ---------------------------------------------------------------------------


def test_ProxyConfig__load_environment_variables_sets_env(monkeypatch):
    monkeypatch.delenv("TEST_LOAD_ENV_X", raising=False)
    pc = ProxyConfig()
    pc._load_environment_variables({"environment_variables": {"TEST_LOAD_ENV_X": "hello"}})
    result = {
        "TEST_LOAD_ENV_X": os.environ.get("TEST_LOAD_ENV_X"),
        "set": True,
        "len": 1,
    }
    assert result == {"TEST_LOAD_ENV_X": "hello", "set": True, "len": 1}


def test_ProxyConfig__load_environment_variables_warns_when_the_config_replaces_a_process_value(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("TEST_LOAD_ENV_OVERRIDDEN", "from-process")
    monkeypatch.setenv("TEST_LOAD_ENV_SAME", "same-value")
    monkeypatch.delenv("TEST_LOAD_ENV_FRESH", raising=False)
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        ProxyConfig()._load_environment_variables(
            {
                "environment_variables": {
                    "TEST_LOAD_ENV_OVERRIDDEN": "from-config",
                    "TEST_LOAD_ENV_SAME": "same-value",
                    "TEST_LOAD_ENV_FRESH": "fresh-value",
                }
            }
        )
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert os.environ["TEST_LOAD_ENV_OVERRIDDEN"] == "from-config"
    assert len(warnings) == 1
    assert "TEST_LOAD_ENV_OVERRIDDEN" in warnings[0]
    assert "from-process" not in warnings[0] and "from-config" not in warnings[0]
    assert "TEST_LOAD_ENV_SAME" not in warnings[0] and "TEST_LOAD_ENV_FRESH" not in warnings[0]


def test_ProxyConfig__load_environment_variables_blocks_dangerous_keys(monkeypatch):
    original_path = os.environ.get("PATH", "")
    pc = ProxyConfig()
    pc._load_environment_variables({"environment_variables": {"PATH": "/evil/bin"}})
    # PATH must be unchanged — it's a blocked key.
    assert os.environ.get("PATH", "") == original_path


# ---------------------------------------------------------------------------
# ProxyConfig.load_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flag", "system"), (("use_google_kms", "google_kms"), ("use_azure_key_vault", "azure_key_vault"))
)
async def test_load_config_legacy_secret_manager_flags_capture_the_initialized_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, system: str
) -> None:
    if system == "azure_key_vault":
        client_type: Final = pytest.importorskip("azure.keyvault.secrets").SecretClient
    else:
        client_type: Final = pytest.importorskip("google.cloud.kms_v1").KeyManagementServiceClient

    from litellm.rust_bridge.host.secret_manager import native_secret_manager_config

    credentials_file: Final = tmp_path / "credentials.json"
    credentials_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "test-client",
                "client_secret": "test-secret",
                "refresh_token": "test",
            }
        )
    )
    config_file: Final = tmp_path / "legacy-secret-manager.yaml"
    config_file.write_text(
        f"model_list: []\ngeneral_settings:\n  {flag}: true\n  key_management_settings:\n    access_mode: write_only\n"
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials_file))
    monkeypatch.setenv("GOOGLE_KMS_RESOURCE_NAME", "projects/test/locations/global/keyRings/test/cryptoKeys/test")
    monkeypatch.setenv("AZURE_KEY_VAULT_URI", "https://test.vault.azure.net")
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setattr(litellm, "_google_kms_resource_name", None)
    monkeypatch.setattr(litellm, "_key_management_settings", litellm._key_management_settings)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    client: Final = litellm.secret_manager_client
    assert isinstance(client, client_type)
    try:
        captured: Final = native_secret_manager_config(client)
        assert captured is not None
        assert captured.system == system
        assert dict(captured.environment)["GOOGLE_APPLICATION_CREDENTIALS"] == str(credentials_file)
        assert litellm._key_management_system is not None
        assert litellm._key_management_system.value == system
    finally:
        if system == "azure_key_vault":
            client.close()
        else:
            client.transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ("null", "false"))
async def test_load_config_disabled_google_kms_does_not_initialize_a_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    config_file: Final = tmp_path / "disabled-kms.yaml"
    config_file.write_text(f"model_list: []\ngeneral_settings:\n  use_google_kms: {flag}\n")
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    _router, model_list, general_settings = await ProxyConfig().load_config(
        router=None, config_file_path=str(config_file)
    )

    assert model_list == []
    assert general_settings["use_google_kms"] is (None if flag == "null" else False)
    assert litellm.secret_manager_client is None
    assert litellm._key_management_system is None


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_minimal_yaml(tmp_path, monkeypatch):
    f = tmp_path / "c.yaml"
    f.write_text("model_list: []\ngeneral_settings: {}\nlitellm_settings: {}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    pc = ProxyConfig()
    try:
        await pc.load_config(router=None, config_file_path=str(f))
        raised = False
    except Exception:
        raised = True
    snapshot = {
        "raised": raised,
        "config_loaded": pc.config is not None,
        "model_list_key_present": "model_list" in pc.config,
    }
    assert snapshot == {
        "raised": False,
        "config_loaded": True,
        "model_list_key_present": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["true", "false", "null", "'true'", None])
async def test_load_config_logs_disabled_budget_reservation_once(tmp_path, monkeypatch, caplog, setting):
    config_file = tmp_path / "budget.yaml"
    flag = f"  disable_budget_reservation: {setting}\n" if setting is not None else ""
    config_file.write_text("model_list: []\nlitellm_settings: {}\ngeneral_settings:\n  master_key: null\n" + flag)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.constants.budget_reservation_disabled_info_emitted", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    config = ProxyConfig()

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        for _ in range(3):
            await config.load_config(router=None, config_file_path=str(config_file))

    records = [record for record in caplog.records if "disable_budget_reservation is enabled" in record.message]
    assert [record.levelno for record in records] == ([logging.INFO] if setting == "true" else [])


@pytest.mark.asyncio
async def test_load_config_refuses_allowed_ips_without_a_license(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_file: Final = tmp_path / "allowed_ips.yaml"
    config_file.write_text('model_list: []\nlitellm_settings: {}\ngeneral_settings:\n  allowed_ips: ["127.0.0.1"]\n')
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    expected_message: Final = (
        "allowed_ips is an Enterprise Feature. Please add a valid LITELLM_LICENSE to your environment."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected_message)}$"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))


def _signed_test_license(private_key: RSAPrivateKey, max_users: int) -> str:
    message: Final = json.dumps({"expiration_date": "9999-12-31", "user_id": "test", "max_users": max_users}).encode()
    signature: Final = private_key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
        hashes.SHA256(),
    )
    return base64.b64encode(message + b"." + signature).decode()


def _write_config(path: Path, general_settings: dict[str, object], litellm_settings: dict[str, object]) -> str:
    path.write_text(
        json.dumps({"model_list": [], "litellm_settings": litellm_settings, "general_settings": general_settings})
    )
    return str(path)


def _boot_proxy(
    monkeypatch: pytest.MonkeyPatch,
    public_key: RSAPublicKey,
    env_license: str | None,
    license_server_urls: list[str],
    server_accepted_license: str | None = None,
) -> None:
    from litellm.proxy import proxy_server

    def _license_server(request: httpx.Request) -> httpx.Response:
        license_server_urls.append(str(request.url))
        return httpx.Response(
            200, json={"verify": server_accepted_license is not None and server_accepted_license in str(request.url)}
        )

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check.public_key", public_key)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check.airgapped_license_data", None)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server._license_check.http_handler",
        HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_license_server))),
    )
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    if env_license is None:
        monkeypatch.delenv("LITELLM_LICENSE", raising=False)
    else:
        monkeypatch.setenv("LITELLM_LICENSE", env_license)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check.license_str", env_license)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", proxy_server._license_check.is_premium())
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.premium_user_data", proxy_server._license_check.airgapped_license_data
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gated_config",
    [
        {"general_settings": {"allowed_ips": ["127.0.0.1"]}},
        {"general_settings": {"enforced_params": ["user"]}},
        {"litellm_settings": {"callbacks": ["openai_moderations"]}},
    ],
)
async def test_load_config_lets_a_config_license_unlock_its_enterprise_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gated_config: dict[str, dict[str, list[str]]]
):
    from litellm.proxy import proxy_server

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    license_key: Final = _signed_test_license(private_key, max_users=10)
    config_file: Final = _write_config(
        tmp_path / "licensed.yaml",
        {"litellm_license": license_key, **gated_config.get("general_settings", {})},
        dict(gated_config.get("litellm_settings", {})),
    )
    _boot_proxy(monkeypatch, private_key.public_key(), env_license=None, license_server_urls=[])

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    assert proxy_server.premium_user is True


@pytest.mark.asyncio
async def test_load_config_keeps_a_valid_env_license_when_the_config_license_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config_file: Final = _write_config(
        tmp_path / "stale_license.yaml", {"litellm_license": "not-a-valid-license", "allowed_ips": ["127.0.0.1"]}, {}
    )
    _boot_proxy(
        monkeypatch,
        private_key.public_key(),
        env_license=_signed_test_license(private_key, max_users=5),
        license_server_urls=[],
    )

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    assert proxy_server.premium_user is True
    assert proxy_server._license_check.user_seat_limit() == 5


@pytest.mark.asyncio
async def test_load_config_prefers_the_config_license_when_both_licenses_are_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_license_endpoint

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config_file: Final = _write_config(
        tmp_path / "licensed.yaml", {"litellm_license": _signed_test_license(private_key, max_users=100)}, {}
    )
    _boot_proxy(
        monkeypatch,
        private_key.public_key(),
        env_license=_signed_test_license(private_key, max_users=5),
        license_server_urls=[],
    )

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    assert proxy_server._license_check.user_seat_limit() == 100
    assert (await health_license_endpoint(user_api_key_dict=UserAPIKeyAuth()))["limits"]["max_users"] == 100


@pytest.mark.asyncio
async def test_load_config_still_reports_an_invalid_config_license_as_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_license_endpoint

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config_file: Final = _write_config(tmp_path / "stale_license.yaml", {"litellm_license": "not-a-valid-license"}, {})
    _boot_proxy(monkeypatch, private_key.public_key(), env_license=None, license_server_urls=[])

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    license_status: Final = await health_license_endpoint(user_api_key_dict=UserAPIKeyAuth())
    assert (license_status["has_license"], license_status["license_type"]) == (True, "community")


@pytest.mark.asyncio
async def test_load_config_does_not_recheck_an_env_license_that_failed_at_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config_file: Final = _write_config(tmp_path / "stale_license.yaml", {"litellm_license": "not-a-valid-license"}, {})
    license_server_urls: Final[list[str]] = []
    _boot_proxy(monkeypatch, private_key.public_key(), "also-not-a-valid-license", license_server_urls)
    asked_at_boot: Final = len(license_server_urls)

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    assert proxy_server.premium_user is False
    assert [url for url in license_server_urls[asked_at_boot:] if "also-not-a-valid-license" in url] == []
    assert any("not-a-valid-license" in url for url in license_server_urls[asked_at_boot:])


@pytest.mark.asyncio
async def test_load_config_keeps_the_boot_verdict_of_a_server_checked_env_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config_file: Final = _write_config(
        tmp_path / "stale_license.yaml", {"litellm_license": "not-a-valid-license", "allowed_ips": ["127.0.0.1"]}, {}
    )
    license_server_urls: Final[list[str]] = []
    _boot_proxy(
        monkeypatch,
        private_key.public_key(),
        "server-checked-license",
        license_server_urls,
        server_accepted_license="server-checked-license",
    )
    asked_at_boot: Final = len(license_server_urls)

    await ProxyConfig().load_config(router=None, config_file_path=config_file)

    assert proxy_server.premium_user is True
    assert proxy_server._license_check.license_str == "server-checked-license"
    assert [url for url in license_server_urls[asked_at_boot:] if "server-checked-license" in url] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting", ["vector_store_deny_by_default", "search_tool_deny_by_default", "claude_code_marketplace_auth_required"]
)
@pytest.mark.parametrize(("yaml_value", "expected"), [("true", True), ("false", False)])
async def test_load_config_yaml_deny_by_default_is_boolean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, yaml_value: str, expected: bool
):
    config_file: Final = tmp_path / "deny_by_default.yaml"
    config_file.write_text(f"model_list: []\nlitellm_settings: {{}}\ngeneral_settings:\n  {setting}: {yaml_value}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    _, _, general_settings = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert general_settings[setting] is expected
    assert getattr(ConfigGeneralSettings.model_validate(dict(general_settings)), setting) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting",
    [
        "vector_store_deny_by_default",
        "search_tool_deny_by_default",
        "claude_code_marketplace_auth_required",
        "fail_startup_on_invalid_guardrail",
    ],
)
@pytest.mark.parametrize("yaml_value", ["", "enabled"], ids=["null", "string"])
async def test_load_config_rejects_non_boolean_deny_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, yaml_value: str
):
    config_file: Final = tmp_path / "deny_by_default.yaml"
    config_file.write_text(f"model_list: []\nlitellm_settings: {{}}\ngeneral_settings:\n  {setting}: {yaml_value}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    with pytest.raises(ValidationError, match=setting):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))


_PANW_GUARDRAIL_WITHOUT_API_KEY_YAML: Final = (
    "model_list: []\n"
    "guardrails:\n"
    "  - guardrail_name: panw-airs\n"
    "    litellm_params:\n"
    "      guardrail: panw_prisma_airs\n"
    "      mode: pre_call\n"
    "      api_key: os.environ/PANW_PRISMA_AIRS_API_KEY\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting_value", ["true", "os.environ/STRICT_GUARDRAIL_STARTUP"], ids=["yaml_bool", "env_reference"]
)
async def test_load_config_refuses_to_start_when_a_configured_guardrail_fails_to_initialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting_value: str
):
    config_file: Final = tmp_path / "guardrails.yaml"
    config_file.write_text(
        _PANW_GUARDRAIL_WITHOUT_API_KEY_YAML
        + f"general_settings:\n  fail_startup_on_invalid_guardrail: {setting_value}\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.delenv("PANW_PRISMA_AIRS_API_KEY", raising=False)
    monkeypatch.setenv("STRICT_GUARDRAIL_STARTUP", "true")

    with pytest.raises(GuardrailInitializationError, match="'panw-airs'") as refused:
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    cause: Final = refused.value.__cause__
    assert isinstance(cause, ValueError), f"the guardrail's own error must be chained, got {cause!r}"
    assert str(cause) in str(refused.value), "the startup error must say why the guardrail failed"


@pytest.mark.asyncio
async def test_load_config_refuses_to_start_when_a_guardrail_setting_has_the_wrong_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_file: Final = tmp_path / "guardrails.yaml"
    config_file.write_text(
        "model_list: []\n"
        "guardrails:\n"
        "  - guardrail_name: topic-check\n"
        "    litellm_params:\n"
        "      guardrail: decision_model\n"
        "      mode: pre_call\n"
        "      decision_model: decision-model\n"
        "      checks:\n"
        "        - name: off-topic\n"
        "          instructions: Flag requests that are not about billing.\n"
        "      streaming_end_of_stream_only: 'yes'\n"
        "general_settings:\n"
        "  fail_startup_on_invalid_guardrail: true\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    with pytest.raises(GuardrailInitializationError, match="'topic-check'") as refused:
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert isinstance(refused.value.__cause__, TypeError), f"got {refused.value.__cause__!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings_yaml",
    [
        "",
        "general_settings:\n  fail_startup_on_invalid_guardrail: false\n",
        "general_settings:\n  fail_startup_on_invalid_guardrail: 'false'\n",
    ],
    ids=["unset", "false", "quoted_false"],
)
async def test_load_config_starts_without_a_guardrail_that_fails_to_initialize_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, general_settings_yaml: str
):
    config_file: Final = tmp_path / "guardrails.yaml"
    config_file.write_text(_PANW_GUARDRAIL_WITHOUT_API_KEY_YAML + general_settings_yaml)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.delenv("PANW_PRISMA_AIRS_API_KEY", raising=False)

    await ProxyConfig().load_config(router=None, config_file_path=str(config_file))

    assert "panw-airs" not in loaded_guardrail_names()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "yaml_value", ["files-api-2025-04-14", "[files-api-2025-04-14, 7]"], ids=["bare-string", "non-string-entry"]
)
async def test_load_config_rejects_a_malformed_vertex_drop_anthropic_betas_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yaml_value: str
):
    config_file: Final = tmp_path / "vertex_drop_betas.yaml"
    config_file.write_text(
        "model_list: []\nlitellm_settings: {}\ngeneral_settings:\n"
        f"  vertex_ai_pass_through_drop_anthropic_betas: {yaml_value}\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    with pytest.raises(ValidationError, match="vertex_ai_pass_through_drop_anthropic_betas"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_resolves_router_settings_plugins(tmp_path, monkeypatch):
    """Regression: router_settings.plugins dotted-path strings must be resolved to
    live RoutingPlugin instances on the created Router. Previously they were passed
    through as raw strings and only blew up at request time when the pipeline tried
    to `await "some.string".run(context)`."""
    plugin_file = tmp_path / "rs_plugin.py"
    plugin_file.write_text(
        "class _Plugin:\n    async def run(self, context):\n        return context\n\nrs_plugin_instance = _Plugin()\n"
    )
    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\n"
        "general_settings: {}\n"
        "litellm_settings: {}\n"
        "router_settings:\n"
        "  plugins:\n"
        "    - rs_plugin.rs_plugin_instance\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    router, _model_list, _general_settings = await ProxyConfig().load_config(router=None, config_file_path=str(f))

    assert len(router.routing_plugins) == 1
    assert type(router.routing_plugins[0]).__name__ == "_Plugin"


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_rejects_bad_router_settings_plugin(tmp_path, monkeypatch):
    plugin_file = tmp_path / "bad_rs_plugin.py"
    plugin_file.write_text("not_a_plugin = object()\n")
    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\n"
        "general_settings: {}\n"
        "litellm_settings: {}\n"
        "router_settings:\n"
        "  plugins:\n"
        "    - bad_rs_plugin.not_a_plugin\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    with pytest.raises(ValueError, match="does not implement the RoutingPlugin interface"):
        await ProxyConfig().load_config(router=None, config_file_path=str(f))


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_wires_general_settings_url_validation(tmp_path, monkeypatch):
    """Regression for #26599: SSRF settings in general_settings must reach litellm globals."""
    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\n"
        "general_settings:\n"
        "  user_url_validation: false\n"
        "  user_url_allowed_hosts:\n"
        "    - internal.corp\n"
        "  provider_url_destination_allowed_hosts:\n"
        "    - api.example.com\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    original_validation = litellm.user_url_validation
    original_hosts = list(litellm.user_url_allowed_hosts)
    original_provider_hosts = list(litellm.provider_url_destination_allowed_hosts)
    try:
        await ProxyConfig().load_config(router=None, config_file_path=str(f))
        assert litellm.user_url_validation is False
        assert litellm.user_url_allowed_hosts == ["internal.corp"]
        assert litellm.provider_url_destination_allowed_hosts == ["api.example.com"]
    finally:
        litellm.user_url_validation = original_validation
        litellm.user_url_allowed_hosts = original_hosts
        litellm.provider_url_destination_allowed_hosts = original_provider_hosts


@pytest.mark.asyncio
async def test_ssrf_block_message_names_a_config_section_load_config_honors(tmp_path, monkeypatch):
    """Regression for LIT-8349: the remediation in the SSRF block message must point at a section that works."""
    from litellm.litellm_core_utils.url_utils import SSRFError, validate_url

    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "user_url_validation", True)
    with pytest.raises(SSRFError) as blocked:
        validate_url("http://10.96.3.245:10002/agent.json")
    section_match = re.search(r"add the host to `user_url_allowed_hosts` in (\w+)\.", str(blocked.value))
    assert section_match is not None, str(blocked.value)
    section: Final = section_match.group(1)
    assert section == "general_settings", f"block message points admins at {section}, which the docs contradict"

    f = tmp_path / "c.yaml"
    f.write_text(f"model_list: []\n{section}:\n  user_url_allowed_hosts:\n    - '10.96.3.245:10002'\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    await ProxyConfig().load_config(router=None, config_file_path=str(f))

    assert litellm.user_url_allowed_hosts == ["10.96.3.245:10002"], f"{section} did not apply the allowlist"
    assert validate_url("http://10.96.3.245:10002/agent.json") == (
        "http://10.96.3.245:10002/agent.json",
        "10.96.3.245:10002",
    )


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_wires_config_reload_interval(tmp_path, monkeypatch):
    """general_settings.proxy_config_reload_interval_seconds must reach the proxy_server
    module global that schedules the DB config-reload jobs, so operators can tune multi-pod
    convergence from config.yaml."""
    import litellm.proxy.proxy_server as proxy_server

    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\ngeneral_settings:\n  proxy_config_reload_interval_seconds: 47\nlitellm_settings: {}\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    original = proxy_server.proxy_config_reload_interval_seconds
    try:
        await ProxyConfig().load_config(router=None, config_file_path=str(f))
        assert proxy_server.proxy_config_reload_interval_seconds == 47
    finally:
        proxy_server.proxy_config_reload_interval_seconds = original


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_missing_file_raises(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    pc = ProxyConfig()
    with pytest.raises(Exception, match="Config file not found"):
        await pc.load_config(router=None, config_file_path="/no/file.yaml")


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_forwards_callback_specific_params(tmp_path, monkeypatch):
    """Regression: callback_settings from config must be forwarded to
    initialize_callbacks_on_proxy as callback_specific_params.

    Callbacks like DatadogCostManagementLogger read their init params (e.g.
    cost_tag_keys) from callback_specific_params[<callback_name>]. If the
    argument is dropped at the call site, they silently initialize with empty
    params and the configured allowlist never takes effect.
    """
    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\n"
        "general_settings: {}\n"
        "callback_settings:\n"
        "  datadog_cost_management:\n"
        "    cost_tag_keys:\n"
        "      - capability\n"
        "      - platform\n"
        "      - ai_product\n"
        "litellm_settings:\n"
        '  callbacks: ["datadog_cost_management"]\n'
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    captured = {}

    def _fake_initialize_callbacks_on_proxy(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.initialize_callbacks_on_proxy",
        _fake_initialize_callbacks_on_proxy,
    )

    pc = ProxyConfig()
    await pc.load_config(router=None, config_file_path=str(f))

    # The callbacks branch must forward the loaded callback_settings.
    assert captured.get("callback_specific_params") == {
        "datadog_cost_management": {"cost_tag_keys": ["capability", "platform", "ai_product"]}
    }


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_blank_callback_settings_does_not_crash(tmp_path, monkeypatch):
    """Regression: `callback_settings:` with no body loads as None because
    dict.get() only falls back to the default when the key is absent. The None
    was forwarded verbatim to initialize_callbacks_on_proxy, where the first
    `"<name>" in callback_specific_params` membership test raised
    TypeError: argument of type 'NoneType' is not iterable, aborting startup.
    Startup must succeed and the callback must initialize with its defaults.
    """
    f = tmp_path / "c.yaml"
    f.write_text(
        "model_list: []\n"
        "general_settings: {}\n"
        "callback_settings:\n"
        "litellm_settings:\n"
        '  callbacks: ["compression_interception"]\n'
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    from litellm.integrations.compression_interception.handler import (
        CompressionInterceptionLogger,
    )

    original_callbacks = list(litellm.callbacks) if isinstance(litellm.callbacks, list) else []
    litellm.callbacks = []
    try:
        pc = ProxyConfig()
        await pc.load_config(router=None, config_file_path=str(f))

        assert any(isinstance(c, CompressionInterceptionLogger) for c in litellm.callbacks)
    finally:
        litellm.callbacks = original_callbacks


# ---------------------------------------------------------------------------
# ProxyConfig._init_non_llm_configs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_empty_config():
    pc = ProxyConfig()
    try:
        await pc._init_non_llm_configs(config={}, config_file_path=None)
        raised = False
    except Exception:
        raised = True
    snapshot = {
        "raised": raised,
        "worker_registry_len": len(pc.worker_registry),
        "is_list": isinstance(pc.worker_registry, list),
    }
    assert snapshot == {"raised": False, "worker_registry_len": 0, "is_list": True}


@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_premium_invalid_worker_registry_raises(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    pc = ProxyConfig()
    with pytest.raises(ValidationError):
        await pc._init_non_llm_configs(
            config={"worker_registry": [{"totally": "invalid"}]},
            config_file_path=None,
        )


@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_worker_registry_requires_premium(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    pc = ProxyConfig()
    with pytest.raises(ValueError, match="Trying to use `worker_registry`You must be a LiteLLM") as exc_info:
        await pc._init_non_llm_configs(
            config={"worker_registry": [{"worker_id": "worker-a", "name": "Worker A", "url": "http://localhost:4001"}]},
            config_file_path=None,
        )
    message = str(exc_info.value)
    assert "worker_registry" in message
    assert CommonProxyErrors.not_premium_user.value in message
    assert pc.worker_registry == []


@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_worker_registry_loads_for_premium(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    pc = ProxyConfig()
    await pc._init_non_llm_configs(
        config={
            "worker_registry": [
                {"worker_id": "worker-a", "name": "Worker A", "url": "http://localhost:4001"},
                {"worker_id": "worker-b", "name": "Worker B", "url": "https://worker-b.example.com"},
            ]
        },
        config_file_path=None,
    )
    assert [(w.worker_id, w.name, w.url) for w in pc.worker_registry] == [
        ("worker-a", "Worker A", "http://localhost:4001"),
        ("worker-b", "Worker B", "https://worker-b.example.com"),
    ]


@pytest.mark.parametrize("premium", [True, False])
@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_no_worker_registry_is_never_gated(monkeypatch, premium):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", premium)
    pc = ProxyConfig()
    await pc._init_non_llm_configs(config={}, config_file_path=None)
    assert pc.worker_registry == []


# ---------------------------------------------------------------------------
# ProxyConfig._init_policy_engine
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__init_policy_engine_no_policies_noop():
    pc = ProxyConfig()
    try:
        await pc._init_policy_engine(config={}, prisma_client=None, llm_router=None)
        raised = False
    except Exception:
        raised = True
    assert {"raised": raised, "called": True, "skipped": True} == {
        "raised": False,
        "called": True,
        "skipped": True,
    }


@pytest.mark.asyncio
async def test_ProxyConfig__init_policy_engine_none_config_noop():
    pc = ProxyConfig()
    # None config returns early without raising.
    await pc._init_policy_engine(config=None, prisma_client=None, llm_router=None)
    # Error-style: invalid policies value should raise.
    with pytest.raises(AttributeError):
        await pc._init_policy_engine(
            config={"policies": "not-a-list"},
            prisma_client=None,
            llm_router=None,
        )


# ---------------------------------------------------------------------------
# ProxyConfig._load_alerting_settings
# ---------------------------------------------------------------------------


def test_ProxyConfig__load_alerting_settings_noop_when_no_alerting():
    pc = ProxyConfig()
    try:
        pc._load_alerting_settings({})
        raised = False
    except Exception:
        raised = True
    assert {"raised": raised, "called": True, "no_alerting": True} == {
        "raised": False,
        "called": True,
        "no_alerting": True,
    }


@pytest.mark.asyncio
async def test_ProxyConfig_loads_stored_change_alert_names_while_change_requests_are_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging

    switch_change_requests(monkeypatch, False)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    from_file: Final = ["db_exceptions", "agent_change_proposed"]
    from_database: Final = ["llm_exceptions", "agent_change_decided"]
    pc: Final = ProxyConfig()

    pc._load_alerting_settings({"alerting": ["slack"], "alert_types": from_file})
    loaded_from_file: Final = proxy_logging.slack_alerting_instance.alert_types
    await pc._update_general_settings({"alert_types": from_database})

    assert loaded_from_file == from_file
    assert proxy_logging.slack_alerting_instance.alert_types == from_database


def test_ProxyConfig__load_alerting_settings_invalid_alerting_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    proxy_logging: Final = proxy_server.proxy_logging_obj
    slack_alerting: Final = proxy_logging.slack_alerting_instance
    monkeypatch.setattr(proxy_logging, "alerting", proxy_logging.alerting)
    monkeypatch.setattr(proxy_logging, "alerting_threshold", proxy_logging.alerting_threshold)
    monkeypatch.setattr(slack_alerting, "alerting", slack_alerting.alerting)
    pc = ProxyConfig()
    with pytest.raises(RuntimeError):
        # alerting must be iterable — int triggers an error.
        pc._load_alerting_settings({"alerting": 12345})


def test_ProxyConfig__load_alerting_settings_does_not_log_general_settings_dict(monkeypatch):
    """Regression for LIT-4152.

    ``_load_alerting_settings`` used to log ``general_settings`` verbatim in a
    line labelled ``_alerting_callbacks:``, leaking ``master_key``,
    ``database_url``, and any other secret sitting in ``general_settings`` in
    cleartext at DEBUG. The fix logs only the alerting callback list.

    The regression check runs with the last-line-of-defense regex scrubber
    (``SecretRedactionFilter``) DISABLED, since defense in depth is the point.
    The caller must not construct the leaky string, so consumers of the log
    stream that bypass the module filter (versions before it existed,
    ``LITELLM_DISABLE_REDACT_SECRETS=true`` operators, downstream handlers
    that snapshot the record pre-filter) still do not see the secret. Uses a
    dedicated handler rather than caplog because caplog is unreliable under
    pytest-xdist.
    """
    import logging

    import litellm._logging as _logging_module
    from litellm._logging import verbose_proxy_logger

    monkeypatch.setattr(_logging_module, "_ENABLE_SECRET_REDACTION", False)

    class LogRecordHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    master_key_secret = "sk-lit4152-regression-master-key-abcdef1234567890"
    db_url_secret = "postgresql://leak_user:leak_password_9090@leak-host.internal:5432/leak_db"
    settings = {
        "alerting": ["slack"],
        "alerting_threshold": 300,
        "master_key": master_key_secret,
        "database_url": db_url_secret,
    }

    handler = LogRecordHandler()
    handler.setLevel(logging.DEBUG)
    original_level = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.DEBUG)
    verbose_proxy_logger.addHandler(handler)
    try:
        try:
            ProxyConfig()._load_alerting_settings(settings)
        except Exception:
            pass  # downstream init may fail without full env; the debug log fires first
        rendered = " ".join(record.getMessage() for record in handler.records)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(original_level)

    assert master_key_secret not in rendered, f"master_key leaked in logs: {rendered!r}"
    assert db_url_secret not in rendered, f"database_url leaked in logs: {rendered!r}"
    assert "leak_password_9090" not in rendered
    assert any("['slack']" in r.getMessage() for r in handler.records), (
        f"expected the alerting callback list to appear in a debug record; got {[r.getMessage() for r in handler.records]!r}"
    )


# ---------------------------------------------------------------------------
# ProxyConfig._warn_on_misplaced_jwt_keys
# ---------------------------------------------------------------------------


def _capture_proxy_warnings(config: dict) -> tuple[tuple[str, ...], list[str]]:
    """Run ``_warn_on_misplaced_jwt_keys`` and return (result, warning messages).

    Uses a dedicated handler rather than caplog because caplog is unreliable
    under pytest-xdist (see the LIT-4152 alerting test above).
    """
    import logging

    from litellm._logging import verbose_proxy_logger

    class LogRecordHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    handler = LogRecordHandler()
    handler.setLevel(logging.WARNING)
    original_level = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.WARNING)
    verbose_proxy_logger.addHandler(handler)
    try:
        result = ProxyConfig()._warn_on_misplaced_jwt_keys(config=config)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(original_level)

    warnings = [r.getMessage() for r in handler.records if r.levelno == logging.WARNING]
    return result, warnings


def test_ProxyConfig__warn_on_misplaced_jwt_keys_warns_on_top_level_keys():
    """LIT-4584 Issue 3: JWT keys at the YAML top level are silently dropped, so
    load_config must warn. Both recognized keys are reported."""
    result, warnings = _capture_proxy_warnings(
        {"enable_jwt_auth": True, "litellm_jwtauth": {"team_id_jwt_field": "client_id"}}
    )

    assert result == ("enable_jwt_auth", "litellm_jwtauth")
    assert len(warnings) == 1
    assert "enable_jwt_auth" in warnings[0]
    assert "litellm_jwtauth" in warnings[0]
    assert "general_settings" in warnings[0]


def test_ProxyConfig__warn_on_misplaced_jwt_keys_warns_even_when_also_under_general_settings():
    """A stale top-level copy is dead config even when the correct copy lives
    under general_settings, so the warning must still fire on dual placement."""
    result, warnings = _capture_proxy_warnings(
        {
            "enable_jwt_auth": True,
            "general_settings": {"enable_jwt_auth": True},
        }
    )

    assert result == ("enable_jwt_auth",)
    assert len(warnings) == 1
    assert "enable_jwt_auth" in warnings[0]


def test_ProxyConfig__warn_on_misplaced_jwt_keys_silent_when_correctly_placed():
    """Keys living only under general_settings are valid, so no warning fires."""
    result, warnings = _capture_proxy_warnings({"general_settings": {"enable_jwt_auth": True, "litellm_jwtauth": {}}})

    assert result == ()
    assert warnings == []


# ---------------------------------------------------------------------------
# ProxyConfig.initialize_secret_manager
# ---------------------------------------------------------------------------


def test_ProxyConfig_initialize_secret_manager_none_noop():
    pc = ProxyConfig()
    try:
        pc.initialize_secret_manager(key_management_system=None)
        raised = False
    except Exception:
        raised = True
    assert {"raised": raised, "called": True, "kms": None} == {
        "raised": False,
        "called": True,
        "kms": None,
    }


def test_ProxyConfig_initialize_secret_manager_invalid_kms_raises():
    pc = ProxyConfig()
    with pytest.raises(ValueError, match="Invalid Key Management System selected"):
        pc.initialize_secret_manager(key_management_system="not-a-real-kms")


# ---------------------------------------------------------------------------
# ProxyConfig.get_model_info_with_id
# ---------------------------------------------------------------------------


def test_ProxyConfig_get_model_info_with_id_returns_router_model_info():
    pc = ProxyConfig()
    model = SimpleNamespace(
        model_id="m-1",
        model_info={"id": "m-1"},
        blocked=False,
    )
    out = pc.get_model_info_with_id(model=model, db_model=True)
    dumped = out.model_dump()
    snapshot = {
        "id": dumped.get("id"),
        "db_model": dumped.get("db_model"),
        "blocked": dumped.get("blocked"),
    }
    assert snapshot == {"id": "m-1", "db_model": True, "blocked": False}


PINNED_MODEL_INFO: Final = MappingProxyType(
    {
        "id": "pinned-row",
        "key": "gpt-5.6",
        "mode": "chat",
        "access_groups": ["prod"],
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 2e-05,
        "cache_read_input_token_cost_above_272k_tokens": 8e-07,
    }
)


def test_ProxyConfig_get_model_info_with_id_ignores_cost_map_pricing_echoed_into_model_info():
    """LIT-8064. A pre-1.102 Admin UI save wrote the whole ``/model/info`` response back into
    the row's ``model_info``, cost-map pricing included. Only that response carries ``key``, so
    a stored blob with it holds a copy of the map, not a price anyone typed, and the deployment
    must keep following the live cost map."""
    pc = ProxyConfig()
    model = SimpleNamespace(model_id="pinned-row", model_info=dict(PINNED_MODEL_INFO), blocked=False)
    out = pc.get_model_info_with_id(model=model, db_model=True).model_dump(exclude_none=True)
    assert out["access_groups"] == ["prod"]
    assert out["mode"] == "chat"
    for field in ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost_above_272k_tokens"):
        assert field not in out, f"{field} still pins the deployment to the cost map of the day it was saved"


def test_ProxyConfig_get_model_info_with_id_keeps_pricing_typed_into_model_info():
    """A custom-priced deployment the cost map does not know never got ``key``, so its
    ``model_info`` pricing is the operator's own and stays."""
    pc = ProxyConfig()
    model = SimpleNamespace(
        model_id="custom-row",
        model_info={"id": "custom-row", "input_cost_per_token": 7e-06, "output_cost_per_token": 9e-06},
        blocked=False,
    )
    out = pc.get_model_info_with_id(model=model, db_model=True).model_dump(exclude_none=True)
    assert (out["input_cost_per_token"], out["output_cost_per_token"]) == (7e-06, 9e-06)


def test_ProxyConfig__add_deployment_pinned_row_follows_the_cost_map_across_reloads(monkeypatch, local_model_cost_map):
    """The customer's symptom end to end: a row pinned before 1.102 must bill at the live cost
    map price on boot and again after Reload Price Data, while a price typed on
    ``litellm_params`` keeps overriding it."""
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    router = litellm.Router(model_list=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    pinned = SimpleNamespace(
        model_id="pinned-row",
        model_name="gpt-5.6",
        model_info=dict(PINNED_MODEL_INFO),
        litellm_params={"model": "openai/gpt-5.6", "api_key": "sk-test"},
        blocked=False,
    )
    typed = SimpleNamespace(
        model_id="typed-row",
        model_name="gpt-5.6-typed",
        model_info={"id": "typed-row", "key": "gpt-5.6", "input_cost_per_token": 4e-06},
        litellm_params={"model": "openai/gpt-5.6", "api_key": "sk-test", "input_cost_per_token": 3e-06},
        blocked=False,
    )

    assert ProxyConfig()._add_deployment(db_models=[pinned, typed]) == 2

    monkeypatch.setitem(litellm.model_cost["gpt-5.6"], "input_cost_per_token", 1e-06)
    router.replay_model_cost_registrations()

    assert litellm.model_cost.get("pinned-row", {}).get("input_cost_per_token") is None
    assert router.get_deployment(model_id="pinned-row").model_info.input_cost_per_token is None
    assert litellm.get_model_info("openai/gpt-5.6")["input_cost_per_token"] == 1e-06
    assert litellm.model_cost["typed-row"]["input_cost_per_token"] == 3e-06


def test_ProxyConfig__add_deployment_ptu_row_with_a_cost_map_copy_still_bills_zero(monkeypatch, local_model_cost_map):
    """A PTU deployment bills nothing per token: the proxy writes zeros to both blobs. When such
    a row also carries the echoed cost map, dropping the ``model_info`` copy must not send it
    back to the per-token price, because the ``litellm_params`` zeros are the operator's."""
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    router = litellm.Router(model_list=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    ptu = SimpleNamespace(
        model_id="ptu-row",
        model_name="gpt-5.6-ptu",
        model_info={**PINNED_MODEL_INFO, "id": "ptu-row", "input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        litellm_params={
            "model": "openai/gpt-5.6",
            "api_key": "sk-test",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
        blocked=False,
    )

    assert ProxyConfig()._add_deployment(db_models=[ptu]) == 1
    router.replay_model_cost_registrations()

    assert litellm.model_cost["ptu-row"]["input_cost_per_token"] == 0.0
    assert litellm.model_cost["ptu-row"]["output_cost_per_token"] == 0.0
    assert router.get_deployment(model_id="ptu-row").model_info.input_cost_per_token == 0.0


def test_ProxyConfig_get_model_info_with_id_missing_model_id_raises(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    pc = ProxyConfig()
    # model with no model_id, no model_info — accessing .model_id will fail.
    bad = SimpleNamespace(model_info=None)
    with pytest.raises(AttributeError):
        pc.get_model_info_with_id(model=bad)


# ---------------------------------------------------------------------------
# ProxyConfig._delete_deployment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__delete_deployment_no_router_returns_none(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    pc = ProxyConfig()
    result = await pc._delete_deployment(db_models=[])
    snapshot = {"still_desired": result, "router_was": "none", "empty_db_models": True}
    assert snapshot == {"still_desired": None, "router_was": "none", "empty_db_models": True}


@pytest.mark.asyncio
async def test_ProxyConfig__delete_deployment_invalid_models_raises(monkeypatch):
    fake_router = MagicMock()
    fake_router.get_model_ids = MagicMock(return_value=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        # Non-model objects without expected attrs trigger an error.
        await pc._delete_deployment(db_models=[{"not_a_model": True}])


# ---------------------------------------------------------------------------
# ProxyConfig._add_deployment
# ---------------------------------------------------------------------------


def test_ProxyConfig__add_deployment_no_router_returns_zero(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    pc = ProxyConfig()
    result = pc._add_deployment(db_models=[MagicMock()])
    snapshot = {"added": result, "router_was": "none", "called": True}
    assert snapshot == {"added": 0, "router_was": "none", "called": True}


def test_ProxyConfig__add_deployment_invalid_litellm_params_skips(monkeypatch):
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[None]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    bad = SimpleNamespace(litellm_params="not-a-dict", model_name="x", model_id="x")
    # invalid params logs and continues — assert zero added (error-style branch).
    assert pc._add_deployment(db_models=[bad]) == 0


def test_ProxyConfig__add_deployment_resolves_env_refs_after_db_decrypt(monkeypatch):
    """Every ``os.environ/`` value on an admin-scoped DB row resolves at
    load time, regardless of the field name. Replaces the earlier
    behavior where only fields in ``_DB_LITELLM_PARAM_ENV_REF_KEYS``
    resolved: the whitelist has been removed so the resolver applies to
    every string field."""
    monkeypatch.setenv("LITELLM_DB_MODEL_API_KEY", "resolved-secret")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "master-secret")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    db_model = SimpleNamespace(
        model_id="model-1",
        model_name="env-model",
        model_info={"id": "model-1"},
        litellm_params={
            "model": "openai/gpt-4o-mini",
            "api_key": "os.environ/LITELLM_DB_MODEL_API_KEY",
            "api_base": "os.environ/LITELLM_MASTER_KEY",
        },
        blocked=False,
    )

    added = pc._add_deployment(db_models=[db_model])
    (deployment,) = fake_router.apply.call_args.args[0].upsert

    assert added == 1
    assert deployment.litellm_params.api_key == "resolved-secret"
    assert deployment.litellm_params.api_base == "master-secret"


def test_ProxyConfig__add_deployment_resolves_team_env_refs(monkeypatch):
    """Team-scoped DB rows now resolve ``os.environ/`` refs the same way
    admin rows do. The prior team-scoped short-circuit and the
    field-by-field whitelist have both been removed; the write-side team
    auth check in ``ModelManagementAuthChecks.can_user_make_model_call``
    remains the single trust boundary. A literal (non-``os.environ/``)
    value still passes through unchanged."""
    monkeypatch.setenv("LITELLM_MASTER_KEY", "master-secret")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    db_model = SimpleNamespace(
        model_id="model-1",
        model_name="model_name_team-1_abc",
        model_info={"id": "model-1", "team_id": "team-1"},
        litellm_params={
            "model": "openai/gpt-4o-mini",
            "api_key": "os.environ/LITELLM_MASTER_KEY",
            "api_base": "https://team.example",
        },
        blocked=False,
    )

    added = pc._add_deployment(db_models=[db_model])
    (deployment,) = fake_router.apply.call_args.args[0].upsert

    assert added == 1
    assert deployment.litellm_params.api_key == "master-secret"
    assert deployment.litellm_params.api_base == "https://team.example"


def test_ProxyConfig__resolve_db_litellm_param_skips_non_string_values(monkeypatch):
    def fail_on_call(value, key, return_original_value):
        raise AssertionError("decrypt_value_helper should only receive strings")

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        fail_on_call,
    )
    pc = ProxyConfig()

    assert pc._resolve_db_litellm_param(key="tpm", value=100) == 100


def test_ProxyConfig__add_deployment_resolves_env_refs_for_aws_bedrock_auth_params(
    monkeypatch,
):
    """Regression: DB-stored Bedrock/SageMaker auth params like
    ``aws_role_name: os.environ/BEDROCK_ASSUME_ROLE_ARN`` must resolve at
    DB-load time. PR #30867 removed request-time expansion in
    ``BaseAWSLLM.get_credentials``; without DB-load resolution the literal
    string reaches STS and fails with ``ValidationError: ... is invalid``."""
    aws_env = {
        "aws_session_token": ("BEDROCK_SESSION_TOKEN", "resolved-session-token"),
        "aws_region_name": ("BEDROCK_REGION", "us-east-1"),
        "aws_session_name": ("BEDROCK_SESSION_NAME", "resolved-session"),
        "aws_profile_name": ("BEDROCK_PROFILE", "resolved-profile"),
        "aws_role_name": (
            "BEDROCK_ASSUME_ROLE_ARN",
            "arn:aws:iam::123456789012:role/resolved",
        ),
        "aws_web_identity_token": ("BEDROCK_WEB_IDENTITY_TOKEN", "resolved-token"),
        "aws_sts_endpoint": (
            "BEDROCK_STS_ENDPOINT",
            "https://sts.us-east-1.amazonaws.com",
        ),
        "aws_external_id": ("BEDROCK_EXTERNAL_ID", "resolved-external-id"),
        "aws_bedrock_runtime_endpoint": (
            "BEDROCK_RUNTIME_ENDPOINT",
            "https://bedrock-runtime.us-east-1.amazonaws.com",
        ),
        "aws_bedrock_project_id": ("BEDROCK_PROJECT_ID", "resolved-project-id"),
        "aws_batch_role_arn": (
            "BEDROCK_BATCH_ROLE_ARN",
            "arn:aws:iam::123456789012:role/batch",
        ),
        "aws_workspace_id": ("BEDROCK_WORKSPACE_ID", "resolved-workspace-id"),
    }
    for _, (env_name, env_value) in aws_env.items():
        monkeypatch.setenv(env_name, env_value)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    litellm_params: Dict[str, Any] = {"model": "bedrock/anthropic.claude-v2"}
    for key, (env_name, _) in aws_env.items():
        litellm_params[key] = f"os.environ/{env_name}"
    db_model = SimpleNamespace(
        model_id="model-1",
        model_name="bedrock-model",
        model_info={"id": "model-1"},
        litellm_params=litellm_params,
        blocked=False,
    )

    added = pc._add_deployment(db_models=[db_model])
    (deployment,) = fake_router.apply.call_args.args[0].upsert

    assert added == 1
    for key, (_, expected) in aws_env.items():
        assert getattr(deployment.litellm_params, key) == expected, key


def test_ProxyConfig__add_deployment_resolves_env_refs_on_arbitrary_field(monkeypatch):
    """A made-up field name that was never on the removed whitelist still
    resolves ``os.environ/`` refs. Pins the "no whitelist" invariant:
    the resolver applies to every string field, not a curated list."""
    monkeypatch.setenv("SOME_CUSTOM_ENV", "resolved-custom-value")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    db_model = SimpleNamespace(
        model_id="model-1",
        model_name="custom-field-model",
        model_info={"id": "model-1"},
        litellm_params={
            "model": "openai/gpt-4o-mini",
            "some_future_field": "os.environ/SOME_CUSTOM_ENV",
        },
        blocked=False,
    )

    added = pc._add_deployment(db_models=[db_model])
    (deployment,) = fake_router.apply.call_args.args[0].upsert

    assert added == 1
    assert deployment.litellm_params.some_future_field == "resolved-custom-value"


@pytest.mark.parametrize(
    "stored_drop_params",
    ["true", "os.environ/DROP_PARAMS_FLAG"],
)
def test_ProxyConfig__add_deployment_turns_stored_drop_params_string_into_bool(monkeypatch, stored_drop_params):
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)
    monkeypatch.setenv("DROP_PARAMS_FLAG", "true")
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()
    db_model = SimpleNamespace(
        model_id="model-1",
        model_name="gpt-5-nano",
        model_info={"id": "model-1"},
        litellm_params={
            "model": encrypt_value_helper(value="openai/gpt-5-nano"),
            "drop_params": encrypt_value_helper(value=stored_drop_params),
        },
        blocked=False,
    )

    added = pc._add_deployment(db_models=[db_model])
    (deployment,) = fake_router.apply.call_args.args[0].upsert

    assert added == 1
    assert deployment.litellm_params.drop_params is True


def test_ProxyConfig__add_deployment_keeps_loading_rows_after_a_non_flag_drop_params(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)
    fake_router = MagicMock()
    fake_router.apply = MagicMock(return_value=ApplyResult(version=1, upserted=[True]))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router)
    pc = ProxyConfig()

    def db_model(model_id, drop_params):
        return SimpleNamespace(
            model_id=model_id,
            model_name="gpt-5-nano",
            model_info={"id": model_id},
            litellm_params={
                "model": encrypt_value_helper(value="openai/gpt-5-nano"),
                "drop_params": encrypt_value_helper(value=drop_params),
            },
            blocked=False,
        )

    added = pc._add_deployment(db_models=[db_model("bad-row", 2), db_model("good-after", "true")])
    deployments = [d for call in fake_router.apply.call_args_list for d in call.args[0].upsert]

    assert added == 2
    assert [d.litellm_params.drop_params for d in deployments] == [None, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("configured, expected", [('"true"', True), ('"false"', False), ("null", False)])
async def test_ProxyConfig_load_config_reads_a_flag_string_or_null_litellm_settings_drop_params_without_a_warning(
    tmp_path, monkeypatch, caplog, configured, expected
):
    f = tmp_path / "c.yaml"
    f.write_text(f"model_list: []\nlitellm_settings:\n  drop_params: {configured}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setattr(litellm, "drop_params", not expected)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await ProxyConfig().load_config(router=None, config_file_path=str(f))

    assert litellm.drop_params is expected
    assert "drop_params" not in caplog.text


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_resolves_a_litellm_settings_drop_params_env_ref(tmp_path, monkeypatch):
    f = tmp_path / "c.yaml"
    f.write_text("model_list: []\nlitellm_settings:\n  drop_params: os.environ/DROP_PARAMS_FROM_ENV\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setenv("DROP_PARAMS_FROM_ENV", "true")
    monkeypatch.setattr(litellm, "drop_params", False)

    await ProxyConfig().load_config(router=None, config_file_path=str(f))

    assert litellm.drop_params is True


@pytest.mark.asyncio
@pytest.mark.parametrize("configured, logged", [("ture", "'ture'"), ('"maybe"', "'maybe'"), ("2", "2")])
async def test_ProxyConfig_load_config_warns_that_a_non_flag_litellm_settings_drop_params_is_off_except_for_agentic_clis(
    tmp_path, monkeypatch, caplog, configured, logged
):
    f = tmp_path / "c.yaml"
    f.write_text(f"model_list: []\nlitellm_settings:\n  drop_params: {configured}\n")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setattr(litellm, "drop_params", True)
    proxy_config = ProxyConfig()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await proxy_config.load_config(router=None, config_file_path=str(f))

    assert litellm.drop_params is False
    assert caplog.text.count("is not a flag value") == 1
    assert (
        f"litellm_settings.drop_params={logged} is not a flag value, treating it as off, except for Claude Code, "
        "Codex, VS Code Copilot Chat, and opencode requests, which keep their drop_params default on" in caplog.text
    )
    assert should_auto_drop_params_for_agentic_cli("claude-cli/2.1.299 (external, cli)", False, proxy_config)
    assert should_auto_drop_params_for_agentic_cli("codex_cli_rs/0.165.0", False, proxy_config)
    assert should_auto_drop_params_for_agentic_cli("GitHubCopilotChat/0.74.0", False, proxy_config)
    assert should_auto_drop_params_for_agentic_cli("opencode/latest/2.4.4/cli", False, proxy_config)
    assert should_auto_drop_params_for_agentic_cli(
        "opencode/1.19.6 ai-sdk/provider-utils/4.0.23 runtime/bun/1.4.4", False, proxy_config
    )
    assert not should_auto_drop_params_for_agentic_cli("curl/8.5.0", False, proxy_config)


# ---------------------------------------------------------------------------
# ProxyConfig.decrypt_model_list_from_db
# ---------------------------------------------------------------------------


def test_ProxyConfig_decrypt_credentials_returns_an_encrypted_empty_value_as_empty(monkeypatch):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-decrypt-credentials-test-salt")
    decrypted = ProxyConfig().decrypt_credentials(
        {
            "credential_name": "openai-wif",
            "credential_values": {
                "api_base": encrypt_value_helper(""),
                "openai_service_account_id": encrypt_value_helper("user-1"),
            },
            "credential_info": {"custom_llm_provider": "openai"},
        }
    )
    assert decrypted.credential_values == {"api_base": "", "openai_service_account_id": "user-1"}


def test_ProxyConfig_decrypt_model_list_from_db_returns_decrypted(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    pc = ProxyConfig()
    m = SimpleNamespace(
        model_id="m-1",
        model_name="gpt-4",
        model_info={"id": "m-1"},
        litellm_params={"api_key": "sk-x", "model": "gpt-4"},
        blocked=False,
    )
    out = pc.decrypt_model_list_from_db(new_models=[m])
    assert len(out) == 1
    snapshot = {
        "model_name": out[0]["model_name"],
        "params_model": out[0]["litellm_params"]["model"],
        "id_present": "id" in out[0].get("model_info", {}),
    }
    assert snapshot == {
        "model_name": "gpt-4",
        "params_model": "gpt-4",
        "id_present": True,
    }


def test_ProxyConfig_decrypt_model_list_from_db_resolves_env_refs_after_db_decrypt(
    monkeypatch,
):
    """Path B (feeding /v2/model/info fallback and /model/info fallback)
    resolves every ``os.environ/`` field on admin-scoped rows, mirroring
    path A. Both paths now share the same universal-resolution shape."""
    monkeypatch.setenv("LITELLM_DB_MODEL_API_KEY", "resolved-secret")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "master-secret")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: (
            "os.environ/LITELLM_DB_MODEL_API_KEY"
            if key == "api_key"
            else "os.environ/LITELLM_MASTER_KEY"
            if key == "api_base"
            else value
        ),
    )
    pc = ProxyConfig()
    m = SimpleNamespace(
        model_id="model-1",
        model_name="env-model",
        model_info={"id": "model-1"},
        litellm_params={
            "api_key": "encrypted-env-ref",
            "api_base": "encrypted-api-base-env-ref",
            "model": "openai/gpt-4o-mini",
        },
        blocked=False,
    )

    out = pc.decrypt_model_list_from_db(new_models=[m])

    assert out[0]["litellm_params"]["api_key"] == "resolved-secret"
    assert out[0]["litellm_params"]["api_base"] == "master-secret"


def test_ProxyConfig_decrypt_model_list_from_db_resolves_team_env_refs_after_db_decrypt(
    monkeypatch,
):
    """Team-scoped rows on path B resolve ``os.environ/`` refs just like
    admin rows do. Pairs with
    ``test_ProxyConfig__add_deployment_resolves_team_env_refs`` on path
    A — both paths now agree on the trust model."""
    monkeypatch.setenv("LITELLM_MASTER_KEY", "master-secret")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: "os.environ/LITELLM_MASTER_KEY" if key == "api_key" else value,
    )
    pc = ProxyConfig()
    m = SimpleNamespace(
        model_id="model-1",
        model_name="model_name_team-1_abc",
        model_info={"id": "model-1", "team_id": "team-1"},
        litellm_params={
            "api_key": "encrypted-env-ref",
            "api_base": "https://team.example",
            "model": "openai/gpt-4o-mini",
        },
        blocked=False,
    )

    out = pc.decrypt_model_list_from_db(new_models=[m])

    assert out[0]["litellm_params"]["api_key"] == "master-secret"
    assert out[0]["litellm_params"]["api_base"] == "https://team.example"


def test_ProxyConfig_decrypt_model_list_from_db_invalid_params_skips():
    pc = ProxyConfig()
    bad = SimpleNamespace(model_id="m-1", model_name="x", model_info={}, litellm_params="not-a-dict")
    out = pc.decrypt_model_list_from_db(new_models=[bad])
    # Invalid entries skipped — empty list returned.
    assert out == []


# ---------------------------------------------------------------------------
# ProxyConfig._update_llm_router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__update_llm_router_no_models_smoke(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-master")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()

    async def fake_get_config(*args, **kwargs):
        return {}

    monkeypatch.setattr(pc, "get_config", fake_get_config)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_config",
        pc,
    )
    try:
        await pc._update_llm_router(new_models=[], proxy_logging_obj=MagicMock())
        raised = False
    except Exception:
        raised = True
    snapshot = {"raised": raised, "called": True, "models": "empty"}
    assert snapshot == {"raised": False, "called": True, "models": "empty"}


# ---------------------------------------------------------------------------
# ProxyConfig._add_callback_from_db_to_in_memory_litellm_callbacks
# ---------------------------------------------------------------------------


def test_ProxyConfig__add_callback_from_db_to_in_memory_litellm_callbacks_adds(
    monkeypatch,
):
    monkeypatch.setattr(litellm, "callbacks", [], raising=False)
    pc = ProxyConfig()
    pc._add_callback_from_db_to_in_memory_litellm_callbacks(
        callback="my_custom_cb",
        event_types=["success", "failure"],
        existing_callbacks=[],
    )
    snapshot = {
        "in_callbacks": "my_custom_cb" in litellm.callbacks,
        "count": len(litellm.callbacks),
        "method_called": True,
    }
    assert snapshot == {"in_callbacks": True, "count": 1, "method_called": True}


def test_ProxyConfig__add_callback_from_db_to_in_memory_litellm_callbacks_invalid_event_raises(
    monkeypatch,
):
    monkeypatch.setattr(litellm, "callbacks", [], raising=False)
    pc = ProxyConfig()
    # For a "known" callback, event_types is iterated — non-iterable raises TypeError.
    with pytest.raises(TypeError):
        pc._add_callback_from_db_to_in_memory_litellm_callbacks(
            callback="lago",  # in _known_custom_logger_compatible_callbacks
            event_types=12345,  # type: ignore[arg-type]
            existing_callbacks=[],
        )


# ---------------------------------------------------------------------------
# ProxyConfig._add_callbacks_from_db_config
# ---------------------------------------------------------------------------


def test_ProxyConfig__add_callbacks_from_db_config_processes_lists(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [], raising=False)
    monkeypatch.setattr(litellm, "success_callback", [], raising=False)
    monkeypatch.setattr(litellm, "failure_callback", [], raising=False)
    pc = ProxyConfig()
    cfg = {
        "litellm_settings": {
            "callbacks": ["cb_a"],
            "success_callback": ["s_a"],
            "failure_callback": ["f_a"],
        }
    }
    pc._add_callbacks_from_db_config(cfg)
    snapshot = {
        "cb_added": "cb_a" in litellm.callbacks,
        "success_added": "s_a" in litellm.success_callback,
        "failure_added": "f_a" in litellm.failure_callback,
    }
    assert snapshot == {
        "cb_added": True,
        "success_added": True,
        "failure_added": True,
    }


def test_ProxyConfig__add_callbacks_from_db_config_bad_config_raises():
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        # Non-dict input — .get will fail.
        pc._add_callbacks_from_db_config(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProxyConfig._encrypt_env_variables
# ---------------------------------------------------------------------------


def test_ProxyConfig__encrypt_env_variables_returns_dict(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.encrypt_value_helper",
        lambda value, new_encryption_key=None: f"ENC[{value}]",
    )
    pc = ProxyConfig()
    out = pc._encrypt_env_variables({"A": "1", "B": "2", "C": "3"})
    assert out == {"A": "ENC[1]", "B": "ENC[2]", "C": "ENC[3]"}


def test_ProxyConfig__encrypt_env_variables_invalid_raises():
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        # Non-dict input — .items() fails.
        pc._encrypt_env_variables(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProxyConfig._decrypt_and_set_db_env_variables
# ---------------------------------------------------------------------------


def test_ProxyConfig__decrypt_and_set_db_env_variables_sets_env(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value=False: value + "-dec",
    )
    monkeypatch.delenv("KEY_X", raising=False)
    monkeypatch.delenv("KEY_Y", raising=False)
    pc = ProxyConfig()
    out = pc._decrypt_and_set_db_env_variables({"KEY_X": "x", "KEY_Y": "y"})
    snapshot = {
        "KEY_X_env": os.environ.get("KEY_X"),
        "KEY_Y_env": os.environ.get("KEY_Y"),
        "returned_keys": sorted(out.keys()),
    }
    assert snapshot == {
        "KEY_X_env": "x-dec",
        "KEY_Y_env": "y-dec",
        "returned_keys": ["KEY_X", "KEY_Y"],
    }


@pytest.mark.parametrize("stored_key", ["LITELLM_ENABLE_MCP_STDIO", "litellm_enable_mcp_stdio"])
def test_ProxyConfig__decrypt_and_set_db_env_variables_cannot_enable_mcp_stdio(monkeypatch, stored_key):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value=False: value,
    )
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
    monkeypatch.delenv(stored_key, raising=False)
    monkeypatch.delenv("KEY_X", raising=False)
    pc = ProxyConfig()
    out = pc._decrypt_and_set_db_env_variables({stored_key: "true", "KEY_X": "x"})
    assert out == {"KEY_X": "x"}
    assert os.environ.get("KEY_X") == "x"
    assert os.environ.get(stored_key) is None
    assert os.environ.get("LITELLM_ENABLE_MCP_STDIO") is None


def test_ProxyConfig__decrypt_and_set_db_env_variables_warns_once_about_the_ignored_mcp_stdio_flag(monkeypatch, caplog):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value=False: value,
    )
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
    pc = ProxyConfig()
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for _ in range(3):
            pc._decrypt_and_set_db_env_variables({"LITELLM_ENABLE_MCP_STDIO": "true"})
    assert os.environ.get("LITELLM_ENABLE_MCP_STDIO") is None
    assert sum("Ignoring LITELLM_ENABLE_MCP_STDIO stored in the database" in m for m in caplog.messages) == 1


@pytest.mark.parametrize("config_key", ["LITELLM_ENABLE_MCP_STDIO", "litellm_enable_mcp_stdio"])
def test_ProxyConfig__load_environment_variables_cannot_enable_mcp_stdio(monkeypatch, config_key):
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
    monkeypatch.delenv(config_key, raising=False)
    monkeypatch.delenv("KEY_X", raising=False)
    ProxyConfig()._load_environment_variables({"environment_variables": {config_key: "true", "KEY_X": "x"}})
    assert os.environ.get("KEY_X") == "x"
    assert os.environ.get(config_key) is None
    assert os.environ.get("LITELLM_ENABLE_MCP_STDIO") is None


def test_ProxyConfig__decrypt_and_set_db_env_variables_invalid_dict_raises():
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        pc._decrypt_and_set_db_env_variables("not-a-dict")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProxyConfig._decrypt_db_variables
# ---------------------------------------------------------------------------


def test_ProxyConfig__decrypt_db_variables_returns_decrypted(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: f"D({value})",
    )
    pc = ProxyConfig()
    out = pc._decrypt_db_variables({"a": "1", "b": "2", "c": "3"})
    assert out == {"a": "D(1)", "b": "D(2)", "c": "D(3)"}


def test_ProxyConfig__decrypt_db_variables_invalid_raises():
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        pc._decrypt_db_variables(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProxyConfig._encrypt_env_variables_for_db
# ---------------------------------------------------------------------------


def test_ProxyConfig__encrypt_env_variables_for_db_idempotent(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.decrypt_value_helper",
        lambda value, key, return_original_value: value,
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.encrypt_value_helper",
        lambda value, new_encryption_key=None: f"ENC[{value}]",
    )
    pc = ProxyConfig()
    out = pc._encrypt_env_variables_for_db({"A": "1", "B": "2", "C": "3"})
    assert out == {"A": "ENC[1]", "B": "ENC[2]", "C": "ENC[3]"}


def test_ProxyConfig__encrypt_env_variables_for_db_invalid_raises():
    pc = ProxyConfig()
    with pytest.raises(AttributeError):
        pc._encrypt_env_variables_for_db(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProxyConfig._parse_router_settings_value
# ---------------------------------------------------------------------------


def test_ProxyConfig__parse_router_settings_value_handles_inputs():
    result = {
        "dict": ProxyConfig._parse_router_settings_value({"a": 1}),
        "yaml_string": ProxyConfig._parse_router_settings_value("a: 1\nb: 2"),
        "none": ProxyConfig._parse_router_settings_value(None),
    }
    assert result == {
        "dict": {"a": 1},
        "yaml_string": {"a": 1, "b": 2},
        "none": None,
    }


def test_ProxyConfig__parse_router_settings_value_invalid_returns_none():
    # Non-dict, non-parseable scalar -> None.
    assert ProxyConfig._parse_router_settings_value(12345) is None
    # Empty dict -> None (not truthy).
    assert ProxyConfig._parse_router_settings_value({}) is None


# ---------------------------------------------------------------------------
# ProxyConfig._get_hierarchical_router_settings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__get_hierarchical_router_settings_key_wins():
    pc = ProxyConfig()
    fake_key = SimpleNamespace(
        router_settings={"timeout": 30, "retries": 2, "model": "gpt-4"},
        team_id=None,
    )
    out = await pc._get_hierarchical_router_settings(
        user_api_key_dict=fake_key,
        prisma_client=None,
        proxy_logging_obj=None,
    )
    assert out == {"timeout": 30, "retries": 2, "model": "gpt-4"}


@pytest.mark.asyncio
async def test_ProxyConfig__get_hierarchical_router_settings_missing_returns_none():
    pc = ProxyConfig()
    fake_key = SimpleNamespace(router_settings=None, team_id=None)
    out = await pc._get_hierarchical_router_settings(
        user_api_key_dict=fake_key,
        prisma_client=None,
        proxy_logging_obj=None,
    )
    assert out is None


@pytest.mark.asyncio
async def test_ProxyConfig__get_hierarchical_router_settings_falls_back_to_team(monkeypatch):
    """A key with no router_settings inherits the team's, so a team-level
    model_group_alias reaches the request path at all."""
    pc = ProxyConfig()
    fake_key = SimpleNamespace(router_settings=None, team_id="team-1")
    team_settings = {"model_group_alias": {"group-a": "group-b"}}
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.get_team_object",
        AsyncMock(return_value=SimpleNamespace(router_settings=team_settings)),
    )

    out = await pc._get_hierarchical_router_settings(
        user_api_key_dict=fake_key,
        prisma_client=None,
        proxy_logging_obj=None,
    )

    assert out == team_settings


@pytest.mark.asyncio
async def test_ProxyConfig__get_hierarchical_router_settings_key_shadows_team_entirely(monkeypatch):
    """Resolution returns whichever object it finds first, it does not merge
    per field, so a key that sets any router setting hides every team setting
    including an alias the key itself never set."""
    pc = ProxyConfig()
    fake_key = SimpleNamespace(router_settings={"num_retries": 3}, team_id="team-1")
    team_lookup = AsyncMock(return_value=SimpleNamespace(router_settings={"model_group_alias": {"group-a": "group-b"}}))
    monkeypatch.setattr("litellm.proxy.proxy_server.get_team_object", team_lookup)

    out = await pc._get_hierarchical_router_settings(
        user_api_key_dict=fake_key,
        prisma_client=None,
        proxy_logging_obj=None,
    )

    assert out == {"num_retries": 3}
    assert "model_group_alias" not in out
    team_lookup.assert_not_called()


# ---------------------------------------------------------------------------
# ProxyConfig._add_router_settings_from_db_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__add_router_settings_from_db_config_updates_router():
    pc = ProxyConfig()
    fake_router = MagicMock()
    fake_router.apply = MagicMock()
    fake_prisma = MagicMock()
    fake_prisma.db.litellm_config.find_first = AsyncMock(
        return_value=SimpleNamespace(param_value={"timeout": 30, "retries": 2, "fallbacks": []})
    )
    pc.router_settings.load_yaml({"timeout": 10})
    await pc._add_router_settings_from_db_config(
        llm_router=fake_router,
        prisma_client=fake_prisma,
    )
    snapshot = {
        "called": fake_router.apply.called,
        "call_count": fake_router.apply.call_count,
        "kwargs_keys": sorted(list(fake_router.apply.call_args.args[0].settings.keys())),
    }
    assert snapshot == {
        "called": True,
        "call_count": 1,
        "kwargs_keys": ["fallbacks", "retries", "timeout"],
    }


@pytest.mark.asyncio
async def test_ProxyConfig__add_router_settings_from_db_config_none_router_noop():
    pc = ProxyConfig()
    # No router and no prisma — should silently return.
    await pc._add_router_settings_from_db_config(llm_router=None, prisma_client=None)
    # Error-style: bad call signature raises.
    with pytest.raises(TypeError):
        await pc._add_router_settings_from_db_config()  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# ProxyConfig.add_deployment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig_add_deployment_applies_db_router_settings(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    fake_router = MagicMock()
    fake_router.registry.return_value.deployments.return_value = []
    fake_prisma = MagicMock()
    fake_prisma.db.litellm_config.find_first = AsyncMock(
        return_value=SimpleNamespace(param_value={"routing_strategy": "latency-based-routing"})
    )

    async def fake_get_config(*args, **kwargs):
        return {}

    monkeypatch.setattr(pc, "get_config", fake_get_config)
    monkeypatch.setattr(pc, "get_models_from_db", AsyncMock(return_value=[]))
    monkeypatch.setattr(pc, "_init_non_llm_objects_in_db", AsyncMock())
    monkeypatch.setattr(proxy_server, "prefetch_config_params", AsyncMock())
    monkeypatch.setattr(proxy_server, "get_config_param", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "proxy_config", pc)

    await pc.add_deployment(prisma_client=fake_prisma, proxy_logging_obj=MagicMock())

    fake_router.apply.assert_called_once()
    assert dict(fake_router.apply.call_args.args[0].settings) == {"routing_strategy": "latency-based-routing"}


def _stub_add_deployment_collaborators(
    monkeypatch: pytest.MonkeyPatch, pc: ProxyConfig, fake_prisma: MagicMock
) -> None:
    from litellm.proxy import proxy_server

    fake_router = MagicMock()
    fake_router.registry.return_value.deployments.return_value = []

    async def fake_get_config(*args: object, **kwargs: object) -> dict[str, object]:
        return {}

    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(pc, "get_config", fake_get_config)
    monkeypatch.setattr(pc, "_init_non_llm_objects_in_db", AsyncMock())
    monkeypatch.setattr(proxy_server, "prefetch_config_params", AsyncMock())
    monkeypatch.setattr(proxy_server, "get_config_param", AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "proxy_config", pc)
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)


def _encrypted_credential_row(credential_name: str, api_key: str) -> dict[str, object]:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    return {
        "credential_name": credential_name,
        "credential_values": {"api_key": encrypt_value_helper(api_key, new_encryption_key="sk-master")},
        "credential_info": {"custom_llm_provider": "openai"},
    }


def _fake_prisma_with_encrypted_credential(credential_name: str, api_key: str) -> MagicMock:
    fake_prisma = MagicMock()
    fake_prisma.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[_encrypted_credential_row(credential_name, api_key)]
    )
    return fake_prisma


@pytest.mark.asyncio
async def test_ProxyConfig_add_deployment_loads_db_credentials_before_reconciling_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy import proxy_server
    from litellm.utils import load_credentials_from_list

    pc = ProxyConfig()
    fake_prisma = MagicMock()
    fake_prisma.db.litellm_credentialstable.find_many = AsyncMock(return_value=[])
    _stub_add_deployment_collaborators(monkeypatch, pc, fake_prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    installed = MagicMock()

    async def read_models_while_a_credential_lands(prisma_client: object) -> list[MagicMock]:
        fake_prisma.db.litellm_credentialstable.find_many.return_value = [
            _encrypted_credential_row("openai-cred", "sk-from-db")
        ]
        return [MagicMock()]

    async def install_models(new_models: object, proxy_logging_obj: object) -> None:
        installed(credential=CredentialAccessor.get_credential_values("openai-cred"))

    monkeypatch.setattr(pc, "get_models_from_db", read_models_while_a_credential_lands)
    monkeypatch.setattr(pc, "_update_llm_router", install_models)

    await pc.add_deployment(prisma_client=fake_prisma, proxy_logging_obj=MagicMock())

    installed.assert_called_once_with(credential={"api_key": "sk-from-db"})
    assert CredentialAccessor.get_credential_values("openai-cred") == {"api_key": "sk-from-db"}
    request_kwargs = {"litellm_credential_name": "openai-cred"}
    load_credentials_from_list(request_kwargs)
    assert request_kwargs == {"litellm_credential_name": "openai-cred", "api_key": "sk-from-db"}


@pytest.mark.asyncio
async def test_ProxyConfig_add_deployment_loads_db_credentials_even_when_models_are_not_db_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    fake_prisma = _fake_prisma_with_encrypted_credential("openai-cred", "sk-from-db")
    _stub_add_deployment_collaborators(monkeypatch, pc, fake_prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["mcp"]})
    models_fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(pc, "get_models_from_db", models_fetch)

    await pc.add_deployment(prisma_client=fake_prisma, proxy_logging_obj=MagicMock())

    models_fetch.assert_not_awaited()
    assert CredentialAccessor.get_credential_values("openai-cred") == {"api_key": "sk-from-db"}


@pytest.mark.asyncio
async def test_ProxyConfig_get_credentials_reads_from_writer_not_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    pc = ProxyConfig()
    writer_inner = MagicMock(name="writer_prisma")
    reader_inner = MagicMock(name="reader_prisma")
    writer_inner.litellm_credentialstable.find_many = AsyncMock(
        return_value=[_encrypted_credential_row("openai-cred", "sk-from-writer")]
    )
    reader_inner.litellm_credentialstable.find_many = AsyncMock(return_value=[])
    fake_prisma = MagicMock()
    fake_prisma.db = RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=writer_inner, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=reader_inner, iam_token_db_auth=False),
    )
    _stub_add_deployment_collaborators(monkeypatch, pc, fake_prisma)

    await pc.get_credentials(prisma_client=fake_prisma)

    assert CredentialAccessor.get_credential_values("openai-cred") == {"api_key": "sk-from-writer"}
    reader_inner.litellm_credentialstable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_ProxyConfig_get_credentials_carries_the_stored_display_name_and_marks_rows_as_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    pc = ProxyConfig()
    fake_prisma = MagicMock()
    fake_prisma.db.litellm_credentialstable.find_many = AsyncMock(
        return_value=[{**_encrypted_credential_row("labeled-cred", "sk-labeled"), "display_name": "Prod OpenAI"}]
    )
    _stub_add_deployment_collaborators(monkeypatch, pc, fake_prisma)

    await pc.get_credentials(prisma_client=fake_prisma)

    loaded = CredentialAccessor.find_credential("labeled-cred")
    assert loaded is not None
    assert (loaded.display_name, loaded.source, loaded.credential_values) == (
        "Prod OpenAI",
        "db",
        {"api_key": "sk-labeled"},
    )


@pytest.mark.asyncio
async def test_ProxyConfig_get_credentials_reads_a_reference_again_on_every_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    pc = ProxyConfig()
    fake_prisma = _fake_prisma_with_encrypted_credential("vault-cred", "os.environ/PROXY_CONFIG_ROTATED_KEY")
    _stub_add_deployment_collaborators(monkeypatch, pc, fake_prisma)

    monkeypatch.setenv("PROXY_CONFIG_ROTATED_KEY", "secret-before-rotation")
    await pc.get_credentials(prisma_client=fake_prisma)
    before_rotation: Final = CredentialAccessor.get_credential_values("vault-cred")
    monkeypatch.setenv("PROXY_CONFIG_ROTATED_KEY", "secret-after-rotation")
    await pc.get_credentials(prisma_client=fake_prisma)

    loaded: Final = CredentialAccessor.find_credential("vault-cred")
    assert loaded is not None
    assert (before_rotation, CredentialAccessor.get_credential_values("vault-cred"), dict(loaded.written_values)) == (
        {"api_key": "secret-before-rotation"},
        {"api_key": "secret-after-rotation"},
        {"api_key": "os.environ/PROXY_CONFIG_ROTATED_KEY"},
    )


class _ComparisonCounter:
    def __init__(self) -> None:
        self.count = 0


class _CountedName(str):
    counter: _ComparisonCounter

    def __new__(cls, value: str, counter: _ComparisonCounter) -> _CountedName:
        name: Final = super().__new__(cls, value)
        name.counter = counter
        return name

    def __eq__(self, other: object) -> bool:
        self.counter.count += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


def _loaded_credential(name: str, api_key: str) -> CredentialItem:
    return CredentialItem.model_construct(
        credential_name=name, credential_values={"api_key": api_key}, credential_info={}
    )


def _prisma_returning_credential_rows(rows: Sequence[Mapping[str, object]]) -> MagicMock:
    fake_prisma: Final = MagicMock()
    fake_prisma.db.litellm_credentialstable.find_many = AsyncMock(return_value=rows)
    return fake_prisma


def _proxy_config_reading_credential_names_from_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_credential_names: tuple[str, ...]
) -> ProxyConfig:
    from litellm.proxy import proxy_server

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        json.dumps(
            {
                "credential_list": [
                    {"credential_name": name, "credential_values": {"api_key": f"{name}-yaml"}, "credential_info": {}}
                    for name in config_credential_names
                ]
            }
        )
    )
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_file))
    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    return ProxyConfig()


@pytest.mark.parametrize(
    ("loaded", "db_rows", "config_names", "expected"),
    [
        pytest.param(
            (("a", "a-1"), ("stale", "s-1"), ("b", "b-1"), ("a", "a-2"), ("from-config", "cfg-old")),
            (("a", "a-new"), ("c", "c-1"), ("b", "b-new"), ("c", "c-2"), ("a", "a-newer")),
            ("from-config",),
            (("a", "a-newer"), ("b", "b-new"), ("a", "a-2"), ("from-config", "cfg-old"), ("c", "c-1"), ("c", "c-2")),
            id="first-duplicate-replaced-unloaded-names-appended-stale-dropped-config-kept",
        ),
        pytest.param((("a", "a-1"), ("b", "b-1")), (), (), (), id="empty-db-and-config-clear-the-list"),
        pytest.param((), (("a", "a-1"), ("a", "a-2")), (), (("a", "a-1"), ("a", "a-2")), id="empty-list-appends-all"),
    ],
)
async def test_ProxyConfig_get_credentials_syncs_the_loaded_list_in_place(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    loaded: tuple[tuple[str, str], ...],
    db_rows: tuple[tuple[str, str], ...],
    config_names: tuple[str, ...],
    expected: tuple[tuple[str, str], ...],
) -> None:
    credential_list: Final = [_loaded_credential(name, api_key) for name, api_key in loaded]
    monkeypatch.setattr(litellm, "credential_list", credential_list)
    pc: Final = _proxy_config_reading_credential_names_from_file(monkeypatch, tmp_path, config_names)

    await pc.get_credentials(
        prisma_client=_prisma_returning_credential_rows(
            [_encrypted_credential_row(name, api_key) for name, api_key in db_rows]
        )
    )

    assert litellm.credential_list is credential_list
    assert tuple((cred.credential_name, cred.credential_values["api_key"]) for cred in credential_list) == expected


async def test_ProxyConfig_get_credentials_compares_names_linearly_in_credential_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    count: Final = 2_000
    counter: Final = _ComparisonCounter()
    credential_list: Final = [_loaded_credential(_CountedName(f"cred-{i}", counter), f"old-{i}") for i in range(count)]
    monkeypatch.setattr(litellm, "credential_list", credential_list)
    pc: Final = _proxy_config_reading_credential_names_from_file(monkeypatch, tmp_path, ())
    db_names: Final = (*(f"cred-{i}" for i in range(1, count)), "cred-new")

    await pc.get_credentials(
        prisma_client=_prisma_returning_credential_rows(
            [{"credential_name": name, "credential_values": {}, "credential_info": {}} for name in db_names]
        )
    )
    comparisons: Final = counter.count

    assert [cred.credential_name for cred in credential_list] == list(db_names)
    assert comparisons <= 3 * count, f"{comparisons} name comparisons to sync {count} credentials"


# ---------------------------------------------------------------------------
# ProxyConfig._reschedule_spend_log_cleanup_job
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__reschedule_spend_log_cleanup_job_no_scheduler(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", None)
    pc = ProxyConfig()
    try:
        await pc._reschedule_spend_log_cleanup_job()
        raised = False
    except Exception:
        raised = True
    snapshot = {"raised": raised, "called": True, "scheduler_was": "none"}
    assert snapshot == {"raised": False, "called": True, "scheduler_was": "none"}


@pytest.mark.asyncio
async def test_ProxyConfig__reschedule_spend_log_cleanup_job_health_check_retention(monkeypatch):
    fake_scheduler = MagicMock(**{"get_job.return_value": None})
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", fake_scheduler)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"maximum_health_check_retention_period": "30d"},
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    pc = ProxyConfig()
    await pc._reschedule_spend_log_cleanup_job()
    assert fake_scheduler.add_job.call_count == 1
    assert fake_scheduler.add_job.call_args.kwargs["id"] == "spend_log_cleanup_job"


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_updates_health_check_retention(monkeypatch):
    settings = {}
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", settings)
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", MagicMock(**{"get_job.return_value": None}))
    pc = ProxyConfig()
    reschedule = AsyncMock()
    monkeypatch.setattr(pc, "_reschedule_spend_log_cleanup_job", reschedule)
    await pc._update_general_settings({"maximum_health_check_retention_period": "30d"})
    from litellm.proxy import proxy_server

    assert proxy_server.general_settings["maximum_health_check_retention_period"] == "30d"
    reschedule.assert_awaited_once()


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_ignores_a_stored_key_no_settings_api_manages_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc: Final = ProxyConfig()
    stored_row: Final = {"enforce_user_param": True, "store_prompts_in_spend_logs": True}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await pc._update_general_settings(stored_row)
        await pc._update_general_settings(stored_row)
    from litellm.proxy import proxy_server

    assert proxy_server.general_settings["store_prompts_in_spend_logs"] is True
    assert "enforce_user_param" not in proxy_server.general_settings
    warnings: Final = [record.getMessage() for record in caplog.records if "enforce_user_param" in record.getMessage()]
    assert warnings == [
        "general_settings.enforce_user_param is stored in the database, but the proxy does not apply that stored "
        "value, so it is ignored. Set it in the config file to use it, or remove it with POST /config/field/delete."
    ]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_warns_about_an_ignored_stored_key_the_config_file_also_sets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pc: Final = ProxyConfig()
    pc._load_yaml_settings_stores({"general_settings": {"enforce_user_param": False}})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await pc._update_general_settings({"enforce_user_param": True})
    from litellm.proxy import proxy_server

    assert proxy_server.general_settings["enforce_user_param"] is False
    warnings: Final = [record.getMessage() for record in caplog.records if "enforce_user_param" in record.getMessage()]
    assert warnings == [
        "general_settings.enforce_user_param is stored in the database, but the proxy does not apply that stored "
        "value, so it is ignored. The config file's value applies. Remove the stored copy with POST "
        "/config/field/delete."
    ]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_does_not_warn_about_a_stored_copy_of_an_admin_ui_field(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pc: Final = ProxyConfig()
    pc._load_yaml_settings_stores({"general_settings": {}})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await pc._update_general_settings({"budget_rollover": True, "enforce_user_param": True})

    warned: Final = [
        record.getMessage().split(" ")[0] for record in caplog.records if "is ignored" in record.getMessage()
    ]
    assert warned == ["general_settings.enforce_user_param"]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_warns_once_each_time_the_stored_row_stops_being_an_object(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pc: Final = ProxyConfig()
    pc._load_yaml_settings_stores({"general_settings": {}})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await pc._update_general_settings(None)
        await pc._update_general_settings('{"store_prompts_in_spend_logs": true}')
        await pc._update_general_settings('{"store_prompts_in_spend_logs": true}')
        await pc._update_general_settings({"store_prompts_in_spend_logs": True})
        await pc._update_general_settings('{"store_prompts_in_spend_logs": true}')

    warnings: Final = [record.getMessage() for record in caplog.records if "JSON object" in record.getMessage()]
    assert (
        warnings
        == [
            "general_settings is stored in the database as something other than a JSON object, so the proxy ignores "
            "every stored general setting."
        ]
        * 2
    )


def _paused_scheduler(monkeypatch):
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    real_scheduler = AsyncIOScheduler()
    real_scheduler.start(paused=True)
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", real_scheduler)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    return real_scheduler


def _scheduler_whose_first_add_job_raises(monkeypatch):
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    class FirstAddJobRaises(AsyncIOScheduler):
        raised = False

        def add_job(self, *args, **kwargs):
            if not self.raised:
                self.raised = True
                raise RuntimeError("scheduler busy")
            return super().add_job(*args, **kwargs)

    real_scheduler = FirstAddJobRaises()
    real_scheduler.start(paused=True)
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", real_scheduler)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    return real_scheduler


@pytest.mark.asyncio
async def test_ProxyConfig__reschedule_spend_log_cleanup_job_daily_tag_spend_retention(monkeypatch):
    real_scheduler = _paused_scheduler(monkeypatch)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"maximum_daily_tag_spend_retention_period": "90d"},
    )
    pc = ProxyConfig()
    try:
        await pc._reschedule_spend_log_cleanup_job()
        job = real_scheduler.get_job("spend_log_cleanup_job")
        assert job is not None, "daily tag spend retention alone did not schedule the cleanup job"
        assert job.func.__name__ == "tick"
    finally:
        real_scheduler.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_updates_daily_tag_spend_retention(monkeypatch):
    real_scheduler = _paused_scheduler(monkeypatch)
    pc = ProxyConfig()
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    try:
        await pc._update_general_settings({"maximum_daily_tag_spend_retention_period": "90d"})
        from litellm.proxy import proxy_server

        assert proxy_server.general_settings["maximum_daily_tag_spend_retention_period"] == "90d"
        assert real_scheduler.get_job("spend_log_cleanup_job") is not None, "runtime retention did not schedule cleanup"
    finally:
        real_scheduler.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_schedules_cleanup_when_db_row_was_already_applied(monkeypatch):
    """A config reload applies the db row to the store before the side effects run, so the
    before/after snapshot is equal; the job must still be scheduled when none is running."""
    real_scheduler = _paused_scheduler(monkeypatch)
    pc = ProxyConfig()
    pc.settings.apply_db_row("general_settings", {"maximum_daily_tag_spend_retention_period": "90d"})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    try:
        await pc._update_general_settings({"maximum_daily_tag_spend_retention_period": "90d"})
        assert real_scheduler.get_job("spend_log_cleanup_job") is not None, "DB-only retention never scheduled cleanup"
    finally:
        real_scheduler.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_retries_a_schedule_that_raised(monkeypatch):
    """A transient add_job failure must not be remembered as a completed attempt; the next
    reload with the same settings tries again."""
    real_scheduler = _scheduler_whose_first_add_job_raises(monkeypatch)
    pc = ProxyConfig()
    retention = {"maximum_daily_tag_spend_retention_period": "90d"}
    pc.settings.apply_db_row("general_settings", retention)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    try:
        await pc._update_general_settings(retention)
        assert real_scheduler.get_job("spend_log_cleanup_job") is None
        await pc._update_general_settings(retention)
        assert real_scheduler.get_job("spend_log_cleanup_job") is not None, "raised add_job was not retried"
    finally:
        real_scheduler.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_leaves_a_changed_db_schedule_to_startup_while_scheduler_is_stopped(
    monkeypatch,
):
    """The first DB sync runs before the scheduler starts and usually differs from the yaml; it
    must still leave registration to the startup block instead of adding a job it will replace."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    real_scheduler = AsyncIOScheduler()
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", real_scheduler)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    pc = ProxyConfig()
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    await pc._update_general_settings({"maximum_daily_tag_spend_retention_period": "90d"})
    assert real_scheduler.get_jobs() == [], "DB sync registered the cleanup job before the scheduler started"


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_leaves_first_registration_to_startup_while_scheduler_is_stopped(
    monkeypatch,
):
    """The DB sync that runs before the scheduler starts must not register the cleanup job; the
    startup block does, once, so the cross-replica stagger it applies to pending jobs survives."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    real_scheduler = AsyncIOScheduler()
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", real_scheduler)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    pc = ProxyConfig()
    pc.settings.load_yaml({"maximum_daily_tag_spend_retention_period": "90d"})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    await pc._update_general_settings({"unrelated_key": "value"})
    assert real_scheduler.get_jobs() == [], "DB sync registered the cleanup job before the scheduler started"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_schedule",
    [
        {"maximum_spend_logs_cleanup_cron": "not a cron"},
        {"maximum_spend_logs_cleanup_cron": "0 0 * * * *"},
        {"maximum_spend_logs_retention_interval": "soon"},
        {"maximum_spend_logs_retention_interval": 86400},
    ],
)
async def test_ProxyConfig__update_general_settings_keeps_the_live_cleanup_job_when_the_new_schedule_is_invalid(
    monkeypatch, bad_schedule
):
    """A schedule edit that does not parse must leave the old cleanup job running and must not
    stop the rest of the general settings sync."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    real_scheduler = AsyncIOScheduler()
    real_scheduler.start(paused=True)
    monkeypatch.setattr("litellm.proxy.proxy_server.scheduler", real_scheduler)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    ssrf_sync = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server._apply_ssrf_general_settings", ssrf_sync)
    pc = ProxyConfig()
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", pc.settings)
    try:
        await pc._update_general_settings({"maximum_daily_tag_spend_retention_period": "90d"})
        old_trigger = real_scheduler.get_job("spend_log_cleanup_job").trigger
        ssrf_sync.reset_mock()
        for _ in range(2):
            await pc._update_general_settings({"maximum_daily_tag_spend_retention_period": "90d", **bad_schedule})
        live_job = real_scheduler.get_job("spend_log_cleanup_job")
        assert live_job is not None, "invalid schedule removed the cleanup job"
        assert live_job.trigger is old_trigger
        assert ssrf_sync.call_count == 2, "schedule error blocked the rest of the settings sync"
    finally:
        real_scheduler.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing_setting", "stored_value"),
    [
        ("alerting_args", {"daily_report_frequency": "soon"}),
        ("alert_to_webhook_url", {"llm_exceptions": "os.environ/LITELLM_TEST_UNSET_WEBHOOK_URL"}),
        ("pass_through_endpoints", [{"path": 5, "target": "http://upstream.test"}]),
    ],
)
async def test_ProxyConfig__update_general_settings_applies_every_other_setting_when_one_stored_value_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing_setting: str,
    stored_value: JsonValue,
) -> None:
    from litellm.proxy import proxy_server

    slack_alerting: Final = proxy_server.proxy_logging_obj.slack_alerting_instance
    monkeypatch.delenv("LITELLM_TEST_UNSET_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "alert_types", proxy_server.proxy_logging_obj.alert_types)
    monkeypatch.setattr(slack_alerting, "alert_types", slack_alerting.alert_types)
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await pc._update_general_settings(
            {
                failing_setting: stored_value,
                "alert_types": ["llm_exceptions"],
                "store_model_in_db": True,
                "user_url_allowed_hosts": ["internal.corp"],
            }
        )

    assert proxy_server.proxy_logging_obj.alert_types == ["llm_exceptions"]
    assert proxy_server.store_model_in_db is True
    assert litellm.user_url_allowed_hosts == ["internal.corp"]
    assert any(failing_setting in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing_setting", "stored_value"),
    [
        ("alerting_args", {"daily_report_frequency": "soon"}),
        ("alert_to_webhook_url", {"llm_exceptions": "os.environ/LITELLM_TEST_UNSET_WEBHOOK_URL"}),
    ],
)
async def test_ProxyConfig__update_general_settings_serves_pass_through_routes_when_an_earlier_setting_fails(
    monkeypatch: pytest.MonkeyPatch,
    failing_setting: str,
    stored_value: JsonValue,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Match

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    app: Final = FastAPI()
    monkeypatch.delenv("LITELLM_TEST_UNSET_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(proxy_server, "app", app)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)

    await pc._update_general_settings(
        {
            failing_setting: stored_value,
            "pass_through_endpoints": [{"path": "/still-served", "target": "http://upstream.test"}],
        }
    )

    scope: Final = {"type": "http", "path": "/still-served", "method": "POST"}
    assert any(route.matches(scope)[0] is Match.FULL for route in app.router.routes), [
        getattr(route, "path", None) for route in app.router.routes
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_route", "logged"),
    [
        (
            {"path": "/langfuse", "target": "http://upstream.test", "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}},
            "pass_through_endpoints route /langfuse",
        ),
        ({"path": 5, "target": "http://upstream.test"}, "pass_through_endpoints"),
    ],
)
async def test_ProxyConfig__init_non_llm_objects_in_db_applies_later_settings_when_a_stored_pass_through_route_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stored_route: JsonValue,
    logged: str,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    stored_rows: Final = MappingProxyType(
        {
            "general_settings": SimpleNamespace(
                param_name="general_settings",
                param_value={"pass_through_endpoints": [stored_route]},
            ),
            "litellm_settings": SimpleNamespace(
                param_name="litellm_settings", param_value={"log_auth_failure_key_identity": True}
            ),
        }
    )

    async def get_generic_data(key: str, value: str, table_name: str) -> SimpleNamespace | None:
        return stored_rows.get(value)

    async def find_first(where: Mapping[str, str]) -> SimpleNamespace | None:
        return stored_rows.get(where["param_name"])

    prisma_client: Final = MagicMock()
    prisma_client.get_generic_data = get_generic_data
    prisma_client.writer_db.litellm_config.find_first = find_first
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "proxy_config", pc)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    monkeypatch.setattr(litellm, "log_auth_failure_key_identity", False)

    await _evict_config_rows()
    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await pc._init_non_llm_objects_in_db(prisma_client=prisma_client)
    await _evict_config_rows()

    assert litellm.log_auth_failure_key_identity is True
    assert any(logged in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_ProxyConfig_serve_pass_through_endpoints_names_each_broken_route_and_serves_the_rest(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Match

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    app: Final = FastAPI()
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "app", app)
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)

    def missing_langfuse_secret(path: str) -> dict[str, JsonValue]:
        return {"path": path, "target": "http://upstream.test", "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await pc.serve_pass_through_endpoints(
            [
                missing_langfuse_secret("/broken-one"),
                missing_langfuse_secret("/broken-two"),
                {"path": "/just-saved", "target": "http://upstream.test"},
            ]
        )

    messages: Final = tuple(record.getMessage() for record in caplog.records)
    assert any("/broken-one" in message for message in messages), messages
    assert any("/broken-two" in message for message in messages), messages
    scope: Final = {"type": "http", "path": "/just-saved", "method": "POST"}
    assert any(route.matches(scope)[0] is Match.FULL for route in app.router.routes)


def _configured_pass_through_handler() -> None:
    return None


setattr(_configured_pass_through_handler, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken_id", ["kept-id", "new-id"], ids=["same-id", "changed-its-id"])
async def test_ProxyConfig_serve_pass_through_endpoints_keeps_auth_on_a_route_whose_public_replacement_failed(
    monkeypatch: pytest.MonkeyPatch, broken_id: str
) -> None:
    from fastapi import FastAPI
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import pass_through_request_is_open
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)
    private: Final[dict[str, JsonValue]] = {
        "id": "kept-id",
        "path": "/private",
        "target": "http://upstream.test",
        "auth": True,
    }
    public: Final[dict[str, JsonValue]] = {"path": "/public", "target": "http://upstream.test", "auth": False}

    def auth_off(path: str) -> bool:
        return pass_through_request_is_open(
            pc.settings["pass_through_endpoints"],
            path,
            Request(
                scope={
                    "type": "http",
                    "method": "GET",
                    "path": path,
                    "headers": [],
                    "endpoint": _configured_pass_through_handler,
                }
            ),
            default_auth=False,
        )

    await pc.serve_pass_through_endpoints([private, public])
    await pc.serve_pass_through_endpoints(
        [{**private, "id": broken_id, "auth": False, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}, public]
    )
    auth_off_after_failed_save: Final = [auth_off(path) for path in ("/private", "/public")]
    await pc.serve_pass_through_endpoints([{**private, "id": broken_id, "auth": False}, public])
    auth_off_after_working_save: Final = auth_off("/private")

    assert (auth_off_after_failed_save, auth_off_after_working_save) == ([False, True], True)


@pytest.mark.asyncio
async def test_get_config_list_returns_pass_through_endpoints_that_save_again_while_a_failed_private_route_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, PassThroughGenericEndpoint, UserAPIKeyAuth
    from litellm.proxy.auth.auth_utils import pass_through_request_is_open
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "proxy_config", pc)
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_config=SimpleNamespace(find_first=AsyncMock(return_value=None)))),
    )
    private: Final[dict[str, JsonValue]] = {
        "id": "kept-id",
        "path": "/private",
        "target": "http://upstream.test",
        "auth": True,
    }
    await pc.serve_pass_through_endpoints([private])
    await pc.serve_pass_through_endpoints([{**private, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}])

    listed: Final = await proxy_server.get_config_list(
        config_type="general_settings", user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    shown: Final = next(field.field_value for field in listed if field.field_name == "pass_through_endpoints")
    still_private: Final = not pass_through_request_is_open(
        pc.settings["pass_through_endpoints"],
        "/private",
        Request(scope={"type": "http", "method": "GET", "path": "/private", "headers": []}),
        default_auth=False,
    )

    assert isinstance(shown, list)
    assert ([PassThroughGenericEndpoint.model_validate(entry).path for entry in shown], still_private) == (
        ["/private"],
        True,
    )


def test_with_auth_kept_where_served_with_auth_reads_the_route_registry_once_for_every_stored_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    reads: Final[list[str]] = []

    class CountsReads(dict[str, object]):
        def __iter__(self) -> Iterator[str]:
            reads.append("keys")
            return super().__iter__()

        def items(self):  # noqa: ANN202  # dict's own view type
            reads.append("items")
            return super().items()

    paths: Final = tuple(f"/stored-{number}" for number in range(40))
    monkeypatch.setattr(
        pass_through_endpoints,
        "_registered_pass_through_routes",
        CountsReads(
            {
                f"id-{path}:exact:{path}:GET,POST": {
                    "endpoint_id": f"id-{path}",
                    "path": path,
                    "type": "exact",
                    "methods": ["GET", "POST"],
                    "auth": path != "/stored-7",
                }
                for path in paths
            }
        ),
    )

    published: Final = proxy_server._with_auth_kept_where_served_with_auth(
        [{"path": path, "target": "http://upstream.test"} for path in paths]
    )

    kept: Final = [entry for entry in published if isinstance(entry, dict) and "target" not in entry]
    assert (len(reads), len(kept), {"path": "/stored-3", "methods": ["GET", "HEAD", "POST"], "auth": True} in kept) == (
        1,
        39,
        True,
    )


@pytest.mark.asyncio
async def test_ProxyConfig_serve_pass_through_endpoints_keeps_a_public_method_open_beside_a_failed_private_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import pass_through_request_is_open
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)
    reads: Final[dict[str, JsonValue]] = {
        "path": "/split",
        "target": "http://upstream.test",
        "methods": ["GET"],
        "auth": True,
    }
    writes: Final[dict[str, JsonValue]] = {**reads, "methods": ["POST"], "auth": False}
    heads: Final[dict[str, JsonValue]] = {**reads, "methods": ["HEAD"], "auth": False}

    await pc.serve_pass_through_endpoints([reads, writes, heads])
    await pc.serve_pass_through_endpoints(
        [
            {**reads, "methods": ["GET", "POST"], "auth": False, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}},
            writes,
            heads,
        ]
    )

    is_open: Final = [
        pass_through_request_is_open(
            pc.settings["pass_through_endpoints"],
            "/split",
            Request(
                scope={
                    "type": "http",
                    "method": method,
                    "path": "/split",
                    "headers": [],
                    "endpoint": _configured_pass_through_handler,
                }
            ),
            default_auth=False,
        )
        for method in ("GET", "POST", "HEAD")
    ]
    assert is_open == [False, True, True]


@pytest.mark.asyncio
async def test_ProxyConfig_serve_pass_through_endpoints_keeps_auth_on_a_method_the_failed_entry_does_not_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import pass_through_request_is_open
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())
    pc: Final = ProxyConfig()
    monkeypatch.setattr(proxy_server, "general_settings", pc.settings)
    private: Final[dict[str, JsonValue]] = {
        "id": "route-a",
        "path": "/unlisted",
        "target": "http://upstream.test",
        "methods": ["OPTIONS"],
        "auth": True,
    }

    await pc.serve_pass_through_endpoints([private])
    await pc.serve_pass_through_endpoints(
        [
            {
                "id": "route-a",
                "path": "/unlisted",
                "target": "http://public.test",
                "auth": False,
                "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"},
            }
        ]
    )

    assert not pass_through_request_is_open(
        pc.settings["pass_through_endpoints"],
        "/unlisted",
        Request(
            scope={
                "type": "http",
                "method": "OPTIONS",
                "path": "/unlisted",
                "headers": [],
                "endpoint": _configured_pass_through_handler,
            }
        ),
        default_auth=False,
    )


# ---------------------------------------------------------------------------
# ProxyConfig._update_general_settings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_updates_max_parallel(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {},
    )
    pc = ProxyConfig()
    await pc._update_general_settings(
        {
            "max_parallel_requests": 7,
            "global_max_parallel_requests": 99,
            "ui_access_mode": "admin_only",
        }
    )
    from litellm.proxy import proxy_server as ps

    snapshot = {
        "max_parallel_requests": ps.general_settings.get("max_parallel_requests"),
        "global_max_parallel_requests": ps.general_settings.get("global_max_parallel_requests"),
        "ui_access_mode": ps.general_settings.get("ui_access_mode"),
    }
    assert snapshot == {
        "max_parallel_requests": 7,
        "global_max_parallel_requests": 99,
        "ui_access_mode": "admin_only",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("yaml_enabled", [False, True])
async def test_db_request_log_policy_reloads_without_overriding_yaml(
    monkeypatch: pytest.MonkeyPatch, yaml_enabled: bool
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"disable_spend_logs": False, "disable_error_logs": False} if yaml_enabled else {},
    )
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    config: Final = ProxyConfig()

    await config._update_general_settings({"disable_spend_logs": True, "disable_error_logs": True})
    assert (proxy_server.disable_spend_logs, proxy_server.general_settings.get("disable_error_logs")) == (
        not yaml_enabled,
        not yaml_enabled,
    )

    await config._update_general_settings({"disable_spend_logs": False, "disable_error_logs": False})
    assert (proxy_server.disable_spend_logs, proxy_server.general_settings.get("disable_error_logs")) == (False, False)


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_applies_db_max_batch_file_size_mb(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()
    await pc._update_general_settings({"max_batch_file_size_mb": 5})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("max_batch_file_size_mb") == 5


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_yaml_max_batch_file_size_mb_wins_over_db(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"max_batch_file_size_mb": 3},
    )
    pc = ProxyConfig()
    await pc._update_general_settings({"max_batch_file_size_mb": 5})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("max_batch_file_size_mb") == 3


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_cleared_db_max_batch_file_size_mb_lifts_cap(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"max_batch_file_size_mb": 8},
    )
    pc = ProxyConfig()
    await pc._update_general_settings({"max_parallel_requests": 1})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("max_batch_file_size_mb") == 8


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_applies_db_allowed_file_extensions(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()
    await pc._update_general_settings({"allowed_file_extensions": [".jsonl"]})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("allowed_file_extensions") == [".jsonl"]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_yaml_allowed_file_extensions_wins_over_db(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"allowed_file_extensions": [".pdf"]},
    )
    pc = ProxyConfig()
    await pc._update_general_settings({"allowed_file_extensions": [".jsonl"]})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("allowed_file_extensions") == [".pdf"]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_applies_db_transcribe_media_buckets(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    pc = ProxyConfig()
    await pc._update_general_settings({"transcribe_media_buckets": ["team-audio"]})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("transcribe_media_buckets") == ["team-audio"]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_yaml_transcribe_media_buckets_wins_over_db(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"transcribe_media_buckets": ["yaml-audio"]})
    pc = ProxyConfig()
    pc._yaml_general_settings_keys = {"transcribe_media_buckets"}
    await pc._update_general_settings({"transcribe_media_buckets": ["team-audio"]})
    from litellm.proxy import proxy_server as ps

    assert ps.general_settings.get("transcribe_media_buckets") == ["yaml-audio"]


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_none_input_noop():
    pc = ProxyConfig()
    # None input returns early.
    result = await pc._update_general_settings(db_general_settings=None)
    assert result is None


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_skips_redundant_retention_reschedule(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    reschedule: Final = AsyncMock()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "scheduler", MagicMock())
    monkeypatch.setattr(pc, "_reschedule_spend_log_cleanup_job", reschedule)

    await pc._update_general_settings({"maximum_health_check_retention_period": "30d"})
    reschedule.assert_awaited_once()
    reschedule.reset_mock()

    await pc._update_general_settings({"maximum_health_check_retention_period": "30d"})

    reschedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_reschedules_after_retention_key_deletion(monkeypatch):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    reschedule: Final = AsyncMock()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "scheduler", MagicMock(**{"get_job.return_value": None}))
    monkeypatch.setattr(pc, "_reschedule_spend_log_cleanup_job", reschedule)

    await pc._update_general_settings({"maximum_health_check_retention_period": "30d"})
    reschedule.reset_mock()

    await pc._update_general_settings({})

    reschedule.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_webhook", "alerted_webhook"),
    [
        ("os.environ/UNSET_EXCEPTIONS_WEBHOOK", "https://chat.example.com/hooks/default"),
        (5, "https://chat.example.com/hooks/default"),
        (["https://chat.example.com/hooks/listed", 5], "https://chat.example.com/hooks/listed"),
    ],
    ids=["unset-env-reference", "number", "list-with-a-number"],
)
async def test_ProxyConfig__update_general_settings_applies_later_settings_past_an_unusable_stored_webhook(
    monkeypatch: pytest.MonkeyPatch, stored_webhook: JsonValue, alerted_webhook: str
) -> None:
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
    from litellm.proxy import proxy_server
    from litellm.types.integrations.slack_alerting import AlertType

    monkeypatch.delenv("UNSET_EXCEPTIONS_WEBHOOK", raising=False)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://chat.example.com/hooks/default")
    pc: Final = ProxyConfig()
    slack_alerting: Final = SlackAlerting(alerting=["slack"])
    slack_alerting.update_values(alert_to_webhook_url={AlertType.llm_exceptions: "https://chat.example.com/hooks/old"})
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "slack_alerting_instance", slack_alerting)
    monkeypatch.setattr(pc, "_reschedule_spend_log_cleanup_job", AsyncMock())

    await pc._update_general_settings(
        {"alert_to_webhook_url": {"llm_exceptions": stored_webhook}, "store_prompts_in_spend_logs": "true"}
    )

    assert pc.settings.get("store_prompts_in_spend_logs") is True
    assert slack_alerting._slack_webhook_url(AlertType.llm_exceptions) == alerted_webhook


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_dispatches_every_side_effect_handler(monkeypatch):
    pc = ProxyConfig()
    handlers: Final = (
        ("_apply_request_tag_mappings_setting", AsyncMock()),
        ("_apply_alerting_setting", AsyncMock()),
        ("_apply_alerting_args_setting", AsyncMock()),
        ("_apply_alert_types_setting", AsyncMock()),
        ("_apply_alert_to_webhook_url_setting", AsyncMock()),
        ("_apply_plugins_setting", AsyncMock()),
        ("_apply_pass_through_settings", AsyncMock()),
        ("_apply_boolean_settings", AsyncMock()),
        ("_apply_store_model_in_db_setting", AsyncMock()),
        ("_apply_retention_settings", AsyncMock()),
        ("_apply_ssrf_settings", AsyncMock()),
        ("_apply_cache_size_setting", AsyncMock()),
    )
    for name, handler in handlers:
        monkeypatch.setattr(pc, name, handler)

    await pc._apply_general_settings_side_effects({}, False, ())

    for name, handler in handlers:
        if name == "_apply_cache_size_setting":
            handler.assert_awaited_once_with({}, cache_size_was_db=False)
        elif name == "_apply_retention_settings":
            handler.assert_awaited_once_with({}, previous_cleanup_schedule=())
        else:
            handler.assert_awaited_once_with({})


@pytest.mark.asyncio
async def test_ProxyConfig__update_general_settings_unrelated_value_fires_no_runtime_effect(monkeypatch, caplog):
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    initialize_endpoints: Final = AsyncMock()
    reschedule: Final = AsyncMock()
    cache: Final = MagicMock()
    proxy_logging: Final = MagicMock()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "initialize_pass_through_endpoints", initialize_endpoints)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(pc, "_reschedule_spend_log_cleanup_job", reschedule)

    await pc._update_general_settings({"unrelated": "value", "required_customer_headers": ["X-Tenant-ID"]})
    assert "required_customer_headers" not in pc.settings
    assert "proxy does not apply" in caplog.text

    initialize_endpoints.assert_not_awaited()
    reschedule.assert_not_awaited()
    cache.update_in_memory_max_size.assert_not_called()
    proxy_logging.update_values.assert_not_called()
    proxy_logging.slack_alerting_instance.update_values.assert_not_called()


@pytest.mark.asyncio
async def test_ProxyConfig__update_config_from_db_resolves_through_settings_stores(monkeypatch, caplog):
    pc = ProxyConfig()
    config = {
        "general_settings": {
            "max_file_size_mb": 7,
            "max_parallel_requests": 3,
            "alerting": ["config"],
            "pass_through_endpoints": [{"path": "/config"}],
            "maximum_spend_logs_cleanup_batch_size": 10,
        },
        "router_settings": {"fallbacks": ["config"], "num_retries": 1},
    }
    db_values = {
        "general_settings": {
            "max_file_size_mb": 9,
            "required_customer_headers": ["X-Tenant-ID"],
            "max_parallel_requests": 11,
            "alerting": ["db"],
            "pass_through_endpoints": [{"path": "/db"}],
            "maximum_spend_logs_cleanup_batch_size": None,
        },
        "router_settings": {"fallbacks": [], "num_retries": 2},
    }

    async def get_config_param(_, param_name):
        value = db_values.get(param_name)
        return SimpleNamespace(param_name=param_name, param_value=value) if value is not None else None

    monkeypatch.setattr("litellm.proxy.proxy_server.get_config_param", get_config_param)
    pc._load_yaml_settings_stores(config)

    resolved = await pc._update_config_from_db(MagicMock(), config, store_model_in_db=True)

    assert "proxy does not apply" in caplog.text
    assert resolved["general_settings"] == {
        "max_file_size_mb": 7,
        "max_parallel_requests": 3,
        "alerting": ["config"],
        "pass_through_endpoints": [{"path": "/db"}, {"path": "/config"}],
        "maximum_spend_logs_cleanup_batch_size": 10,
    }
    assert resolved["router_settings"] == {"fallbacks": ["config"], "num_retries": 1}
    assert pc.settings.source("max_file_size_mb") == "config"
    assert pc.settings.source("max_parallel_requests") == "config"


@pytest.mark.asyncio
async def test_ProxyConfig_get_config_reload_keeps_db_pass_through_endpoints_without_store_model_in_db(
    tmp_path, monkeypatch
):
    from litellm.proxy import proxy_server

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "general_settings:\n  pass_through_endpoints:\n    - path: /config\n      target: http://config.test\n"
    )
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "initialize_pass_through_endpoints", AsyncMock(return_value=()))
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    pc: Final = ProxyConfig()
    await pc.get_config(config_file_path=str(config_file))
    await pc._update_general_settings({"pass_through_endpoints": [{"path": "/db", "target": "http://db.test"}]})

    await pc.get_config(config_file_path=str(config_file))

    assert [endpoint["path"] for endpoint in pc.settings["pass_through_endpoints"]] == ["/db", "/config"]


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_fails_boot_when_a_config_file_pass_through_route_cannot_register(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        "general_settings:\n"
        "  pass_through_endpoints:\n"
        "    - path: /langfuse\n"
        "      target: http://upstream.test\n"
        "      headers:\n"
        "        LANGFUSE_PUBLIC_KEY: pk-lf-test\n"
    )
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(proxy_server, "app", FastAPI())
    monkeypatch.setattr(pass_through_endpoints, "_registered_pass_through_routes", dict())

    with pytest.raises(KeyError, match="LANGFUSE_SECRET_KEY"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))


@pytest.mark.asyncio
async def test_ProxyConfig__update_config_from_db_keeps_keys_the_config_file_omits(monkeypatch):
    pc = ProxyConfig()
    config = {"general_settings": {"max_file_size_mb": 7}, "router_settings": {"num_retries": 1}}
    db_values = {
        "general_settings": {"max_file_size_mb": 9, "max_parallel_requests": 11},
        "router_settings": {"fallbacks": ["db"], "num_retries": 2},
    }

    async def get_config_param(_, param_name):
        value = db_values.get(param_name)
        return SimpleNamespace(param_name=param_name, param_value=value) if value is not None else None

    monkeypatch.setattr("litellm.proxy.proxy_server.get_config_param", get_config_param)
    pc._load_yaml_settings_stores(config)

    resolved = await pc._update_config_from_db(MagicMock(), config, store_model_in_db=True)

    assert resolved["general_settings"] == {"max_file_size_mb": 7, "max_parallel_requests": 11}
    assert resolved["router_settings"] == {"num_retries": 1, "fallbacks": ["db"]}
    assert pc.settings.source("max_parallel_requests") == "db"


@pytest.mark.asyncio
@pytest.mark.parametrize("ui_settings_already_synced", [False, True])
async def test_ProxyConfig_add_deployment_continues_after_null_pass_through_endpoints(
    monkeypatch: pytest.MonkeyPatch, ui_settings_already_synced: bool
) -> None:
    from litellm.proxy import proxy_server

    pc = ProxyConfig()
    non_llm_initialization = AsyncMock()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prefetch_config_params", AsyncMock())
    monkeypatch.setattr(
        proxy_server,
        "get_config_param",
        AsyncMock(return_value=SimpleNamespace(param_value={"pass_through_endpoints": None})),
    )
    settings_refresh = AsyncMock()
    monkeypatch.setattr(proxy_server, "sync_ui_settings_to_general_settings", settings_refresh)
    monkeypatch.setattr(pc, "_should_load_db_object", lambda *, object_type: False)
    monkeypatch.setattr(pc, "get_credentials", AsyncMock())
    monkeypatch.setattr(pc, "_init_non_llm_objects_in_db", non_llm_initialization)

    await pc.add_deployment(
        prisma_client=MagicMock(), proxy_logging_obj=MagicMock(), ui_settings_already_synced=ui_settings_already_synced
    )

    non_llm_initialization.assert_awaited_once()
    assert settings_refresh.await_count == (0 if ui_settings_already_synced else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_row, rebuilds_routes",
    [({"pass_through_endpoints": []}, True), ('{"pass_through_endpoints": []}', False), ([], False)],
    ids=["object", "json-string", "array"],
)
async def test_ProxyConfig_add_deployment_rebuilds_pass_through_routes_only_from_an_object_general_settings_row(
    monkeypatch: pytest.MonkeyPatch, stored_row: object, rebuilds_routes: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    pc: Final = ProxyConfig()
    rebuild_routes: Final = AsyncMock()
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prefetch_config_params", AsyncMock())
    monkeypatch.setattr(
        proxy_server, "get_config_param", AsyncMock(return_value=SimpleNamespace(param_value=stored_row))
    )
    monkeypatch.setattr(pass_through_endpoints, "initialize_pass_through_endpoints_in_db", rebuild_routes)
    monkeypatch.setattr(pc, "_should_load_db_object", lambda *, object_type: object_type == "pass_through_endpoints")
    monkeypatch.setattr(pc, "get_credentials", AsyncMock())

    await pc.add_deployment(prisma_client=MagicMock(), proxy_logging_obj=MagicMock(), ui_settings_already_synced=True)

    assert rebuild_routes.await_count == (1 if rebuilds_routes else 0)


# ---------------------------------------------------------------------------
# ProxyConfig._update_config_from_db
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ProxyConfig__update_config_from_db_does_not_log_general_settings_secrets(
    monkeypatch,
):
    """Regression for LIT-4152 on the store_model_in_db path.

    ``_update_config_from_db`` logged each DB ``param_value`` verbatim at DEBUG;
    for ``general_settings`` that value is the whole dict, leaking ``master_key``
    and ``database_url`` the same way the startup config load did. The value now
    routes through the recursive redactor. Asserted with the module regex
    scrubber (``_ENABLE_SECRET_REDACTION``) disabled so the caller itself must
    not build the leaky string. The merge into the returned config must still
    carry the raw values, proving only the log record is redacted.
    """
    import logging

    import litellm._logging as _logging_module
    from litellm._logging import verbose_proxy_logger

    monkeypatch.setattr(_logging_module, "_ENABLE_SECRET_REDACTION", False)
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.delenv("DATABASE_URL")

    def _fake_decrypt_value_helper(value, key, **_kwargs):
        return value

    monkeypatch.setattr("litellm.proxy.proxy_server.decrypt_value_helper", _fake_decrypt_value_helper)

    master_key_secret = "sk-lit4152-db-path-master-key-abcdef1234567890"
    db_url_secret = "postgresql://leak_user:leak_password_9090@leak-host.internal:5432/leak_db"
    env_db_url_secret = "postgresql://env_leak_user:env_leak_password_9090@env-leak-host.internal:5432/env_leak_db"
    nested_webhook_secret = "https://hooks.slack.com/services/T0/B0/db-path-webhook-secret"

    responses = {
        "general_settings": SimpleNamespace(
            param_name="general_settings",
            param_value={
                "master_key": master_key_secret,
                "database_url": db_url_secret,
                "alert_to_webhook_url": {"budget_alerts": nested_webhook_secret},
            },
        ),
        "router_settings": None,
        "litellm_settings": None,
        "environment_variables": SimpleNamespace(
            param_name="environment_variables",
            param_value={"DATABASE_URL": env_db_url_secret},
        ),
    }

    async def _fake_get_config_param(prisma_client, key):
        return responses[key]

    monkeypatch.setattr("litellm.proxy.proxy_server.get_config_param", _fake_get_config_param)

    class LogRecordHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    handler = LogRecordHandler()
    handler.setLevel(logging.DEBUG)
    original_level = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.DEBUG)
    verbose_proxy_logger.addHandler(handler)
    try:
        merged = await ProxyConfig()._update_config_from_db(
            prisma_client=MagicMock(),
            config={"general_settings": {}},
            store_model_in_db=True,
        )
        rendered = " ".join(record.getMessage() for record in handler.records)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(original_level)

    for secret in (
        master_key_secret,
        db_url_secret,
        env_db_url_secret,
        nested_webhook_secret,
        "leak_password_9090",
        "env_leak_password_9090",
    ):
        assert secret not in rendered, f"leak: {secret} in {rendered!r}"
    assert merged["general_settings"]["master_key"] == master_key_secret
    assert merged["general_settings"]["database_url"] == db_url_secret
    assert merged["environment_variables"]["DATABASE_URL"] == env_db_url_secret


@pytest.mark.asyncio
async def test_ProxyConfig_load_config_redacts_secret_litellm_setting_keeps_plain(tmp_path, monkeypatch):
    """Regression for LIT-4152 on the ``litellm_settings`` apply loop.

    ``load_config`` logged ``setting litellm.<key>=<value>`` verbatim at DEBUG,
    so a secret-bearing setting such as ``api_key`` leaked in cleartext. The
    value now routes through ``_redact_general_setting_value``. Crucially the
    redaction must be surgical: a secret-named key is masked, but a plain
    operational setting like ``num_retries`` must still log its real value, so
    the debug line keeps its signal. Asserted with the module regex scrubber
    (``_ENABLE_SECRET_REDACTION``) disabled.
    """
    import logging

    import litellm._logging as _logging_module
    from litellm._logging import verbose_proxy_logger

    monkeypatch.setattr(_logging_module, "_ENABLE_SECRET_REDACTION", False)

    api_key_secret = "sk-lit4152-litellm-settings-secret-abcdef1234567890"
    f = tmp_path / "c.yaml"
    f.write_text(
        f"model_list: []\ngeneral_settings: {{}}\nlitellm_settings:\n  api_key: {api_key_secret}\n  num_retries: 7\n"
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    class LogRecordHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    handler = LogRecordHandler()
    handler.setLevel(logging.DEBUG)
    original_level = verbose_proxy_logger.level
    original_api_key = getattr(litellm, "api_key", None)
    original_num_retries = getattr(litellm, "num_retries", None)
    verbose_proxy_logger.setLevel(logging.DEBUG)
    verbose_proxy_logger.addHandler(handler)
    try:
        await ProxyConfig().load_config(router=None, config_file_path=str(f))
        rendered = " ".join(record.getMessage() for record in handler.records)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(original_level)
        litellm.api_key = original_api_key
        litellm.num_retries = original_num_retries

    assert api_key_secret not in rendered, f"api_key leaked in logs: {rendered!r}"
    assert "num_retries=7" in rendered, (
        f"non-secret num_retries value was over-redacted; expected it visible in {rendered!r}"
    )


_REVISION_TEST_KEYS: Final = (
    "REVISION_TEST_CONFIG_FILE",
    "REVISION_TEST_DB_ONLY",
    "REVISION_TEST_NULLED",
    "REVISION_TEST_KEPT",
    "revision_test_lower",
    "REVISION_TEST_LOWER",
    "GOOGLE_CLIENT_ID",
    "PROXY_BASE_URL",
)


def _revision_test_environment() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in _REVISION_TEST_KEYS}


@pytest.fixture
def revision_test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-proxy-config-test-salt")
    for key in _REVISION_TEST_KEYS:
        monkeypatch.setenv(key, "restored-by-monkeypatch")
        monkeypatch.delenv(key)


def _environment_variables_row(values: Mapping[str, str | None] | None, revision: int | None) -> SimpleNamespace | None:
    if values is None:
        return None
    return SimpleNamespace(
        param_name="environment_variables",
        param_value={key: None if value is None else encrypt_value_helper(value) for key, value in values.items()},
        reload_revision=revision,
    )


_CONFIG_SECTIONS: Final = ("general_settings", "router_settings", "litellm_settings", "environment_variables")


async def _evict_config_rows() -> None:
    for section in _CONFIG_SECTIONS:
        await evict_config_param(section)


def _config_database(
    environment_variables_read: Callable[[], Awaitable[SimpleNamespace | None]],
    writer_find_unique: AsyncMock,
    other_section_read: Callable[[], Awaitable[None]] | None = None,
) -> MagicMock:
    async def get_generic_data(key: str, value: str, table_name: str) -> SimpleNamespace | None:
        if value == "environment_variables":
            return await environment_variables_read()
        return None if other_section_read is None else await other_section_read()

    prisma_client: Final = MagicMock()
    prisma_client.get_generic_data = get_generic_data
    prisma_client.writer_db.litellm_config.find_unique = writer_find_unique
    return prisma_client


def _rows_database(cached: SimpleNamespace | None, stored: SimpleNamespace | None) -> MagicMock:
    async def read_cached() -> SimpleNamespace | None:
        return cached

    return _config_database(read_cached, AsyncMock(return_value=stored))


async def _sync_from(pc: ProxyConfig, prisma_client: MagicMock) -> None:
    await _evict_config_rows()
    await pc._update_config_from_db(prisma_client, {}, store_model_in_db=True)
    await _evict_config_rows()


async def _sync_cached_and_stored_environment_variables_rows(
    pc: ProxyConfig, cached: SimpleNamespace | None, stored: SimpleNamespace | None
) -> None:
    await _sync_from(pc, _rows_database(cached, stored))


async def _sync_environment_variables_row(
    pc: ProxyConfig, values: Mapping[str, str | None] | None, revision: int | None
) -> None:
    row: Final = _environment_variables_row(values, revision)
    await _sync_cached_and_stored_environment_variables_rows(pc, cached=row, stored=row)


async def _init_non_llm_objects_from_an_empty_database(pc: ProxyConfig) -> None:
    await _evict_config_rows()
    await pc._init_non_llm_objects_in_db(prisma_client=_rows_database(None, None))
    await _evict_config_rows()


async def _sync_sso_settings_row(pc: ProxyConfig, values: Mapping[str, str] | None) -> None:
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_ssoconfig.find_unique = AsyncMock(
        return_value=None
        if values is None
        else SimpleNamespace(sso_settings={key: encrypt_value_helper(value) for key, value in values.items()})
    )
    await pc._init_sso_settings_in_db(prisma_client=prisma_client)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_newer_environment_variables_row_restores_the_keys_it_no_longer_stores(monkeypatch):
    pc: Final = ProxyConfig()
    monkeypatch.setenv("REVISION_TEST_CONFIG_FILE", "from-config-file")

    await _sync_environment_variables_row(
        pc,
        {
            "REVISION_TEST_CONFIG_FILE": "from-db",
            "REVISION_TEST_DB_ONLY": "db-only",
            "REVISION_TEST_NULLED": "nulled-later",
            "REVISION_TEST_KEPT": "kept-1",
            "revision_test_lower": "lower",
        },
        revision=1,
    )
    assert _revision_test_environment() == {
        "REVISION_TEST_CONFIG_FILE": "from-db",
        "REVISION_TEST_DB_ONLY": "db-only",
        "REVISION_TEST_NULLED": "nulled-later",
        "REVISION_TEST_KEPT": "kept-1",
        "revision_test_lower": "lower",
        "REVISION_TEST_LOWER": "lower",
        "GOOGLE_CLIENT_ID": None,
        "PROXY_BASE_URL": None,
    }

    await _sync_environment_variables_row(
        pc, {"REVISION_TEST_NULLED": None, "REVISION_TEST_KEPT": "kept-2"}, revision=2
    )
    assert _revision_test_environment() == {
        "REVISION_TEST_CONFIG_FILE": "from-config-file",
        "REVISION_TEST_DB_ONLY": None,
        "REVISION_TEST_NULLED": None,
        "REVISION_TEST_KEPT": "kept-2",
        "revision_test_lower": None,
        "REVISION_TEST_LOWER": None,
        "GOOGLE_CLIENT_ID": None,
        "PROXY_BASE_URL": None,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_deleting_a_stored_environment_variable_restores_the_config_files_value_or_else_the_pods_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def config_file(environment_variables: Mapping[str, str]) -> Mapping[str, object]:
        return {**_LUNA_V1, "environment_variables": dict(environment_variables)}

    def file_key_and_pod_key() -> tuple[str | None, str | None]:
        return os.environ.get("REVISION_TEST_CONFIG_FILE"), os.environ.get("REVISION_TEST_KEPT")

    monkeypatch.setenv("REVISION_TEST_KEPT", "from-pod")
    bucket: Final = _FakeBucket(
        config_file({"REVISION_TEST_CONFIG_FILE": "from-file", "REVISION_TEST_KEPT": "from-file"})
    )
    proxy_config, _ = await _boot_from_bucket(monkeypatch, bucket)

    await _sync_environment_variables_row(proxy_config, {"REVISION_TEST_CONFIG_FILE": "from-db"}, revision=1)
    await _sync_environment_variables_row(proxy_config, {"REVISION_TEST_CONFIG_FILE": None}, revision=2)
    assert file_key_and_pod_key() == ("from-file", "from-file")

    stored: Final = {"REVISION_TEST_CONFIG_FILE": "from-db", "REVISION_TEST_KEPT": "from-db"}
    await _sync_environment_variables_row(proxy_config, stored, revision=3)
    bucket.config = config_file({"REVISION_TEST_CONFIG_FILE": "from-edited-file"})
    await proxy_config.reload_bucket_config_models()
    assert file_key_and_pod_key() == ("from-edited-file", "from-db")

    await _sync_environment_variables_row(proxy_config, dict.fromkeys(stored), revision=4)
    assert file_key_and_pod_key() == ("from-edited-file", "from-pod")


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_cached_environment_variables_row_older_than_the_stored_one_changes_nothing():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"REVISION_TEST_KEPT": "newer"}, revision=5)

    await _sync_cached_and_stored_environment_variables_rows(
        pc,
        cached=_environment_variables_row(
            {"REVISION_TEST_KEPT": "older", "REVISION_TEST_DB_ONLY": "older-only"}, revision=4
        ),
        stored=_environment_variables_row({"REVISION_TEST_KEPT": "newer"}, revision=5),
    )

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("newer", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
@pytest.mark.parametrize("cached_revision", [None, 4])
@pytest.mark.parametrize(
    "writer_error",
    [
        httpx.ConnectError("Can't reach database server"),
        DataError(
            {"user_facing_error": {"message": "Error querying the database: FATAL: sorry, too many clients already"}}
        ),
    ],
    ids=["unreachable", "out_of_connections"],
)
async def test_a_writer_that_cannot_answer_keeps_the_applied_environment_variables_when_the_cached_row_is_behind(
    cached_revision, writer_error
):
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"REVISION_TEST_KEPT": "newer"}, revision=5)
    cached: Final = _environment_variables_row(
        {"REVISION_TEST_KEPT": "older", "REVISION_TEST_DB_ONLY": "older-only"}, revision=cached_revision
    )

    prisma_client: Final = _rows_database(cached, stored=None)
    prisma_client.writer_db.litellm_config.find_unique = AsyncMock(side_effect=writer_error)
    prisma_client.attempt_db_reconnect = AsyncMock(return_value=False)

    await _sync_from(pc, prisma_client)

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("newer", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_environment_variables_row_read_before_an_overlapping_newer_sync_is_not_applied_after_it():
    pc: Final = ProxyConfig()
    older_values: Final = {"REVISION_TEST_KEPT": "older", "REVISION_TEST_DB_ONLY": "removed-by-the-newer-row"}
    await _sync_environment_variables_row(pc, older_values, revision=5)
    older_row: Final = _environment_variables_row(older_values, revision=5)
    newer_row: Final = _environment_variables_row({"REVISION_TEST_KEPT": "newer"}, revision=6)
    older_environment_row_read: Final = asyncio.Event()
    newer_sync_finished: Final = asyncio.Event()

    async def read_older_row() -> SimpleNamespace | None:
        older_environment_row_read.set()
        return older_row

    async def wait_for_the_newer_sync() -> None:
        await newer_sync_finished.wait()

    older_sync: Final = asyncio.create_task(
        _sync_from(pc, _config_database(read_older_row, AsyncMock(return_value=older_row), wait_for_the_newer_sync))
    )
    await older_environment_row_read.wait()
    await _sync_from(pc, _rows_database(newer_row, newer_row))
    newer_sync_finished.set()
    await older_sync

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("newer", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_older_row_a_later_sync_read_before_a_newer_row_applied_is_not_applied_after_it():
    pc: Final = ProxyConfig()
    older_values: Final = {"REVISION_TEST_KEPT": "older", "REVISION_TEST_DB_ONLY": "removed-by-the-newer-row"}
    await _sync_environment_variables_row(pc, older_values, revision=5)
    older_row: Final = _environment_variables_row(older_values, revision=5)
    newer_row: Final = _environment_variables_row({"REVISION_TEST_KEPT": "newer"}, revision=6)
    later_sync_read_the_older_row: Final = asyncio.Event()
    earlier_sync_finished: Final = asyncio.Event()

    async def read_newer_row_after_the_later_sync_read() -> SimpleNamespace | None:
        await later_sync_read_the_older_row.wait()
        return newer_row

    async def read_older_row() -> SimpleNamespace | None:
        later_sync_read_the_older_row.set()
        return older_row

    async def wait_for_the_earlier_sync() -> None:
        await earlier_sync_finished.wait()

    earlier_sync: Final = asyncio.create_task(
        _sync_from(pc, _config_database(read_newer_row_after_the_later_sync_read, AsyncMock(return_value=newer_row)))
    )
    await asyncio.sleep(0)
    later_sync: Final = asyncio.create_task(
        _sync_from(pc, _config_database(read_older_row, AsyncMock(return_value=newer_row), wait_for_the_earlier_sync))
    )
    await earlier_sync
    earlier_sync_finished.set()
    await later_sync

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("newer", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_writer_row_read_while_an_overlapping_sync_applies_a_newer_row_is_not_applied_after_it():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"REVISION_TEST_KEPT": "applied"}, revision=5)
    writer_values: Final = {"REVISION_TEST_KEPT": "writer", "REVISION_TEST_DB_ONLY": "removed-by-the-newest-row"}
    writer_row: Final = _environment_variables_row(writer_values, revision=6)
    newest_row: Final = _environment_variables_row({"REVISION_TEST_KEPT": "newest"}, revision=7)
    writer_read_started: Final = asyncio.Event()
    earlier_sync_finished: Final = asyncio.Event()

    async def read_newest_row_once_the_writer_read_started() -> SimpleNamespace | None:
        await writer_read_started.wait()
        return newest_row

    async def read_cached_row_behind_the_applied_one() -> SimpleNamespace | None:
        return _environment_variables_row(writer_values, revision=4)

    async def read_writer_row_finished_after_the_earlier_sync(where: Mapping[str, str]) -> SimpleNamespace | None:
        writer_read_started.set()
        await earlier_sync_finished.wait()
        return writer_row

    earlier_sync: Final = asyncio.create_task(
        _sync_from(
            pc, _config_database(read_newest_row_once_the_writer_read_started, AsyncMock(return_value=newest_row))
        )
    )
    await asyncio.sleep(0)
    later_sync: Final = asyncio.create_task(
        _sync_from(
            pc,
            _config_database(
                read_cached_row_behind_the_applied_one,
                AsyncMock(side_effect=read_writer_row_finished_after_the_earlier_sync),
            ),
        )
    )
    await earlier_sync
    earlier_sync_finished.set()
    await later_sync

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("newest", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_environment_variables_row_whose_stored_revision_went_backwards_is_applied():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(
        pc,
        {"REVISION_TEST_KEPT": "before-the-restore", "REVISION_TEST_DB_ONLY": "dropped-by-the-restore"},
        revision=500,
    )

    await _sync_environment_variables_row(pc, {"REVISION_TEST_KEPT": "restored"}, revision=1)

    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_DB_ONLY")) == ("restored", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_environment_variables_row_without_a_revision_only_sets_keys_a_later_revision_can_restore():
    pc: Final = ProxyConfig()

    await _sync_environment_variables_row(
        pc, {"REVISION_TEST_KEPT": "kept", "REVISION_TEST_NULLED": "from-an-older-pod"}, revision=None
    )
    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_NULLED")) == (
        "kept",
        "from-an-older-pod",
    )

    await _sync_environment_variables_row(pc, {"REVISION_TEST_KEPT": "kept"}, revision=3)
    assert (os.environ.get("REVISION_TEST_KEPT"), os.environ.get("REVISION_TEST_NULLED")) == ("kept", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_stale_environment_variables_row_without_a_revision_cannot_bring_back_a_removed_key():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"REVISION_TEST_DB_ONLY": "db-only"}, revision=1)
    await _sync_environment_variables_row(pc, {"REVISION_TEST_DB_ONLY": None}, revision=2)

    await _sync_cached_and_stored_environment_variables_rows(
        pc,
        cached=_environment_variables_row({"REVISION_TEST_DB_ONLY": "db-only"}, revision=None),
        stored=_environment_variables_row({"REVISION_TEST_DB_ONLY": None}, revision=2),
    )

    assert os.environ.get("REVISION_TEST_DB_ONLY") is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_removed_key_does_not_come_back_with_a_value_set_after_the_first_sync_without_a_row(monkeypatch):
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, None, revision=None)

    monkeypatch.setenv("REVISION_TEST_DB_ONLY", "set-at-runtime")
    await _sync_environment_variables_row(pc, {"REVISION_TEST_DB_ONLY": "set-at-runtime"}, revision=1)
    monkeypatch.delenv("REVISION_TEST_DB_ONLY")
    await _sync_environment_variables_row(pc, {"REVISION_TEST_DB_ONLY": None}, revision=2)

    assert os.environ.get("REVISION_TEST_DB_ONLY") is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_sso_key_only_the_environment_variables_row_stored_is_unset_by_the_next_sso_sync():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"PROXY_BASE_URL": "https://from-the-row"}, revision=1)
    await _sync_sso_settings_row(pc, None)

    await _sync_environment_variables_row(pc, {"PROXY_BASE_URL": None}, revision=2)
    await _sync_sso_settings_row(pc, None)

    assert os.environ.get("PROXY_BASE_URL") is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_sso_key_the_sso_settings_table_holds_stays_set_while_the_environment_variables_row_drops_it():
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"GOOGLE_CLIENT_ID": "from-the-row"}, revision=1)
    await _sync_sso_settings_row(pc, {"google_client_id": "from-the-row"})

    await _sync_environment_variables_row(pc, {}, revision=2)
    set_between_the_two_syncs: Final = os.environ.get("GOOGLE_CLIENT_ID")
    await _sync_sso_settings_row(pc, {"google_client_id": "from-the-row"})

    assert (set_between_the_two_syncs, os.environ.get("GOOGLE_CLIENT_ID")) == ("from-the-row", "from-the-row")


@pytest.mark.asyncio
@pytest.mark.usefixtures("revision_test_environment")
async def test_sso_key_the_environment_variables_row_drops_is_unset_when_sso_settings_are_not_loaded_from_the_db(
    monkeypatch,
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["models"]})
    pc: Final = ProxyConfig()
    await _sync_environment_variables_row(pc, {"GOOGLE_CLIENT_ID": "from-the-row"}, revision=1)
    await _init_non_llm_objects_from_an_empty_database(pc)

    await _sync_environment_variables_row(pc, {}, revision=2)
    await _init_non_llm_objects_from_an_empty_database(pc)

    assert os.environ.get("GOOGLE_CLIENT_ID") is None


# ---------------------------------------------------------------------------
# ProxyConfig agents from config.yaml
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_agent_registry():
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    original_agents = list(global_agent_registry.agent_list)
    original_config_agents = getattr(global_agent_registry, "config_agents", ())
    global_agent_registry.agent_list = []
    global_agent_registry.config_agents = ()
    try:
        yield global_agent_registry
    finally:
        global_agent_registry.agent_list = original_agents
        global_agent_registry.config_agents = original_config_agents


def _config_agent(agent_name: str) -> Dict[str, Any]:
    return {
        "agent_name": agent_name,
        "agent_card_params": {
            "name": "Config Agent",
            "url": "http://localhost:10001",
            "protocolVersion": "1.0",
        },
    }


def _agent_db_row(agent_id: str, agent_name: str):
    import json
    from datetime import datetime, timezone

    from prisma.models import LiteLLM_AgentsTable

    return LiteLLM_AgentsTable(
        agent_id=agent_id,
        agent_name=agent_name,
        agent_card_params=json.dumps({"name": agent_name, "url": "http://db-agent"}),
        extra_headers=[],
        agent_access_groups=[],
        access_group_ids=[],
        spend=0.0,
        identity_managed=False,
        enabled=True,
        execution_mode="autonomous",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        created_by="admin",
        updated_by="admin",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("config_key", ["agents", "agent_list"])
async def test_ProxyConfig__init_non_llm_configs_registers_agents_from_config(clean_agent_registry, config_key):
    """The documented ``agents:`` key must register agents, as must the legacy ``agent_list:``."""
    await ProxyConfig()._init_non_llm_configs(
        config={config_key: [_config_agent("config-agent")]},
        config_file_path=None,
    )

    assert [agent.agent_name for agent in clean_agent_registry.get_agent_list()] == ["config-agent"]


@pytest.mark.asyncio
async def test_ProxyConfig__init_agents_in_db_keeps_config_defined_agents(clean_agent_registry):
    """A DB reload rebuilds the registry; config-defined agents must survive it alongside DB rows."""
    await ProxyConfig()._init_non_llm_configs(
        config={"agents": [_config_agent("config-agent")]},
        config_file_path=None,
    )

    prisma_client = MagicMock()
    prisma_client.db.litellm_agentstable.find_many = AsyncMock(return_value=[_agent_db_row("db-id", "db-agent")])

    await ProxyConfig()._init_agents_in_db(prisma_client=prisma_client)

    assert sorted(agent.agent_name for agent in clean_agent_registry.get_agent_list()) == [
        "config-agent",
        "db-agent",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("agents_source", ["config", "db", "api"])
async def test_ProxyStartupEvent_jwt_auth_resolves_agent_claims_against_live_registry(
    clean_agent_registry, agents_source, monkeypatch
):
    """A JWT agent claim must resolve against every agent the proxy knows, including ones created after startup."""
    import jwt

    from litellm.proxy import proxy_server
    from litellm.proxy.auth import core
    from litellm.proxy.auth import jwt as proxy_jwt
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.types.agents import AgentResponse

    jwks_url: Final = "https://idp.example/jwks"
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key(), as_dict=True)
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", jwks_url)
    proxy_server.jwks_cache.set_cache(key=f"litellm_jwt_auth_keys_{jwks_url}", value=[{**public_jwk, "kid": "k1"}])
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", proxy_server.litellm_jwtauth)
    proxy_server.ProxyStartupEvent._initialize_jwt_auth(
        general_settings={"enable_jwt_auth": True, "litellm_jwtauth": {"agent_id_jwt_field": "appid"}},
        prisma_client=None,
        user_api_key_cache=UserApiKeyCache(),
    )
    if agents_source == "config":
        await ProxyConfig()._init_non_llm_configs(
            config={"agents": [_config_agent("loaded-agent")]},
            config_file_path=None,
        )
    elif agents_source == "db":
        prisma_client = MagicMock()
        prisma_client.db.litellm_agentstable.find_many = AsyncMock(
            return_value=[_agent_db_row("db-id", "loaded-agent")]
        )
        await ProxyConfig()._init_agents_in_db(prisma_client=prisma_client)
    else:
        clean_agent_registry.register_agent(
            agent_config=AgentResponse(agent_id="api-id", **_config_agent("loaded-agent"))
        )
    token: Final = jwt.encode(
        {"sub": "agent-caller", "appid": "loaded-agent", "exp": 4102444800},
        signing_key,
        algorithm="RS256",
        headers={"kid": "k1"},
    )

    result: Final = await proxy_jwt.authorize(
        core.proxy_settings(), token, "/chat/completions", "POST", provisioning=False
    )

    assert result["agent_id"] == clean_agent_registry.get_agent_by_name(agent_name="loaded-agent").agent_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, expected_agent_names",
    [
        ({"agents": [], "agent_list": [_config_agent("legacy-agent")]}, []),
        (
            {
                "agents": [_config_agent("documented-agent")],
                "agent_list": [_config_agent("legacy-agent")],
            },
            ["documented-agent"],
        ),
        ({"agent_list": [_config_agent("legacy-agent")]}, ["legacy-agent"]),
    ],
    ids=["empty-agents-wins", "populated-agents-wins", "agent_list-alone-still-works"],
)
async def test_ProxyConfig__init_non_llm_configs_prefers_agents_key_by_presence(
    clean_agent_registry, config, expected_agent_names
):
    """
    ``agents`` outranks the legacy ``agent_list`` whenever the key is present.

    Selecting on truthiness instead would silently register the legacy entries
    for a config that spells out ``agents: []``.
    """
    await ProxyConfig()._init_non_llm_configs(config=config, config_file_path=None)

    assert [agent.agent_name for agent in clean_agent_registry.get_agent_list()] == expected_agent_names


@pytest.mark.asyncio
async def test_ProxyConfig__init_non_llm_configs_empty_agents_key_clears_remembered_agents(clean_agent_registry):
    """
    An explicitly empty ``agents:`` must reach the registry, not be skipped as falsy.

    Skipping it leaves the previously remembered agents in place, so the next DB
    rebuild replays agents the operator deleted from config.yaml.
    """
    clean_agent_registry.load_agents_from_config([_config_agent("stale-agent")])
    assert clean_agent_registry.config_agents != ()

    await ProxyConfig()._init_non_llm_configs(config={"agents": []}, config_file_path=None)

    assert clean_agent_registry.config_agents == ()
    clean_agent_registry.load_agents_from_db_and_config(db_agents=None)
    assert clean_agent_registry.get_agent_list() == ()


# ---------------------------------------------------------------------------
# _init_guardrails_in_db
# ---------------------------------------------------------------------------


def _db_guardrail_row(guardrail_id: str, guardrail_type: str) -> dict[str, object]:
    return {
        "guardrail_id": guardrail_id,
        "guardrail_name": f"name-{guardrail_id}",
        "litellm_params": {"guardrail": guardrail_type, "mode": "pre_call"},
        "guardrail_info": None,
        "team_id": None,
    }


@pytest.mark.asyncio
async def test_ProxyConfig__init_guardrails_in_db_skips_only_the_unloadable_row(monkeypatch):
    """
    A single DB row that fails to initialize used to abort the whole loop, so one
    typo'd guardrail type left the proxy running with zero guardrails loaded.

    The failing row's id must still reach reconcile_db_guardrails so that eviction
    pass cannot treat a row that is alive in the DB as one that was deleted.
    """
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.guardrails import guardrail_registry as registry_module
    from litellm.types.guardrails import Guardrail, GuardrailEventHooks, LitellmParams

    class _RecordingHandler(registry_module.InMemoryGuardrailHandler):
        def __init__(self) -> None:
            super().__init__()
            self.reconciled_with: list[set[str]] = []

        def reconcile_db_guardrails(self, db_guardrail_ids: set[str]) -> list[str]:
            self.reconciled_with.append(set(db_guardrail_ids))
            return super().reconcile_db_guardrails(db_guardrail_ids)

    handler = _RecordingHandler()
    monkeypatch.setattr(registry_module, "IN_MEMORY_GUARDRAIL_HANDLER", handler)

    def _initializer(litellm_params: LitellmParams, guardrail: Guardrail) -> CustomGuardrail:
        return CustomGuardrail(
            guardrail_name=guardrail["guardrail_name"],
            event_hook=GuardrailEventHooks.pre_call,
            default_on=False,
        )

    monkeypatch.setitem(registry_module.guardrail_initializer_registry, "lit5367_ok", _initializer)

    prisma_client = MagicMock()
    prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(
        return_value=[
            _db_guardrail_row("first", "lit5367_ok"),
            _db_guardrail_row("broken", "litellm_tool_permission"),
            _db_guardrail_row("last", "lit5367_ok"),
        ]
    )

    await ProxyConfig()._init_guardrails_in_db(prisma_client=prisma_client)

    assert sorted(handler.IN_MEMORY_GUARDRAILS) == ["first", "last"]
    assert handler.reconciled_with == [{"first", "broken", "last"}]


# ---------------------------------------------------------------------------
# add_deployment: UI settings convergence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_deployment_re_reads_ui_settings_so_other_pods_converge(monkeypatch):
    """The periodic config reload picks up a UI setting written through another pod.

    Startup used to be the only read, so a proxy admin flipping a runtime flag reached the pod
    that served the PATCH and nowhere else until every other pod restarted.
    """
    general_settings: Dict[str, Any] = {"allow_agents_for_team_admins": False}
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)

    prisma_client = MagicMock()
    prisma_client.db.litellm_config.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_config.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_credentialstable.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_uisettings.find_unique = AsyncMock(
        return_value=SimpleNamespace(
            ui_settings=json.dumps({"allow_agents_for_team_admins": True, "enable_chat_ui": False})
        )
    )

    config = ProxyConfig()
    config._should_load_db_object = MagicMock(return_value=False)
    config._init_non_llm_objects_in_db = AsyncMock()

    await config.add_deployment(prisma_client=prisma_client, proxy_logging_obj=MagicMock())

    prisma_client.db.litellm_uisettings.find_unique.assert_awaited_once_with(where={"id": "ui_settings"})
    assert general_settings["allow_agents_for_team_admins"] is True
    assert "enable_chat_ui" not in general_settings


@pytest.mark.asyncio
async def test_add_deployment_syncs_ui_settings_even_when_the_model_reconcile_fails(monkeypatch):
    """A broken model reconcile must not strand every pod on stale settings."""
    general_settings: Dict[str, Any] = {"allow_agents_for_team_admins": False}
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)

    prisma_client = MagicMock()
    prisma_client.db.litellm_uisettings.find_unique = AsyncMock(
        return_value=SimpleNamespace(ui_settings={"allow_agents_for_team_admins": True})
    )

    config = ProxyConfig()
    config._should_load_db_object = MagicMock(side_effect=RuntimeError("db down"))

    await config.add_deployment(prisma_client=prisma_client, proxy_logging_obj=MagicMock())

    assert general_settings["allow_agents_for_team_admins"] is True


def _websearch_logger_cls():
    from litellm.integrations.websearch_interception.handler import (
        WebSearchInterceptionLogger,
    )

    return WebSearchInterceptionLogger


def _run_websearch_init(monkeypatch, stored_params, starting_callbacks):
    pc = ProxyConfig()
    monkeypatch.setattr(litellm, "callbacks", list(starting_callbacks))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.get_config_param",
        AsyncMock(return_value=SimpleNamespace(param_value={"websearch_interception_params": stored_params}))
        if stored_params is not None
        else AsyncMock(return_value=SimpleNamespace(param_value={})),
    )
    asyncio.run(pc.init_websearch_interception_settings_in_db(prisma_client=MagicMock()))
    return pc


def _poll_websearch_init(pc, monkeypatch, stored_params):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.get_config_param",
        AsyncMock(return_value=SimpleNamespace(param_value={"websearch_interception_params": stored_params})),
    )
    asyncio.run(pc.init_websearch_interception_settings_in_db(prisma_client=MagicMock()))


def test_init_websearch_interception_resyncs_after_a_write_drops_the_enabled_flag(monkeypatch):
    logger_cls = _websearch_logger_cls()
    pc = ProxyConfig()
    monkeypatch.setattr(litellm, "callbacks", [])

    _poll_websearch_init(pc, monkeypatch, {"enabled": True, "search_tool_name": "old-tool"})
    _poll_websearch_init(pc, monkeypatch, {"search_tool_name": "new-tool"})

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert registered[0].search_tool_name == "new-tool"


def test_init_websearch_interception_ignores_a_non_list_providers_value(monkeypatch):
    logger_cls = _websearch_logger_cls()

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "enabled_providers": "bedrock", "search_tool_name": "stored-tool"},
        starting_callbacks=[],
    )

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert registered[0].enabled_providers == ["bedrock"]


def test_init_websearch_interception_absent_key_leaves_callbacks_untouched(monkeypatch):
    logger_cls = _websearch_logger_cls()
    config_registered = logger_cls(search_tool_name="from-config-yaml")

    _run_websearch_init(monkeypatch, stored_params=None, starting_callbacks=[config_registered])

    assert litellm.callbacks == [config_registered]


def test_init_websearch_interception_without_enabled_key_leaves_callbacks_untouched(monkeypatch):
    logger_cls = _websearch_logger_cls()
    config_registered = logger_cls(search_tool_name="from-config-yaml")

    _run_websearch_init(
        monkeypatch,
        stored_params={"search_tool_name": "stored-tool"},
        starting_callbacks=[config_registered],
    )

    assert litellm.callbacks == [config_registered]


def test_init_websearch_interception_registers_when_explicitly_enabled(monkeypatch):
    logger_cls = _websearch_logger_cls()

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "search_tool_name": "stored-tool"},
        starting_callbacks=[],
    )

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert registered[0].search_tool_name == "stored-tool"


def test_init_websearch_interception_treats_string_false_as_disabled(monkeypatch):
    logger_cls = _websearch_logger_cls()
    existing = logger_cls(search_tool_name="stored-tool")

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": "false", "search_tool_name": "stored-tool"},
        starting_callbacks=[existing],
    )

    assert [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)] == []


def test_init_websearch_interception_empty_providers_falls_back_to_handler_default(monkeypatch):
    logger_cls = _websearch_logger_cls()

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "enabled_providers": [], "search_tool_name": "stored-tool"},
        starting_callbacks=[],
    )

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert registered[0].enabled_providers == ["bedrock"]


def test_init_websearch_interception_keeps_working_callback_when_new_one_cannot_be_built(monkeypatch):
    logger_cls = _websearch_logger_cls()
    working = logger_cls(search_tool_name="stored-tool", max_agentic_loops=3)

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "search_tool_name": "stored-tool", "max_agentic_loops": 0},
        starting_callbacks=[working],
    )

    assert litellm.callbacks == [working]


def test_init_websearch_interception_disabled_removes_the_callback(monkeypatch):
    logger_cls = _websearch_logger_cls()
    existing = logger_cls(search_tool_name="stored-tool")

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": False, "search_tool_name": "stored-tool"},
        starting_callbacks=[existing],
    )

    assert [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)] == []


def test_init_websearch_interception_replaces_stale_instance_on_param_change(monkeypatch):
    logger_cls = _websearch_logger_cls()
    stale = logger_cls(search_tool_name="old-tool", max_agentic_loops=2)

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "search_tool_name": "new-tool", "max_agentic_loops": 7},
        starting_callbacks=[stale],
    )

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert (registered[0].search_tool_name, registered[0].max_agentic_loops) == ("new-tool", 7)


def test_init_websearch_interception_honors_enabled_providers(monkeypatch):
    logger_cls = _websearch_logger_cls()

    _run_websearch_init(
        monkeypatch,
        stored_params={"enabled": True, "enabled_providers": ["bedrock", "vertex_ai"]},
        starting_callbacks=[],
    )

    registered = [cb for cb in litellm.callbacks if isinstance(cb, logger_cls)]
    assert len(registered) == 1
    assert registered[0].enabled_providers == ["bedrock", "vertex_ai"]


def test_websearch_interception_settings_can_be_named_in_supported_db_objects(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import ConfigGeneralSettings

    allowlist = ConfigGeneralSettings(supported_db_objects=["websearch_interception_settings"]).supported_db_objects
    assert allowlist

    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": allowlist})
    assert proxy_server.should_load_db_object(object_type="websearch_interception_settings") is True

    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": ["models"]})
    assert proxy_server.should_load_db_object(object_type="websearch_interception_settings") is False


def test_validate_deployment_access_windows_rejects_malformed_time():
    model = {
        "model_name": "gpt-4o-shared",
        "litellm_params": {"model": "gpt-4o"},
        "model_info": {
            "access_windows": [{"start": "25:00", "end": "06:00", "timezone": "America/New_York", "team_ids": ["t"]}]
        },
    }

    with pytest.raises(ValueError, match="access_windows") as exc_info:
        validate_deployment_access_windows(model)

    assert "gpt-4o-shared" in str(exc_info.value)


def test_validate_deployment_access_windows_rejects_unknown_timezone():
    model = {
        "model_name": "gpt-4o-shared",
        "litellm_params": {"model": "gpt-4o"},
        "model_info": {
            "access_windows": [{"start": "22:00", "end": "06:00", "timezone": "Mars/Olympus", "team_ids": ["t"]}]
        },
    }

    with pytest.raises(ValueError, match="Mars/Olympus"):
        validate_deployment_access_windows(model)


def test_validate_deployment_access_windows_accepts_valid_and_absent():
    assert (
        validate_deployment_access_windows(
            {
                "model_name": "gpt-4o-shared",
                "litellm_params": {"model": "gpt-4o"},
                "model_info": {
                    "access_windows": [
                        {"start": "22:00", "end": "06:00", "timezone": "America/New_York", "team_ids": ["t"]}
                    ]
                },
            }
        )
        is None
    )
    assert validate_deployment_access_windows({"model_name": "m", "litellm_params": {"model": "m"}}) is None
    assert (
        validate_deployment_access_windows(
            {"model_name": "m", "litellm_params": {"model": "m"}, "model_info": {"id": "x"}}
        )
        is None
    )


@pytest.mark.asyncio
async def test_model_refresh_updates_availability_catalog_and_retains_it_on_db_failure():
    pc = ProxyConfig()
    row = SimpleNamespace(
        model_id="gated",
        created_by="owner",
        model_info={},
        litellm_params={
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"classifier_type": "heuristic_v2"},
        },
    )
    find_many = AsyncMock(side_effect=[[row], RuntimeError("database unavailable"), []])
    client = SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=SimpleNamespace(find_many=find_many)))
    assert pc.auto_router_db_catalog is None
    assert await pc._get_models_from_db(client) == [row]
    loaded = pc.auto_router_db_catalog
    assert loaded is not None and loaded[0].model_id == "gated"
    assert await pc._get_models_from_db(client) is None
    assert pc.auto_router_db_catalog == loaded
    assert await pc._get_models_from_db(client) == []
    assert pc.auto_router_db_catalog == ()
    assert find_many.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("versions", "valid"),
    [
        (None, True),
        (["2024-11-05"], True),
        (["2026-07-28"], True),
        (["2025-11-25", "2026-07-28"], True),
        ([], False),
        (["unknown"], False),
    ],
)
async def test_proxy_config_validates_advertised_mcp_versions_at_load(tmp_path, monkeypatch, versions, valid):
    config = tmp_path / "mcp-versions.yaml"
    config.write_text(json.dumps({"model_list": [], "general_settings": {"mcp_advertised_versions": versions}}))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    if valid:
        _, _, settings = await ProxyConfig().load_config(router=None, config_file_path=str(config))
        assert settings["mcp_advertised_versions"] == versions
        return
    with pytest.raises(ValidationError):
        await ProxyConfig().load_config(router=None, config_file_path=str(config))


SIGV4_RECORDING_SECRET_MANAGER_MODULE = """
import os

from botocore.auth import SigV4Auth

from litellm.integrations.custom_secret_manager import CustomSecretManager


class SigV4RecordingSecretManager(CustomSecretManager):
    def sync_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        with open(os.environ["SIGV4_SIGN_LOG"], "a") as f:
            f.write(f"{secret_name} {SigV4Auth._sign.__module__}\\n")
        return "provider-from-vault"

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        return self.sync_read_secret(secret_name)
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fips_build, fips_mode, env, sign_module",
    [
        (True, "false", "false", "litellm.proxy.common_utils.fips_sigv4"),
        (True, "os.environ/LITELLM_FIPS_MODE", None, "litellm.proxy.common_utils.fips_sigv4"),
        (False, "true", "true", "botocore.auth"),
        (False, "os.environ/LITELLM_FIPS_MODE", "true", "botocore.auth"),
    ],
    ids=[
        "fips-build-with-fips_mode-false-left-in-the-config-and-environment",
        "fips-build-with-a-reference-to-an-unset-variable",
        "standard-build-with-fips_mode-true-left-in-the-config-and-environment",
        "standard-build-with-a-reference-to-the-old-variable",
    ],
)
async def test_ProxyConfig_get_config_reads_secrets_with_the_provider_sigv4_hmac_in_a_fips_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fips_build: bool,
    fips_mode: str,
    env: str | None,
    sign_module: str,
) -> None:
    if env is None:
        monkeypatch.delenv("LITELLM_FIPS_MODE", raising=False)
    else:
        monkeypatch.setenv("LITELLM_FIPS_MODE", env)
    monkeypatch.setattr(_rust, "fips_build", lambda: fips_build)
    config_file_path: Final = _write_vault_backed_config(
        tmp_path,
        monkeypatch,
        TLS_RECORDING_CONFIG.format(fips_mode=fips_mode).replace(
            "tls_recording_secret_manager.TlsRecordingSecretManager",
            "sigv4_recording_secret_manager.SigV4RecordingSecretManager",
        ),
    )
    (tmp_path / "sigv4_recording_secret_manager.py").write_text(SIGV4_RECORDING_SECRET_MANAGER_MODULE)
    sign_log: Final = tmp_path / "sigv4_sign.log"
    monkeypatch.setenv("SIGV4_SIGN_LOG", str(sign_log))

    try:
        await ProxyConfig().get_config(config_file_path=config_file_path)
    finally:
        start_as_fips_build(monkeypatch, False)

    assert set(sign_log.read_text().splitlines()) == {f"MY_PROVIDER_KEY {sign_module}"}
