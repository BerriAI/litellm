"""
Test that register_model() in completion() and embedding() passes all
custom pricing fields from kwargs and model_info, not just the base
input/output costs.

Previously, only input_cost_per_token, output_cost_per_token, and
litellm_provider were forwarded. Fields like cache_read_input_token_cost,
mode, and supports_prompt_caching were dropped, causing incorrect cost
calculations for DB-sourced models with prompt caching pricing.
"""

import asyncio
import copy
import datetime
import itertools
import json
import os
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Final, NoReturn

import pytest
import time_machine

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
    model_cost_inputs,
)
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.rust_bridge._rust import RustTableSwapped
from litellm.types.utils import (
    Choices,
    CompletionTokensDetailsWrapper,
    Message,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)


def _snapshot_model_cost_entries(keys):
    return {key: copy.deepcopy(litellm.model_cost.get(key)) for key in keys}


def _restore_model_cost_entries(original_entries):
    for key, value in original_entries.items():
        if value is None:
            litellm.model_cost.pop(key, None)
        else:
            litellm.model_cost[key] = value
    publish(litellm.model_cost)


def test_register_model_receives_cache_pricing_fields():
    """End-to-end: when register_model is called with a full pricing entry,
    the cache pricing fields should be present in litellm.model_cost."""
    model_key = "openai/test-custom-model-with-cache-pricing"

    litellm.register_model(
        {
            model_key: {
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
                "cache_read_input_token_cost": 0.00025,
                "supports_prompt_caching": True,
                "mode": "chat",
                "max_tokens": 8192,
                "litellm_provider": "openai",
            }
        }
    )

    registered = litellm.model_cost.get(model_key)
    assert registered is not None, f"{model_key} should be in model_cost"
    assert registered["cache_read_input_token_cost"] == 0.00025
    assert registered["supports_prompt_caching"] is True
    assert registered["mode"] == "chat"
    assert registered["max_tokens"] == 8192

    # Cleanup
    litellm.model_cost.pop(model_key, None)


def test_register_model_given_neither_a_table_nor_a_url_registers_nothing():
    registered: Final = model_cost_inputs.registered_keys()

    assert litellm.register_model(None) is None

    assert model_cost_inputs.registered_keys() == registered


def test_register_model_strips_none_litellm_provider():
    """``get_model_info`` returns ``litellm_provider: None`` for deployments
    registered without a provider (e.g. ``Router.add_deployment`` flows).
    ``register_model`` must not persist that None into ``model_cost``,
    otherwise ``_check_provider_match`` will drop custom pricing on
    subsequent cost lookups.

    Regression test for https://github.com/BerriAI/litellm/issues/28336.
    """
    from litellm.utils import _check_provider_match

    model_key = "test-custom-pricing-no-provider-28336"
    litellm.model_cost.pop(model_key, None)

    try:
        litellm.register_model(
            {
                model_key: {
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                }
            }
        )

        registered = litellm.model_cost.get(model_key)
        assert registered is not None, f"{model_key} should be in model_cost"
        # The key may be absent entirely, but if present it must not be None.
        assert "litellm_provider" not in registered or registered["litellm_provider"] is not None
        # Downstream consumers must accept this entry for any provider,
        # mirroring what the cost calculator does.
        assert _check_provider_match(registered, "openai") is True
        assert _check_provider_match(registered, "anthropic") is True
    finally:
        litellm.model_cost.pop(model_key, None)


def test_register_model_strips_none_litellm_provider_from_get_model_info(monkeypatch):
    """Directly exercise the strip in ``register_model``.

    The companion test above hits the ``except Exception`` branch where
    ``existing_model`` is an empty dict, so the ``pop`` is a no-op. This
    test patches the catalog lookup to return the failure mode the strip
    was added to handle, namely a populated dict whose ``litellm_provider``
    is ``None``. Without the strip, the merged entry in
    ``litellm.model_cost`` would carry ``litellm_provider: None`` and
    ``_check_provider_match`` would drop custom pricing.

    Regression test for https://github.com/BerriAI/litellm/issues/28336.
    """
    from litellm import utils as litellm_utils
    from litellm.utils import _check_provider_match

    model_key = "test-strip-none-provider-from-get-model-info-28336"
    litellm.model_cost.pop(model_key, None)

    def _fake_get_model_info(model, *args, **kwargs):
        assert model == model_key
        return {
            "key": model_key,
            "litellm_provider": None,
            "mode": "chat",
            "max_tokens": 4096,
        }

    monkeypatch.setattr(litellm_utils, "get_model_info_helper", _fake_get_model_info)

    try:
        litellm.register_model(
            {
                model_key: {
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                }
            }
        )

        registered = litellm.model_cost.get(model_key)
        assert registered is not None, f"{model_key} should be in model_cost"
        # The strip must have removed the None-valued provider that
        # ``get_model_info`` returned. The key may be absent entirely, but
        # it must never be present with value ``None``.
        assert "litellm_provider" not in registered or (registered["litellm_provider"] is not None), (
            "register_model failed to strip litellm_provider=None returned "
            f"by get_model_info, got {registered.get('litellm_provider')!r}"
        )
        # Metadata from the patched catalog lookup must still flow
        # through, so we know the strip did not nuke the rest of the entry.
        assert registered.get("mode") == "chat"
        assert registered.get("max_tokens") == 4096
        # And custom pricing from the registration call must be preserved.
        assert registered.get("input_cost_per_token") == 0.001
        assert registered.get("output_cost_per_token") == 0.002
        # Downstream _check_provider_match must accept any provider for
        # this entry, mirroring the cost calculator path.
        assert _check_provider_match(registered, "openai") is True
        assert _check_provider_match(registered, "anthropic") is True
    finally:
        litellm.model_cost.pop(model_key, None)


def test_register_model_inherits_builtin_cache_pricing_for_unmapped_key(monkeypatch):
    """Registering a custom override under a key shape that
    ``get_model_info`` cannot resolve (e.g. a triple provider prefix like
    ``bedrock/bedrock/bedrock/us.anthropic.claude-sonnet-4-6``; a double
    prefix now resolves like a routing prefix) must still inherit
    the built-in cache pricing for the underlying model.

    Before the fix ``register_model`` fell back to an empty ``existing_model``
    so the merged entry only carried the fields the user set explicitly
    (input/output cost). ``cache_creation_input_token_cost`` and
    ``cache_read_input_token_cost`` were absent, and the cost calculator
    silently charged 0 for every cache token, dropping the bulk of the bill
    for cache-heavy Anthropic traffic.

    Regression for the cache-pricing dropout under partial overrides.
    """
    from litellm.cost.shared.token_cost import generic_cost_per_token
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    original_model_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    builtin_key = "us.anthropic.claude-sonnet-4-6"
    registered_key = f"bedrock/bedrock/bedrock/{builtin_key}"
    builtin = litellm.model_cost[builtin_key]

    assert builtin["cache_creation_input_token_cost"] > 0
    assert builtin["cache_read_input_token_cost"] > 0

    try:
        litellm.register_model(
            {
                registered_key: {
                    "input_cost_per_token": builtin["input_cost_per_token"],
                    "output_cost_per_token": builtin["output_cost_per_token"],
                    "litellm_provider": "bedrock",
                }
            }
        )

        registered = litellm.model_cost[registered_key]
        assert registered.get("cache_creation_input_token_cost") == builtin["cache_creation_input_token_cost"]
        assert registered.get("cache_read_input_token_cost") == builtin["cache_read_input_token_cost"]
        assert registered["litellm_provider"] == "bedrock"

        usage = Usage(
            prompt_tokens=1100,
            completion_tokens=100,
            total_tokens=1200,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=800,
                text_tokens=100,
            ),
            cache_creation_input_tokens=200,
        )

        input_cost, output_cost = generic_cost_per_token(
            model=registered_key,
            usage=usage,
            custom_llm_provider="bedrock",
        )

        text_only_cost = builtin["input_cost_per_token"] * 100
        expected_input_cost = (
            text_only_cost
            + builtin["cache_read_input_token_cost"] * 800
            + builtin["cache_creation_input_token_cost"] * 200
        )
        assert abs(input_cost - expected_input_cost) < 1e-12
        assert abs(output_cost - builtin["output_cost_per_token"] * 100) < 1e-12
        assert input_cost > text_only_cost + 1e-12
    finally:
        litellm.model_cost.pop(registered_key, None)
        litellm.model_cost = original_model_cost
        os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        from litellm.litellm_core_utils.model_cost_table import publish

        publish(litellm.model_cost)


def test_register_model_warns_when_no_builtin_match_for_cache_pricing(caplog):
    """When a custom override is registered under a key that neither
    ``get_model_info`` nor any prefix/region variant can resolve to a
    built-in entry, ``register_model`` must warn that cache cost fields will
    default to 0 instead of silently producing an under-billed entry.
    """
    import logging

    from litellm._logging import verbose_logger

    registered_key = "bedrock/totally-made-up-model-alias-xyz"
    litellm.model_cost.pop(registered_key, None)

    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            litellm.register_model(
                {
                    registered_key: {
                        "input_cost_per_token": 0.001,
                        "output_cost_per_token": 0.002,
                        "litellm_provider": "bedrock",
                    }
                }
            )

        assert any(
            registered_key in record.message and "cache_creation_input_token_cost" in record.message
            for record in caplog.records
        ), "expected a warning naming the unmapped key and the cache cost fields"
    finally:
        litellm.model_cost.pop(registered_key, None)


def test_register_model_no_warning_without_custom_pricing(caplog):
    """LIT-6318: an entry with no custom pricing (e.g. router deployment
    metadata) never drives cost calculation, so registering it under an
    unmatched key must not emit the missing-cache-pricing warning.
    """
    import logging

    from litellm._logging import verbose_logger

    registered_key = "azure/lit6318-deployment-without-pricing"
    litellm.model_cost.pop(registered_key, None)

    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            litellm.register_model(
                {
                    registered_key: {
                        "litellm_provider": "azure",
                        "base_model": "azure/text-embedding-3-large",
                    }
                }
            )

        assert not any("register_model" in record.message for record in caplog.records), (
            "entry without custom pricing must register silently"
        )
    finally:
        litellm.model_cost.pop(registered_key, None)


def test_register_model_no_warning_for_tiered_pricing_without_cache_costs(caplog):
    """LIT-6318: tiered pricing bills cache reads at the tier's input rate when
    cache costs are omitted, so a tiered entry must not trigger the
    cache-defaults-to-0 warning.
    """
    import logging

    from litellm._logging import verbose_logger

    registered_key = "bedrock/lit6318-tiered-priced-model"
    litellm.model_cost.pop(registered_key, None)

    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            litellm.register_model(
                {
                    registered_key: {
                        "litellm_provider": "bedrock",
                        "tiered_pricing": [
                            {
                                "range": [0, 200000],
                                "input_cost_per_token": 1e-06,
                                "output_cost_per_token": 5e-06,
                            }
                        ],
                    }
                }
            )

        assert not any("register_model" in record.message for record in caplog.records), (
            "tiered pricing entry must register silently"
        )
    finally:
        litellm.model_cost.pop(registered_key, None)


def test_router_deployment_without_custom_pricing_registers_silently(caplog):
    """LIT-6318: the router registers every deployment under its hashed id and
    its backend key. Deployments without custom pricing are costed at request
    time from the underlying model name, so startup must not warn about them.
    """
    import logging

    from litellm import Router
    from litellm._logging import verbose_logger

    deployment_model = "azure/lit6318-my-deployment-name"
    deployment_id = "lit6318-no-pricing-deployment"
    snapshot = _snapshot_model_cost_entries([deployment_model, deployment_id])

    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            Router(
                model_list=[
                    {
                        "model_name": "indexing",
                        "litellm_params": {
                            "model": deployment_model,
                            "api_base": "https://example.openai.azure.com",
                            "api_key": "fake-key",
                        },
                        "model_info": {
                            "id": deployment_id,
                            "base_model": "azure/text-embedding-3-large",
                        },
                    }
                ]
            )

        register_warnings = [record.message for record in caplog.records if "register_model" in record.message]
        assert not register_warnings, register_warnings
    finally:
        _restore_model_cost_entries(snapshot)


def test_router_custom_priced_deployment_warning_names_model_not_hash(caplog):
    """LIT-6318: when a custom-priced deployment genuinely lacks cache pricing
    and no built-in entry matches, the warning must name the deployment's
    model rather than its opaque hashed id.
    """
    import logging

    from litellm import Router
    from litellm._logging import verbose_logger

    deployment_model = "bedrock/lit6318-totally-made-up-model"
    deployment_id = "lit6318-custom-priced-deployment-hash"
    snapshot = _snapshot_model_cost_entries([deployment_model, deployment_id])

    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            Router(
                model_list=[
                    {
                        "model_name": "made-up",
                        "litellm_params": {
                            "model": deployment_model,
                            "aws_region_name": "us-east-1",
                            "input_cost_per_token": 1e-06,
                            "output_cost_per_token": 5e-06,
                        },
                        "model_info": {"id": deployment_id},
                    }
                ]
            )

        register_warnings = [record.message for record in caplog.records if "register_model" in record.message]
        assert register_warnings, "expected a warning for missing cache pricing"
        for message in register_warnings:
            assert deployment_id not in message, message
            assert deployment_model in message, message
    finally:
        _restore_model_cost_entries(snapshot)


def test_register_model_router_add_deployment_custom_pricing_applies():
    """End-to-end regression for https://github.com/BerriAI/litellm/issues/28336.

    ``Router.add_deployment`` registers custom pricing without passing
    ``litellm_provider``. Cost calculation must still pick up the custom
    pricing instead of falling back to the default provider price.
    """
    from litellm import Router

    model_key = "router-add-deployment-custom-pricing-28336"
    deployment_model = f"openai/{model_key}"
    litellm.model_cost.pop(model_key, None)
    litellm.model_cost.pop(deployment_model, None)

    router = Router(
        model_list=[
            {
                "model_name": model_key,
                "litellm_params": {
                    "model": deployment_model,
                    "api_key": "fake-key-for-registration",
                    "input_cost_per_token": 0.00042,
                    "output_cost_per_token": 0.00084,
                },
                "model_info": {"id": "deployment-28336"},
            }
        ]
    )

    try:
        # ``add_deployment`` runs as part of ``Router.__init__``; the
        # registered entry must not block ``_check_provider_match`` for
        # the deployment's provider.
        from litellm.utils import _check_provider_match

        registered_keys = [k for k in (deployment_model, model_key) if k in litellm.model_cost]
        assert registered_keys, (
            f"Router.add_deployment did not register custom pricing for {model_key} / {deployment_model}"
        )
        for k in registered_keys:
            assert _check_provider_match(litellm.model_cost[k], "openai") is True, (
                f"custom pricing for {k} was dropped by _check_provider_match"
            )
    finally:
        litellm.model_cost.pop(model_key, None)
        litellm.model_cost.pop(deployment_model, None)
        del router


def test_embedding_router_zero_pricing_does_not_clobber_builtin_pricing():
    """LIT-3991: a router-originated embedding request that carries explicit
    zero custom pricing (e.g. resolved through an ``openai/*`` wildcard
    deployment with ``input_cost_per_token: 0``) must not overwrite the shared
    ``openai/text-embedding-3-small`` entry in ``litellm.model_cost``. Before
    the fix, one call through the wildcard poisoned the shared key and every
    sibling deployment relying on built-in pricing logged $0 until restart.
    """
    shared_key = "openai/text-embedding-3-small"
    deployment_id = "lit3991-wildcard-embed-zero"
    snapshot = _snapshot_model_cost_entries([shared_key, "text-embedding-3-small", deployment_id])
    builtin_input_cost = litellm.get_model_info(model=shared_key)["input_cost_per_token"]
    assert builtin_input_cost > 0

    try:
        litellm.embedding(
            model=shared_key,
            input=["hello"],
            api_key="fake-key",
            input_cost_per_token=0.0,
            output_cost_per_token=0.0,
            model_info={"id": deployment_id},
            metadata={"model_info": {"id": deployment_id}},
            mock_response=[0.1, 0.2],
        )

        assert litellm.get_model_info(model=shared_key)["input_cost_per_token"] == builtin_input_cost, (
            "wildcard deployment's zero pricing leaked into the shared model_cost key"
        )
        assert deployment_id not in litellm.model_cost

        sibling_response = litellm.embedding(
            model=shared_key,
            input=["hello"],
            api_key="fake-key",
            mock_response=[0.1, 0.2],
        )
        sibling_cost = litellm.completion_cost(completion_response=sibling_response, call_type="embedding")
        assert sibling_cost == pytest.approx(10 * builtin_input_cost)
    finally:
        _restore_model_cost_entries(snapshot)


def test_embedding_router_custom_pricing_costs_request_via_deployment_id():
    """A Router registers the deployment's pricing under its id when the deployment is added. The routed request
    is costed from that entry, and the shared backend key keeps the built-in rate for siblings."""
    shared_key = "openai/text-embedding-3-small"
    deployment_id = "lit3991-wildcard-embed-custom"
    override_input_cost = 5e-05
    snapshot = _snapshot_model_cost_entries([shared_key, "text-embedding-3-small", deployment_id])
    builtin_input_cost = litellm.get_model_info(model=shared_key)["input_cost_per_token"]
    assert builtin_input_cost != override_input_cost

    try:
        litellm.register_model(
            {
                deployment_id: {
                    "input_cost_per_token": override_input_cost,
                    "output_cost_per_token": override_input_cost * 2,
                    "litellm_provider": "openai",
                    "mode": "embedding",
                }
            }
        )
        response = litellm.embedding(
            model=shared_key,
            input=["hello"],
            api_key="fake-key",
            input_cost_per_token=override_input_cost,
            output_cost_per_token=override_input_cost * 2,
            model_info={"id": deployment_id},
            metadata={"model_info": {"id": deployment_id}},
            mock_response=[0.1, 0.2],
        )

        assert response._hidden_params["response_cost"] == pytest.approx(
            response.usage.prompt_tokens * override_input_cost
        )
        assert litellm.get_model_info(model=shared_key)["input_cost_per_token"] == builtin_input_cost
    finally:
        _restore_model_cost_entries(snapshot)


def test_completion_router_zero_pricing_does_not_clobber_builtin_pricing():
    """Same isolation as the embedding path, exercised through completion()."""
    shared_key = "openai/gpt-4o-mini"
    deployment_id = "lit3991-wildcard-chat-zero"
    snapshot = _snapshot_model_cost_entries([shared_key, "gpt-4o-mini", deployment_id])
    builtin_input_cost = litellm.get_model_info(model=shared_key)["input_cost_per_token"]
    assert builtin_input_cost > 0

    try:
        litellm.completion(
            model=shared_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            input_cost_per_token=0.0,
            output_cost_per_token=0.0,
            model_info={"id": deployment_id},
            metadata={"model_info": {"id": deployment_id}},
            mock_response="hello back",
        )

        assert litellm.get_model_info(model=shared_key)["input_cost_per_token"] == builtin_input_cost, (
            "wildcard deployment's zero pricing leaked into the shared model_cost key"
        )
        assert deployment_id not in litellm.model_cost
    finally:
        _restore_model_cost_entries(snapshot)


def test_embedding_direct_sdk_custom_pricing_prices_the_call_without_writing_the_cost_map():
    """A direct SDK call with its own prices is costed with them and leaves ``litellm.model_cost`` alone, so the
    next call for the same model name, and every other deployment of it, is priced from the cost map again."""
    model_key: Final = "openai/lit3991-direct-sdk-embed-model"
    override_input_cost: Final = 3e-05
    try:
        response: Final = litellm.embedding(
            model=model_key,
            input=["hello"],
            api_key="fake-key",
            input_cost_per_token=override_input_cost,
            output_cost_per_token=override_input_cost * 2,
            mock_response=[0.1, 0.2],
        )

        assert model_key not in litellm.model_cost
        assert response._hidden_params["response_cost"] == pytest.approx(
            response.usage.prompt_tokens * override_input_cost
        )

        plain: Final = litellm.embedding(model=model_key, input=["hello"], api_key="fake-key", mock_response=[0.1, 0.2])
        assert plain._hidden_params["response_cost"] != response._hidden_params["response_cost"]
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_register_model_keeps_a_catalog_rows_own_prices_when_the_lookup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    geo_key: Final = "au.anthropic.lit-5853-geo-model"
    geo_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3.3e-06,
        "output_cost_per_token": 1.65e-05,
        "cache_read_input_token_cost": 3.3e-07,
    }
    sibling_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3e-06,
        "output_cost_per_token": 1.5e-05,
        "cache_read_input_token_cost": 3e-07,
    }
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            geo_key: dict(geo_row),
            "anthropic.lit-5853-geo-model": sibling_row,
        },
    )
    publish(litellm.model_cost)

    def lookup_tripped_by_a_concurrent_registration(
        model: str,
        custom_llm_provider: str | None = None,
        *,
        catalog_only: bool = False,
        own_names_only: bool = False,
    ) -> NoReturn:
        raise RuntimeError("dictionary changed size during iteration")

    with pytest.MonkeyPatch.context() as lookup_patch:
        lookup_patch.setattr(litellm.utils, "get_model_info_helper", lookup_tripped_by_a_concurrent_registration)
        litellm.register_model({geo_key: {"mode": "chat"}}, persist_across_reloads=False)

    try:
        for field in ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost"):
            assert litellm.model_cost[geo_key][field] == geo_row[field]
            assert litellm.get_model_info(geo_key)[field] == geo_row[field]
        assert litellm.model_cost[geo_key]["litellm_provider"] == geo_row["litellm_provider"]
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize("route", ["", "converse/", "invoke/"])
def test_register_model_leaves_no_shadow_key_when_the_lookup_trips_once(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    catalog_key: Final = "au.anthropic.lit-5853-geo-model"
    alias: Final = f"bedrock/{route}{catalog_key}"
    repriced_input_cost: Final = 9e-06
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            catalog_key: {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                "input_cost_per_token": 3.3e-06,
                "output_cost_per_token": 1.65e-05,
            },
        },
    )
    publish(litellm.model_cost)
    real_lookup: Final = litellm.utils.get_model_info_helper
    lookups: Final = itertools.count()

    def lookup_tripped_once_by_a_concurrent_registration(
        model: str,
        custom_llm_provider: str | None = None,
        *,
        catalog_only: bool = False,
        own_names_only: bool = False,
    ) -> object:
        if next(lookups) == 0:
            raise RuntimeError("dictionary changed size during iteration")
        return real_lookup(
            model=model,
            custom_llm_provider=custom_llm_provider,
            catalog_only=catalog_only,
            own_names_only=own_names_only,
        )

    with pytest.MonkeyPatch.context() as lookup_patch:
        lookup_patch.setattr(litellm.utils, "get_model_info_helper", lookup_tripped_once_by_a_concurrent_registration)
        litellm.register_model({alias: {"litellm_provider": "bedrock", "mode": "chat"}}, persist_across_reloads=False)
    litellm.register_model({catalog_key: {"input_cost_per_token": repriced_input_cost}}, persist_across_reloads=False)

    try:
        assert litellm.get_model_info(alias)["key"] == catalog_key
        assert litellm.get_model_info(alias)["input_cost_per_token"] == repriced_input_cost
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize("key_prefix", ["", "bedrock/", "bedrock/converse/"])
def test_register_model_bills_a_catalog_rows_tier_rates_the_same_when_the_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, key_prefix: str
) -> None:
    from litellm.types.utils import ModelResponse, Usage

    catalog_key: Final = "au.anthropic.lit-5853-tiered-geo-model"
    registered_key: Final = f"{key_prefix}{catalog_key}"
    catalog_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3.3e-06,
        "output_cost_per_token": 1.65e-05,
        "input_cost_per_token_above_200k_tokens": 6.6e-06,
        "output_cost_per_token_above_200k_tokens": 2.475e-05,
    }
    builtin_cost_map: Final = litellm.get_model_cost_map(url="")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    def lookup_tripped_by_a_concurrent_registration(
        model: str,
        custom_llm_provider: str | None = None,
        *,
        catalog_only: bool = False,
        own_names_only: bool = False,
    ) -> NoReturn:
        raise RuntimeError("dictionary changed size during iteration")

    def long_prompt_cost_after_registering_with(lookup: Callable[..., object]) -> float:
        monkeypatch.setattr(litellm, "model_cost", {**builtin_cost_map, catalog_key: dict(catalog_row)})
        publish(litellm.model_cost)
        with pytest.MonkeyPatch.context() as lookup_patch:
            lookup_patch.setattr(litellm.utils, "get_model_info_helper", lookup)
            litellm.register_model(
                {
                    registered_key: {
                        "litellm_provider": "bedrock",
                        "input_cost_per_token": 1e-06,
                        "output_cost_per_token": 2e-06,
                    }
                },
                persist_across_reloads=False,
            )
        return litellm.completion_cost(
            completion_response=ModelResponse(
                model=registered_key,
                usage=Usage(prompt_tokens=250_000, completion_tokens=1_000, total_tokens=251_000),
            ),
            model=registered_key,
            custom_llm_provider="bedrock",
        )

    try:
        assert long_prompt_cost_after_registering_with(lookup_tripped_by_a_concurrent_registration) == pytest.approx(
            long_prompt_cost_after_registering_with(litellm.utils.get_model_info_helper)
        )
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize("lookup_trips", [False, True])
def test_register_model_prices_a_provider_less_azure_ai_key_without_repricing_the_openai_row(
    monkeypatch: pytest.MonkeyPatch, lookup_trips: bool
) -> None:
    openai_key: Final = "lit-5853-openai-model"
    azure_ai_key: Final = f"azure_ai/{openai_key}"
    openai_row: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 1.5e-05,
    }
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://lit-5853.openai.azure.com")
    monkeypatch.setattr(litellm, "model_cost", {**litellm.get_model_cost_map(url=""), openai_key: dict(openai_row)})
    monkeypatch.setattr(
        litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, openai_key}
    )
    publish(litellm.model_cost)

    def lookup_tripped_by_a_concurrent_registration(
        model: str,
        custom_llm_provider: str | None = None,
        *,
        catalog_only: bool = False,
        own_names_only: bool = False,
    ) -> NoReturn:
        raise RuntimeError("dictionary changed size during iteration")

    with pytest.MonkeyPatch.context() as lookup_patch:
        if lookup_trips:
            lookup_patch.setattr(litellm.utils, "get_model_info_helper", lookup_tripped_by_a_concurrent_registration)
        litellm.register_model(
            {azure_ai_key: {"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}},
            persist_across_reloads=False,
        )

    try:
        assert litellm.model_cost[openai_key] == openai_row
        assert litellm.cost_per_token(model=azure_ai_key, prompt_tokens=1000, completion_tokens=1000) == pytest.approx(
            (1e-03, 2e-03)
        )
    finally:
        publish(litellm.model_cost)


def _publish(cost_map: dict[str, dict[str, object]]) -> None:
    publish(cost_map)


def test_register_model_keeps_the_prices_a_reload_adopts_while_it_registers(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog_key: Final = "au.anthropic.lit-5853-reloaded-model"
    deployment_key: Final = f"bedrock/{catalog_key}"
    catalog_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3.3e-06,
        "output_cost_per_token": 1.65e-05,
    }
    reloaded_input_cost: Final = 6.6e-06
    builtin_cost_map: Final = litellm.get_model_cost_map(url="")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", {**builtin_cost_map, catalog_key: dict(catalog_row)})
    publish(litellm.model_cost)
    reloaded_cost_map: Final = {
        **builtin_cost_map,
        catalog_key: {**catalog_row, "input_cost_per_token": reloaded_input_cost},
    }
    real_lookup: Final = litellm.utils.get_model_info_helper

    def lookup_racing_a_price_data_reload(
        model: str,
        custom_llm_provider: str | None = None,
        *,
        catalog_only: bool = False,
        own_names_only: bool = False,
    ) -> object:
        info: Final = real_lookup(
            model=model,
            custom_llm_provider=custom_llm_provider,
            catalog_only=catalog_only,
            own_names_only=own_names_only,
        )
        if litellm.model_cost is not reloaded_cost_map:
            _publish(reloaded_cost_map)
        return info

    with pytest.MonkeyPatch.context() as lookup_patch:
        lookup_patch.setattr(litellm.utils, "get_model_info_helper", lookup_racing_a_price_data_reload)
        litellm.register_model({deployment_key: {"litellm_provider": "bedrock"}}, persist_across_reloads=False)

    try:
        assert litellm.model_cost[catalog_key]["input_cost_per_token"] == reloaded_input_cost
        assert litellm.get_model_info(deployment_key)["input_cost_per_token"] == reloaded_input_cost
    finally:
        publish(litellm.model_cost)


def test_register_model_keeps_its_price_when_a_reload_adopts_a_map_as_it_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog_key: Final = "au.anthropic.lit-5853-reloaded-as-written-model"
    deployment_key: Final = f"bedrock/{catalog_key}"
    catalog_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3.3e-06,
        "output_cost_per_token": 1.65e-05,
    }
    reloaded_input_cost: Final = 6.6e-06
    registered_output_cost: Final = 2e-05
    builtin_cost_map: Final = litellm.get_model_cost_map(url="")
    reloaded_cost_map: Final = {
        **builtin_cost_map,
        catalog_key: {**catalog_row, "input_cost_per_token": reloaded_input_cost},
    }

    written_map: Final = {**builtin_cost_map, catalog_key: dict(catalog_row)}
    registration_base: Final = litellm.utils.registration_base

    def reload_while_resolving(*args: object, **kwargs: object) -> object:
        resolved = registration_base(*args, **kwargs)
        if litellm.model_cost is written_map:
            _publish(reloaded_cost_map)
        return resolved

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", written_map)
    monkeypatch.setattr(litellm.utils, "registration_base", reload_while_resolving)
    publish(litellm.model_cost)

    litellm.register_model(
        {deployment_key: {"litellm_provider": "bedrock", "output_cost_per_token": registered_output_cost}},
        persist_across_reloads=False,
    )

    try:
        assert litellm.model_cost is reloaded_cost_map
        assert litellm.get_model_info(deployment_key)["input_cost_per_token"] == reloaded_input_cost
        assert litellm.get_model_info(deployment_key)["output_cost_per_token"] == registered_output_cost
    finally:
        publish(litellm.model_cost)


def test_register_model_lands_in_the_live_map_when_a_reload_swaps_it_on_every_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key: Final = "lit-always-swapped-model"
    builtin_cost_map: Final = litellm.get_model_cost_map(url="")
    registration_base: Final = litellm.utils.registration_base

    def reload_while_resolving(*args: object, **kwargs: object) -> object:
        resolved = registration_base(*args, **kwargs)
        _publish(dict(builtin_cost_map))
        return resolved

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", dict(builtin_cost_map))
    monkeypatch.setattr(litellm.utils, "registration_base", reload_while_resolving)
    publish(litellm.model_cost)

    litellm.register_model(
        {key: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-06}},
        persist_across_reloads=False,
    )

    try:
        assert litellm.model_cost.get(key, {}).get("input_cost_per_token") == 1e-06, sorted(litellm.model_cost)[:3]
    finally:
        publish(litellm.model_cost)


def test_register_model_leaves_the_entry_a_lookup_is_walking_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog_key: Final = "lit-5853-live-entry-model"
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            catalog_key: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 2e-06},
        },
    )
    publish(litellm.model_cost)
    walk: Final = iter(litellm.model_cost[catalog_key].items())
    first_field: Final = next(walk)

    try:
        litellm.register_model(
            {catalog_key: {"litellm_provider": "openai", "input_cost_per_token": 1e-06, "supports_vision": True}},
            persist_across_reloads=False,
        )
        assert dict((first_field, *walk)) == {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 2e-06,
        }
        assert litellm.get_model_info(catalog_key)["input_cost_per_token"] == 1e-06
        assert litellm.get_model_info(catalog_key)["supports_vision"] is True
    finally:
        publish(litellm.model_cost)


_CANONICAL_KEY: Final = "lit-5853-canonical-model"
_ALIAS_KEY: Final = "lit-5853-alias-model"


def _install_aliased_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    document: Final = {
        **GetModelCostMap.load_local_model_cost_map(),
        _CANONICAL_KEY: {
            "aliases": [_ALIAS_KEY],
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 2e-06,
            "output_cost_per_token": 8e-06,
        },
    }
    assert isinstance(install_model_cost_map(json.dumps(document).encode()), ModelCostMapReloaded)


def _token_prices(name: str) -> tuple[float | None, float | None]:
    info: Final = litellm.get_model_info(name)
    return info["input_cost_per_token"], info["output_cost_per_token"]


@pytest.mark.parametrize("registered_key", [_CANONICAL_KEY, _ALIAS_KEY])
def test_register_model_prices_every_alias_of_the_registered_entry(
    monkeypatch: pytest.MonkeyPatch, registered_key: str
) -> None:
    _install_aliased_cost_map(monkeypatch)

    try:
        litellm.register_model(
            {registered_key: {"litellm_provider": "openai", "input_cost_per_token": 1e-06}},
            persist_across_reloads=False,
        )
        litellm.register_model(
            {registered_key: {"litellm_provider": "openai", "output_cost_per_token": 4e-06}},
            persist_across_reloads=False,
        )
        assert {name: _token_prices(name) for name in (_CANONICAL_KEY, _ALIAS_KEY)} == {
            _CANONICAL_KEY: (1e-06, 4e-06),
            _ALIAS_KEY: (1e-06, 4e-06),
        }
    finally:
        publish(litellm.model_cost)


def test_register_model_leaves_an_alias_repointed_at_its_own_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_aliased_cost_map(monkeypatch)
    litellm.model_cost[_ALIAS_KEY] = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 6e-06,
    }

    try:
        litellm.register_model(
            {_CANONICAL_KEY: {"litellm_provider": "openai", "input_cost_per_token": 1e-06}},
            persist_across_reloads=False,
        )
        assert {name: _token_prices(name) for name in (_CANONICAL_KEY, _ALIAS_KEY)} == {
            _CANONICAL_KEY: (1e-06, 8e-06),
            _ALIAS_KEY: (5e-06, 6e-06),
        }
    finally:
        publish(litellm.model_cost)


def test_register_model_inherits_builtin_token_pricing_for_unmapped_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    publish(litellm.model_cost)
    builtin_key: Final = "us.anthropic.claude-sonnet-4-6"
    registered_key: Final = f"bedrock/bedrock/bedrock/{builtin_key}"
    builtin: Final = litellm.model_cost[builtin_key]

    try:
        litellm.register_model(
            {registered_key: {"litellm_provider": "bedrock", "mode": "chat"}}, persist_across_reloads=False
        )
        info: Final = litellm.get_model_info(registered_key)
        assert info["input_cost_per_token"] == builtin["input_cost_per_token"] > 0
        assert info["output_cost_per_token"] == builtin["output_cost_per_token"] > 0
        assert info["cache_read_input_token_cost"] == builtin["cache_read_input_token_cost"]
    finally:
        publish(litellm.model_cost)


@pytest.mark.parametrize("geo", ["au", "ca", "in"])
def test_register_model_inherits_the_base_rows_prices_for_an_unmapped_geo_profile(
    monkeypatch: pytest.MonkeyPatch, geo: str
) -> None:
    base_key: Final = "anthropic.lit-geo-inherit-model"
    base_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3e-06,
        "output_cost_per_token": 1.5e-05,
    }
    geo_key: Final = f"{geo}.{base_key}"
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", {**litellm.get_model_cost_map(url=""), base_key: base_row})
    publish(litellm.model_cost)

    try:
        litellm.register_model({geo_key: {"mode": "chat"}}, persist_across_reloads=False)
        info: Final = litellm.get_model_info(geo_key)
        assert info["input_cost_per_token"] == base_row["input_cost_per_token"]
        assert info["output_cost_per_token"] == base_row["output_cost_per_token"]
    finally:
        publish(litellm.model_cost)


def test_register_model_keeps_the_capabilities_an_unregistered_region_alias_resolves_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.fallback_generalizations import (
        get_fallback_generalization_rules,
        set_fallback_generalizations,
    )

    sibling_key: Final = "anthropic.lit-5853-flagless-model"
    region_alias: Final = f"bedrock/ap-northeast-1.{sibling_key}"
    sibling_row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 3e-06,
        "output_cost_per_token": 1.5e-05,
    }
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", {**litellm.get_model_cost_map(url=""), sibling_key: sibling_row})
    publish(litellm.model_cost)
    previous_rules: Final = list(get_fallback_generalization_rules())
    set_fallback_generalizations(
        [
            {
                "name": "lit-5853-flagless",
                "pattern": "lit-5853-flagless",
                "model_info": {"supports_system_messages": True, "supports_parallel_function_calling": True},
            }
        ]
    )

    try:
        unregistered: Final = litellm.get_model_info(region_alias)
        litellm.register_model(
            {region_alias: {"litellm_provider": "bedrock", "mode": "chat"}}, persist_across_reloads=False
        )
        registered: Final = litellm.get_model_info(region_alias)
        assert registered["supports_system_messages"] is unregistered["supports_system_messages"] is True
        assert (
            registered["supports_parallel_function_calling"]
            is unregistered["supports_parallel_function_calling"]
            is True
        )
        assert registered["input_cost_per_token"] == sibling_row["input_cost_per_token"]
    finally:
        set_fallback_generalizations(previous_rules)
        publish(litellm.model_cost)


@pytest.mark.parametrize(
    ("builtin_prices", "custom_prices", "usage", "expected_cost"),
    [
        pytest.param(
            {
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 1.5e-05,
                "input_cost_per_token_above_200k_tokens": 6e-06,
                "output_cost_per_token_above_200k_tokens": 2.25e-05,
            },
            {"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06},
            {"prompt_tokens": 250_000, "completion_tokens": 1_000},
            250_000 * 1e-06 + 1_000 * 2e-06,
            id="above-200k-tier",
        ),
        pytest.param(
            {
                "tiered_pricing": [
                    {"input_cost_per_token": 5e-08, "output_cost_per_token": 4e-07, "range": [0, 256_000]},
                    {"input_cost_per_token": 2.5e-07, "output_cost_per_token": 2e-06, "range": [256_000, 1_000_000]},
                ]
            },
            {"input_cost_per_token": 1e-06},
            {"prompt_tokens": 300_000, "completion_tokens": 1_000},
            300_000 * 1e-06 + 1_000 * 2e-06,
            id="tiered-pricing-input-only",
        ),
        pytest.param(
            {"input_cost_per_token": 3e-06, "output_cost_per_token": 1.5e-05, "output_cost_per_reasoning_token": 3e-05},
            {"output_cost_per_token": 2e-06},
            {"prompt_tokens": 100, "completion_tokens": 1_000, "reasoning_tokens": 600},
            100 * 3e-06 + 1_000 * 2e-06,
            id="reasoning-rate-output-only",
        ),
        pytest.param(
            {
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 1.5e-05,
                "off_peak_pricing": {
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 5e-06,
                    "hours_utc": "00:00-00:00",
                },
            },
            {"output_cost_per_token": 2e-06},
            {"prompt_tokens": 100, "completion_tokens": 1_000},
            100 * 1e-06 + 1_000 * 2e-06,
            id="off-peak-output-only",
        ),
    ],
)
def test_register_model_keeps_custom_flat_prices_over_inherited_rate_variants(
    monkeypatch: pytest.MonkeyPatch,
    builtin_prices: dict[str, object],
    custom_prices: dict[str, float],
    usage: dict[str, int],
    expected_cost: float,
) -> None:
    from litellm.types.utils import CompletionTokensDetailsWrapper, ModelResponse, Usage

    builtin_key: Final = "anthropic.lit-5853-tiered-model-v1:0"
    alias: Final = f"bedrock/ap-northeast-1.{builtin_key}"
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            builtin_key: {"litellm_provider": "bedrock", "mode": "chat", **builtin_prices},
        },
    )
    publish(litellm.model_cost)

    try:
        litellm.register_model(
            {alias: {"litellm_provider": "bedrock", **custom_prices}},
            persist_across_reloads=False,
        )
        response_usage: Final = Usage(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["prompt_tokens"] + usage["completion_tokens"],
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=usage.get("reasoning_tokens", 0)),
        )
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(model=alias, usage=response_usage),
            model=alias,
            custom_llm_provider="bedrock",
        )
        assert cost == pytest.approx(expected_cost)
    finally:
        publish(litellm.model_cost)


def test_register_model_never_inherits_pricing_across_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    openai_key: Final = "lit-5853-openai-only-model"
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.get_model_cost_map(url=""),
            openai_key: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 2.5e-06,
                "output_cost_per_token": 1e-05,
                "cache_read_input_token_cost": 1.25e-06,
            },
        },
    )
    publish(litellm.model_cost)
    registered_key: Final = f"bedrock/{openai_key}"

    try:
        litellm.register_model(
            {registered_key: {"litellm_provider": "bedrock", "mode": "chat"}}, persist_across_reloads=False
        )
        registered: Final = litellm.model_cost[registered_key]
        assert "cache_read_input_token_cost" not in registered
        assert "input_cost_per_token" not in registered
        assert "output_cost_per_token" not in registered
    finally:
        publish(litellm.model_cost)


def test_update_dictionary_merges_nested_dicts_without_aliasing():
    """A nested dict must be merged copy-on-write: the pre-existing nested dict
    object stays untouched, and the caller's incoming nested dict is never
    inserted by reference into the merged result.
    """
    from typing import cast

    from litellm.utils import update_dictionary

    existing_nested = cast(dict[str, object], {"hours_utc": "01:00-02:00", 1: "existing"})
    existing = {"off_peak_pricing": existing_nested}
    incoming_nested = cast(
        dict[str, object],
        {"windows": [{"hours_utc": "16:00-19:00", "weekdays": [2]}], 2: "new"},
    )
    incoming = {"off_peak_pricing": incoming_nested}

    merged = update_dictionary(existing, incoming)

    assert merged["off_peak_pricing"] == {
        "hours_utc": "01:00-02:00",
        "windows": [{"hours_utc": "16:00-19:00", "weekdays": [2]}],
        1: "existing",
        2: "new",
    }
    assert existing_nested == {"hours_utc": "01:00-02:00", 1: "existing"}
    assert merged["off_peak_pricing"] is not incoming_nested

    fresh = update_dictionary({}, incoming)
    assert fresh["off_peak_pricing"] == incoming_nested
    assert fresh["off_peak_pricing"] is not incoming_nested


def test_router_deployments_sharing_backend_keep_their_own_off_peak_pricing():
    """Two deployments of the same backend model with different
    ``off_peak_pricing`` blocks must each keep their own schedule under their
    unique model id, and neither block may leak onto the shared backend keys.

    Before the fix, ``register_model`` inserted the first deployment's block by
    reference into the built-in ``gpt-4o-mini`` entry, and the second
    deployment's registration merged its keys into that same object, corrupting
    the first deployment's schedule and polluting the built-in entry.
    """
    from litellm import Router

    active_block = {
        "windows": [{"hours_utc": "16:00-19:00", "weekdays": [2]}],
        "input_cost_per_token": 5e-07,
        "output_cost_per_token": 1e-06,
    }
    inactive_block = {
        "hours_utc": "05:00-06:00",
        "input_cost_per_token": 5e-07,
        "output_cost_per_token": 1e-06,
    }
    shared_keys = ["gpt-4o-mini", "openai/gpt-4o-mini"]
    deployment_ids = ["offpeak-alias-dep-1", "offpeak-alias-dep-2"]
    original_entries = _snapshot_model_cost_entries(shared_keys)

    router = Router(
        model_list=[
            {
                "model_name": "offpeak-active-weekday",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "fake-key-for-registration",
                },
                "model_info": {
                    "id": deployment_ids[0],
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                    "off_peak_pricing": dict(active_block),
                },
            },
            {
                "model_name": "offpeak-inactive-hours",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "fake-key-for-registration",
                },
                "model_info": {
                    "id": deployment_ids[1],
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                    "off_peak_pricing": dict(inactive_block),
                },
            },
        ]
    )

    try:
        registered_first = litellm.model_cost[deployment_ids[0]]["off_peak_pricing"]
        registered_second = litellm.model_cost[deployment_ids[1]]["off_peak_pricing"]
        assert registered_first == active_block
        assert registered_second == inactive_block
        for shared_key in shared_keys:
            shared_entry = litellm.model_cost.get(shared_key) or {}
            assert not shared_entry.get("off_peak_pricing")
    finally:
        for deployment_id in deployment_ids:
            litellm.model_cost.pop(deployment_id, None)
        _restore_model_cost_entries(original_entries)
        del router


def test_router_off_peak_only_deployment_inherits_builtin_base_rates():
    """A deployment that sets only ``off_peak_pricing`` on its model_info must
    still be costed from its deployment-scoped entry: the base token rates are
    inherited from the backend model's built-in cost map entry, since the
    shared backend key deliberately never carries the off-peak block.
    """
    from litellm import Router

    block = {
        "hours_utc": "00:00-00:00",
        "input_cost_per_token": 5e-05,
        "output_cost_per_token": 1e-04,
    }
    shared_keys = ["gpt-4o-mini", "openai/gpt-4o-mini"]
    deployment_id = "offpeak-only-dep-1"
    original_entries = _snapshot_model_cost_entries(shared_keys + [deployment_id])
    builtin_info = litellm.get_model_info(model="openai/gpt-4o-mini")

    router = Router(
        model_list=[
            {
                "model_name": "offpeak-only",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "fake-key-for-registration",
                },
                "model_info": {"id": deployment_id, "off_peak_pricing": dict(block)},
            }
        ]
    )

    try:
        entry = litellm.model_cost[deployment_id]
        assert entry["off_peak_pricing"] == block
        assert entry["input_cost_per_token"] is not None
        assert entry["input_cost_per_token"] == builtin_info["input_cost_per_token"]
        assert entry["output_cost_per_token"] == builtin_info["output_cost_per_token"]
        for shared_key in shared_keys:
            shared_entry = litellm.model_cost.get(shared_key) or {}
            assert not shared_entry.get("off_peak_pricing")
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_use_custom_pricing_for_model_sees_off_peak_only_model_info():
    from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model

    block = {"hours_utc": "00:00-00:00", "input_cost_per_token": 5e-05}
    assert use_custom_pricing_for_model({"metadata": {"model_info": {"off_peak_pricing": block}}}) is True
    assert use_custom_pricing_for_model({"metadata": {"model_info": {"off_peak_pricing": None}}}) is False
    assert use_custom_pricing_for_model({"metadata": {"model_info": {"id": "some-id"}}}) is False


def test_completion_cost_applies_off_peak_only_deployment_pricing():
    """End to end through the cost calculator: with ``custom_pricing`` set and
    a ``router_model_id`` whose entry carries only an always-on off-peak block,
    the request bills at the block's rates rather than the shared backend rate.
    """
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    block = {
        "hours_utc": "00:00-00:00",
        "input_cost_per_token": 5e-05,
        "output_cost_per_token": 1e-04,
    }
    shared_keys = ["gpt-4o-mini", "openai/gpt-4o-mini"]
    deployment_id = "offpeak-only-dep-2"
    original_entries = _snapshot_model_cost_entries(shared_keys + [deployment_id])

    router = Router(
        model_list=[
            {
                "model_name": "offpeak-only",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "fake-key-for-registration",
                },
                "model_info": {"id": deployment_id, "off_peak_pricing": dict(block)},
            }
        ]
    )

    try:
        response = ModelResponse(
            model="gpt-4o-mini",
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )
        cost = litellm.completion_cost(
            completion_response=response,
            model="openai/gpt-4o-mini",
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(100 * 5e-05 + 50 * 1e-04)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_CUSTOM_INPUT_RATE: Final = 7e-06
_CUSTOM_OUTPUT_RATE: Final = 9e-04


@pytest.mark.parametrize(
    ("litellm_params_prices", "model_info_prices", "expected_input_rate", "expected_output_rate"),
    [
        pytest.param({"output_cost_per_token": _CUSTOM_OUTPUT_RATE}, {}, None, _CUSTOM_OUTPUT_RATE, id="params-output"),
        pytest.param({"input_cost_per_token": _CUSTOM_INPUT_RATE}, {}, _CUSTOM_INPUT_RATE, None, id="params-input"),
        pytest.param(
            {"output_cost_per_token": _CUSTOM_OUTPUT_RATE, "regional_processing_uplift_multiplier_eu": 1.1},
            {},
            None,
            _CUSTOM_OUTPUT_RATE,
            id="params-output-beside-uplift-multiplier",
        ),
        pytest.param({}, {"output_cost_per_token": _CUSTOM_OUTPUT_RATE}, None, _CUSTOM_OUTPUT_RATE, id="info-output"),
        pytest.param({}, {"input_cost_per_token": _CUSTOM_INPUT_RATE}, _CUSTOM_INPUT_RATE, None, id="info-input"),
        pytest.param(
            {"input_cost_per_token": _CUSTOM_INPUT_RATE},
            {"output_cost_per_token": _CUSTOM_OUTPUT_RATE},
            _CUSTOM_INPUT_RATE,
            _CUSTOM_OUTPUT_RATE,
            id="params-input-info-output",
        ),
        pytest.param(
            {"input_cost_per_token": 0, "output_cost_per_token": _CUSTOM_OUTPUT_RATE},
            {},
            0,
            _CUSTOM_OUTPUT_RATE,
            id="params-zero-input",
        ),
        pytest.param(
            {},
            {"input_cost_per_token": _CUSTOM_INPUT_RATE, "output_cost_per_token": 0},
            _CUSTOM_INPUT_RATE,
            0,
            id="info-zero-output",
        ),
    ],
)
def test_deployment_bills_an_unset_flat_rate_at_the_cost_map_rate(
    litellm_params_prices: dict[str, float],
    model_info_prices: dict[str, float],
    expected_input_rate: float | None,
    expected_output_rate: float | None,
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "one-sided-custom-price-dep"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-4o-mini", "openai/gpt-4o-mini", deployment_id])
    cost_map_row: Final = litellm.get_model_info(model="openai/gpt-4o-mini")
    assert cost_map_row["input_cost_per_token"] and cost_map_row["output_cost_per_token"]
    router: Final = Router(
        model_list=[
            {
                "model_name": "one-sided",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "unused", **litellm_params_prices},
                "model_info": {"id": deployment_id, **model_info_prices},
            }
        ]
    )

    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="gpt-4o-mini", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
            ),
            model="openai/gpt-4o-mini",
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        input_rate: Final = cost_map_row["input_cost_per_token"] if expected_input_rate is None else expected_input_rate
        output_rate: Final = (
            cost_map_row["output_cost_per_token"] if expected_output_rate is None else expected_output_rate
        )
        assert cost == pytest.approx(100 * input_rate + 50 * output_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("litellm_params_prices", "model_info_prices"),
    [
        pytest.param({"input_cost_per_token": _CUSTOM_INPUT_RATE}, {}, id="params-input"),
        pytest.param({"output_cost_per_token": _CUSTOM_OUTPUT_RATE}, {}, id="params-output"),
        pytest.param({"cache_read_input_token_cost": 3e-06}, {}, id="params-cache-read"),
        pytest.param({}, {"cache_creation_input_token_cost": 9e-06}, id="info-cache-write"),
        pytest.param(
            {"cache_read_input_token_cost": 3e-06}, {"cache_creation_input_token_cost": 9e-06}, id="read-and-write"
        ),
        pytest.param(
            {"input_cost_per_token": _CUSTOM_INPUT_RATE, "cache_read_input_token_cost": 0},
            {"cache_creation_input_token_cost": 0},
            id="zero-cache-rates",
        ),
    ],
)
def test_deployment_bills_each_unset_cache_and_token_rate_at_the_cost_map_rate(
    litellm_params_prices: dict[str, float], model_info_prices: dict[str, float]
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "one-field-custom-price-dep"
    backend_model: Final = "anthropic/claude-haiku-4-5"
    original_entries: Final = _snapshot_model_cost_entries(["claude-haiku-4-5", backend_model, deployment_id])
    cost_map_row: Final = litellm.get_model_info(model=backend_model)
    rate_fields: Final = (
        "input_cost_per_token",
        "output_cost_per_token",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost",
    )
    assert all(cost_map_row[field] for field in rate_fields)
    rates: Final = {
        field: {**model_info_prices, **litellm_params_prices}.get(field, cost_map_row[field]) for field in rate_fields
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": "one-field",
                "litellm_params": {"model": backend_model, "api_key": "unused", **litellm_params_prices},
                "model_info": {"id": deployment_id, **model_info_prices},
            }
        ]
    )

    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="claude-haiku-4-5",
                usage=Usage(
                    prompt_tokens=100 + 2000 + 3000,
                    completion_tokens=50,
                    total_tokens=5150,
                    cache_read_input_tokens=2000,
                    cache_creation_input_tokens=3000,
                ),
            ),
            model=backend_model,
            custom_llm_provider="anthropic",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(
            100 * rates["input_cost_per_token"]
            + 50 * rates["output_cost_per_token"]
            + 2000 * rates["cache_read_input_token_cost"]
            + 3000 * rates["cache_creation_input_token_cost"]
        )
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("tier", "expected_output_rate"),
    [
        pytest.param({"input_cost_per_token_priority": 1e-06}, 3.2e-06, id="priority-input-only"),
        pytest.param({"input_cost_per_token_flex": 4e-07}, 3.2e-06, id="flex-input-only"),
        pytest.param({"input_cost_per_token_batches": 4e-07}, 3.2e-06, id="batches-input-only"),
        pytest.param(
            {"input_cost_per_token_priority": 1e-06, "output_cost_per_token": 4e-06}, 4e-06, id="tier-plain-output"
        ),
    ],
)
def test_deployment_tiers_with_only_a_suffixed_input_price_bill_the_flat_input(
    tier: dict[str, float], expected_output_rate: float
) -> None:
    from litellm import Router

    deployment_id: Final = "suffixed-tier-input-dep"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-4o-mini", "openai/gpt-4o-mini", deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": "suffixed-tier-input",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "unused"},
                "model_info": {
                    "id": deployment_id,
                    "input_cost_per_token": 8e-07,
                    "output_cost_per_token": 3.2e-06,
                    "tiered_pricing": [{"range": [0, 256000], **tier}],
                },
            }
        ]
    )

    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="gpt-4o-mini", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
            ),
            model="openai/gpt-4o-mini",
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(100 * 8e-07 + 50 * expected_output_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("params_prices", "info_prices", "cache_rate"),
    [
        pytest.param({"cache_read_input_token_cost": 0}, {}, 0, id="params-free"),
        pytest.param({"cache_read_input_token_cost": 1e-5}, {}, 1e-5, id="params-paid"),
        pytest.param({}, {"cache_read_input_token_cost": 0}, 0, id="info-free"),
        pytest.param({}, {"cache_read_input_token_cost": 1e-5}, 1e-5, id="info-paid"),
        pytest.param({}, {}, None, id="unset"),
    ],
)
@pytest.mark.parametrize(
    ("backend_model", "provider", "threshold_rate_field"),
    [
        pytest.param("openai/gpt-5.4", "openai", "cache_read_input_token_cost_above_272k_tokens", id="272k"),
        pytest.param(
            "gemini/gemini-3.1-pro-preview", "gemini", "cache_read_input_token_cost_above_200k_tokens", id="200k"
        ),
    ],
)
def test_long_prompt_bills_cached_tokens_at_the_deployment_rate(
    params_prices: dict[str, float],
    info_prices: dict[str, float],
    cache_rate: float | None,
    backend_model: str,
    provider: str,
    threshold_rate_field: str,
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "long-prompt-cache-price"
    model: Final = backend_model.removeprefix(f"{provider}/")
    original_entries: Final = _snapshot_model_cost_entries([model, backend_model, deployment_id])
    threshold_rate: Final = litellm.get_model_info(model=backend_model)[threshold_rate_field]
    expected_rate: Final = threshold_rate if cache_rate is None else cache_rate
    router: Final = Router(
        model_list=[
            {
                "model_name": "long-prompt",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    **params_prices,
                },
                "model_info": {"id": deployment_id, **info_prices},
            }
        ]
    )
    try:
        usage: Final = Usage(
            prompt_tokens=276000,
            completion_tokens=0,
            total_tokens=276000,
            prompt_tokens_details={"cached_tokens": 275000},
        )
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(model=model, usage=usage),
            model=backend_model,
            custom_llm_provider=provider,
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE + 275000 * expected_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("params_prices", "info_prices", "cache_write_rate"),
    [
        pytest.param({"cache_creation_input_token_cost": 0}, {}, 0, id="params-free"),
        pytest.param({"cache_creation_input_token_cost": 1e-5}, {}, 1e-5, id="params-paid"),
        pytest.param({}, {"cache_creation_input_token_cost": 0}, 0, id="info-free"),
        pytest.param({}, {"cache_creation_input_token_cost": 1e-5}, 1e-5, id="info-paid"),
        pytest.param({}, {}, None, id="unset"),
    ],
)
@pytest.mark.parametrize(
    ("backend_model", "provider", "threshold_rate_field"),
    [
        pytest.param(
            "anthropic/claude-haiku-5-5", "anthropic", "cache_creation_input_token_cost_above_100k_tokens", id="100k"
        ),
        pytest.param("openai/gpt-6-sol", "openai", "cache_creation_input_token_cost_above_272k_tokens", id="272k"),
    ],
)
def test_long_prompt_bills_cache_writes_at_the_deployment_rate(
    params_prices: dict[str, float],
    info_prices: dict[str, float],
    cache_write_rate: float | None,
    backend_model: str,
    provider: str,
    threshold_rate_field: str,
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "long-prompt-cache-write-price"
    model: Final = backend_model.removeprefix(f"{provider}/")
    original_entries: Final = _snapshot_model_cost_entries([model, backend_model, deployment_id])
    threshold_rate: Final = litellm.get_model_info(model=backend_model)[threshold_rate_field]
    expected_rate: Final = threshold_rate if cache_write_rate is None else cache_write_rate
    router: Final = Router(
        model_list=[
            {
                "model_name": "long-prompt",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    **params_prices,
                },
                "model_info": {"id": deployment_id, **info_prices},
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model=model,
                usage=Usage(
                    prompt_tokens=276000,
                    completion_tokens=0,
                    total_tokens=276000,
                    cache_creation_input_tokens=275000,
                ),
            ),
            model=backend_model,
            custom_llm_provider=provider,
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE + 275000 * expected_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize("cache_rate", [pytest.param(0, id="free"), pytest.param(1e-5, id="paid"), None])
@time_machine.travel(datetime.datetime(2026, 12, 1, 8, tzinfo=datetime.timezone.utc), tick=False)
def test_off_peak_deployment_bills_long_prompt_cached_tokens_at_its_rate_outside_the_window(
    cache_rate: float | None,
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "off-peak-long-prompt-cache-price"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", "openai/gpt-5.4", deployment_id])
    builtin: Final = litellm.get_model_info(model="openai/gpt-5.4")
    expected_rate: Final = (
        builtin["cache_read_input_token_cost_above_272k_tokens"] if cache_rate is None else cache_rate
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "off-peak-long-prompt",
                "litellm_params": {"model": "openai/gpt-5.4", "api_key": "unused"},
                "model_info": {
                    "id": deployment_id,
                    "off_peak_pricing": {"hours_utc": "10:00-11:00", "input_cost_per_token": 1e-9},
                    **({} if cache_rate is None else {"cache_read_input_token_cost": cache_rate}),
                },
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="gpt-5.4",
                usage=Usage(
                    prompt_tokens=276000,
                    completion_tokens=0,
                    total_tokens=276000,
                    prompt_tokens_details={"cached_tokens": 275000},
                ),
            ),
            model="openai/gpt-5.4",
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * builtin["input_cost_per_token_above_272k_tokens"] + 275000 * expected_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_SET_CACHE_PRICES: Final = {"cache_read_input_token_cost": 1e-7, "cache_creation_input_token_cost": 2e-6}


@pytest.mark.parametrize("prices_in", ["litellm_params", "model_info"])
@pytest.mark.parametrize(
    ("usage_fields", "rate_field"),
    [
        pytest.param({"prompt_tokens_details": {"cached_tokens": 240000}}, "cache_read_input_token_cost", id="read"),
        pytest.param({"cache_creation_input_tokens": 240000}, "cache_creation_input_token_cost", id="write"),
    ],
)
def test_bedrock_profile_deployment_bills_long_prompt_cache_tokens_at_its_rates(
    prices_in: str, usage_fields: dict[str, object], rate_field: str
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "bedrock-profile-long-prompt-cache-price"
    profile: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    model: Final = "bedrock/converse/anthropic.claude-sonnet-4-5-20250929-v1:0"
    original_entries: Final = _snapshot_model_cost_entries([profile, deployment_id])
    profile_input_rate: Final = litellm.model_cost[profile]["input_cost_per_token_above_200k_tokens"]
    router: Final = Router(
        model_list=[
            {
                "model_name": "bedrock-profile-long-prompt",
                "litellm_params": {
                    "model": model,
                    "model_id": profile,
                    "aws_region_name": "us-east-1",
                    **(_SET_CACHE_PRICES if prices_in == "litellm_params" else {}),
                },
                "model_info": {"id": deployment_id, **(_SET_CACHE_PRICES if prices_in == "model_info" else {})},
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="anthropic.claude-sonnet-4-5-20250929-v1:0",
                usage=Usage(prompt_tokens=241000, completion_tokens=0, total_tokens=241000, **usage_fields),
            ),
            model=model,
            custom_llm_provider="bedrock",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * profile_input_rate + 240000 * _SET_CACHE_PRICES[rate_field])
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize("prices_in", ["litellm_params", "model_info"])
@pytest.mark.parametrize("prompt_tokens", [pytest.param(100000, id="first-tier"), pytest.param(300000, id="second-tier")])
def test_tiered_deployment_bills_cached_tokens_at_its_cache_rate(prices_in: str, prompt_tokens: int) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "tiered-cache-price"
    cache_price: Final = {"cache_read_input_token_cost": 1e-9}
    original_entries: Final = _snapshot_model_cost_entries(["qwen-plus", "dashscope/qwen-plus", deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": "tiered-cache-price",
                "litellm_params": {
                    "model": "dashscope/qwen-plus",
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    **(cache_price if prices_in == "litellm_params" else {}),
                },
                "model_info": {"id": deployment_id, **(cache_price if prices_in == "model_info" else {})},
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="qwen-plus",
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    prompt_tokens_details={"cached_tokens": prompt_tokens - 10000},
                ),
            ),
            model="dashscope/qwen-plus",
            custom_llm_provider="dashscope",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(10000 * _CUSTOM_INPUT_RATE + (prompt_tokens - 10000) * 1e-9)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    "cache_prices",
    [
        pytest.param({"cache_read_input_token_cost": 1e-9, "explicit_cache_read_input_token_cost": 2e-9}, id="both"),
        pytest.param({"explicit_cache_read_input_token_cost": 2e-9}, id="explicit-only"),
    ],
)
@pytest.mark.parametrize("prompt_tokens", [pytest.param(100000, id="first-tier"), pytest.param(300000, id="second-tier")])
def test_tiered_deployment_bills_explicit_cache_reads_at_its_explicit_cache_rate(
    cache_prices: Mapping[str, float], prompt_tokens: int
) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "tiered-explicit-cache-price"
    original_entries: Final = _snapshot_model_cost_entries(["qwen-plus", "dashscope/qwen-plus", deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": "tiered-explicit-cache-price",
                "litellm_params": {"model": "dashscope/qwen-plus", "api_key": "unused"},
                "model_info": {"id": deployment_id, "input_cost_per_token": _CUSTOM_INPUT_RATE, **cache_prices},
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="qwen-plus",
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    prompt_tokens_details={"cached_tokens": prompt_tokens - 10000, "cache_type": "ephemeral"},
                ),
            ),
            model="dashscope/qwen-plus",
            custom_llm_provider="dashscope",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(10000 * _CUSTOM_INPUT_RATE + (prompt_tokens - 10000) * 2e-9)
    finally:
        _restore_model_cost_entries(original_entries)
        del router

@pytest.mark.parametrize("prompt_tokens", [pytest.param(100000, id="first-tier"), pytest.param(300000, id="second-tier")])
def test_tiered_deployment_cache_read_price_leaves_explicit_cache_reads_at_the_tier_rate(prompt_tokens: int) -> None:
    from litellm import Router
    from litellm.types.utils import ModelResponse, Usage

    deployments: Final = (
        ("tiered-cache-read-price", {"cache_read_input_token_cost": 1e-9}),
        ("tiered-input-price-only", {}),
    )
    original_entries: Final = _snapshot_model_cost_entries(
        ["qwen-plus", "dashscope/qwen-plus", *(deployment_id for deployment_id, _ in deployments)]
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": deployment_id,
                "litellm_params": {"model": "dashscope/qwen-plus", "api_key": "unused"},
                "model_info": {"id": deployment_id, "input_cost_per_token": _CUSTOM_INPUT_RATE, **cache_price},
            }
            for deployment_id, cache_price in deployments
        ]
    )

    def explicit_cache_read_cost(deployment_id: str) -> float:
        return litellm.completion_cost(
            completion_response=ModelResponse(
                model="qwen-plus",
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    prompt_tokens_details={"cached_tokens": prompt_tokens - 10000, "cache_type": "ephemeral"},
                ),
            ),
            model="dashscope/qwen-plus",
            custom_llm_provider="dashscope",
            custom_pricing=True,
            router_model_id=deployment_id,
        )

    try:
        assert explicit_cache_read_cost("tiered-cache-read-price") == pytest.approx(
            explicit_cache_read_cost("tiered-input-price-only")
        )
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize("prompt_tokens", [pytest.param(101000, id="first-tier"), pytest.param(301000, id="second-tier")])
def test_tiered_deployment_bills_12_hour_cache_writes_at_its_12_hour_write_rate(prompt_tokens: int) -> None:
    from litellm import Router
    from litellm.types.utils import CacheCreationTokenDetails, ModelResponse, PromptTokensDetailsWrapper, Usage

    deployment_id: Final = "tiered-12-hour-write-price"
    twelve_hour_write_rate: Final = 9e-9
    written_tokens: Final = prompt_tokens - 1000
    original_entries: Final = _snapshot_model_cost_entries(["gpt-6-luna", "opencode_go/gpt-6-luna", deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": "tiered-12-hour-write-price",
                "litellm_params": {"model": "opencode_go/gpt-6-luna", "api_key": "unused"},
                "model_info": {
                    "id": deployment_id,
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_creation_input_token_cost_above_12hr": twelve_hour_write_rate,
                },
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model="gpt-6-luna",
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    prompt_tokens_details=PromptTokensDetailsWrapper(
                        cache_creation_tokens=written_tokens,
                        cache_creation_token_details=CacheCreationTokenDetails(
                            ephemeral_12h_input_tokens=written_tokens
                        ),
                    ),
                ),
            ),
            model="opencode_go/gpt-6-luna",
            custom_llm_provider="opencode_go",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE + written_tokens * twelve_hour_write_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_REAL_TIME_CACHE_RATE_ONLY: Final = {"cache_read_input_token_cost": 1e-5}
_FREE_REAL_TIME_CACHE_RATE_ONLY: Final = {"cache_read_input_token_cost": 0}
_BATCH_CACHE_RATE: Final = {"cache_read_input_token_cost": 1e-5, "cache_read_input_token_cost_batches": 3e-6}
_THRESHOLD_BATCH_CACHE_RATE: Final = {
    **_BATCH_CACHE_RATE,
    "cache_read_input_token_cost_above_272k_tokens_batches": 4e-6,
}


@pytest.mark.parametrize(
    ("cache_prices", "prompt_tokens", "expected_rate"),
    [
        pytest.param(_FREE_REAL_TIME_CACHE_RATE_ONLY, 20000, None, id="free-real-time-rate-short"),
        pytest.param(_REAL_TIME_CACHE_RATE_ONLY, 20000, None, id="real-time-rate-short"),
        pytest.param(_REAL_TIME_CACHE_RATE_ONLY, 276000, None, id="real-time-rate-long"),
        pytest.param(_BATCH_CACHE_RATE, 20000, 3e-6, id="batch-rate-short"),
        pytest.param(_BATCH_CACHE_RATE, 276000, 3e-6, id="batch-rate-long"),
        pytest.param(_THRESHOLD_BATCH_CACHE_RATE, 20000, 3e-6, id="threshold-batch-rate-short"),
        pytest.param(_THRESHOLD_BATCH_CACHE_RATE, 276000, 4e-6, id="threshold-batch-rate-long"),
        pytest.param({}, 20000, None, id="unset-short"),
        pytest.param({}, 276000, None, id="unset-long"),
    ],
)
def test_batch_bills_cached_tokens_at_a_batch_cache_rate(
    cache_prices: dict[str, float], prompt_tokens: int, expected_rate: float | None
) -> None:
    """A real-time cache read price is no batch price, so a batch keeps the cost map's batch cache rate until the
    deployment sets a batch cache rate of its own."""
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.types.utils import Usage

    deployment_id: Final = "batch-prompt-cache-price"
    backend_model: Final = "openai/gpt-5.4"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", backend_model, deployment_id])
    catalog: Final = litellm.model_cost["gpt-5.4"]
    variant: Final = "_above_272k_tokens_batches" if prompt_tokens > 272000 else "_batches"
    cached_rate: Final = catalog[f"cache_read_input_token_cost{variant}"] if expected_rate is None else expected_rate
    cached_tokens: Final = prompt_tokens - 1000
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-prompt",
                "litellm_params": {"model": backend_model, "api_key": "unused", **cache_prices},
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details={"cached_tokens": cached_tokens},
        )
        prompt_cost, completion_cost = batch_cost_calculator(
            usage, model=backend_model, custom_llm_provider="openai", model_info=litellm.model_cost[deployment_id]
        )
        assert prompt_cost == pytest.approx(
            1000 * catalog[f"input_cost_per_token{variant}"] + cached_tokens * cached_rate
        )
        assert completion_cost == 0
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_CUSTOM_CACHE_READ_RATE: Final = 1e-8
_CUSTOM_LONG_CONTEXT_CACHE_READ_RATE: Final = 2e-8


@pytest.mark.parametrize(
    ("cache_prices", "prompt_tokens", "cached_rate"),
    [
        pytest.param(
            lambda _: {"cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE},
            20000,
            lambda _: _CUSTOM_CACHE_READ_RATE / 2,
            id="own-cache-price-short",
        ),
        pytest.param(
            lambda _: {"cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE},
            276000,
            lambda _: _CUSTOM_CACHE_READ_RATE / 2,
            id="own-cache-price-long",
        ),
        pytest.param(
            lambda row: {"cache_read_input_token_cost": row["cache_read_input_token_cost"]},
            20000,
            lambda row: row["cache_read_input_token_cost_batches"],
            id="cost-map-cache-price-short",
        ),
        pytest.param(
            lambda row: {"cache_read_input_token_cost": row["cache_read_input_token_cost"]},
            276000,
            lambda row: row["cache_read_input_token_cost_batches"],
            id="cost-map-cache-price-long",
        ),
        pytest.param(
            lambda _: {
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE,
            },
            276000,
            lambda _: _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE / 2,
            id="own-long-context-cache-price-long",
        ),
        pytest.param(
            lambda row: {
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": row["cache_read_input_token_cost_above_272k_tokens"],
            },
            276000,
            lambda row: row["cache_read_input_token_cost_above_272k_tokens_batches"],
            id="cost-map-long-context-cache-price-long",
        ),
        pytest.param(
            lambda _: {
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens_batches": _CUSTOM_CACHE_READ_RATE / 4,
            },
            276000,
            lambda _: _CUSTOM_CACHE_READ_RATE / 4,
            id="own-long-context-cache-batch-price-long",
        ),
        pytest.param(
            lambda _: {
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE,
                "cache_read_input_token_cost_batches": _CUSTOM_CACHE_READ_RATE / 4,
            },
            276000,
            lambda _: _CUSTOM_CACHE_READ_RATE / 4,
            id="own-cache-batch-price-long",
        ),
        pytest.param(
            lambda _: {
                "input_cost_per_token_batches": _CUSTOM_INPUT_RATE / 10,
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE,
            },
            20000,
            lambda _: _CUSTOM_CACHE_READ_RATE / 2,
            id="own-input-batch-price-short",
        ),
        pytest.param(
            lambda _: {
                "input_cost_per_token_batches": _CUSTOM_INPUT_RATE / 10,
                "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                "cache_read_input_token_cost_above_272k_tokens": _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE,
            },
            276000,
            lambda _: _CUSTOM_LONG_CONTEXT_CACHE_READ_RATE / 2,
            id="own-input-batch-price-long",
        ),
        pytest.param(lambda _: {}, 20000, lambda row: row["cache_read_input_token_cost_batches"], id="unset-short"),
        pytest.param(
            lambda _: {},
            276000,
            lambda row: row["cache_read_input_token_cost_above_272k_tokens_batches"],
            id="unset-long",
        ),
    ],
)
def test_batch_bills_cached_tokens_beside_a_custom_input_price_at_the_batch_rate_of_their_own_price(
    cache_prices: Callable[[Mapping[str, float]], Mapping[str, float]],
    prompt_tokens: int,
    cached_rate: Callable[[Mapping[str, float]], float],
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import Usage

    deployment_id: Final = "batch-input-and-cache-price"
    backend_model: Final = "openai/gpt-5.4"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", backend_model, deployment_id])
    catalog: Final = litellm.model_cost["gpt-5.4"]
    cached_tokens: Final = prompt_tokens - 1000
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-input-and-cache",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    **cache_prices(catalog),
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=prompt_tokens,
                prompt_tokens_details={"cached_tokens": cached_tokens},
            ),
            model=backend_model,
            custom_llm_provider="openai",
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        uncached_rate: Final = cache_prices(catalog).get("input_cost_per_token_batches", _CUSTOM_INPUT_RATE / 2)
        assert prompt_cost == pytest.approx(1000 * uncached_rate + cached_tokens * cached_rate(catalog))
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_batch_keeps_the_cost_map_batch_rate_of_a_long_context_cache_price_equal_to_the_cost_maps() -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import Usage

    deployment_id: Final = "batch-input-and-cost-map-long-context-cache-price"
    backend_model: Final = "gemini/gemini-3.1-pro-preview"
    original_entries: Final = _snapshot_model_cost_entries([backend_model, deployment_id])
    catalog: Final = litellm.model_cost[backend_model]
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-input-and-cost-map-long-context-cache",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                    "cache_read_input_token_cost_above_200k_tokens": catalog[
                        "cache_read_input_token_cost_above_200k_tokens"
                    ],
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=210000,
                completion_tokens=0,
                total_tokens=210000,
                prompt_tokens_details={"cached_tokens": 209000},
            ),
            model=backend_model,
            custom_llm_provider="gemini",
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        assert prompt_cost == pytest.approx(
            1000 * _CUSTOM_INPUT_RATE / 2 + 209000 * catalog["cache_read_input_token_cost_above_200k_tokens_batches"]
        )
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    "input_batch_price",
    [
        pytest.param({}, id="no-input-batch-price"),
        pytest.param({"input_cost_per_token_batches": _CUSTOM_INPUT_RATE / 10}, id="own-input-batch-price"),
    ],
)
def test_batch_bills_long_context_cached_tokens_at_the_batch_rate_of_the_price_real_time_bills(
    input_batch_price: Mapping[str, float],
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import ModelResponse, Usage

    deployment_id: Final = "batch-gemini-input-and-cache-price"
    backend_model: Final = "gemini/gemini-3.1-pro-preview"
    original_entries: Final = _snapshot_model_cost_entries([backend_model, deployment_id])
    catalog: Final = litellm.model_cost[backend_model]
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-gemini-input-and-cache",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_read_input_token_cost": _CUSTOM_CACHE_READ_RATE,
                    **input_batch_price,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )

    def usage() -> Usage:
        return Usage(
            prompt_tokens=210000,
            completion_tokens=0,
            total_tokens=210000,
            prompt_tokens_details={"cached_tokens": 209000},
        )

    try:
        real_time_cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(model=backend_model, usage=usage()),
            model=backend_model,
            custom_llm_provider="gemini",
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        batch_prompt_cost, _ = batch_cost_calculator(
            usage(),
            model=backend_model,
            custom_llm_provider="gemini",
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        real_time_cached_rate: Final = (real_time_cost - 1000 * _CUSTOM_INPUT_RATE) / 209000
        batch_cached_rate: Final = (
            catalog["cache_read_input_token_cost_above_200k_tokens_batches"]
            if real_time_cached_rate == pytest.approx(catalog["cache_read_input_token_cost_above_200k_tokens"])
            else real_time_cached_rate / 2
        )
        uncached_rate: Final = input_batch_price.get("input_cost_per_token_batches", _CUSTOM_INPUT_RATE / 2)
        assert batch_prompt_cost == pytest.approx(1000 * uncached_rate + 209000 * batch_cached_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("backend_model", "catalog_model", "ttl_write_price", "ttl_written_tokens", "prompt_tokens"),
    [
        pytest.param(
            "openai/gpt-5.6",
            "gpt-5.6",
            "cache_creation_input_token_cost_above_12hr",
            "ephemeral_12h_input_tokens",
            20000,
            id="12-hour",
        ),
        pytest.param(
            "anthropic/claude-opus-5-6",
            "claude-opus-5-6",
            "cache_creation_input_token_cost_above_1hr",
            "ephemeral_1h_input_tokens",
            20000,
            id="1-hour",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "claude-haiku-5-5",
            "cache_creation_input_token_cost_above_1hr",
            "ephemeral_1h_input_tokens",
            150000,
            id="1-hour-over-the-long-context-threshold",
        ),
    ],
)
def test_batch_bills_a_ttl_cache_write_price_beside_a_custom_input_price_at_half_that_price(
    backend_model: str, catalog_model: str, ttl_write_price: str, ttl_written_tokens: str, prompt_tokens: int
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import CacheCreationTokenDetails, PromptTokensDetailsWrapper, Usage

    deployment_id: Final = f"batch-input-and-{ttl_write_price}"
    original_entries: Final = _snapshot_model_cost_entries([catalog_model, backend_model, deployment_id])
    write_rate: Final = 2e-6
    router: Final = Router(
        model_list=[
            {
                "model_name": f"batch-input-and-{ttl_write_price}",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_creation_input_token_cost": write_rate / 2,
                    ttl_write_price: write_rate,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=prompt_tokens,
                prompt_tokens_details=PromptTokensDetailsWrapper(
                    cache_creation_tokens=prompt_tokens - 1000,
                    cache_creation_token_details=CacheCreationTokenDetails(**{ttl_written_tokens: prompt_tokens - 1000}),
                ),
            ),
            model=backend_model,
            custom_llm_provider=backend_model.split("/")[0],
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        assert prompt_cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE / 2 + (prompt_tokens - 1000) * write_rate / 2)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_a_deployments_own_1_hour_write_price_leaves_a_sibling_deployments_batch_bill_alone() -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import CacheCreationTokenDetails, PromptTokensDetailsWrapper, Usage

    backend_model: Final = "anthropic/claude-opus-5-6"
    sibling_id: Final = "batch-1-hour-write-sibling"
    own_price_id: Final = "batch-1-hour-write-own-price"
    sibling: Final = {
        "model_name": "batch-1-hour-write",
        "litellm_params": {"model": backend_model, "api_key": "unused", "input_cost_per_token": _CUSTOM_INPUT_RATE},
        "model_info": {"id": sibling_id},
    }
    own_price: Final = {
        "model_name": "batch-1-hour-write",
        "litellm_params": {
            "model": backend_model,
            "api_key": "unused",
            "input_cost_per_token": _CUSTOM_INPUT_RATE,
            "cache_creation_input_token_cost_above_1hr": 4e-5,
        },
        "model_info": {"id": own_price_id},
    }
    usage: Final = Usage(
        prompt_tokens=20000,
        completion_tokens=0,
        total_tokens=20000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=19000,
            cache_creation_token_details=CacheCreationTokenDetails(ephemeral_1h_input_tokens=19000),
        ),
    )

    def sibling_batch_cost(model_list: list[dict[str, object]]) -> float:
        original_entries: Final = _snapshot_model_cost_entries(
            ["claude-opus-5-6", backend_model, sibling_id, own_price_id]
        )
        router: Final = Router(model_list=model_list)
        try:
            return batch_cost_calculator(
                usage,
                model=backend_model,
                custom_llm_provider="anthropic",
                model_info=batch_pricing_model_info(model_id=sibling_id, deployment_model=backend_model),
            )[0]
        finally:
            _restore_model_cost_entries(original_entries)
            del router

    assert sibling_batch_cost([own_price, sibling]) == pytest.approx(sibling_batch_cost([sibling]))


@pytest.mark.parametrize(
    ("backend_model", "provider", "own_prices", "cost_map_price", "prompt_tokens"),
    [
        pytest.param(
            "anthropic/claude-opus-5-6",
            "anthropic",
            {"cache_creation_input_token_cost": 1e-6},
            "cache_creation_input_token_cost_above_1hr",
            20000,
            id="cost-map-1-hour-price-beside-an-own-5-minute-price",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "anthropic",
            {"cache_creation_input_token_cost": 1.5e-6},
            "cache_creation_input_token_cost_above_1hr_above_100k_tokens",
            150000,
            id="cost-map-long-context-1-hour-price-beside-an-own-5-minute-price",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "anthropic",
            {"cache_creation_input_token_cost_above_100k_tokens": 2e-6},
            "cache_creation_input_token_cost_above_1hr_above_100k_tokens",
            150000,
            id="cost-map-long-context-1-hour-price-beside-an-own-long-context-5-minute-price",
        ),
        pytest.param(
            "anthropic/claude-opus-5-6",
            "anthropic",
            {"input_cost_per_token_batches": _CUSTOM_INPUT_RATE / 10},
            "cache_creation_input_token_cost_above_1hr",
            20000,
            id="cost-map-1-hour-price-beside-an-own-input-batch-price",
        ),
        pytest.param(
            "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
            "bedrock",
            {},
            "cache_creation_input_token_cost_above_1hr_above_200k_tokens",
            210000,
            id="cost-map-long-context-1-hour-price-beside-an-own-input-price",
        ),
        pytest.param(
            "vertex_ai/gemini-3.1-pro-preview",
            "vertex_ai",
            {},
            "cache_read_input_token_cost_above_200k_tokens",
            210000,
            id="cost-map-long-context-read-price-beside-an-own-input-price",
        ),
    ],
)
def test_batch_bills_a_cost_map_cache_price_beside_an_own_input_price_at_the_batch_rate_of_the_price_real_time_bills(
    backend_model: str, provider: str, own_prices: Mapping[str, float], cost_map_price: str, prompt_tokens: int
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import CacheCreationTokenDetails, ModelResponse, PromptTokensDetailsWrapper, Usage

    deployment_id: Final = f"batch-own-input-beside-{cost_map_price}"
    catalog_model: Final = backend_model.split("/", 1)[1]
    original_entries: Final = _snapshot_model_cost_entries([catalog_model, backend_model, deployment_id])
    catalog: Final = litellm.model_cost[catalog_model]
    cache_tokens: Final = prompt_tokens - 1000
    uncached_batch_rate: Final = own_prices.get("input_cost_per_token_batches", _CUSTOM_INPUT_RATE / 2)
    router: Final = Router(
        model_list=[
            {
                "model_name": deployment_id,
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    **own_prices,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )

    def usage() -> Usage:
        details: Final = (
            PromptTokensDetailsWrapper(cached_tokens=cache_tokens)
            if cost_map_price.startswith("cache_read")
            else PromptTokensDetailsWrapper(
                cache_creation_tokens=cache_tokens,
                cache_creation_token_details=CacheCreationTokenDetails(ephemeral_1h_input_tokens=cache_tokens),
            )
        )
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details=details,
        )

    try:
        real_time_cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(model=backend_model, usage=usage()),
            model=backend_model,
            custom_llm_provider=provider,
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        batch_prompt_cost, _ = batch_cost_calculator(
            usage(),
            model=backend_model,
            custom_llm_provider=provider,
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        real_time_cache_rate: Final = (real_time_cost - 1000 * _CUSTOM_INPUT_RATE) / cache_tokens
        assert real_time_cache_rate == pytest.approx(catalog[cost_map_price])
        batch_cache_rate: Final = catalog.get(f"{cost_map_price}_batches", real_time_cache_rate / 2)
        assert batch_prompt_cost == pytest.approx(1000 * uncached_batch_rate + cache_tokens * batch_cache_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_FLAT_WRITE_BATCH: Final = "cache_creation_input_token_cost_batches"


@pytest.mark.parametrize(
    ("backend_model", "provider", "own_prices", "ttl_field", "prompt_tokens", "write_batch_field"),
    [
        pytest.param(
            "openai/gpt-5.6",
            "openai",
            {"input_cost_per_token_batches": _CUSTOM_INPUT_RATE / 10},
            "ephemeral_12h_input_tokens",
            20000,
            _FLAT_WRITE_BATCH,
            id="12-hour-writes-beside-an-own-input-batch-price",
        ),
        pytest.param(
            "openai/gpt-5.6", "openai", {}, "ephemeral_12h_input_tokens", 20000, _FLAT_WRITE_BATCH, id="12-hour-writes"
        ),
        pytest.param(
            "openai/gpt-5.6",
            "openai",
            {},
            "ephemeral_12h_input_tokens",
            280000,
            _FLAT_WRITE_BATCH,
            id="long-context-12-hour-writes",
        ),
        pytest.param(
            "anthropic/claude-opus-5-6",
            "anthropic",
            {},
            "ephemeral_1h_input_tokens",
            20000,
            _FLAT_WRITE_BATCH,
            id="1-hour-writes",
        ),
        pytest.param(
            "openai/gpt-6.3-astra",
            "openai",
            {},
            "ephemeral_12h_input_tokens",
            300000,
            "cache_creation_input_token_cost_above_272k_tokens_batches",
            id="long-context-12-hour-writes-beside-an-own-long-context-write-batch-price",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "anthropic",
            {},
            "ephemeral_1h_input_tokens",
            150000,
            "cache_creation_input_token_cost_above_100k_tokens_batches",
            id="long-context-1-hour-writes-beside-an-own-long-context-write-batch-price",
        ),
    ],
)
def test_batch_bills_every_cache_write_beside_an_own_input_price_at_the_write_batch_rate_the_deployment_sets(
    backend_model: str,
    provider: str,
    own_prices: Mapping[str, float],
    ttl_field: str,
    prompt_tokens: int,
    write_batch_field: str,
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import CacheCreationTokenDetails, PromptTokensDetailsWrapper, Usage

    deployment_id: Final = f"batch-own-write-batch-rate-{ttl_field}-{prompt_tokens}"
    catalog_model: Final = backend_model.split("/", 1)[1]
    original_entries: Final = _snapshot_model_cost_entries([catalog_model, backend_model, deployment_id])
    write_batch_rate: Final = _CUSTOM_INPUT_RATE / 50
    cache_tokens: Final = prompt_tokens - 1000
    uncached_batch_rate: Final = own_prices.get("input_cost_per_token_batches", _CUSTOM_INPUT_RATE / 2)
    router: Final = Router(
        model_list=[
            {
                "model_name": deployment_id,
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    write_batch_field: write_batch_rate,
                    **own_prices,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=cache_tokens,
            cache_creation_token_details=CacheCreationTokenDetails(**{ttl_field: cache_tokens}),
        ),
    )

    try:
        batch_prompt_cost, _ = batch_cost_calculator(
            usage,
            model=backend_model,
            custom_llm_provider=provider,
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        assert batch_prompt_cost == pytest.approx(1000 * uncached_batch_rate + cache_tokens * write_batch_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_batch_bills_a_long_context_cache_price_written_as_text_under_model_info_at_half_of_it() -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    deployment_id: Final = "batch-long-context-cache-price-as-text"
    long_cache_rate: Final = 2e-8
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", "openai/gpt-5.4", deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": deployment_id,
                "litellm_params": {
                    "model": "openai/gpt-5.4",
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_read_input_token_cost": long_cache_rate / 2,
                },
                "model_info": {"id": deployment_id, "cache_read_input_token_cost_above_272k_tokens": str(long_cache_rate)},
            }
        ]
    )

    try:
        batch_prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=300000,
                completion_tokens=0,
                total_tokens=300000,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=299000),
            ),
            model="openai/gpt-5.4",
            custom_llm_provider="openai",
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model="openai/gpt-5.4"),
        )
        assert batch_prompt_cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE / 2 + 299000 * long_cache_rate / 2)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_batch_bills_a_long_context_cache_price_written_as_text_equal_to_the_cost_map_like_the_same_number() -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    backend_model: Final = "xai/grok-4.7"
    field: Final = "cache_read_input_token_cost_above_200k_tokens"
    prompt_tokens: Final = 250000
    original_entries: Final = _snapshot_model_cost_entries(
        ["grok-4.7", backend_model, "batch-cache-price-as-text", "batch-cache-price-as-number"]
    )
    cost_map_price: Final = litellm.model_cost[backend_model][field]
    router: Final = Router(
        model_list=[
            {
                "model_name": deployment_id,
                "litellm_params": {"model": backend_model, "api_key": "unused", "input_cost_per_token": _CUSTOM_INPUT_RATE},
                "model_info": {"id": deployment_id, field: price},
            }
            for deployment_id, price in (
                ("batch-cache-price-as-text", str(cost_map_price)),
                ("batch-cache-price-as-number", cost_map_price),
            )
        ]
    )
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=prompt_tokens - 1000),
    )

    try:
        text_cost, number_cost = (
            batch_cost_calculator(
                usage,
                model=backend_model,
                custom_llm_provider="xai",
                model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
            )[0]
            for deployment_id in ("batch-cache-price-as-text", "batch-cache-price-as-number")
        )
        assert text_cost == pytest.approx(number_cost)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_batch_bills_a_cache_write_price_beside_a_custom_input_price_at_half_that_price() -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import Usage

    deployment_id: Final = "batch-input-and-cache-write-price"
    backend_model: Final = "anthropic/claude-haiku-4-5"
    original_entries: Final = _snapshot_model_cost_entries(["claude-haiku-4-5", backend_model, deployment_id])
    catalog: Final = litellm.model_cost["claude-haiku-4-5"]
    cache_write_rate: Final = catalog["cache_creation_input_token_cost"] / 5
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-input-and-cache-write",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "cache_creation_input_token_cost": cache_write_rate,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=100 + 2000 + 3000,
                completion_tokens=0,
                total_tokens=5100,
                cache_read_input_tokens=2000,
                cache_creation_input_tokens=3000,
            ),
            model=backend_model,
            custom_llm_provider="anthropic",
            model_info=batch_pricing_model_info(model_id=deployment_id, deployment_model=backend_model),
        )
        assert prompt_cost == pytest.approx(
            100 * _CUSTOM_INPUT_RATE / 2
            + 3000 * cache_write_rate / 2
            + 2000 * catalog["cache_read_input_token_cost_batches"]
        )
    finally:
        _restore_model_cost_entries(original_entries)
        del router


_READ: Final = "cache_read_input_token_cost"
_WRITE: Final = "cache_creation_input_token_cost"
_LONG_READ: Final = "cache_read_input_token_cost_above_272k_tokens"
_LONG_WRITE: Final = "cache_creation_input_token_cost_above_272k_tokens"
_LONG_WRITE_CATALOG: Final = {
    _WRITE: 2e-6,
    f"{_WRITE}_batches": 1e-6,
    _LONG_WRITE: 4e-6,
    f"{_LONG_WRITE}_batches": 2e-6,
}


@pytest.mark.parametrize(
    ("catalog_cache_rates", "own_prices", "cached", "written", "cached_rate"),
    [
        pytest.param({_READ: 2e-7, f"{_READ}_batches": 1e-7}, {_READ: 1e-4}, 400, 0, 5e-5, id="read-half"),
        pytest.param({_WRITE: 2e-6, f"{_WRITE}_batches": 1e-6}, {_WRITE: 1e-4}, 0, 400, 5e-5, id="write-half"),
        pytest.param({f"{_READ}_batches": 0.0}, {_READ: 1e-4}, 400, 0, 5e-5, id="no-catalog-cache-price"),
        pytest.param({_READ: 2e-7, f"{_READ}_batches": 2e-7}, {_READ: 1e-4}, 400, 0, 2e-7, id="batch-rate-not-half"),
        pytest.param(
            {_READ: 2e-7, f"{_READ}_batches": 1e-7, _LONG_READ: 4e-7, f"{_LONG_READ}_batches": 2e-7},
            {_LONG_READ: 1e-4},
            300_000,
            0,
            2e-7,
            id="long-context-price-only",
        ),
        pytest.param(_LONG_WRITE_CATALOG, {_WRITE: 1e-4}, 0, 300_000, 2e-6, id="write-price-keeps-long-context-rate"),
        pytest.param(
            _LONG_WRITE_CATALOG,
            {_WRITE: 1e-4, "input_cost_per_token": 2e-6},
            0,
            300_000,
            5e-5,
            id="write-and-input-price-bill-long-writes-at-half-the-write-price",
        ),
        pytest.param(
            _LONG_WRITE_CATALOG,
            {_WRITE: 1e-4, _LONG_WRITE: 3e-4, "input_cost_per_token": 2e-6},
            0,
            300_000,
            1.5e-4,
            id="own-long-context-write-and-input-price-bill-half-the-long-context-price",
        ),
    ],
)
def test_batch_bills_a_cache_price_set_alone_at_half_when_the_cost_map_batch_rate_is_half_its_own_price(
    catalog_cache_rates: Mapping[str, float],
    own_prices: Mapping[str, float],
    cached: int,
    written: int,
    cached_rate: float,
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import Usage

    backend_model: Final = "openai/batch-cache-price-alone-backend"
    deployment_id: Final = "batch-cache-price-alone"
    original_entries: Final = _snapshot_model_cost_entries([backend_model, deployment_id])
    litellm.register_model(
        {
            backend_model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 2e-6,
                "input_cost_per_token_batches": 1e-6,
                "output_cost_per_token": 4e-6,
                "output_cost_per_token_batches": 2e-6,
                **catalog_cache_rates,
            }
        }
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-cache-price-alone",
                "litellm_params": {"model": backend_model, "api_key": "unused", **own_prices},
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=600 + cached + written,
                completion_tokens=0,
                total_tokens=600 + cached + written,
                cache_read_input_tokens=cached,
                cache_creation_input_tokens=written,
            ),
            model=backend_model,
            custom_llm_provider="openai",
            model_info=batch_pricing_model_info(deployment_id, backend_model, None, "openai"),
        )
        assert prompt_cost == pytest.approx(600 * 1e-6 + (cached + written) * cached_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    "own_prices",
    [
        pytest.param({_WRITE: 1e-4}, id="write-price"),
        pytest.param({_WRITE: 1e-4, "input_cost_per_token": 2e-6}, id="write-and-input-price"),
    ],
)
def test_batch_keeps_the_cost_map_12_hour_cache_write_rate_beside_a_custom_flat_cache_write_price(
    own_prices: Mapping[str, float],
) -> None:
    from litellm import Router
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.litellm_core_utils.litellm_logging import batch_pricing_model_info
    from litellm.types.utils import CacheCreationTokenDetails, PromptTokensDetailsWrapper, Usage

    backend_model: Final = "openai/batch-12-hour-cache-write-backend"
    deployment_id: Final = "batch-12-hour-cache-write"
    original_entries: Final = _snapshot_model_cost_entries([backend_model, deployment_id])
    litellm.register_model(
        {
            backend_model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 2e-6,
                "input_cost_per_token_batches": 1e-6,
                "output_cost_per_token": 4e-6,
                "output_cost_per_token_batches": 2e-6,
                _WRITE: 2e-6,
                f"{_WRITE}_batches": 1e-6,
                f"{_WRITE}_above_12hr": 4e-6,
                f"{_WRITE}_above_12hr_batches": 2e-6,
            }
        }
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-12-hour-cache-write",
                "litellm_params": {"model": backend_model, "api_key": "unused", **own_prices},
                "model_info": {"id": deployment_id},
            }
        ]
    )
    try:
        prompt_cost, _ = batch_cost_calculator(
            Usage(
                prompt_tokens=1000,
                completion_tokens=0,
                total_tokens=1000,
                cache_creation_input_tokens=400,
                prompt_tokens_details=PromptTokensDetailsWrapper(
                    cache_creation_tokens=400,
                    cache_creation_token_details=CacheCreationTokenDetails(ephemeral_12h_input_tokens=400),
                ),
            ),
            model=backend_model,
            custom_llm_provider="openai",
            model_info=batch_pricing_model_info(deployment_id, backend_model, None, "openai"),
        )
        assert prompt_cost == pytest.approx(600 * 1e-6 + 400 * 2e-6)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_flat_custom_rate_stands_in_for_its_cost_map_threshold_variant() -> None:
    from litellm import Router

    deployment_id: Final = "flat-rate-masks-threshold-dep"
    backend_model: Final = "openai/gpt-5.4"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", backend_model, deployment_id])
    cost_map_row: Final = litellm.model_cost["gpt-5.4"]
    input_variant: Final = "input_cost_per_token_above_272k_tokens"
    output_variant: Final = "output_cost_per_token_above_272k_tokens"
    assert cost_map_row[input_variant] and cost_map_row[output_variant]
    router: Final = Router(
        model_list=[
            {
                "model_name": "flat",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )

    try:
        registered: Final = litellm.model_cost[deployment_id]
        assert registered.get(input_variant) is None
        assert registered[output_variant] == cost_map_row[output_variant]
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    "model_info",
    [
        pytest.param({}, id="no-cost-map-row"),
        pytest.param({"cost_per_second": 0.5}, id="per-second-price"),
    ],
)
def test_deployment_does_not_inherit_rates_it_has_no_row_or_basis_for(model_info: dict[str, float]) -> None:
    from litellm import Router

    deployment_id: Final = "one-sided-custom-price-no-inherit-dep"
    backend_model: Final = "openai/gpt-4o-mini" if model_info else "openai/one-sided-unmapped-model"
    original_entries: Final = _snapshot_model_cost_entries([backend_model, deployment_id])
    router: Final = Router(
        model_list=[
            {
                "model_name": "one-sided",
                "litellm_params": {"model": backend_model, "api_key": "unused", "output_cost_per_token": 9e-04},
                "model_info": {"id": deployment_id, **model_info},
            }
        ]
    )

    try:
        assert litellm.model_cost[deployment_id].get("input_cost_per_token") is None
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_completion_prices_cost_per_second_from_the_call_without_writing_the_cost_map():
    model_key: Final = "openai/test-cost-per-second-registration"
    original_entries: Final = _snapshot_model_cost_entries([model_key])

    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            cost_per_second=0.02,
            mock_response="hello back",
        )

        assert model_key not in litellm.model_cost
        assert response._hidden_params["response_cost"] > 0
        assert litellm.completion_cost(completion_response=response, custom_cost_per_second=0.02) == pytest.approx(
            0.02 * response._response_ms / 1000
        )
    finally:
        _restore_model_cost_entries(original_entries)


def test_update_model_cost():
    try:
        litellm.register_model(
            {
                "gpt-4": {
                    "max_tokens": 8192,
                    "input_cost_per_token": 0.00002,
                    "output_cost_per_token": 0.00006,
                    "litellm_provider": "openai",
                    "mode": "chat",
                },
            }
        )
        assert litellm.model_cost["gpt-4"]["input_cost_per_token"] == 0.00002
    except Exception as e:
        pytest.fail(f"An error occurred: {e}")


def test_register_model_scopes_builtin_match_to_the_given_provider():
    """Registering under an id that collides with another provider's catalog
    key keeps the entry provider-less under the id instead of merging into the
    baseten row."""
    colliding_id: Final = "baseten/zai-org/glm-5.2"
    builtin_key: Final = "baseten/zai-org/GLM-5.2"
    model_cost_entries: Final = _snapshot_model_cost_entries((colliding_id, builtin_key))
    builtin_row_before: Final = copy.deepcopy(litellm.model_cost[builtin_key])
    try:
        litellm.register_model(
            {
                colliding_id: {
                    "input_cost_per_token": 0.00000096,
                    "output_cost_per_token": 0.00000302,
                    "cache_read_input_token_cost": 0.00000010,
                    "mode": "chat",
                }
            },
            custom_llm_provider="openai",
        )

        entry: Final = litellm.model_cost[colliding_id]
        assert "litellm_provider" not in entry
        assert entry["input_cost_per_token"] == 0.00000096
        assert entry["output_cost_per_token"] == 0.00000302
        assert entry["cache_read_input_token_cost"] == 0.00000010
        assert litellm.model_cost[builtin_key] == builtin_row_before
    finally:
        _restore_model_cost_entries(model_cost_entries)


def _audio_reply() -> ModelResponse:
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=1000,
        total_tokens=2000,
        prompt_tokens_details=PromptTokensDetailsWrapper(audio_tokens=1000, text_tokens=0),
        completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=1000, text_tokens=0),
    )
    return ModelResponse(model="gpt-audio-2025-08-28", choices=[Choices(message=Message(content="hi"))], usage=usage)


_AUDIO_RATES: Final = {
    "input_cost_per_token": 2.5e-06,
    "output_cost_per_token": 1e-05,
    "input_cost_per_audio_token": 4e-05,
    "output_cost_per_audio_token": 8e-05,
}


def test_router_call_with_audio_rates_is_priced_per_modality_from_its_registered_deployment():
    """A Router registers the deployment's full custom pricing when the deployment is added. The per-call flat
    prices must not override that entry, or 1000 audio input plus 1000 audio output tokens would bill at the text
    rates ($0.0125) instead of the audio rates ($0.12)."""
    deployment_id: Final = "audio-rates-deployment"
    snapshot: Final = _snapshot_model_cost_entries([deployment_id])
    try:
        litellm.register_model({deployment_id: {**_AUDIO_RATES, "litellm_provider": "openai", "mode": "chat"}})
        response: Final = litellm.completion(
            model="openai/gpt-audio-2025-08-28",
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            metadata={"model_info": {"id": deployment_id}},
            mock_response=_audio_reply(),
            **_AUDIO_RATES,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 4e-05 + 1000 * 8e-05)
    finally:
        _restore_model_cost_entries(snapshot)


def test_direct_call_with_flat_rates_is_priced_from_them_without_writing_the_cost_map():
    model_key: Final = "openai/lit-direct-flat-rates-model"
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response=_audio_reply(),
            input_cost_per_token=2.5e-06,
            output_cost_per_token=1e-05,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 2.5e-06 + 1000 * 1e-05)
        assert model_key not in litellm.model_cost
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_direct_call_with_audio_rates_is_priced_per_modality_without_writing_the_cost_map():
    model_key: Final = "openai/lit-direct-audio-rates-model"
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response=_audio_reply(),
            input_cost_per_token=2.5e-06,
            output_cost_per_token=1e-05,
            input_cost_per_audio_token=4e-05,
            output_cost_per_audio_token=8e-05,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 4e-05 + 1000 * 8e-05)
        assert model_key not in litellm.model_cost
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_direct_call_with_directional_per_second_rates_is_priced_from_them_without_writing_the_cost_map():
    model_key: Final = "openai/lit-direct-per-second-model"
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response="ok",
            input_cost_per_second=0.004,
        )
        assert litellm.completion_cost(completion_response=response, custom_cost_per_second=0.004) == pytest.approx(
            0.004 * response._response_ms / 1000
        )
        assert response._hidden_params["response_cost"] > 0
        assert model_key not in litellm.model_cost
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_router_call_with_request_prices_bills_them_over_the_deployment_rates():
    from litellm import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "lit-request-override",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "fake-key",
                    "mock_response": "ok",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                    "input_cost_per_audio_token": 4e-05,
                    "output_cost_per_audio_token": 8e-05,
                },
            }
        ]
    )
    overridden: Final = router.completion(
        model="lit-request-override",
        messages=[{"role": "user", "content": "hello"}],
        input_cost_per_token=5e-05,
        output_cost_per_token=9e-05,
    )
    assert overridden._hidden_params["response_cost"] == pytest.approx(
        overridden.usage.prompt_tokens * 5e-05 + overridden.usage.completion_tokens * 9e-05
    )
    plain: Final = router.completion(model="lit-request-override", messages=[{"role": "user", "content": "hello"}])
    assert plain._hidden_params["response_cost"] == pytest.approx(
        plain.usage.prompt_tokens * 1e-06 + plain.usage.completion_tokens * 2e-06
    )


@pytest.mark.parametrize(
    ("prices", "expected_cost"),
    [
        ({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, 0.016),
        ({"input_cost_per_token": 0.001}, 0.016),
        ({"output_cost_per_token": 0.002}, 0.016),
        ({"input_cost_per_token": 0.001, "output_cost_per_token": 0.02}, 0.034),
        ({}, 0.0000027),
    ],
)
def test_router_bills_explicit_rates_over_provider_cost_even_when_they_match_the_deployment(
    prices: dict[str, float], expected_cost: float
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "request-prices",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-4o-mini",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
            }
        ]
    )
    response: Final = router.completion(
        model="request-prices",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="openrouter/openai/gpt-4o-mini",
            usage=Usage(prompt_tokens=14, completion_tokens=1, total_tokens=15, cost=0.0000027),
        ),
        **prices,
    )
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)


def test_router_bills_the_provider_total_when_the_deployment_itself_stores_the_request_price_mark() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "stored-mark",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-4o-mini",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
                "model_info": {"_request_set_prices": True},
            }
        ]
    )
    response: Final = router.completion(
        model="stored-mark",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="openrouter/openai/gpt-4o-mini",
            usage=Usage(prompt_tokens=14, completion_tokens=1, total_tokens=15, cost=0.25),
        ),
    )
    assert response._hidden_params["response_cost"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("model_info", "metadata"),
    [
        ({"_request_set_prices": True}, None),
        ({"id": "abc123", "_request_set_prices": True}, None),
        ({"_request_set_prices": True}, {"tags": ["team-a"]}),
    ],
)
def test_call_no_router_served_bills_the_provider_total_whatever_model_info_it_passes(
    model_info: dict[str, object], metadata: dict[str, list[str]] | None
) -> None:
    response: Final = litellm.completion(
        model="openrouter/openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="openrouter/openai/gpt-4o-mini",
            usage=Usage(prompt_tokens=14, completion_tokens=1, total_tokens=15, cost=0.25),
        ),
        model_info=model_info,
        metadata=metadata,
    )
    assert response._hidden_params["response_cost"] == pytest.approx(0.25)


class _LoggedCallRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: asyncio.Queue[Mapping[str, object]] = asyncio.Queue()

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.logged.put_nowait(kwargs)


def _logged_model_infos(logged: Mapping[str, object]) -> tuple[object, ...]:
    litellm_params: Final = logged["litellm_params"]
    assert isinstance(litellm_params, Mapping)
    metadata: Final = litellm_params["metadata"]
    assert isinstance(metadata, Mapping)
    proxy_server_request: Final = litellm_params["proxy_server_request"]
    assert isinstance(proxy_server_request, Mapping)
    stored_body: Final = proxy_server_request["body"]
    assert isinstance(stored_body, Mapping)
    stored_metadata: Final = stored_body["metadata"]
    assert isinstance(stored_metadata, Mapping)
    return (litellm_params["model_info"], metadata["model_info"], stored_metadata["model_info"])


async def test_router_loggers_never_receive_the_request_price_mark_while_the_call_bills_the_sent_rates() -> None:
    recorder: Final = _LoggedCallRecorder()
    request_metadata: Final = {}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "request-prices",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-4o-mini",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
                "model_info": {"id": "request-prices-deployment"},
            }
        ]
    )
    response: Final = await router.acompletion(
        model="request-prices",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="openrouter/openai/gpt-4o-mini",
            usage=Usage(prompt_tokens=14, completion_tokens=1, total_tokens=15, cost=0.0000027),
        ),
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
        metadata=request_metadata,
        proxy_server_request={"body": {"metadata": request_metadata}},
        callbacks=[recorder],
    )
    logged: Final = await asyncio.wait_for(recorder.logged.get(), timeout=5)

    assert response._hidden_params["response_cost"] == pytest.approx(0.016)
    assert logged["response_cost"] == pytest.approx(0.016)
    for model_info in _logged_model_infos(logged):
        assert isinstance(model_info, Mapping)
        assert model_info["id"] == "request-prices-deployment"
        assert "_request_set_prices" not in model_info


@pytest.mark.parametrize(
    ("backend_model", "provider", "threshold_rate_field", "cache_tokens"),
    [
        pytest.param(
            "openai/gpt-6-luna",
            "openai",
            "cache_read_input_token_cost_above_272k_tokens",
            {"prompt_tokens_details": PromptTokensDetailsWrapper(cached_tokens=275_000, text_tokens=1_000)},
            id="read-above-272k",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "anthropic",
            "cache_creation_input_token_cost_above_100k_tokens",
            {"cache_creation_input_tokens": 275_000},
            id="write-above-100k",
        ),
    ],
)
def test_an_unset_cache_price_keeps_its_long_context_rate_beside_a_non_token_price(
    backend_model: str, provider: str, threshold_rate_field: str, cache_tokens: dict[str, object]
) -> None:
    deployment_id: Final = "unset-cache-price-beside-search-price"
    model: Final = backend_model.removeprefix(f"{provider}/")
    original_entries: Final = _snapshot_model_cost_entries([model, backend_model, deployment_id])
    threshold_rate: Final = litellm.get_model_info(model=backend_model)[threshold_rate_field]
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "unset-cache-price",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "unused",
                    "input_cost_per_token": _CUSTOM_INPUT_RATE,
                    "output_cost_per_token": _CUSTOM_INPUT_RATE,
                },
                "model_info": {
                    "id": deployment_id,
                    "search_context_cost_per_query": {
                        "search_context_size_low": 0.01,
                        "search_context_size_medium": 0.01,
                        "search_context_size_high": 0.01,
                    },
                },
            }
        ]
    )
    try:
        cost: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model=model,
                usage=Usage(prompt_tokens=276_000, completion_tokens=0, total_tokens=276_000, **cache_tokens),
            ),
            model=backend_model,
            custom_llm_provider=provider,
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        assert cost == pytest.approx(1000 * _CUSTOM_INPUT_RATE + 275_000 * threshold_rate)
    finally:
        _restore_model_cost_entries(original_entries)
        del router


@pytest.mark.parametrize(
    ("backend_model", "provider", "cache_prices", "threshold_rate_field", "cache_tokens", "non_token_price"),
    [
        pytest.param(
            "gemini/gemini-3.1-pro-preview",
            "gemini",
            {"cache_read_input_token_cost": 1e-07},
            "cache_read_input_token_cost_above_200k_tokens",
            {"prompt_tokens_details": PromptTokensDetailsWrapper(cached_tokens=275_000, text_tokens=1_000)},
            {"input_cost_per_image": 0.001},
            id="gemini-read-beside-image-price",
        ),
        pytest.param(
            "gemini/gemini-3.1-pro-preview",
            "gemini",
            {"cache_read_input_token_cost": 1e-07},
            "cache_read_input_token_cost_above_200k_tokens",
            {"prompt_tokens_details": PromptTokensDetailsWrapper(cached_tokens=275_000, text_tokens=1_000)},
            {"search_context_cost_per_query": {"search_context_size_medium": 0.01}},
            id="gemini-read-beside-search-price",
        ),
        pytest.param(
            "anthropic/claude-haiku-5-5",
            "anthropic",
            {"cache_read_input_token_cost": 2e-08, "cache_creation_input_token_cost": 3e-07},
            "cache_creation_input_token_cost_above_100k_tokens",
            {"cache_creation_input_tokens": 275_000},
            {"input_cost_per_image": 0.001},
            id="haiku-write-beside-image-price",
        ),
    ],
)
def test_model_info_keeps_the_long_context_cache_rate_billing_charges_without_an_input_price(
    backend_model: str,
    provider: str,
    cache_prices: dict[str, float],
    threshold_rate_field: str,
    cache_tokens: dict[str, object],
    non_token_price: dict[str, object],
) -> None:
    """A deployment with a cache price and an image or search price but no input price is billed from the cost map,
    so the model info its budget is checked against must show the long-context cache rate the bill uses."""
    deployment_id: Final = "cache-price-beside-non-token-price-without-input-price"
    model: Final = backend_model.removeprefix(f"{provider}/")
    original_entries: Final = _snapshot_model_cost_entries([model, backend_model, deployment_id])
    catalog: Final = litellm.get_model_info(model=backend_model)
    threshold_rate: Final = catalog[threshold_rate_field]
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cache-price-without-input-price",
                "litellm_params": {"model": backend_model, "api_key": "unused", **cache_prices},
                "model_info": {"id": deployment_id, **non_token_price},
            }
        ]
    )
    try:
        billed: Final = litellm.completion_cost(
            completion_response=ModelResponse(
                model=model,
                usage=Usage(prompt_tokens=276_000, completion_tokens=0, total_tokens=276_000, **cache_tokens),
            ),
            model=backend_model,
            custom_llm_provider=provider,
            custom_pricing=True,
            router_model_id=deployment_id,
        )
        info: Final = router.get_deployment_model_info(model_id=deployment_id, model_name=backend_model)
        assert info is not None
        uncached_rate: Final = catalog[f"input_cost_per_token_{threshold_rate_field.partition('_cost_')[2]}"]
        assert billed == pytest.approx(1000 * uncached_rate + 275_000 * threshold_rate)
        assert info[threshold_rate_field] == threshold_rate
    finally:
        _restore_model_cost_entries(original_entries)
        del router


def test_an_output_price_in_the_request_keeps_the_deployment_cache_read_price_on_a_long_prompt() -> None:
    deployment_id: Final = "own-cache-read-with-request-price"
    original_entries: Final = _snapshot_model_cost_entries(["gpt-5.4", "openai/gpt-5.4", deployment_id])
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "own-cache-read",
                "litellm_params": {
                    "model": "openai/gpt-5.4",
                    "api_key": "unused",
                    "cache_read_input_token_cost": 3e-8,
                },
                "model_info": {"id": deployment_id},
            }
        ]
    )

    def billed(**request_prices: float) -> float:
        response: Final = router.completion(
            model="own-cache-read",
            messages=[{"role": "user", "content": "hello"}],
            mock_response=ModelResponse(
                model="gpt-5.4",
                usage=Usage(
                    prompt_tokens=295_000,
                    completion_tokens=0,
                    total_tokens=295_000,
                    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=290_000, text_tokens=5_000),
                ),
            ),
            **request_prices,
        )
        return response._hidden_params["response_cost"]

    try:
        assert billed(output_cost_per_token=2e-5) == pytest.approx(billed())
    finally:
        _restore_model_cost_entries(original_entries)


def test_router_request_rates_matching_a_tiered_deployment_bill_its_tiers_over_provider_cost() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "tiered-request-prices",
                "litellm_params": {
                    "model": "openrouter/openai/gpt-4o-mini",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    "tiered_pricing": [
                        {"range": [0, 1000000], "input_cost_per_token": 0.003, "output_cost_per_token": 0.004}
                    ],
                },
            }
        ]
    )
    response: Final = router.completion(
        model="tiered-request-prices",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="openrouter/openai/gpt-4o-mini",
            usage=Usage(prompt_tokens=14, completion_tokens=1, total_tokens=15, cost=0.0000027),
        ),
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
    )
    assert response._hidden_params["response_cost"] == pytest.approx(14 * 0.003 + 1 * 0.004)


def test_router_request_rates_matching_the_deployment_keep_its_flat_price_on_long_prompts() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "long-prompt-request-prices",
                "litellm_params": {
                    "model": "gemini/gemini-2.5-pro",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
            }
        ]
    )
    response: Final = router.completion(
        model="long-prompt-request-prices",
        messages=[{"role": "user", "content": "hello"}],
        mock_response=ModelResponse(
            model="gemini/gemini-2.5-pro",
            usage=Usage(prompt_tokens=250000, completion_tokens=10, total_tokens=250010),
        ),
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
    )
    assert response._hidden_params["response_cost"] == pytest.approx(250000 * 0.001 + 10 * 0.002)


def test_direct_call_flat_rates_override_the_catalogs_tiers_per_direction():
    model_key: Final = "openai/lit-tiered-catalog-model"
    litellm.register_model(
        {
            model_key: {
                "litellm_provider": "openai",
                "mode": "chat",
                "tiered_pricing": [
                    {"range": [0, 128000], "input_cost_per_token": 3e-07, "output_cost_per_token": 6e-07},
                    {"range": [128000, 1000000], "input_cost_per_token": 6e-07, "output_cost_per_token": 1.2e-06},
                ],
            }
        },
        persist_across_reloads=False,
    )
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response="ok",
            input_cost_per_token=1e-05,
            output_cost_per_token=2e-05,
        )
        assert response._hidden_params["response_cost"] == pytest.approx(
            response.usage.prompt_tokens * 1e-05 + response.usage.completion_tokens * 2e-05
        )
        input_only: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response="ok",
            input_cost_per_token=1e-05,
        )
        assert input_only._hidden_params["response_cost"] == pytest.approx(
            input_only.usage.prompt_tokens * 1e-05 + input_only.usage.completion_tokens * 6e-07
        )
        assert "input_cost_per_token" not in litellm.model_cost[model_key]
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_direct_call_with_only_a_per_second_rate_on_a_mapped_model_is_billed_per_second():
    model_key: Final = "openai/lit-mapped-token-rates-model"
    litellm.register_model(
        {
            model_key: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response="ok",
            cost_per_second=0.02,
        )
        token_rate_cost: Final = response.usage.prompt_tokens * 1e-06 + response.usage.completion_tokens * 2e-06
        assert response._hidden_params["response_cost"] != pytest.approx(token_rate_cost)
        assert response._hidden_params["response_cost"] == pytest.approx(0.02 * response._response_ms / 1000, rel=0.25)
        assert litellm.model_cost[model_key]["input_cost_per_token"] == 1e-06
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


def test_direct_call_flat_rate_applies_to_the_callers_own_tiers_not_the_catalogs():
    model_key: Final = "openai/lit-caller-tiers-model"
    litellm.register_model(
        {
            model_key: {
                "litellm_provider": "openai",
                "mode": "chat",
                "tiered_pricing": [
                    {"range": [0, 1000000], "input_cost_per_token": 3e-07, "output_cost_per_token": 6e-07}
                ],
            }
        },
        persist_across_reloads=False,
    )
    try:
        response: Final = litellm.completion(
            model=model_key,
            messages=[{"role": "user", "content": "hello"}],
            api_key="fake-key",
            mock_response="ok",
            input_cost_per_token=1e-05,
            tiered_pricing=[{"range": [0, 1000000], "input_cost_per_token": 5e-06, "output_cost_per_token": 9e-06}],
        )
        assert response._hidden_params["response_cost"] == pytest.approx(
            response.usage.prompt_tokens * 1e-05 + response.usage.completion_tokens * 9e-06
        )
        assert litellm.model_cost[model_key]["tiered_pricing"][0]["output_cost_per_token"] == 6e-07
    finally:
        litellm.model_cost.pop(model_key, None)
        publish(litellm.model_cost)


_RELOAD_BASE_KEY: Final = "lit-reload-base-model"
_RELOAD_NESTED_KEY: Final = "lit-reload-nested-model"
_RELOAD_DOCUMENT: Final = {
    **GetModelCostMap.load_local_model_cost_map(),
    _RELOAD_BASE_KEY: {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 2e-06,
        "cache_read_input_token_cost": 1e-07,
        "cache_creation_input_token_cost": 3e-06,
    },
    _RELOAD_NESTED_KEY: {
        "litellm_provider": "openai",
        "mode": "chat",
        "search_context_cost_per_query": {
            "search_context_size_low": 0.01,
            "search_context_size_medium": 0.02,
            "search_context_size_high": 0.03,
        },
    },
}


def _reload_cost_map() -> None:
    assert isinstance(install_model_cost_map(json.dumps(_RELOAD_DOCUMENT).encode()), ModelCostMapReloaded)


def test_a_reload_keeps_what_a_registration_inherited_for_a_key_the_document_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    _reload_cost_map()
    registered_key: Final = f"bedrock/bedrock/bedrock/{_RELOAD_BASE_KEY}"
    litellm.register_model(
        {registered_key: {"input_cost_per_token": 5e-06, "output_cost_per_token": 6e-06, "litellm_provider": "bedrock"}}
    )
    registered: Final = dict(litellm.model_cost[registered_key])
    assert (
        registered["cache_read_input_token_cost"] == _RELOAD_DOCUMENT[_RELOAD_BASE_KEY]["cache_read_input_token_cost"]
    )

    _reload_cost_map()

    assert dict(litellm.model_cost[registered_key]) == registered


def test_a_persisted_registration_keeps_values_json_cannot_hold_across_a_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    registered_key: Final = "lit-registered-with-python-values"
    created_at: Final = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)
    litellm.register_model(
        {
            registered_key: {
                "litellm_provider": "openai",
                "input_cost_per_token": Decimal("0.000001"),
                "created_at": created_at,
            }
        }
    )

    _reload_cost_map()

    assert litellm.model_cost[registered_key]["created_at"] is created_at
    assert litellm.model_cost[registered_key]["input_cost_per_token"] == Decimal("0.000001")


def test_a_reload_keeps_the_document_sub_keys_beside_a_registered_nested_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    _reload_cost_map()
    litellm.register_model({_RELOAD_NESTED_KEY: {"search_context_cost_per_query": {"search_context_size_low": 0.5}}})
    expected: Final = {
        **_RELOAD_DOCUMENT[_RELOAD_NESTED_KEY]["search_context_cost_per_query"],
        "search_context_size_low": 0.5,
    }
    assert litellm.model_cost[_RELOAD_NESTED_KEY]["search_context_cost_per_query"] == expected

    _reload_cost_map()

    assert litellm.model_cost[_RELOAD_NESTED_KEY]["search_context_cost_per_query"] == expected


def test_a_lookup_that_raises_reaches_the_caller_and_keeps_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    error: Final = LookupError("lit-lookup-failed")

    def failing_lookup(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(litellm.utils, "registration_base", failing_lookup)
    registered_before: Final = model_cost_inputs.registered_keys()

    with pytest.raises(LookupError) as raised:
        litellm.register_model({"lit-raise-model": {"input_cost_per_token": 1e-06, "litellm_provider": "openai"}})

    assert raised.value is error
    assert model_cost_inputs.registered_keys() == registered_before
    assert "lit-raise-model" not in litellm.model_cost


def test_registering_into_a_table_that_is_not_published_reports_it_and_writes_nothing() -> None:
    other: Final = {"lit-other-model": {"litellm_provider": "openai"}}

    result: Final = model_cost_inputs.register(other, {"lit-swap-model": {"input_cost_per_token": 1e-06}}, False)

    assert isinstance(result, RustTableSwapped)
    assert other == {"lit-other-model": {"litellm_provider": "openai"}}


def test_an_entry_landing_on_an_earlier_entry_of_the_same_call_merges_onto_that_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    key: Final = "lit-chained-model"
    litellm.register_model(
        {
            key: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        },
        persist_across_reloads=False,
    )
    assert litellm.get_model_info(f"openai/{key}")["max_input_tokens"] is None

    litellm.register_model(
        {key: {"max_input_tokens": 4096}, f"openai/{key}": {"input_cost_per_token": 5e-06}},
        persist_across_reloads=False,
    )

    assert litellm.model_cost[key]["max_input_tokens"] == 4096
    assert litellm.model_cost[key]["input_cost_per_token"] == 5e-06


def test_a_router_deployment_registers_a_datetime_in_its_model_info(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import Router

    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    created_at: Final = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    router: Final = Router(
        model_list=[
            {
                "model_name": "lit-datetime-model",
                "litellm_params": {
                    "model": "openai/lit-datetime-model",
                    "api_key": "fake-key-for-registration",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                },
                "model_info": {"id": "lit-datetime-deployment", "created_at": created_at},
            }
        ]
    )

    assert litellm.model_cost["lit-datetime-deployment"]["created_at"] == created_at
    assert litellm.model_cost["lit-datetime-deployment"]["input_cost_per_token"] == 1e-06
    del router
