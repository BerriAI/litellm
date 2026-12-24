import json
import logging
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
from litellm.proxy.management_helpers.copied_cache_read_prices import (
    CLEAR_COPIED_CACHE_READ_PRICE_BODY,
    CatalogRow,
    CopiedCacheReadPrice,
    copied_cache_read_prices,
    loaded_catalog_row,
    warn_on_copied_cache_read_prices,
)
from litellm.proxy.management_helpers.model_runtime_pricing import runtime_pricing
from litellm.types.proxy.management_endpoints.model_management_endpoints import PatchModelRequest
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

SHORT_PROMPT_RATE: Final = 1e-06
LONG_PROMPT_RATE: Final = 2e-06
TIER_RATE: Final = 4e-06
TYPED_RATE: Final = 5e-07
OWN_LONG_PROMPT_RATE: Final = 5e-06

FIXTURE_CATALOG: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "acme-long-context": MappingProxyType(
            {
                "input_cost_per_token": 3e-06,
                "cache_read_input_token_cost": SHORT_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens": LONG_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_priority": TIER_RATE,
                "cache_read_input_token_cost_above_272k_tokens_batches": TIER_RATE,
                "cache_creation_input_token_cost_above_200k_tokens": TIER_RATE,
            }
        ),
        "acme-short-context": MappingProxyType({"cache_read_input_token_cost": SHORT_PROMPT_RATE}),
        "acme-flat-long-context": MappingProxyType(
            {
                "cache_read_input_token_cost": SHORT_PROMPT_RATE,
                "cache_read_input_token_cost_above_200k_tokens": SHORT_PROMPT_RATE,
            }
        ),
        "acme-tier-only": MappingProxyType(
            {
                "cache_read_input_token_cost": SHORT_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_priority": LONG_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_batches": LONG_PROMPT_RATE,
            }
        ),
    }
)

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")


def _fixture_row(deployment: Deployment) -> CatalogRow | None:
    key: Final = deployment.litellm_params.model.removeprefix("openai/")
    entry: Final = FIXTURE_CATALOG.get(key)
    return None if entry is None else CatalogRow(key=key, entry=entry)


def _billed_without_long_context_rates(deployment: Deployment) -> Mapping[str, object]:
    return {"cache_read_input_token_cost": deployment.litellm_params.cache_read_input_token_cost}


def _billed_with_catalog_long_context_rates(deployment: Deployment) -> Mapping[str, object]:
    row: Final = _fixture_row(deployment)
    return {**(row.entry if row is not None else {}), **_billed_without_long_context_rates(deployment)}


def _billed_with(field: str, value: object) -> Callable[[Deployment], Mapping[str, object]]:
    return lambda deployment: {**_billed_without_long_context_rates(deployment), field: value}


def _deployment(
    model: str,
    cache_read_input_token_cost: float | None,
    *,
    db_model: bool = True,
    model_info: Mapping[str, object] = MappingProxyType({}),
) -> Deployment:
    return Deployment(
        model_name="acme-edited",
        litellm_params=LiteLLM_Params.model_validate(
            {
                "model": model,
                "input_cost_per_token": TYPED_RATE * 3,
                "cache_read_input_token_cost": cache_read_input_token_cost,
            }
        ),
        model_info=ModelInfo.model_validate({"id": "dep-copied", "db_model": db_model, **model_info}),
    )


def test_a_db_model_whose_billing_lost_the_long_context_rate_is_flagged_with_only_that_rate() -> None:
    flagged: Final = copied_cache_read_prices(
        (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),),
        _fixture_row,
        _billed_without_long_context_rates,
    )

    assert flagged == (
        CopiedCacheReadPrice(
            model_id="dep-copied",
            model_name="acme-edited",
            cost_map_key="acme-long-context",
            cache_read_input_token_cost=SHORT_PROMPT_RATE,
            long_context_cache_read_rates={"cache_read_input_token_cost_above_272k_tokens": LONG_PROMPT_RATE},
        ),
    )


@pytest.mark.parametrize(
    "billed_value", (pytest.param(None, id="billed-as-none"), pytest.param(SHORT_PROMPT_RATE, id="billed-at-stored"))
)
def test_a_long_context_rate_billed_as_none_or_at_the_stored_price_counts_as_replaced(billed_value: object) -> None:
    flagged: Final = copied_cache_read_prices(
        (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),),
        _fixture_row,
        _billed_with("cache_read_input_token_cost_above_272k_tokens", billed_value),
    )

    assert tuple(copied.long_context_cache_read_rates for copied in flagged) == (
        {"cache_read_input_token_cost_above_272k_tokens": LONG_PROMPT_RATE},
    )


def test_a_team_model_is_reported_by_its_public_name() -> None:
    flagged: Final = copied_cache_read_prices(
        (
            _deployment(
                "openai/acme-long-context",
                SHORT_PROMPT_RATE,
                model_info={"team_id": "team-1", "team_public_model_name": "acme-public"},
            ),
        ),
        _fixture_row,
        _billed_without_long_context_rates,
    )

    assert tuple(copied.model_name for copied in flagged) == ("acme-public",)


def test_only_the_copied_deployments_are_flagged_in_order() -> None:
    deployments: Final = (
        _deployment("openai/acme-long-context", TYPED_RATE),
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-first"}),
        _deployment("openai/acme-short-context", SHORT_PROMPT_RATE),
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-second"}),
    )

    flagged: Final = copied_cache_read_prices(deployments, _fixture_row, _billed_without_long_context_rates)

    assert tuple(copied.model_id for copied in flagged) == ("dep-first", "dep-second")


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param(_deployment("openai/acme-long-context", TYPED_RATE), id="typed-price-differs-from-cost-map"),
        pytest.param(_deployment("openai/acme-long-context", None), id="no-cache-read-price"),
        pytest.param(
            _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, db_model=False), id="config-deployment"
        ),
        pytest.param(_deployment("openai/acme-short-context", SHORT_PROMPT_RATE), id="no-long-context-rate"),
        pytest.param(
            _deployment("openai/acme-flat-long-context", SHORT_PROMPT_RATE), id="long-context-rate-equals-price"
        ),
        pytest.param(_deployment("openai/acme-tier-only", SHORT_PROMPT_RATE), id="only-tier-suffixed-rates"),
        pytest.param(_deployment("openai/acme-unmapped", SHORT_PROMPT_RATE), id="unmapped-model"),
    ),
)
def test_a_deployment_that_does_not_store_a_copied_rate_is_not_flagged(deployment: Deployment) -> None:
    assert copied_cache_read_prices((deployment,), _fixture_row, _billed_without_long_context_rates) == ()


@pytest.mark.parametrize(
    "billed_prices",
    (
        pytest.param(_billed_with_catalog_long_context_rates, id="billing-keeps-the-catalog-rate"),
        pytest.param(
            _billed_with("cache_read_input_token_cost_above_272k_tokens", OWN_LONG_PROMPT_RATE),
            id="billing-uses-the-deployment-own-rate",
        ),
    ),
)
def test_a_copy_whose_billing_still_charges_a_long_context_rate_is_not_flagged(
    billed_prices: Callable[[Deployment], Mapping[str, object]],
) -> None:
    deployments: Final = (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),)

    assert copied_cache_read_prices(deployments, _fixture_row, billed_prices) == ()


def _openai_catalog_models_with_a_long_context_cache_read_rate() -> tuple[tuple[str, float], ...]:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    candidates: Final = (
        (key, entry, entry.get("cache_read_input_token_cost"))
        for key, entry in sorted(catalog.items())
        if entry.get("litellm_provider") == "openai" and "/" not in key
    )
    return tuple(
        (key, rate)
        for key, entry, rate in candidates
        if isinstance(rate, float)
        and any(_LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field) and value != rate for field, value in entry.items())
    )


def _billed_by_the_cost_calculation(deployment: Deployment) -> Mapping[str, object]:
    pricing: Final = runtime_pricing(
        model_id=deployment.model_info.id,
        litellm_params=deployment.litellm_params.model_dump(exclude_none=True),
        model_info=deployment.model_info.model_dump(exclude_none=True),
        find_deployment=None,
    )
    return {price.field: price.value for price in pricing.prices}


def _catalog_rates_billing_dropped(deployment: Deployment, key: str, stored: float) -> Mapping[str, object]:
    billed: Final = _billed_by_the_cost_calculation(deployment)
    return {
        field: value
        for field, value in GetModelCostMap.loaded_model_cost_map()[key].items()
        if _LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field) and value != stored and billed.get(field) in (None, stored)
    }


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    (
        pytest.param({"model": "openai/{key}"}, {}, id="openai-model"),
        pytest.param({"model": "openai/acme-alias-{key}"}, {"base_model": "{key}"}, id="priced-through-base-model"),
    ),
)
def test_the_production_lookups_flag_exactly_the_copies_whose_billing_lost_a_long_context_rate(
    litellm_params: Mapping[str, str], model_info: Mapping[str, str]
) -> None:
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()

    def entry(key: str, stored: float, kind: str) -> dict[str, object]:
        return {
            "model_name": f"catalog-copy-{key}",
            "litellm_params": {
                **{name: value.format(key=key) for name, value in litellm_params.items()},
                "cache_read_input_token_cost": stored,
            },
            "model_info": {
                "id": f"dep-{kind}-{key}",
                "db_model": True,
                **{name: value.format(key=key) for name, value in model_info.items()},
            },
        }

    router: Final = litellm.Router(
        model_list=[
            *(entry(key, rate, "copied") for key, rate in candidates),
            *(entry(key, rate * 2, "typed") for key, rate in candidates),
        ]
    )
    deployments: Final = tuple(Deployment.model_validate(listed) for listed in router.registry().deployments() or ())
    copied_keys: Final = {f"dep-copied-{key}": (key, rate) for key, rate in candidates}
    dropped: Final = {
        deployment.model_info.id: _catalog_rates_billing_dropped(deployment, *copied_keys[deployment.model_info.id])
        for deployment in deployments
        if deployment.model_info.id in copied_keys
    }
    if not any(dropped.values()):
        pytest.skip("no openai catalog model loses a long-context cache read rate when a cache read price is set")

    flagged: Final = warn_on_copied_cache_read_prices(deployments)

    assert {copied.model_id: copied.long_context_cache_read_rates for copied in flagged} == {
        model_id: rates for model_id, rates in dropped.items() if rates
    }
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    assert all(
        catalog[copied.cost_map_key]["cache_read_input_token_cost"] == copied.cache_read_input_token_cost
        for copied in flagged
    )


def test_the_production_lookup_finds_no_row_for_an_unmapped_model() -> None:
    unmapped: Final = Deployment(
        model_name="unmapped",
        litellm_params=LiteLLM_Params(model="openai/acme-model-the-cost-map-does-not-list"),
        model_info=ModelInfo(id="dep-unmapped", db_model=True),
    )

    assert loaded_catalog_row(unmapped) is None


def _copied_price_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM Proxy" and record.levelno == logging.WARNING
    )


def test_the_warning_names_each_copied_deployment_and_how_to_clear_it(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        flagged: Final = warn_on_copied_cache_read_prices(
            (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),),
            _fixture_row,
            _billed_without_long_context_rates,
        )

    warnings: Final = _copied_price_warnings(caplog)
    assert len(flagged) == 1
    assert len(warnings) == 1
    assert "'acme-edited' (id dep-copied)" in warnings[0]
    assert f"cache_read_input_token_cost={SHORT_PROMPT_RATE}" in warnings[0]
    assert f"cache_read_input_token_cost_above_272k_tokens={LONG_PROMPT_RATE}" in warnings[0]
    assert f"PATCH /model/<id>/update and the body {CLEAR_COPIED_CACHE_READ_PRICE_BODY}" in warnings[0]


def test_nothing_is_logged_when_no_deployment_stores_a_copy(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        flagged: Final = warn_on_copied_cache_read_prices(
            (_deployment("openai/acme-long-context", TYPED_RATE),), _fixture_row, _billed_without_long_context_rates
        )

    assert flagged == ()
    assert _copied_price_warnings(caplog) == ()


def test_the_suggested_body_removes_the_copied_price_from_both_stored_blobs() -> None:
    written: Final = update_db_model(
        db_model=_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),
        updated_patch=PatchModelRequest.model_validate(json.loads(CLEAR_COPIED_CACHE_READ_PRICE_BODY)),
    )

    litellm_params: Final = json.loads(written["litellm_params"])
    model_info: Final = json.loads(written["model_info"])
    assert "cache_read_input_token_cost" not in litellm_params
    assert "cache_read_input_token_cost" not in model_info
    assert litellm_params["input_cost_per_token"] == TYPED_RATE * 3
