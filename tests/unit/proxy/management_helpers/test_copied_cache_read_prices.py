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
from litellm.proxy.management_helpers.copied_cache_read_price_history import EARLIER_SHORT_PROMPT_CACHE_READ_PRICES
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
EARLIER_SHORT_PROMPT_RATE: Final = 8e-07
LONG_PROMPT_RATE: Final = 2e-06
TIER_RATE: Final = 4e-06
TYPED_RATE: Final = 5e-07
OWN_LONG_PROMPT_RATE: Final = 5e-06
LONG_CONTEXT_FIELD: Final = "cache_read_input_token_cost_above_272k_tokens"

FIXTURE_CATALOG: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "acme-long-context": MappingProxyType(
            {
                "input_cost_per_token": 3e-06,
                "cache_read_input_token_cost": SHORT_PROMPT_RATE,
                LONG_CONTEXT_FIELD: LONG_PROMPT_RATE,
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
FIXTURE_HISTORY: Final = MappingProxyType({"acme-long-context": frozenset((EARLIER_SHORT_PROMPT_RATE,))})

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")


def _fixture_row(deployment: Deployment) -> CatalogRow | None:
    key: Final = deployment.litellm_params.model.removeprefix("openai/")
    entry: Final = FIXTURE_CATALOG.get(key)
    if entry is None:
        return None
    return CatalogRow(key=key, entry=entry, earlier_short_prompt_prices=FIXTURE_HISTORY.get(key, frozenset()))


def _billed_without_long_context_rates(deployment: Deployment) -> Mapping[str, object]:
    return {"cache_read_input_token_cost": deployment.litellm_params.cache_read_input_token_cost}


def _billed_with_catalog_long_context_rates(deployment: Deployment) -> Mapping[str, object]:
    row: Final = _fixture_row(deployment)
    return {**(row.entry if row is not None else {}), **_billed_without_long_context_rates(deployment)}


def _billed_with(value: object) -> Callable[[Deployment], Mapping[str, object]]:
    return lambda deployment: {**_billed_without_long_context_rates(deployment), LONG_CONTEXT_FIELD: value}


def _deployment(
    model: str,
    cache_read_input_token_cost: float | None,
    *,
    db_model: bool = True,
    model_name: str = "acme-edited",
    model_info: Mapping[str, object] = MappingProxyType({}),
) -> Deployment:
    return Deployment(
        model_name=model_name,
        litellm_params=LiteLLM_Params.model_validate(
            {
                "model": model,
                "input_cost_per_token": TYPED_RATE * 3,
                "cache_read_input_token_cost": cache_read_input_token_cost,
            }
        ),
        model_info=ModelInfo.model_validate({"id": "dep-copied", "db_model": db_model, **model_info}),
    )


def test_a_copy_whose_billing_lost_the_long_context_rate_is_named_with_only_that_rate() -> None:
    flagged: Final = copied_cache_read_prices(
        (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),), _fixture_row, _billed_without_long_context_rates
    )

    assert flagged == (
        CopiedCacheReadPrice(
            model_id="dep-copied",
            model_name="acme-edited",
            cost_map_key="acme-long-context",
            cache_read_input_token_cost=SHORT_PROMPT_RATE,
            matches_current_price=True,
            long_context_cache_read_rates={LONG_CONTEXT_FIELD: LONG_PROMPT_RATE},
            still_billed_long_context_rates={},
        ),
    )


@pytest.mark.parametrize(
    ("billed_prices", "still_billed"),
    (
        pytest.param(_billed_with(None), {}, id="billed-as-none"),
        pytest.param(_billed_with(SHORT_PROMPT_RATE), {}, id="billed-at-stored"),
        pytest.param(_billed_with_catalog_long_context_rates, {LONG_CONTEXT_FIELD: LONG_PROMPT_RATE}, id="catalog"),
        pytest.param(_billed_with(OWN_LONG_PROMPT_RATE), {LONG_CONTEXT_FIELD: OWN_LONG_PROMPT_RATE}, id="own-rate"),
    ),
)
def test_a_copy_is_named_with_the_long_context_rate_its_billing_still_charges(
    billed_prices: Callable[[Deployment], Mapping[str, object]], still_billed: Mapping[str, float]
) -> None:
    flagged: Final = copied_cache_read_prices(
        (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),), _fixture_row, billed_prices
    )

    assert tuple(copied.still_billed_long_context_rates for copied in flagged) == (still_billed,)


def test_a_price_the_cost_map_listed_in_an_earlier_release_is_named_as_a_copy() -> None:
    flagged: Final = copied_cache_read_prices(
        (_deployment("openai/acme-long-context", EARLIER_SHORT_PROMPT_RATE),),
        _fixture_row,
        _billed_without_long_context_rates,
    )

    assert tuple((copied.matches_current_price, copied.long_context_cache_read_rates) for copied in flagged) == (
        (False, {LONG_CONTEXT_FIELD: LONG_PROMPT_RATE}),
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


def test_only_the_copied_deployments_are_named_in_order_and_once_per_model_id() -> None:
    deployments: Final = (
        _deployment("openai/acme-long-context", TYPED_RATE),
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-first"}),
        _deployment("openai/acme-short-context", SHORT_PROMPT_RATE),
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-second"}),
        _deployment(
            "openai/acme-long-context", SHORT_PROMPT_RATE, model_name="acme-alias", model_info={"id": "dep-first"}
        ),
    )

    flagged: Final = copied_cache_read_prices(deployments, _fixture_row, _billed_without_long_context_rates)

    assert tuple((copied.model_id, copied.model_name) for copied in flagged) == (
        ("dep-first", "acme-edited"),
        ("dep-second", "acme-edited"),
    )


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param(_deployment("openai/acme-long-context", TYPED_RATE), id="price-the-cost-map-never-listed"),
        pytest.param(_deployment("openai/acme-long-context", None), id="no-cache-read-price"),
        pytest.param(
            _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, db_model=False), id="config-deployment"
        ),
        pytest.param(_deployment("openai/acme-short-context", SHORT_PROMPT_RATE), id="no-long-context-rate"),
        pytest.param(
            _deployment("openai/acme-short-context", EARLIER_SHORT_PROMPT_RATE), id="earlier-price-of-another-row"
        ),
        pytest.param(
            _deployment("openai/acme-flat-long-context", SHORT_PROMPT_RATE), id="long-context-rate-equals-price"
        ),
        pytest.param(_deployment("openai/acme-tier-only", SHORT_PROMPT_RATE), id="only-tier-suffixed-rates"),
        pytest.param(_deployment("openai/acme-unmapped", SHORT_PROMPT_RATE), id="unmapped-model"),
    ),
)
def test_a_deployment_that_does_not_store_a_copied_rate_is_not_named(deployment: Deployment) -> None:
    assert copied_cache_read_prices((deployment,), _fixture_row, _billed_with_catalog_long_context_rates) == ()


def _billed_by_model_id(deployment: Deployment) -> Mapping[str, object]:
    if deployment.model_info.id == "dep-still-long":
        return _billed_with_catalog_long_context_rates(deployment)
    return _billed_without_long_context_rates(deployment)


def _copied_price_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM Proxy" and record.levelno == logging.WARNING
    )


def test_the_warning_puts_each_copy_on_its_own_line_with_its_billing_and_ends_with_how_to_clear_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    deployments: Final = (
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-already-short"}),
        _deployment("openai/acme-long-context", EARLIER_SHORT_PROMPT_RATE, model_info={"id": "dep-still-long"}),
    )
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        flagged: Final = warn_on_copied_cache_read_prices(deployments, _fixture_row, _billed_by_model_id)

    warnings: Final = _copied_price_warnings(caplog)
    assert len(flagged) == 2
    assert len(warnings) == 1
    header, already_short, still_long, closing = warnings[0].split("\n")
    assert header.startswith("Found 2 DB model(s)")
    assert already_short.startswith("'acme-edited' (id dep-already-short)")
    assert f"cache_read_input_token_cost={SHORT_PROMPT_RATE}, which is the short-prompt rate" in already_short
    assert (
        f"already bill at this stored price instead of the cost map's {LONG_CONTEXT_FIELD}={LONG_PROMPT_RATE}"
        in already_short
    )
    assert "still bill" not in already_short
    assert still_long.startswith("'acme-edited' (id dep-still-long)")
    assert "listed as its short-prompt rate in an earlier release" in still_long
    assert f"still bill the long-context rate {LONG_CONTEXT_FIELD}={LONG_PROMPT_RATE}" in still_long
    assert "already bill" not in still_long
    assert f"PATCH /model/<id>/update and the body {CLEAR_COPIED_CACHE_READ_PRICE_BODY}" in closing


def test_nothing_is_logged_when_no_deployment_stores_a_copy(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        flagged: Final = warn_on_copied_cache_read_prices(
            (_deployment("openai/acme-long-context", TYPED_RATE),), _fixture_row, _billed_without_long_context_rates
        )

    assert flagged == ()
    assert _copied_price_warnings(caplog) == ()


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


def _expected_rates(
    deployment: Deployment, key: str, stored: float
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    billed: Final = _billed_by_the_cost_calculation(deployment)
    listed: Final = {
        field: value
        for field, value in GetModelCostMap.loaded_model_cost_map()[key].items()
        if _LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field) and value != stored
    }
    return listed, {field: billed[field] for field in listed if billed.get(field) not in (None, stored)}


def _router_deployments(entries: tuple[Mapping[str, object], ...]) -> tuple[Deployment, ...]:
    router: Final = litellm.Router(model_list=[dict(entry) for entry in entries])
    return tuple(Deployment.model_validate(listed) for listed in router.registry().all())


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    (
        pytest.param({"model": "openai/{key}"}, {}, id="openai-model"),
        pytest.param({"model": "openai/acme-alias-{key}"}, {"base_model": "{key}"}, id="priced-through-base-model"),
    ),
)
def test_the_production_lookups_name_every_copy_with_the_billing_the_cost_calculation_reports(
    litellm_params: Mapping[str, str], model_info: Mapping[str, str]
) -> None:
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()

    def entry(key: str, stored: float, kind: str) -> Mapping[str, object]:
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

    never_listed: Final = tuple(
        (key, rate * 1.37)
        for key, rate in candidates
        if rate * 1.37 not in EARLIER_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset())
    )
    deployments: Final = _router_deployments(
        tuple(entry(key, rate, "copied") for key, rate in candidates)
        + tuple(entry(key, rate, "typed") for key, rate in never_listed)
    )
    copied_keys: Final = {f"dep-copied-{key}": (key, rate) for key, rate in candidates}
    expected: Final = {
        deployment.model_info.id: _expected_rates(deployment, *copied_keys[deployment.model_info.id])
        for deployment in deployments
        if deployment.model_info.id in copied_keys
    }

    flagged: Final = warn_on_copied_cache_read_prices(deployments)

    assert {
        copied.model_id: (copied.long_context_cache_read_rates, copied.still_billed_long_context_rates)
        for copied in flagged
    } == expected
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    assert all(
        catalog[copied.cost_map_key]["cache_read_input_token_cost"] == copied.cache_read_input_token_cost
        for copied in flagged
    )


def test_the_production_lookup_names_a_price_an_earlier_cost_map_listed() -> None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()
    histories: Final = ((key, EARLIER_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset())) for key, _ in candidates)
    earlier: Final = next(((key, min(prices)) for key, prices in histories if prices), None)
    if earlier is None:
        pytest.skip("no openai model with a long-context cache read rate has an earlier short-prompt price")
    key, price = earlier
    deployment: Final = Deployment(
        model_name="earlier-copy",
        litellm_params=LiteLLM_Params(model=f"openai/{key}", cache_read_input_token_cost=price),
        model_info=ModelInfo(id="dep-earlier", db_model=True),
    )

    flagged: Final = warn_on_copied_cache_read_prices((deployment,))

    assert price != catalog[key]["cache_read_input_token_cost"]
    assert tuple((copied.cost_map_key, copied.matches_current_price) for copied in flagged) == ((key, False),)


def test_the_production_lookup_prices_through_model_info_pricing_provider() -> None:
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()
    if not candidates:
        pytest.skip("the loaded cost map has no openai model with a long-context cache read rate")
    key: Final = candidates[0][0]

    def resolved_key(litellm_params: LiteLLM_Params, model_info: ModelInfo) -> str | None:
        row: Final = loaded_catalog_row(
            Deployment(model_name="priced-elsewhere", litellm_params=litellm_params, model_info=model_info)
        )
        return None if row is None else row.key

    openai_key: Final = resolved_key(LiteLLM_Params(model=f"openai/{key}"), ModelInfo(id="dep-openai"))
    self_hosted: Final = LiteLLM_Params(model=key, custom_llm_provider="hosted_vllm")

    assert openai_key is not None
    assert resolved_key(self_hosted, ModelInfo(id="dep-hosted")) != openai_key
    assert resolved_key(self_hosted, ModelInfo(id="dep-hosted", pricing_provider="openai")) == openai_key


def test_the_production_lookup_finds_no_row_for_an_unmapped_model() -> None:
    unmapped: Final = Deployment(
        model_name="unmapped",
        litellm_params=LiteLLM_Params(model="openai/acme-model-the-cost-map-does-not-list"),
        model_info=ModelInfo(id="dep-unmapped", db_model=True),
    )

    assert loaded_catalog_row(unmapped) is None


def test_the_production_lookup_finds_no_row_for_a_model_only_a_router_registration_lists() -> None:
    registered: Final = _router_deployments(
        (
            {
                "model_name": "runtime-only",
                "litellm_params": {
                    "model": "openai/acme-runtime-only-model",
                    "cache_read_input_token_cost": SHORT_PROMPT_RATE,
                    "input_cost_per_token": TYPED_RATE,
                },
                "model_info": {"id": "dep-runtime-only", "db_model": True},
            },
        )
    )

    assert tuple(loaded_catalog_row(deployment) for deployment in registered) == (None,)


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
