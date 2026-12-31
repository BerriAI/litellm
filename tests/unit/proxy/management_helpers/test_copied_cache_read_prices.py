import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final

import pytest
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import MAX_STRING_LENGTH_STDOUT_LOG
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
from litellm.proxy.management_helpers.copied_cache_read_price_history import LISTED_SHORT_PROMPT_CACHE_READ_PRICES
from litellm.proxy.management_helpers.copied_cache_read_prices import (
    CLEAR_COPIED_CACHE_READ_PRICE_BODY,
    COPIED_CACHE_READ_PRICE_LOG_PREFIX,
    CacheReadRate,
    CatalogRow,
    CopiedCacheReadPrice,
    catalog_row_as_of,
    copied_cache_read_prices,
    loaded_catalog_row,
    registered_deployments,
    runtime_billed_prices,
    warn_on_copied_cache_read_prices,
)
from litellm.proxy.management_helpers.model_runtime_pricing import runtime_pricing
from litellm.types.proxy.management_endpoints.model_management_endpoints import PatchModelRequest
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo
from litellm.utils import potential_model_names_in_lookup_order

SHORT_PROMPT_RATE: Final = 1e-06
EARLIER_SHORT_PROMPT_RATE: Final = 8e-07
ALIAS_SHORT_PROMPT_RATE: Final = 9e-07
LONG_PROMPT_RATE: Final = 2e-06
TIER_RATE: Final = 4e-06
TYPED_RATE: Final = 5e-07
INPUT_RATE: Final = 1.5e-06
SHORT_TIER_CACHE_RATE: Final = 1e-07
LONG_TIER_CACHE_RATE: Final = 3e-07
OWN_LONG_PROMPT_RATE: Final = 5e-06
LOWER_LONG_PROMPT_RATE: Final = 1.8e-06
EARLIER_FLAT_ONLY_RATE: Final = 4e-06
ROUND_TRIP_LISTED_RATE: Final = 6.2503e-07
ROUND_TRIP_SAVED_RATE: Final = 6.250300000000001e-07
LOWER_LONG_CONTEXT_FIELD: Final = "cache_read_input_token_cost_above_200k_tokens"
FLAT_FIELD: Final = "cache_read_input_token_cost"
LONG_CONTEXT_FIELD: Final = "cache_read_input_token_cost_above_272k_tokens"
SHORT_TIER_LABEL: Final = "tiered_pricing 0-200000 token tier cache_read_input_token_cost"
LONG_TIER_LABEL: Final = "tiered_pricing 200000-1000000 token tier cache_read_input_token_cost"

FIXTURE_CATALOG: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "acme-long-context": MappingProxyType(
            {
                "input_cost_per_token": 3e-06,
                FLAT_FIELD: SHORT_PROMPT_RATE,
                LONG_CONTEXT_FIELD: LONG_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_priority": TIER_RATE,
                "cache_read_input_token_cost_above_272k_tokens_batches": TIER_RATE,
                "cache_creation_input_token_cost_above_200k_tokens": TIER_RATE,
            }
        ),
        "acme-short-context": MappingProxyType({FLAT_FIELD: SHORT_PROMPT_RATE}),
        "acme-flat-long-context": MappingProxyType(
            {FLAT_FIELD: SHORT_PROMPT_RATE, "cache_read_input_token_cost_above_200k_tokens": SHORT_PROMPT_RATE}
        ),
        "acme-tier-only": MappingProxyType(
            {
                FLAT_FIELD: SHORT_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_priority": LONG_PROMPT_RATE,
                "cache_read_input_token_cost_above_272k_tokens_batches": LONG_PROMPT_RATE,
            }
        ),
        "acme-two-thresholds": MappingProxyType(
            {
                FLAT_FIELD: SHORT_PROMPT_RATE,
                LOWER_LONG_CONTEXT_FIELD: LOWER_LONG_PROMPT_RATE,
                LONG_CONTEXT_FIELD: LONG_PROMPT_RATE,
            }
        ),
        "acme-round-trip": MappingProxyType({FLAT_FIELD: ROUND_TRIP_LISTED_RATE, LONG_CONTEXT_FIELD: LONG_PROMPT_RATE}),
        "acme-flat-and-tiered": MappingProxyType(
            {
                FLAT_FIELD: SHORT_PROMPT_RATE,
                "tiered_pricing": (
                    {"range": (0, 200000.0), "input_cost_per_token": 1e-06, FLAT_FIELD: SHORT_TIER_CACHE_RATE},
                    {"range": (200000.0, 1e6), "input_cost_per_token": 2e-06, FLAT_FIELD: LONG_TIER_CACHE_RATE},
                ),
            }
        ),
        "acme-tiered": MappingProxyType(
            {
                "tiered_pricing": (
                    {"range": (0, 200000.0), "input_cost_per_token": 1e-06, FLAT_FIELD: SHORT_TIER_CACHE_RATE},
                    {"range": (200000.0, 1e6), "input_cost_per_token": 2e-06, FLAT_FIELD: LONG_TIER_CACHE_RATE},
                )
            }
        ),
        "acme-no-cache": MappingProxyType({"input_cost_per_token": 3e-06}),
    }
)
FIXTURE_LISTED: Final = MappingProxyType(
    {
        "acme-long-context": frozenset((SHORT_PROMPT_RATE, EARLIER_SHORT_PROMPT_RATE, ROUND_TRIP_LISTED_RATE)),
        "acme-short-context": frozenset((SHORT_PROMPT_RATE, EARLIER_FLAT_ONLY_RATE)),
        "acme-latest": frozenset((ALIAS_SHORT_PROMPT_RATE,)),
    }
)
FIXTURE_ALIASES: Final = MappingProxyType({"acme-latest": "acme-long-context"})

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")
_RATE_PAIRS: Final = TypeAdapter(tuple[tuple[float, float | None], ...])


class _JsonRecord(TypedDict):
    message: ReadOnly[str]


_JSON_RECORD: Final = TypeAdapter(_JsonRecord)


def _fixture_row(deployment: Deployment) -> CatalogRow | None:
    name: Final = deployment.litellm_params.model.removeprefix("openai/")
    key: Final = FIXTURE_ALIASES.get(name, name)
    entry: Final = FIXTURE_CATALOG.get(key)
    if entry is None:
        return None
    return CatalogRow(
        key=key,
        entry=entry,
        listed_short_prompt_prices=MappingProxyType(
            {listed: FIXTURE_LISTED.get(listed, frozenset()) for listed in dict.fromkeys((key, name))}
        ),
    )


def _billed_without_cost_map_cache_rates(deployment: Deployment) -> Mapping[str, object]:
    return {FLAT_FIELD: deployment.litellm_params.cache_read_input_token_cost}


def _billed_with_cost_map_cache_rates(deployment: Deployment) -> Mapping[str, object]:
    row: Final = _fixture_row(deployment)
    return {**(row.entry if row is not None else {}), **_billed_without_cost_map_cache_rates(deployment)}


def _billed_with(value: object) -> Callable[[Deployment], Mapping[str, object]]:
    return lambda deployment: {**_billed_without_cost_map_cache_rates(deployment), LONG_CONTEXT_FIELD: value}


def _deployment(
    model: str,
    cache_read_input_token_cost: float | None,
    *,
    input_cost_per_token: float = INPUT_RATE,
    db_model: bool = True,
    model_name: str = "acme-edited",
    model_info: Mapping[str, object] = MappingProxyType({}),
) -> Deployment:
    return Deployment(
        model_name=model_name,
        litellm_params=LiteLLM_Params.model_validate(
            {"model": model, "input_cost_per_token": input_cost_per_token, FLAT_FIELD: cache_read_input_token_cost}
        ),
        model_info=ModelInfo.model_validate({"id": "dep-copied", "db_model": db_model, **model_info}),
    )


def _named(
    deployment: Deployment,
    billed_prices: Callable[[Deployment], Mapping[str, object]] = _billed_without_cost_map_cache_rates,
) -> tuple[CopiedCacheReadPrice, ...]:
    return copied_cache_read_prices((deployment,), _fixture_row, billed_prices)


def _long_context_rate(still_billed: float | None) -> CacheReadRate:
    return CacheReadRate(
        kind="long_context", label=LONG_CONTEXT_FIELD, listed=LONG_PROMPT_RATE, still_billed=still_billed
    )


def _flat_rate(listed: float) -> CacheReadRate:
    return CacheReadRate(kind="short_prompt", label=FLAT_FIELD, listed=listed, still_billed=None)


def test_a_copy_whose_billing_lost_the_long_context_rate_is_named_with_only_that_rate() -> None:
    assert _named(_deployment("openai/acme-long-context", SHORT_PROMPT_RATE)) == (
        CopiedCacheReadPrice(
            model_id="dep-copied",
            model_name="acme-edited",
            cost_map_key="acme-long-context",
            cache_read_input_token_cost=SHORT_PROMPT_RATE,
            source="cost_map",
            listed_by="acme-long-context",
            rates=(_long_context_rate(None),),
        ),
    )


@pytest.mark.parametrize(
    "billed_prices",
    (
        pytest.param(_billed_with(None), id="billed-as-none"),
        pytest.param(_billed_with(SHORT_PROMPT_RATE), id="at-stored"),
    ),
)
def test_a_copy_is_named_when_its_billing_charges_the_stored_price_above_the_threshold(
    billed_prices: Callable[[Deployment], Mapping[str, object]],
) -> None:
    named: Final = _named(_deployment("openai/acme-long-context", SHORT_PROMPT_RATE), billed_prices)

    assert tuple(copied.rates for copied in named) == ((_long_context_rate(None),),)


@pytest.mark.parametrize(
    "billed_prices",
    (
        pytest.param(_billed_with_cost_map_cache_rates, id="catalog-rate"),
        pytest.param(_billed_with(OWN_LONG_PROMPT_RATE), id="own-rate"),
    ),
)
def test_a_copy_of_todays_price_whose_billing_still_charges_every_listed_rate_is_not_named(
    billed_prices: Callable[[Deployment], Mapping[str, object]],
) -> None:
    assert _named(_deployment("openai/acme-long-context", SHORT_PROMPT_RATE), billed_prices) == ()


def _billed_keeping_the_lower_threshold(deployment: Deployment) -> Mapping[str, object]:
    return {**_billed_without_cost_map_cache_rates(deployment), LOWER_LONG_CONTEXT_FIELD: LOWER_LONG_PROMPT_RATE}


def test_a_copy_that_replaces_one_threshold_names_both_with_their_billing() -> None:
    named: Final = _named(
        _deployment("openai/acme-two-thresholds", SHORT_PROMPT_RATE), _billed_keeping_the_lower_threshold
    )

    assert tuple(copied.rates for copied in named) == (
        (
            CacheReadRate(
                kind="long_context",
                label=LOWER_LONG_CONTEXT_FIELD,
                listed=LOWER_LONG_PROMPT_RATE,
                still_billed=LOWER_LONG_PROMPT_RATE,
            ),
            _long_context_rate(None),
        ),
    )


def test_a_price_the_cost_map_listed_before_is_named_with_the_short_prompt_rate_it_replaces() -> None:
    named: Final = _named(_deployment("openai/acme-long-context", EARLIER_SHORT_PROMPT_RATE))

    assert tuple((copied.source, copied.listed_by, copied.rates) for copied in named) == (
        ("earlier_cost_map", "acme-long-context", (_flat_rate(SHORT_PROMPT_RATE), _long_context_rate(None))),
    )


def test_a_stale_copy_on_a_row_with_only_a_flat_rate_is_named_with_the_current_rate() -> None:
    named: Final = _named(_deployment("openai/acme-short-context", EARLIER_FLAT_ONLY_RATE))

    assert tuple((copied.source, copied.rates) for copied in named) == (
        ("earlier_cost_map", (_flat_rate(SHORT_PROMPT_RATE),)),
    )


def test_a_price_an_alias_listed_is_named_under_the_alias_but_not_for_the_row_it_now_points_to() -> None:
    through_alias: Final = _named(_deployment("openai/acme-latest", ALIAS_SHORT_PROMPT_RATE))
    direct: Final = _named(_deployment("openai/acme-long-context", ALIAS_SHORT_PROMPT_RATE))

    assert tuple((copied.listed_by, copied.cost_map_key) for copied in through_alias) == (
        ("acme-latest", "acme-long-context"),
    )
    assert direct == ()


@pytest.mark.parametrize(
    ("model", "source", "rates"),
    (
        pytest.param("openai/acme-round-trip", "cost_map", (_long_context_rate(None),), id="todays-price"),
        pytest.param(
            "openai/acme-long-context",
            "earlier_cost_map",
            (_flat_rate(SHORT_PROMPT_RATE), _long_context_rate(None)),
            id="earlier-price",
        ),
    ),
)
def test_a_price_the_old_page_round_tripped_through_per_million_display_still_matches(
    model: str, source: str, rates: tuple[CacheReadRate, ...]
) -> None:
    named: Final = _named(_deployment(model, ROUND_TRIP_SAVED_RATE))

    assert ROUND_TRIP_SAVED_RATE != ROUND_TRIP_LISTED_RATE
    assert tuple((copied.source, copied.rates) for copied in named) == ((source, rates),)


@pytest.mark.parametrize(
    ("billed_prices", "still_billed"),
    (
        pytest.param(_billed_without_cost_map_cache_rates, (None, None), id="tiers-billed-at-stored"),
        pytest.param(
            _billed_with_cost_map_cache_rates, (SHORT_TIER_CACHE_RATE, LONG_TIER_CACHE_RATE), id="tiers-still-billed"
        ),
    ),
)
def test_a_copy_on_a_row_with_tiered_cache_reads_is_named_only_while_billing_replaces_a_tier(
    billed_prices: Callable[[Deployment], Mapping[str, object]], still_billed: tuple[float | None, ...]
) -> None:
    named: Final = _named(_deployment("openai/acme-flat-and-tiered", SHORT_PROMPT_RATE), billed_prices)
    expected: Final = (
        CacheReadRate(kind="tier", label=SHORT_TIER_LABEL, listed=SHORT_TIER_CACHE_RATE, still_billed=still_billed[0]),
        CacheReadRate(kind="tier", label=LONG_TIER_LABEL, listed=LONG_TIER_CACHE_RATE, still_billed=still_billed[1]),
    )

    assert tuple(copied.rates for copied in named) == (() if all(still_billed) else ((expected),))


@pytest.mark.parametrize(
    ("model", "price"),
    (
        pytest.param("openai/acme-tiered", INPUT_RATE, id="tiered"),
        pytest.param("openai/acme-short-context", INPUT_RATE, id="short-context"),
        pytest.param("openai/acme-long-context", INPUT_RATE, id="long-context"),
        pytest.param("openai/acme-no-cache", INPUT_RATE, id="no-cache"),
        pytest.param("openai/acme-long-context", SHORT_PROMPT_RATE, id="todays-listed-price"),
        pytest.param("openai/acme-long-context", EARLIER_SHORT_PROMPT_RATE, id="earlier-listed-price"),
        pytest.param("openai/acme-short-context", EARLIER_FLAT_ONLY_RATE, id="earlier-flat-only-price"),
        pytest.param("openai/acme-latest", ALIAS_SHORT_PROMPT_RATE, id="alias-listed-price"),
    ),
)
def test_a_cache_read_price_equal_to_the_own_input_price_is_not_named(model: str, price: float) -> None:
    assert _named(_deployment(model, price, input_cost_per_token=price)) == ()


def test_a_team_model_is_reported_by_its_public_name() -> None:
    named: Final = _named(
        _deployment(
            "openai/acme-long-context",
            SHORT_PROMPT_RATE,
            model_info={"team_id": "team-1", "team_public_model_name": "acme-public"},
        )
    )

    assert tuple(copied.model_name for copied in named) == ("acme-public",)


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

    named: Final = copied_cache_read_prices(deployments, _fixture_row, _billed_without_cost_map_cache_rates)

    assert tuple((copied.model_id, copied.model_name) for copied in named) == (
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
        pytest.param(
            _deployment("openai/acme-no-cache", INPUT_RATE, input_cost_per_token=INPUT_RATE),
            id="input-price-copy-of-a-row-without-cache-read-rates",
        ),
        pytest.param(
            _deployment("openai/acme-tiered", TYPED_RATE, input_cost_per_token=INPUT_RATE),
            id="price-differs-from-the-input-price",
        ),
    ),
)
def test_a_deployment_that_does_not_store_a_copied_rate_is_not_named(deployment: Deployment) -> None:
    assert _named(deployment, _billed_without_cost_map_cache_rates) == ()


def _billed_by_model_id(deployment: Deployment) -> Mapping[str, object]:
    if deployment.model_info.id == "dep-mixed":
        return _billed_keeping_the_lower_threshold(deployment)
    return _billed_without_cost_map_cache_rates(deployment)


def _copied_price_warnings(capsys: pytest.CaptureFixture[str]) -> tuple[str, ...]:
    return tuple(
        line for line in capsys.readouterr().out.splitlines() if line.startswith(COPIED_CACHE_READ_PRICE_LOG_PREFIX)
    )


def test_the_warning_puts_each_copy_on_its_own_line_with_its_billing_and_ends_with_how_to_clear_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    deployments: Final = (
        _deployment("openai/acme-long-context", SHORT_PROMPT_RATE, model_info={"id": "dep-already-short"}),
        _deployment("openai/acme-long-context", EARLIER_SHORT_PROMPT_RATE, model_info={"id": "dep-stale-long"}),
        _deployment("openai/acme-short-context", EARLIER_FLAT_ONLY_RATE, model_info={"id": "dep-stale-flat"}),
        _deployment("openai/acme-two-thresholds", SHORT_PROMPT_RATE, model_info={"id": "dep-mixed"}),
    )
    named: Final = warn_on_copied_cache_read_prices(deployments, _fixture_row, _billed_by_model_id)

    warnings: Final = _copied_price_warnings(capsys)
    assert len(named) == 4
    assert all(warning.startswith(f"{COPIED_CACHE_READ_PRICE_LOG_PREFIX} ") for warning in warnings)
    header, already_short, stale_long, stale_flat, mixed, closing = (
        warning.removeprefix(f"{COPIED_CACHE_READ_PRICE_LOG_PREFIX} ") for warning in warnings
    )
    assert header.startswith("Found 4 DB model(s)")
    assert "when an admin edited the model's Input Cost" in header
    assert "input price" not in header
    assert already_short.startswith("'acme-edited' (id dep-already-short)")
    assert f"{FLAT_FIELD}={SHORT_PROMPT_RATE}, which is the short-prompt cache read rate" in already_short
    assert (
        f"already bill at this stored price instead of the cost map's {LONG_CONTEXT_FIELD}={LONG_PROMPT_RATE}"
        in already_short
    )
    assert "still bill" not in already_short
    assert stale_long.startswith("'acme-edited' (id dep-stale-long)")
    assert "which cost map name 'acme-long-context' listed as its short-prompt cache read rate" in stale_long
    assert (
        "Short-prompt cache reads bill at this stored price instead of the cost map's current "
        f"{FLAT_FIELD}={SHORT_PROMPT_RATE}" in stale_long
    )
    assert stale_flat.startswith("'acme-edited' (id dep-stale-flat)")
    assert (
        f"Its cache reads bill at this stored price instead of the cost map's current {FLAT_FIELD}={SHORT_PROMPT_RATE}."
        in stale_flat
    )
    assert mixed.startswith("'acme-edited' (id dep-mixed)")
    assert f"still bill the long-context rate {LOWER_LONG_CONTEXT_FIELD}={LOWER_LONG_PROMPT_RATE}" in mixed
    assert (
        f"already bill at this stored price instead of the cost map's {LONG_CONTEXT_FIELD}={LONG_PROMPT_RATE}" in mixed
    )
    assert f"PATCH /model/<id>/update and the body {CLEAR_COPIED_CACHE_READ_PRICE_BODY}" in closing


def test_every_named_model_gets_its_own_record_under_the_stdout_log_limit(capsys: pytest.CaptureFixture[str]) -> None:
    deployments: Final = tuple(
        _deployment(
            "openai/acme-long-context",
            SHORT_PROMPT_RATE,
            model_name=f"acme-team-model-with-a-long-public-name-{index:02d}",
            model_info={"id": f"dep-copied-{index:02d}"},
        )
        for index in range(20)
    )
    named: Final = warn_on_copied_cache_read_prices(deployments, _fixture_row, _billed_without_cost_map_cache_rates)

    warnings: Final = _copied_price_warnings(capsys)
    assert len(named) == len(deployments)
    assert all(
        sum(f"(id {deployment.model_info.id})" in warning for warning in warnings) == 1 for deployment in deployments
    )
    assert max(len(warning) for warning in warnings) < MAX_STRING_LENGTH_STDOUT_LOG
    assert sum(len(warning) for warning in warnings) > MAX_STRING_LENGTH_STDOUT_LOG


def test_nothing_is_logged_when_no_deployment_stores_a_copy(capsys: pytest.CaptureFixture[str]) -> None:
    named: Final = warn_on_copied_cache_read_prices(
        (_deployment("openai/acme-long-context", TYPED_RATE),), _fixture_row, _billed_without_cost_map_cache_rates
    )

    assert named == ()
    assert _copied_price_warnings(capsys) == ()


@pytest.mark.parametrize("json_logs", (False, True), ids=("plain-logs", "json-logs"))
def test_the_warning_prints_when_the_proxy_logger_only_shows_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], json_logs: bool
) -> None:
    monkeypatch.setattr(litellm, "json_logs", json_logs)
    previous_level: Final = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.ERROR)
    try:
        named: Final = warn_on_copied_cache_read_prices(
            (_deployment("openai/acme-long-context", SHORT_PROMPT_RATE),),
            _fixture_row,
            _billed_without_cost_map_cache_rates,
        )
    finally:
        verbose_proxy_logger.setLevel(previous_level)

    lines: Final = tuple(line for line in capsys.readouterr().out.splitlines() if line.strip())
    messages: Final = tuple(_JSON_RECORD.validate_json(line)["message"] for line in lines) if json_logs else lines
    assert len(named) == 1
    assert sum("(id dep-copied)" in message for message in messages) == 1
    assert all(message.startswith(COPIED_CACHE_READ_PRICE_LOG_PREFIX) for message in messages)


def test_a_registered_model_that_does_not_validate_is_skipped_and_the_rest_are_read() -> None:
    registered: Final = registered_deployments(
        (
            {
                "model_name": "fractional-tpm",
                "litellm_params": {"model": "openai/acme-long-context", "tpm": "1e6"},
                "model_info": {"id": "config-fractional-tpm"},
            },
            _deployment("openai/acme-long-context", SHORT_PROMPT_RATE).model_dump(),
        )
    )

    assert tuple(deployment.model_info.id for deployment in registered) == ("dep-copied",)


def _openai_catalog_models_with_a_long_context_cache_read_rate() -> tuple[tuple[str, float], ...]:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    candidates: Final = (
        (key, entry, entry.get(FLAT_FIELD))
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


def _expected_long_context_rates(deployment: Deployment, key: str, stored: float) -> Mapping[str, object]:
    billed: Final = _billed_by_the_cost_calculation(deployment)
    return {
        field: (value, billed[field] if billed.get(field) not in (None, stored) else None)
        for field, value in GetModelCostMap.loaded_model_cost_map()[key].items()
        if _LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field) and value != stored
    }


def _replaces_a_rate(rates: Mapping[str, object]) -> bool:
    return any(still_billed is None for _, still_billed in _RATE_PAIRS.validate_python(tuple(rates.values())))


def _router_deployments(entries: tuple[Mapping[str, object], ...]) -> tuple[Deployment, ...]:
    router: Final = litellm.Router(model_list=[dict(entry) for entry in entries])
    return tuple(Deployment.model_validate(listed) for listed in router.registry().all())


def _db_entry(
    model_id: str, litellm_params: Mapping[str, object], model_info: Mapping[str, object] = MappingProxyType({})
) -> Mapping[str, object]:
    return {
        "model_name": f"catalog-copy-{model_id}",
        "litellm_params": dict(litellm_params),
        "model_info": {"id": model_id, "db_model": True, **model_info},
    }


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
        return _db_entry(
            f"dep-{kind}-{key}",
            {**{name: value.format(key=key) for name, value in litellm_params.items()}, FLAT_FIELD: stored},
            {name: value.format(key=key) for name, value in model_info.items()},
        )

    never_listed: Final = tuple(
        (key, rate * 1.37)
        for key, rate in candidates
        if rate * 1.37 not in LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset())
    )
    deployments: Final = _router_deployments(
        tuple(entry(key, rate, "copied") for key, rate in candidates)
        + tuple(entry(key, rate, "typed") for key, rate in never_listed)
    )
    copied_keys: Final = {f"dep-copied-{key}": (key, rate) for key, rate in candidates}
    expected: Final = {
        deployment.model_info.id: _expected_long_context_rates(deployment, *copied_keys[deployment.model_info.id])
        for deployment in deployments
        if deployment.model_info.id in copied_keys
    }

    named: Final = warn_on_copied_cache_read_prices(deployments)

    assert {
        copied.model_id: {rate.label: (rate.listed, rate.still_billed) for rate in copied.rates} for copied in named
    } == {model_id: rates for model_id, rates in expected.items() if _replaces_a_rate(rates)}
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    assert all(catalog[copied.cost_map_key][FLAT_FIELD] == copied.cache_read_input_token_cost for copied in named)


def test_the_production_lookup_names_a_price_an_earlier_cost_map_listed() -> None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()
    histories: Final = (
        (key, LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset()) - {rate}) for key, rate in candidates
    )
    earlier: Final = next(((key, min(prices)) for key, prices in histories if prices), None)
    if earlier is None:
        pytest.skip("no openai model with a long-context cache read rate listed another short-prompt price")
    key, price = earlier
    deployment: Final = Deployment(
        model_name="earlier-copy",
        litellm_params=LiteLLM_Params(model=f"openai/{key}", cache_read_input_token_cost=price),
        model_info=ModelInfo(id="dep-earlier", db_model=True),
    )

    named: Final = warn_on_copied_cache_read_prices((deployment,))

    assert price != catalog[key][FLAT_FIELD]
    assert tuple((copied.cost_map_key, copied.source) for copied in named) == ((key, "earlier_cost_map"),)


def test_a_copy_of_a_long_context_names_price_still_matches_after_the_loaded_cost_map_changes_it() -> None:
    unchanged: Final = (
        (key, rate)
        for key, rate in _openai_catalog_models_with_a_long_context_cache_read_rate()
        if LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset()) <= frozenset((rate,))
    )
    found: Final = next(unchanged, None)
    if found is None:
        pytest.skip("every openai long-context model listed more than one short-prompt cache read price")
    key, todays_price = found
    deployment: Final = Deployment(
        model_name="copy-before-a-price-change",
        litellm_params=LiteLLM_Params(model=f"openai/{key}", cache_read_input_token_cost=todays_price),
        model_info=ModelInfo(id="dep-before-change", db_model=True),
    )

    def after_a_price_change(listed: Deployment) -> CatalogRow | None:
        row: Final = loaded_catalog_row(listed)
        moved: Final = MappingProxyType({**row.entry, FLAT_FIELD: todays_price * 3}) if row is not None else None
        return None if row is None or moved is None else replace(row, entry=moved)

    named: Final = copied_cache_read_prices((deployment,), after_a_price_change, runtime_billed_prices)

    assert tuple((copied.source, copied.listed_by) for copied in named) == (("earlier_cost_map", key),)
    assert named[0].rates[0] == CacheReadRate(
        kind="short_prompt", label=FLAT_FIELD, listed=todays_price * 3, still_billed=None
    )


def _moved_base_rate(new_rate: float) -> Callable[[Deployment], CatalogRow | None]:
    def served(deployment: Deployment) -> CatalogRow | None:
        row: Final = loaded_catalog_row(deployment)
        return None if row is None else replace(row, entry=MappingProxyType({**row.entry, FLAT_FIELD: new_rate}))

    return served


def _flat_only_row_with_one_listed_price() -> tuple[str, float] | None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    flat_only: Final = (
        (key, rate)
        for key, entry in sorted(catalog.items())
        if "/" in key
        and _has_no_long_context_cache_read_rate(entry)
        and isinstance(rate := entry.get(FLAT_FIELD), float)
        and LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset()) <= frozenset((rate,))
    )
    return next(
        ((key, rate) for key, rate in flat_only if (row := _resolved_row(key)) is not None and row.key == key), None
    )


def test_a_copy_of_a_flat_only_names_listed_price_is_named_once_the_served_cost_map_moves_its_base_rate() -> None:
    found: Final = _flat_only_row_with_one_listed_price()
    if found is None:
        pytest.skip("no resolvable flat-only cost map row kept one short-prompt cache read price")
    key, table_price = found
    moved_rate: Final = table_price * 3

    def copy_of(price: float, model_id: str) -> Deployment:
        return Deployment(
            model_name="flat-only-copy",
            litellm_params=LiteLLM_Params(model=key, cache_read_input_token_cost=price),
            model_info=ModelInfo(id=model_id, db_model=True),
        )

    named: Final = copied_cache_read_prices(
        (copy_of(table_price, "dep-table-price"), copy_of(moved_rate, "dep-current-price")),
        _moved_base_rate(moved_rate),
        runtime_billed_prices,
    )

    assert tuple((copied.model_id, copied.source, copied.rates) for copied in named) == (
        (
            "dep-table-price",
            "earlier_cost_map",
            (CacheReadRate(kind="short_prompt", label=FLAT_FIELD, listed=moved_rate, still_billed=None),),
        ),
    )


def test_a_copy_of_todays_price_on_a_flat_only_name_is_not_named() -> None:
    found: Final = _flat_only_row_with_one_listed_price()
    if found is None:
        pytest.skip("no resolvable flat-only cost map row kept one short-prompt cache read price")
    key, today = found
    deployment: Final = Deployment(
        model_name="flat-only-today",
        litellm_params=LiteLLM_Params(model=key, cache_read_input_token_cost=today),
        model_info=ModelInfo(id="dep-flat-today", db_model=True),
    )

    assert warn_on_copied_cache_read_prices((deployment,)) == ()


_SCHEDULE: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _scheduled_changes(entry: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    schedule: Final = entry.get("scheduled_pricing")
    return _SCHEDULE.validate_python(schedule) if isinstance(schedule, list) else ()


def _switch_time(change: Mapping[str, object]) -> datetime | None:
    written: Final = change.get("effective_at")
    if not isinstance(written, str) or "T" not in written:
        return None
    moment: Final = datetime.fromisoformat(written.replace("Z", "+00:00"))
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _scheduled_cache_read_change() -> tuple[str, float, float, datetime] | None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    changes: Final = chain.from_iterable(
        ((key, entry.get(FLAT_FIELD), change) for change in _scheduled_changes(entry))
        for key, entry in sorted(catalog.items())
    )
    moving: Final = (
        (key, before, after, switch)
        for key, before, change in changes
        if isinstance(before, float)
        and isinstance(after := change.get(FLAT_FIELD), float)
        and after != before
        and (switch := _switch_time(change)) is not None
    )
    return next(
        (
            (key, before, after, switch)
            for key, before, after, switch in moving
            if (row := _resolved_row(key)) is not None and row.key == key
        ),
        None,
    )


def test_a_copy_of_the_price_before_a_scheduled_change_is_named_once_the_change_takes_effect() -> None:
    found: Final = _scheduled_cache_read_change()
    if found is None:
        pytest.skip("the loaded cost map schedules no cache read price change on a resolvable row")
    key, before, after, switch = found
    deployments: Final = _router_deployments(
        (
            _db_entry("dep-before-price", {"model": key, FLAT_FIELD: before}),
            _db_entry("dep-after-price", {"model": key, FLAT_FIELD: after}),
        )
    )

    def named_at(moment: datetime) -> tuple[CopiedCacheReadPrice, ...]:
        return copied_cache_read_prices(deployments, catalog_row_as_of(lambda: moment), runtime_billed_prices)

    before_the_switch: Final = named_at(switch - timedelta(hours=1))
    after_the_switch: Final = named_at(switch + timedelta(hours=1))

    assert all(copied.source == "cost_map" for copied in before_the_switch)
    assert tuple(
        (copied.model_id, copied.source, tuple(rate for rate in copied.rates if rate.kind == "short_prompt"))
        for copied in after_the_switch
        if copied.model_id == "dep-before-price"
    ) == (
        (
            "dep-before-price",
            "earlier_cost_map",
            (CacheReadRate(kind="short_prompt", label=FLAT_FIELD, listed=after, still_billed=None),),
        ),
    )
    assert all(copied.source == "cost_map" for copied in after_the_switch if copied.model_id == "dep-after-price")


def test_a_copy_of_the_price_before_a_scheduled_change_is_named_when_no_earlier_price_was_recorded() -> None:
    found: Final = _scheduled_cache_read_change()
    if found is None:
        pytest.skip("the loaded cost map schedules no cache read price change on a resolvable row")
    key, before, after, switch = found
    deployments: Final = _router_deployments((_db_entry("dep-before-price", {"model": key, FLAT_FIELD: before}),))
    no_recorded_prices: Final[Mapping[str, frozenset[float]]] = MappingProxyType({})

    named: Final = copied_cache_read_prices(
        deployments,
        catalog_row_as_of(lambda: switch + timedelta(hours=1), no_recorded_prices),
        runtime_billed_prices,
    )

    assert tuple((copied.model_id, copied.source) for copied in named) == (("dep-before-price", "earlier_cost_map"),)
    assert tuple(rate.listed for copied in named for rate in copied.rates if rate.kind == "short_prompt") == (after,)


def test_a_deployment_registered_under_a_catalog_key_does_not_change_the_price_copies_are_compared_to() -> None:
    candidates: Final = _openai_catalog_models_with_a_long_context_cache_read_rate()
    if not candidates:
        pytest.skip("the loaded cost map has no openai model with a long-context cache read rate")
    key, rate = candidates[0]
    typed: Final = rate * 1.37
    deployments: Final = _router_deployments(
        (
            _db_entry(key, {"model": f"openai/{key}", FLAT_FIELD: typed}),
            _db_entry("dep-catalog-copy", {"model": f"openai/{key}", FLAT_FIELD: rate}),
        )
    )

    named: Final = warn_on_copied_cache_read_prices(deployments)

    assert tuple((copied.model_id, copied.source) for copied in named) == (("dep-catalog-copy", "cost_map"),)


def _resolved_row(model: str) -> CatalogRow | None:
    return loaded_catalog_row(
        Deployment(model_name=model, litellm_params=LiteLLM_Params(model=model), model_info=ModelInfo(id="dep-probe"))
    )


def _price_only_an_alias_listed(name: str, row: CatalogRow | None) -> tuple[str, str, frozenset[float]] | None:
    if row is None or row.key == name:
        return None
    own: Final = LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(row.key, frozenset()) | {row.entry.get(FLAT_FIELD)}
    return name, row.key, LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(name, frozenset()) - own


def test_the_production_lookup_names_a_price_a_moved_alias_listed_only_through_that_alias() -> None:
    names: Final = (name for name, _ in _openai_catalog_models_with_a_long_context_cache_read_rate())
    moved: Final = (_price_only_an_alias_listed(name, _resolved_row(f"openai/{name}")) for name in names)
    found: Final = next(((alias, key, min(prices)) for alias, key, prices in filter(None, moved) if prices), None)
    if found is None:
        pytest.skip("no openai alias listed a price its current row never listed")
    alias, key, price = found
    deployments: Final = _router_deployments(
        (
            _db_entry("dep-through-alias", {"model": f"openai/{alias}", FLAT_FIELD: price}),
            _db_entry("dep-current-row", {"model": f"openai/{key}", FLAT_FIELD: price}),
        )
    )

    named: Final = warn_on_copied_cache_read_prices(deployments)

    assert tuple((copied.model_id, copied.listed_by, copied.cost_map_key) for copied in named) == (
        ("dep-through-alias", alias, key),
    )


def _price_only_another_lookup_name_listed(key: str) -> float | None:
    own: Final = LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset())
    published: Final = model_cost_table.published().get(key)
    row_names: Final = published.names if isinstance(published, model_cost_table.AliasedCostEntry) else (key,)
    other_names: Final = (
        name for name in potential_model_names_in_lookup_order(key, key.partition("/")[0]) if name not in row_names
    )
    other_prices: Final = (LISTED_SHORT_PROMPT_CACHE_READ_PRICES.get(name, frozenset()) - own for name in other_names)
    return next((min(prices) for prices in other_prices if prices), None)


def test_a_price_only_another_lookup_name_of_the_model_listed_is_not_named() -> None:
    resolvable: Final = (
        key
        for key in sorted(LISTED_SHORT_PROMPT_CACHE_READ_PRICES)
        if "/" in key and (row := _resolved_row(key)) is not None and row.key == key
    )
    found: Final = next(
        ((key, price) for key in resolvable if (price := _price_only_another_lookup_name_listed(key)) is not None),
        None,
    )
    if found is None:
        pytest.skip("no cost map row has a lookup name outside its own names that listed another price")
    key, price = found
    deployment: Final = Deployment(
        model_name="other-name-price",
        litellm_params=LiteLLM_Params(model=key, cache_read_input_token_cost=price),
        model_info=ModelInfo(id="dep-other-name", db_model=True),
    )

    assert warn_on_copied_cache_read_prices((deployment,)) == ()


def _tier_cache_reads(tiers: object) -> tuple[object, ...]:
    listed: Final = tiers if isinstance(tiers, (list, tuple)) else ()
    return tuple(tier.get(FLAT_FIELD) for tier in listed if isinstance(tier, dict))


def _tiered_row_with_cache_reads() -> tuple[str, tuple[float, ...]] | None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    tiered: Final = ((key, _tier_cache_reads(entry.get("tiered_pricing"))) for key, entry in sorted(catalog.items()))
    with_rates: Final = (
        (key, rates) for key, rates in tiered if rates and all(isinstance(rate, float) for rate in rates)
    )
    resolvable: Final = (
        (key, tuple(float(rate) for rate in rates if isinstance(rate, float)))
        for key, rates in with_rates
        if (row := _resolved_row(key)) is not None and row.key == key
    )
    return next(resolvable, None)


def test_the_production_lookups_do_not_name_an_input_price_copy_on_a_tiered_row() -> None:
    found: Final = _tiered_row_with_cache_reads()
    if found is None:
        pytest.skip("the loaded cost map has no resolvable tiered_pricing row with cache read rates")
    key, tier_rates = found
    copied_input_price: Final = max(tier_rates) * 3
    deployments: Final = _router_deployments(
        (
            _db_entry(
                "dep-input-copy",
                {"model": key, "input_cost_per_token": copied_input_price, FLAT_FIELD: copied_input_price},
            ),
        )
    )

    assert warn_on_copied_cache_read_prices(deployments) == ()


def _has_no_long_context_cache_read_rate(entry: Mapping[str, object]) -> bool:
    return not any(_LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field) for field in entry) and not _tier_cache_reads(
        entry.get("tiered_pricing")
    )


def _stale_price_of_a_flat_only_row() -> tuple[str, float, float] | None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    flat_only: Final = (
        (key, catalog[key], LISTED_SHORT_PROMPT_CACHE_READ_PRICES[key])
        for key in sorted(LISTED_SHORT_PROMPT_CACHE_READ_PRICES)
        if key in catalog and _has_no_long_context_cache_read_rate(catalog[key])
    )
    stale: Final = (
        (key, today, min(prices - {today}))
        for key, entry, prices in flat_only
        if isinstance(today := entry.get(FLAT_FIELD), float) and prices - {today}
    )
    return next(
        (
            (key, today, price)
            for key, today, price in stale
            if (row := _resolved_row(key)) is not None and row.key == key
        ),
        None,
    )


def test_the_production_lookups_name_a_stale_copy_on_a_row_with_only_a_flat_cache_read_rate() -> None:
    found: Final = _stale_price_of_a_flat_only_row()
    if found is None:
        pytest.skip("no flat-only cost map row listed another short-prompt cache read price")
    key, today, price = found
    deployments: Final = _router_deployments((_db_entry("dep-stale-flat", {"model": key, FLAT_FIELD: price}),))

    named: Final = warn_on_copied_cache_read_prices(deployments)

    assert tuple((copied.source, copied.cost_map_key, copied.rates) for copied in named) == (
        (
            "earlier_cost_map",
            key,
            (CacheReadRate(kind="short_prompt", label=FLAT_FIELD, listed=today, still_billed=None),),
        ),
    )


def _listed_price_the_old_page_round_tripped() -> tuple[str, float] | None:
    listed: Final = chain.from_iterable(
        ((key, price) for price in sorted(prices))
        for key, prices in sorted(LISTED_SHORT_PROMPT_CACHE_READ_PRICES.items())
    )
    return next(
        (
            (key, price)
            for key, price in listed
            if price * 1_000_000 / 1_000_000 != price
            and (row := _resolved_row(key)) is not None
            and row.key == key
            and row.entry.get(FLAT_FIELD) != price
        ),
        None,
    )


def test_the_production_lookups_name_a_copy_the_old_page_round_tripped_through_per_million_display() -> None:
    found: Final = _listed_price_the_old_page_round_tripped()
    if found is None:
        pytest.skip("no earlier listed price changes in the per-million round trip")
    key, listed = found
    saved: Final = listed * 1_000_000 / 1_000_000
    deployments: Final = _router_deployments((_db_entry("dep-round-trip", {"model": key, FLAT_FIELD: saved}),))

    named: Final = warn_on_copied_cache_read_prices(deployments)

    assert saved != listed
    assert tuple((copied.cost_map_key, copied.source) for copied in named) == ((key, "earlier_cost_map"),)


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
            _db_entry(
                "dep-runtime-only",
                {"model": "openai/acme-runtime-only-model", FLAT_FIELD: SHORT_PROMPT_RATE, "input_cost_per_token": 1},
            ),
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
    assert FLAT_FIELD not in litellm_params
    assert FLAT_FIELD not in model_info
    assert litellm_params["input_cost_per_token"] == INPUT_RATE
