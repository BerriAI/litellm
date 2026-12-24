import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy.management_helpers.copied_cache_read_price_history import EARLIER_SHORT_PROMPT_CACHE_READ_PRICES
from litellm.proxy.management_helpers.model_runtime_pricing import runtime_pricing
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.router import Deployment
from litellm.utils import ModelInfoLookupMiss, lookup_catalog_model_info

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")

CLEAR_COPIED_CACHE_READ_PRICE_BODY: Final = '{"litellm_params": {"cache_read_input_token_cost": null}}'


@dataclass(frozen=True, slots=True)
class CatalogRow:
    key: str
    entry: Mapping[str, object]
    earlier_short_prompt_prices: frozenset[float] = frozenset()


CatalogLookup: TypeAlias = Callable[[Deployment], CatalogRow | None]
BilledPricesLookup: TypeAlias = Callable[[Deployment], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class CopiedCacheReadPrice:
    model_id: str | None
    model_name: str
    cost_map_key: str
    cache_read_input_token_cost: float
    matches_current_price: bool
    long_context_cache_read_rates: Mapping[str, float]
    still_billed_long_context_rates: Mapping[str, float]


def loaded_catalog_row(deployment: Deployment) -> CatalogRow | None:
    info: Final = lookup_catalog_model_info(
        cost_map_backend_model(deployment),
        deployment.model_info.pricing_provider or deployment.litellm_params.custom_llm_provider,
    )
    if isinstance(info, ModelInfoLookupMiss):
        return None
    key: Final = info["key"]
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(key)
    if entry is None:
        return None
    return CatalogRow(
        key=key, entry=entry, earlier_short_prompt_prices=EARLIER_SHORT_PROMPT_CACHE_READ_PRICES.get(key, frozenset())
    )


def runtime_billed_prices(deployment: Deployment) -> Mapping[str, object]:
    pricing: Final = runtime_pricing(
        model_id=deployment.model_info.id,
        litellm_params=deployment.litellm_params.model_dump(exclude_none=True),
        model_info=deployment.model_info.model_dump(exclude_none=True),
        find_deployment=None,
    )
    return MappingProxyType({price.field: price.value for price in pricing.prices})


def _long_context_rates_other_than(entry: Mapping[str, object], stored: float) -> Mapping[str, float]:
    return MappingProxyType(
        {
            field: value
            for field, value in entry.items()
            if _LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value != stored
        }
    )


def _copied_cache_read_price(
    deployment: Deployment, catalog_row: CatalogLookup, billed_prices: BilledPricesLookup
) -> CopiedCacheReadPrice | None:
    stored: Final = deployment.litellm_params.cache_read_input_token_cost
    if not deployment.model_info.db_model or stored is None:
        return None
    row: Final = catalog_row(deployment)
    if row is None:
        return None
    matches_current_price: Final = row.entry.get("cache_read_input_token_cost") == stored
    if not matches_current_price and stored not in row.earlier_short_prompt_prices:
        return None
    long_context: Final = _long_context_rates_other_than(row.entry, stored)
    if not long_context:
        return None
    billed: Final = billed_prices(deployment)
    return CopiedCacheReadPrice(
        model_id=deployment.model_info.id,
        model_name=deployment.model_info.team_public_model_name or deployment.model_name,
        cost_map_key=row.key,
        cache_read_input_token_cost=stored,
        matches_current_price=matches_current_price,
        long_context_cache_read_rates=long_context,
        still_billed_long_context_rates=MappingProxyType(
            {
                field: value
                for field in long_context
                if isinstance(value := billed.get(field), (int, float)) and value != stored
            }
        ),
    )


def _first_per_model_id(deployments: Iterable[Deployment]) -> tuple[Deployment, ...]:
    listed: Final = tuple(deployments)
    first_index: Final = MappingProxyType(
        {deployment.model_info.id: index for index, deployment in reversed(tuple(enumerate(listed)))}
    )
    return tuple(
        deployment for index, deployment in enumerate(listed) if first_index[deployment.model_info.id] == index
    )


def copied_cache_read_prices(
    deployments: Iterable[Deployment], catalog_row: CatalogLookup, billed_prices: BilledPricesLookup
) -> tuple[CopiedCacheReadPrice, ...]:
    found: Final = (
        _copied_cache_read_price(deployment, catalog_row, billed_prices)
        for deployment in _first_per_model_id(deployments)
    )
    return tuple(copied for copied in found if copied is not None)


def _joined(rates: Iterable[tuple[str, float]]) -> str:
    return " and ".join(f"{field}={rate}" for field, rate in rates)


def _describe(copied: CopiedCacheReadPrice) -> str:
    source: Final = (
        f"which is the short-prompt rate of cost map row '{copied.cost_map_key}'"
        if copied.matches_current_price
        else f"which cost map row '{copied.cost_map_key}' listed as its short-prompt rate in an earlier release"
    )
    replaced: Final = _joined(
        (field, rate)
        for field, rate in copied.long_context_cache_read_rates.items()
        if field not in copied.still_billed_long_context_rates
    )
    kept: Final = _joined(copied.still_billed_long_context_rates.items())
    billing: Final = tuple(
        sentence
        for sentence in (
            "Cache reads above the long-context threshold already bill at this stored price instead of the cost "
            f"map's {replaced}."
            if replaced
            else "",
            f"Cache reads above the long-context threshold still bill the long-context rate {kept}." if kept else "",
        )
        if sentence
    )
    return " ".join(
        (
            f"'{copied.model_name}' (id {copied.model_id}) stores cache_read_input_token_cost="
            f"{copied.cache_read_input_token_cost}, {source}.",
            *billing,
        )
    )


def warn_on_copied_cache_read_prices(
    deployments: Iterable[Deployment],
    catalog_row: CatalogLookup = loaded_catalog_row,
    billed_prices: BilledPricesLookup = runtime_billed_prices,
) -> tuple[CopiedCacheReadPrice, ...]:
    flagged: Final = copied_cache_read_prices(deployments, catalog_row, billed_prices)
    if not flagged:
        return flagged
    verbose_proxy_logger.warning(
        "\n".join(
            (
                f"Found {len(flagged)} DB model(s) whose cache read price matches a short-prompt cache read price "
                "from the cost map. Admin UI model edit pages before v1.116.0 saved that price whenever an admin "
                "edited another price, so each one may be a copy nobody set.",
                *(_describe(copied) for copied in flagged),
                "If nobody set a listed price on purpose, clear it with PATCH /model/<id>/update and the body "
                f"{CLEAR_COPIED_CACHE_READ_PRICE_BODY}, sent with the master key or a proxy admin key.",
            )
        )
    )
    return flagged
