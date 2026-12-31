import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm._logging import print_startup_warning
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy.management_helpers.copied_cache_read_price_history import LISTED_SHORT_PROMPT_CACHE_READ_PRICES
from litellm.proxy.management_helpers.model_runtime_pricing import runtime_pricing
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.router import Deployment
from litellm.utils import ModelInfoLookupMiss, lookup_catalog_model_info, potential_model_names_in_lookup_order

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")
_CACHE_READ_FIELD: Final = "cache_read_input_token_cost"
_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_TIER_RANGE: Final = TypeAdapter(tuple[object, ...])

CLEAR_COPIED_CACHE_READ_PRICE_BODY: Final = '{"litellm_params": {"cache_read_input_token_cost": null}}'
COPIED_CACHE_READ_PRICE_LOG_PREFIX: Final = "[copied cache read price]"

CopySource: TypeAlias = Literal["cost_map", "earlier_cost_map"]
RateKind: TypeAlias = Literal["short_prompt", "long_context", "tier"]


@dataclass(frozen=True, slots=True)
class CatalogRow:
    key: str
    entry: Mapping[str, object]
    listed_short_prompt_prices: Mapping[str, frozenset[float]]


CatalogLookup: TypeAlias = Callable[[Deployment], CatalogRow | None]
BilledPricesLookup: TypeAlias = Callable[[Deployment], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class CacheReadRate:
    kind: RateKind
    label: str
    listed: float
    still_billed: float | None


@dataclass(frozen=True, slots=True)
class CopiedCacheReadPrice:
    model_id: str | None
    model_name: str
    cost_map_key: str
    cache_read_input_token_cost: float
    source: CopySource
    listed_by: str
    rates: tuple[CacheReadRate, ...]


def _row_names(key: str) -> tuple[str, ...]:
    published: Final = model_cost_table.published().get(key)
    return published.names if isinstance(published, model_cost_table.AliasedCostEntry) else (key,)


def _own_names(model: str, provider: str | None) -> tuple[str, ...]:
    return (model,) if provider is None else potential_model_names_in_lookup_order(model, provider)


def catalog_row_as_of(
    now: Callable[[], datetime],
    listed_prices: Mapping[str, frozenset[float]] = LISTED_SHORT_PROMPT_CACHE_READ_PRICES,
) -> CatalogLookup:
    def catalog_row(deployment: Deployment) -> CatalogRow | None:
        model: Final = cost_map_backend_model(deployment)
        provider: Final = deployment.model_info.pricing_provider or deployment.litellm_params.custom_llm_provider
        info: Final = lookup_catalog_model_info(model, provider)
        if isinstance(info, ModelInfoLookupMiss):
            return None
        key: Final = info["key"]
        listed_entry: Final = GetModelCostMap.loaded_model_cost_map().get(key)
        if listed_entry is None:
            return None
        listed_price: Final = _rate(listed_entry.get(_CACHE_READ_FIELD))
        row_names: Final = frozenset(_row_names(key))
        own_names: Final = (
            name
            for name in _own_names(model, provider or info.get("litellm_provider"))
            if name in row_names and name != key
        )
        return CatalogRow(
            key=key,
            entry=model_cost_table.priced_as_of(listed_entry, now()),
            listed_short_prompt_prices=MappingProxyType(
                {
                    key: listed_prices.get(key, frozenset())
                    | (frozenset[float]() if listed_price is None else frozenset((listed_price,))),
                    **{name: listed_prices.get(name, frozenset()) for name in own_names},
                }
            ),
        )

    return catalog_row


loaded_catalog_row: Final = catalog_row_as_of(lambda: datetime.now(timezone.utc))


def runtime_billed_prices(deployment: Deployment) -> Mapping[str, object]:
    pricing: Final = runtime_pricing(
        model_id=deployment.model_info.id,
        litellm_params=deployment.litellm_params.model_dump(exclude_none=True),
        model_info=deployment.model_info.model_dump(exclude_none=True),
        find_deployment=None,
    )
    return MappingProxyType({price.field: price.value for price in pricing.prices})


def _rate(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _matches(stored: float, listed: float | None) -> bool:
    return listed is not None and (stored == listed or stored == listed * 1_000_000 / 1_000_000)


def _tiers(entry: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    tiers: Final = entry.get("tiered_pricing")
    return _TIERS.validate_python(tiers) if isinstance(tiers, (list, tuple)) else ()


def _tier_label(tier: Mapping[str, object]) -> str:
    bounds: Final = tier.get("range")
    limits: Final = _TIER_RANGE.validate_python(bounds) if isinstance(bounds, (list, tuple)) else ()
    span: Final = "-".join(format(limit, ".15g") for limit in (_rate(bound) for bound in limits) if limit is not None)
    return f"tiered_pricing {span} token tier {_CACHE_READ_FIELD}"


@dataclass(frozen=True, slots=True)
class _ListedRate:
    kind: RateKind
    label: str
    where: str | int
    value: float | None


def _listed_rates(entry: Mapping[str, object]) -> tuple[_ListedRate, ...]:
    flat: Final = _ListedRate("short_prompt", _CACHE_READ_FIELD, _CACHE_READ_FIELD, _rate(entry.get(_CACHE_READ_FIELD)))
    long_context: Final = tuple(
        _ListedRate("long_context", field, field, _rate(value))
        for field, value in entry.items()
        if _LONG_CONTEXT_CACHE_READ_FIELD.fullmatch(field)
    )
    tiers: Final = tuple(
        _ListedRate("tier", _tier_label(tier), index, _rate(tier.get(_CACHE_READ_FIELD)))
        for index, tier in enumerate(_tiers(entry))
    )
    return (flat, *long_context, *tiers)


def _billed_rate(billed: Mapping[str, object], where: str | int) -> float | None:
    if isinstance(where, str):
        return _rate(billed.get(where))
    tiers: Final = _tiers(billed)
    return _rate(tiers[where].get(_CACHE_READ_FIELD)) if where < len(tiers) else None


def _still_billed(billed: Mapping[str, object], where: str | int, stored: float) -> float | None:
    billed_value: Final = _billed_rate(billed, where)
    return billed_value if billed_value is not None and billed_value != stored else None


def _differing_rates(
    entry: Mapping[str, object], billed: Mapping[str, object], stored: float
) -> tuple[CacheReadRate, ...]:
    return tuple(
        CacheReadRate(
            kind=rate.kind, label=rate.label, listed=value, still_billed=_still_billed(billed, rate.where, stored)
        )
        for rate in _listed_rates(entry)
        if (value := rate.value) is not None and not _matches(stored, value)
    )


def _source(row: CatalogRow, stored: float) -> tuple[CopySource, str] | None:
    if _matches(stored, _rate(row.entry.get(_CACHE_READ_FIELD))):
        return "cost_map", row.key
    listed_by: Final = next(
        (
            name
            for name, prices in row.listed_short_prompt_prices.items()
            if any(_matches(stored, price) for price in prices)
        ),
        None,
    )
    return None if listed_by is None else ("earlier_cost_map", listed_by)


def _copied_cache_read_price(
    deployment: Deployment, catalog_row: CatalogLookup, billed_prices: BilledPricesLookup
) -> CopiedCacheReadPrice | None:
    stored: Final = deployment.litellm_params.cache_read_input_token_cost
    if not deployment.model_info.db_model or stored is None:
        return None
    if stored == deployment.litellm_params.input_cost_per_token:
        return None
    row: Final = catalog_row(deployment)
    if row is None:
        return None
    matched: Final = _source(row, stored)
    if matched is None:
        return None
    source, listed_by = matched
    rates: Final = _differing_rates(row.entry, billed_prices(deployment), stored)
    if not any(rate.still_billed is None for rate in rates):
        return None
    return CopiedCacheReadPrice(
        model_id=deployment.model_info.id,
        model_name=deployment.model_info.team_public_model_name or deployment.model_name,
        cost_map_key=row.key,
        cache_read_input_token_cost=stored,
        source=source,
        listed_by=listed_by,
        rates=rates,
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


_ONLY_RATE_BILLED: Final = "Its cache reads bill at this stored price instead of the cost map's current {rates}."
_ALREADY_BILLED: Final[Mapping[RateKind, str]] = MappingProxyType(
    {
        "short_prompt": "Short-prompt cache reads bill at this stored price instead of the cost map's current {rates}.",
        "long_context": "Cache reads above the long-context threshold already bill at this stored price instead of "
        "the cost map's {rates}.",
        "tier": "Cache reads in each tiered_pricing tier already bill at this stored price instead of the cost map's "
        "{rates}.",
    }
)
_STILL_BILLED: Final[Mapping[RateKind, str]] = MappingProxyType(
    {
        "short_prompt": "Short-prompt cache reads still bill {rates}.",
        "long_context": "Cache reads above the long-context threshold still bill the long-context rate {rates}.",
        "tier": "Cache reads in tiered_pricing still bill {rates}.",
    }
)


def _billing_sentences(copied: CopiedCacheReadPrice, kind: RateKind) -> tuple[str, ...]:
    of_kind: Final = tuple(rate for rate in copied.rates if rate.kind == kind)
    replaced: Final = " and ".join(f"{rate.label}={rate.listed}" for rate in of_kind if rate.still_billed is None)
    kept: Final = " and ".join(f"{rate.label}={rate.still_billed}" for rate in of_kind if rate.still_billed is not None)
    only_rate: Final = kind == "short_prompt" and len(of_kind) == len(copied.rates)
    already: Final = _ONLY_RATE_BILLED if only_rate else _ALREADY_BILLED[kind]
    return tuple(
        template.format(rates=rates) for template, rates in ((already, replaced), (_STILL_BILLED[kind], kept)) if rates
    )


def _origin(copied: CopiedCacheReadPrice) -> str:
    if copied.source == "cost_map":
        return f"which is the short-prompt cache read rate of cost map row '{copied.cost_map_key}'"
    resolves: Final = (
        "" if copied.listed_by == copied.cost_map_key else f", a name that now resolves to '{copied.cost_map_key}'"
    )
    return f"which cost map name '{copied.listed_by}' listed as its short-prompt cache read rate{resolves}"


def _describe(copied: CopiedCacheReadPrice) -> str:
    billing: Final = chain.from_iterable(
        _billing_sentences(copied, kind) for kind in ("short_prompt", "long_context", "tier")
    )
    return " ".join(
        (
            f"'{copied.model_name}' (id {copied.model_id}) stores cache_read_input_token_cost="
            f"{copied.cache_read_input_token_cost}, {_origin(copied)}.",
            *billing,
        )
    )


def _deployment(model: object) -> Deployment | None:
    try:
        return Deployment.model_validate(model)
    except ValidationError:
        return None


def registered_deployments(models: Iterable[object]) -> tuple[Deployment, ...]:
    validated: Final = (_deployment(model) for model in models)
    return tuple(deployment for deployment in validated if deployment is not None)


def warn_on_copied_cache_read_prices(
    deployments: Iterable[Deployment],
    catalog_row: CatalogLookup = loaded_catalog_row,
    billed_prices: BilledPricesLookup = runtime_billed_prices,
) -> tuple[CopiedCacheReadPrice, ...]:
    flagged: Final = copied_cache_read_prices(deployments, catalog_row, billed_prices)
    if not flagged:
        return flagged
    for line in (
        f"Found {len(flagged)} DB model(s) whose cache read price may be a copy of a cost map price that Admin UI "
        "model edit pages before v1.116.0 saved when an admin edited the model's Input Cost, and clearing it changes "
        "what the model bills. Each model is logged on its own line below.",
        *(_describe(copied) for copied in flagged),
        "If nobody set a listed price on purpose, clear it with PATCH /model/<id>/update and the body "
        f"{CLEAR_COPIED_CACHE_READ_PRICE_BODY}, sent with the master key or a proxy admin key.",
    ):
        print_startup_warning(f"{COPIED_CACHE_READ_PRICE_LOG_PREFIX} {line}")
    return flagged
