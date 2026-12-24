import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.router import Deployment
from litellm.utils import ModelInfoLookupMiss, lookup_catalog_model_info

_LONG_CONTEXT_CACHE_READ_FIELD: Final = re.compile(r"cache_read_input_token_cost_above_\d+k_tokens")

CLEAR_COPIED_CACHE_READ_PRICE_BODY: Final = '{"litellm_params": {"cache_read_input_token_cost": null}}'


@dataclass(frozen=True, slots=True)
class CatalogRow:
    key: str
    entry: Mapping[str, object]


CatalogLookup: TypeAlias = Callable[[Deployment], CatalogRow | None]


@dataclass(frozen=True, slots=True)
class CopiedCacheReadPrice:
    model_id: str | None
    model_name: str
    cost_map_key: str
    cache_read_input_token_cost: float
    long_context_cache_read_rates: Mapping[str, float]


def loaded_catalog_row(deployment: Deployment) -> CatalogRow | None:
    info: Final = lookup_catalog_model_info(
        cost_map_backend_model(deployment),
        deployment.model_info.pricing_provider or deployment.litellm_params.custom_llm_provider,
    )
    if isinstance(info, ModelInfoLookupMiss):
        return None
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(info["key"])
    return None if entry is None else CatalogRow(key=info["key"], entry=entry)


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


def _copied_cache_read_price(deployment: Deployment, catalog_row: CatalogLookup) -> CopiedCacheReadPrice | None:
    stored: Final = deployment.litellm_params.cache_read_input_token_cost
    if not deployment.model_info.db_model or stored is None:
        return None
    row: Final = catalog_row(deployment)
    if row is None or row.entry.get("cache_read_input_token_cost") != stored:
        return None
    long_context: Final = _long_context_rates_other_than(row.entry, stored)
    if not long_context:
        return None
    return CopiedCacheReadPrice(
        model_id=deployment.model_info.id,
        model_name=deployment.model_info.team_public_model_name or deployment.model_name,
        cost_map_key=row.key,
        cache_read_input_token_cost=stored,
        long_context_cache_read_rates=long_context,
    )


def copied_cache_read_prices(
    deployments: Iterable[Deployment], catalog_row: CatalogLookup
) -> tuple[CopiedCacheReadPrice, ...]:
    found: Final = (_copied_cache_read_price(deployment, catalog_row) for deployment in deployments)
    return tuple(copied for copied in found if copied is not None)


def _describe(copied: CopiedCacheReadPrice) -> str:
    rates: Final = " and ".join(f"{field}={value}" for field, value in copied.long_context_cache_read_rates.items())
    return (
        f"'{copied.model_name}' (id {copied.model_id}) stores cache_read_input_token_cost="
        f"{copied.cache_read_input_token_cost}, the short-prompt rate of cost map row '{copied.cost_map_key}', "
        f"which lists {rates} for long prompts."
    )


def warn_on_copied_cache_read_prices(
    deployments: Iterable[Deployment], catalog_row: CatalogLookup = loaded_catalog_row
) -> tuple[CopiedCacheReadPrice, ...]:
    flagged: Final = copied_cache_read_prices(deployments, catalog_row)
    if not flagged:
        return flagged
    verbose_proxy_logger.warning(
        " ".join(
            (
                f"Found {len(flagged)} DB model(s) whose cache read price equals the cost map's short-prompt "
                "rate and may be a copy an older Admin UI saved.",
                *(_describe(copied) for copied in flagged),
                "Admin UI model edit pages before v1.116.0 saved the cost map's short-prompt cache read price "
                "whenever an admin edited another price. A cache read price set on a model now also bills cache "
                "reads above the long-context threshold, so those reads bill at the short-prompt rate. "
                "If nobody set the price on purpose, clear it with PATCH /model/<id>/update and the body "
                f"{CLEAR_COPIED_CACHE_READ_PRICE_BODY}, sent with the master key or a proxy admin key.",
            )
        )
    )
    return flagged
