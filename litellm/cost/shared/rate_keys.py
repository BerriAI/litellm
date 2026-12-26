import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal

from litellm._logging import verbose_logger
from litellm.types.utils import (
    ABOVE_THRESHOLD_COST_KEY_PATTERN,
    CustomPricingLiteLLMParams,
    ModelInfo,
    ModelInfoBase,
    ServiceTier,
)

_DEPLOYMENT_PRICING_KEYS: Final[frozenset[str]] = frozenset(CustomPricingLiteLLMParams.model_fields)


_BASE_CACHE_WRITE_RATE_KEY: Final = "cache_creation_input_token_cost"
FLAT_CACHE_RATE_KEYS: Final = ("cache_read_input_token_cost", _BASE_CACHE_WRITE_RATE_KEY)
_TOKEN_THRESHOLD: Final = re.compile(r"_above_\d+k?_tokens")


def is_threshold_variant_of_set_cache_rate(key: str, model_info: Mapping[str, object]) -> bool:
    return (
        key.startswith(FLAT_CACHE_RATE_KEYS)
        and ABOVE_THRESHOLD_COST_KEY_PATTERN.search(key) is not None
        and model_info.get(_TOKEN_THRESHOLD.sub("", key, count=1)) is not None
    )


def without_cache_thresholds_the_entry_replaces(
    row: Mapping[str, object], entry: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        key: value
        for key, value in row.items()
        if entry.get(key) is not None or not is_threshold_variant_of_set_cache_rate(key, entry)
    }


_CACHE_WRITE_RATE_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "5m": _BASE_CACHE_WRITE_RATE_KEY,
        "30m": _BASE_CACHE_WRITE_RATE_KEY,
        "1hr": "cache_creation_input_token_cost_above_1hr",
        "12hr": "cache_creation_input_token_cost_above_12hr",
    }
)


_TTL_PRICED_CACHE_WRITE_RATE_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {ttl: key for ttl, key in _CACHE_WRITE_RATE_KEYS.items() if key != _BASE_CACHE_WRITE_RATE_KEY}
)


# Pre-resolved service-tier cost-key suffixes (e.g. "_priority"). Used per
# request in the cost-calc path, so the f-strings are built once here instead
# of being rebuilt for every model_info key on every call. Longest-first so a
# substring match resolves "_ultrafast" before "_fast".
_SERVICE_TIER_SUFFIXES: Final[tuple[str, ...]] = tuple(
    sorted((f"_{st.value}" for st in ServiceTier), key=len, reverse=True)
)


_SERVICE_TIER_TO_COST_KEY_SUFFIX: Final[Mapping[str, str]] = MappingProxyType(
    {
        ServiceTier.FLEX.value: ServiceTier.FLEX.value,
        ServiceTier.BALANCED.value: ServiceTier.BALANCED.value,
        ServiceTier.PRIORITY.value: ServiceTier.PRIORITY.value,
        ServiceTier.FAST.value: ServiceTier.PRIORITY.value,
        ServiceTier.ULTRAFAST.value: ServiceTier.ULTRAFAST.value,
    }
)


SERVICE_TIER_COST_KEY_SUFFIXES: Final[tuple[str, ...]] = tuple(
    sorted(frozenset(f"_{suffix}" for suffix in _SERVICE_TIER_TO_COST_KEY_SUFFIX.values()))
)


_INCLUSIVE_THRESHOLD_PROVIDERS: Final = frozenset({"xai"})


_BATCH_KEY_SUFFIX: Final = "_batches"


_BATCH_RATE_PREFIXES: Final = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
    "cache_read_input_image_token_cost",
    "cache_creation_input_token_cost",
)


_BATCH_TIER_PREFIXES: Final = (*_BATCH_RATE_PREFIXES, *_TTL_PRICED_CACHE_WRITE_RATE_KEYS.values())


_BATCH_TIER_KEY: Final = re.compile(rf"^({'|'.join(_BATCH_TIER_PREFIXES)})_above_(\d+k?)_tokens{_BATCH_KEY_SUFFIX}$")


_NON_STANDARD_THRESHOLD_SUFFIXES: Final = (*_SERVICE_TIER_SUFFIXES, _BATCH_KEY_SUFFIX)


def is_above_128k(tokens: float) -> bool:
    if tokens > 128000:
        return True
    return False


_is_above_128k = is_above_128k


def select_cost_metric_for_model(
    model_info: ModelInfoBase,
) -> Literal["cost_per_character", "cost_per_token"]:
    """
    Select 'cost_per_character' if model_info has 'input_cost_per_character'
    Select 'cost_per_token' if model_info has 'input_cost_per_token'
    """
    if model_info.get("input_cost_per_character") is not None:
        return "cost_per_character"
    elif model_info.get("input_cost_per_token") is not None:
        return "cost_per_token"
    else:
        raise ValueError(
            f"Model {model_info['key']} does not have 'input_cost_per_character' or 'input_cost_per_token'"
        )


def get_service_tier_cost_key(base_key: str, service_tier: str | None) -> str:
    """
    Get the appropriate cost key based on service tier.

    Args:
        base_key: The base cost key (e.g., "input_cost_per_token")
        service_tier: The service tier ("flex", "balanced", "priority", "fast", "ultrafast", or None for standard)

    Returns:
        str: The cost key to use (e.g., "input_cost_per_token_flex" or "input_cost_per_token")
    """
    if service_tier is None:
        return base_key

    suffix: Final = _SERVICE_TIER_TO_COST_KEY_SUFFIX.get(service_tier.lower())
    if suffix is None:
        return base_key

    return f"{base_key}_{suffix}"


_get_service_tier_cost_key = get_service_tier_cost_key


@dataclass(frozen=True, slots=True)
class BatchCostRates:
    input: float | None
    output: float | None
    cache_read: float | None
    cache_creation: float | None
    cache_creation_rates_by_ttl: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    cache_read_image: float | None = None


def get_cost_per_unit(model_info: ModelInfo, cost_key: str, default_value: float | None = 0.0) -> float | None:
    # Sometimes the cost per unit is a string (e.g.: If a value like "3e-7" was read from the config.yaml)
    cost_per_unit: Final = model_info.get(cost_key)
    if isinstance(cost_per_unit, float):
        return cost_per_unit
    if isinstance(cost_per_unit, int):
        return float(cost_per_unit)
    if isinstance(cost_per_unit, str):
        try:
            return float(cost_per_unit)
        except ValueError:
            verbose_logger.exception(
                "litellm.cost.shared.utils.py::calculate_cost_per_component(): Exception occured - %s\nDefaulting to 0.0",
                cost_per_unit,
            )

    # If the service tier key doesn't exist or is None, try to fall back to the standard key
    if cost_per_unit is None:
        # Check if any service tier suffix exists in the cost key
        for suffix in _SERVICE_TIER_SUFFIXES:
            if suffix in cost_key:
                # Extract the base key by removing the matched suffix
                base_key = cost_key.replace(suffix, "")
                fallback_cost = model_info.get(base_key)
                if isinstance(fallback_cost, float):
                    return fallback_cost
                if isinstance(fallback_cost, int):
                    return float(fallback_cost)
                if isinstance(fallback_cost, str):
                    try:
                        return float(fallback_cost)
                    except ValueError:
                        verbose_logger.exception(
                            "litellm.cost.shared.utils.py::get_cost_per_unit(): Exception occured - %s\nDefaulting to 0.0",
                            fallback_cost,
                        )
                break  # Only try the first matching suffix

    return default_value


_get_cost_per_unit = get_cost_per_unit


def deployment_pricing(model_info: ModelInfo | None) -> ModelInfo | None:
    """The prices a deployment sets itself, as floats; None when it sets none that parse."""
    if model_info is None:
        return None
    priced_keys: Final = tuple(key for key in _DEPLOYMENT_PRICING_KEYS if model_info.get(key) is not None)
    pricing: Final = MappingProxyType(
        {
            key: price
            for key in priced_keys
            if (price := get_cost_per_unit(model_info, key, default_value=None)) is not None
        }
    )
    if not pricing:
        return None
    return pricing  # pyright: ignore[reportReturnType]  # a read-only subset of ModelInfo pricing keys, values validated above
