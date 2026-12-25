"""Caps the cache read rates a custom-priced deployment inherits from the cost map at the rates its fresh tokens bill"""

import itertools
import re
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.cost.shared.batch_rates import BATCH_DISCOUNT
from litellm.cost.shared.rate_keys import SERVICE_TIER_COST_KEY_SUFFIXES

_INPUT_RATE: Final = "input_cost_per_token"
_BATCH_SUFFIX: Final = "_batches"
_TIERS: Final = "tiered_pricing"
_FRESH_RATE_OF_CACHE_READ: Final = (
    ("explicit_cache_read_input_token_cost", _INPUT_RATE),
    ("cache_read_input_audio_token_cost", "input_cost_per_audio_token"),
    ("cache_read_input_image_token_cost", "input_cost_per_image_token"),
    ("cache_read_input_token_cost", _INPUT_RATE),
)
_TOKEN_THRESHOLD: Final = re.compile(r"_above_\d+k?_tokens")
_RATE_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _rate_value(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _cache_read_and_fresh_rate(field: str) -> tuple[str, str] | None:
    return next(
        (
            (cache_read, fresh)
            for cache_read, fresh in _FRESH_RATE_OF_CACHE_READ
            if field == cache_read or field.startswith(f"{cache_read}_")
        ),
        None,
    )


def _is_standard_cache_read(field: str) -> bool:
    pair: Final = _cache_read_and_fresh_rate(field)
    return pair is not None and _TOKEN_THRESHOLD.sub("", field.removeprefix(pair[0])) == ""


def _service_tier_fallbacks(rates: Mapping[str, object]) -> Mapping[str, object]:
    """The standard cache read rates a service tier with a fresh rate of its own bills by falling back, written under the
    tier's fields, so capping a standard rate at the deployment's input price leaves that tier's cached tokens as
    they were"""
    priced_tiers: Final = tuple(
        suffix for suffix in SERVICE_TIER_COST_KEY_SUFFIXES if rates.get(f"{_INPUT_RATE}{suffix}") is not None
    )
    standard: Final = tuple(
        (field, value)
        for field, value in rates.items()
        if _is_standard_cache_read(field) and _rate_value(value) is not None
    )
    return {
        f"{field}{suffix}": value
        for (field, value), suffix in itertools.product(standard, priced_tiers)
        if rates.get(f"{field}{suffix}") is None
    }


def _fresh_rate(rates: Mapping[str, object], own_input: float, cache_read_field: str) -> float | None:
    """The rate a fresh token bills under the condition ``cache_read_field`` prices a cached one at (a prompt size,
    service tier, or batch), falling back the way the cost calculator does: a batch rate to the flat batch rate, any
    other rate to the same prompt size outside the tier, then to the tier's flat rate"""
    pair: Final = _cache_read_and_fresh_rate(cache_read_field)
    if pair is None:
        return None
    cache_read, fresh = pair
    condition: Final = cache_read_field.removeprefix(cache_read)
    threshold_match: Final = _TOKEN_THRESHOLD.match(condition)
    threshold: Final = "" if threshold_match is None else threshold_match.group(0)
    suffix: Final = condition.removeprefix(threshold)
    batch: Final = suffix == _BATCH_SUFFIX
    candidates: Final = (
        (f"{fresh}{condition}", f"{fresh}{_BATCH_SUFFIX}")
        if batch
        else (f"{fresh}{condition}", f"{fresh}{threshold}", f"{fresh}{suffix}", fresh)
    )
    flat: Final = own_input * BATCH_DISCOUNT if batch else own_input
    return next((rate for field in candidates if (rate := _rate_value(rates.get(field))) is not None), flat)


def _capped(field: str, value: object, rates: Mapping[str, object], own_input: float) -> object:
    rate: Final = _rate_value(value)
    fresh: Final = _fresh_rate(rates, own_input, field)
    if rate is None or fresh is None or rate <= fresh:
        return value
    return fresh


def _capped_tier(tier: Mapping[str, object], own: Mapping[str, object], own_input: float) -> Mapping[str, object]:
    tier_input: Final = _rate_value(tier.get(_INPUT_RATE))
    fresh_input: Final = own_input if tier_input is None else tier_input
    return {
        field: value if own.get(field) is not None else _capped(field, value, tier, fresh_input)
        for field, value in tier.items()
    }


def _capped_field(
    field: str, value: object, rates: Mapping[str, object], own: Mapping[str, object], own_input: float
) -> object:
    if own.get(field) is not None:
        return value
    if field != _TIERS:
        return _capped(field, value, rates, own_input)
    try:
        tiers: Final = _RATE_TIERS.validate_python(value)
    except ValueError:
        return value
    return [_capped_tier(tier, own, own_input) for tier in tiers]


def cache_reads_capped_at_fresh_rates(rates: Mapping[str, object], own: Mapping[str, object]) -> Mapping[str, object]:
    """``rates``, a deployment's billing row, with each cache read rate it inherited lowered to the rate a fresh token
    of the same request bills, when ``own``, the prices the deployment sets, holds a flat input price. A price the
    deployment sets stays as set"""
    own_input: Final = _rate_value(own.get(_INPUT_RATE))
    if own_input is None:
        return rates
    with_fallbacks: Final = {**rates, **_service_tier_fallbacks(rates)}
    return {
        field: _capped_field(field, value, with_fallbacks, own, own_input) for field, value in with_fallbacks.items()
    }
