"""Caps the cache read rates a custom-priced deployment inherits from the cost map at the rates its fresh tokens bill"""

import itertools
import math
import re
from collections.abc import Mapping
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm.cost.shared.batch_rates import BATCH_DISCOUNT
from litellm.cost.shared.billed_usage import call_context
from litellm.cost.shared.rate_keys import SERVICE_TIER_COST_KEY_SUFFIXES
from litellm.rust_bridge._rust import RustPrices, RustQuote

_INPUT_RATE: Final = "input_cost_per_token"
_CACHE_READ: Final = "cache_read_input_token_cost"
_EXPLICIT_CACHE_READ: Final = "explicit_cache_read_input_token_cost"
_BATCH_SUFFIX: Final = "_batches"
_DECISIONS_SUFFIX: Final = "_decisions"
_TIERS: Final = "tiered_pricing"
_TIME_WINDOWS: Final = ("off_peak_pricing", "scheduled_pricing")
_ONLINE_TEXT_CACHE_READS: Final = (_EXPLICIT_CACHE_READ, _CACHE_READ)
_FRESH_RATE_OF_CACHE_READ: Final = (
    (_EXPLICIT_CACHE_READ, _INPUT_RATE),
    ("cache_read_input_audio_token_cost", "input_cost_per_audio_token"),
    ("cache_read_input_image_token_cost", "input_cost_per_image_token"),
    (_CACHE_READ, _INPUT_RATE),
)
_TOKEN_THRESHOLD: Final = re.compile(r"_above_(\d+)(k?)_tokens")
_RATE_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_FLOAT_SLACK: Final = 1e-9

_Cell: TypeAlias = tuple[str, str]


def _rate_value(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        rate: Final = float(value)
    except ValueError:
        return None
    return rate if math.isfinite(rate) else None


def _cache_read_and_fresh_rate(field: str) -> tuple[str, str] | None:
    return next(
        (
            (cache_read, fresh)
            for cache_read, fresh in _FRESH_RATE_OF_CACHE_READ
            if field == cache_read or field.startswith(f"{cache_read}_")
        ),
        None,
    )


def _is_online_text_cache_read(field: str) -> bool:
    pair: Final = _cache_read_and_fresh_rate(field)
    return (
        pair is not None
        and pair[0] in _ONLINE_TEXT_CACHE_READS
        and not field.endswith((_BATCH_SUFFIX, _DECISIONS_SUFFIX))
    )


def _is_standard_cache_read(field: str) -> bool:
    pair: Final = _cache_read_and_fresh_rate(field)
    return pair is not None and _TOKEN_THRESHOLD.sub("", field.removeprefix(pair[0])) == ""


def _above(rate: float, fresh: float) -> bool:
    return rate > fresh * (1 + _FLOAT_SLACK)


def _band_floor(band: str) -> int:
    match: Final = _TOKEN_THRESHOLD.fullmatch(band)
    if match is None:
        return 0
    return int(match.group(1)) * (1000 if match.group(2) else 1)


def _cells(rates: Mapping[str, object]) -> tuple[_Cell, ...]:
    """Each prompt band and service tier the input and cache read rates of ``rates`` tell apart"""
    priced: Final = tuple(
        field
        for field in rates
        if field.startswith((_INPUT_RATE, *_ONLINE_TEXT_CACHE_READS))
        and not field.endswith((_BATCH_SUFFIX, _DECISIONS_SUFFIX))
    )
    bands: Final = sorted(
        {"", *(match.group(0) for field in priced if (match := _TOKEN_THRESHOLD.search(field)) is not None)},
        key=_band_floor,
    )
    tiers: Final = (
        "",
        *(suffix for suffix in SERVICE_TIER_COST_KEY_SUFFIXES if any(field.endswith(suffix) for field in priced)),
    )
    return tuple(itertools.product(bands, tiers))


def _quotes(rates: Mapping[str, object], provider: str | None, cells: tuple[_Cell, ...]) -> Mapping[_Cell, RustQuote]:
    prices: Final = RustPrices(rates, provider)
    return {
        (band, tier): prices.quote(
            _band_floor(band) + 1, call_context(tier.removeprefix("_") or None, None, None, None)
        )
        for band, tier in cells
    }


def _quoted_rate(quote: RustQuote, cache_read: str) -> float:
    return quote.explicit_cache_read if cache_read == _EXPLICIT_CACHE_READ else quote.cache_read


def _pinned_online_cache_reads(
    rates: Mapping[str, object], own: Mapping[str, object], provider: str | None
) -> Mapping[str, object] | None:
    """The text cache read rate of every prompt band and service tier, as the cost calculator bills it, lowered to that
    band and tier's fresh rate where it bills above it and the deployment did not set the price in force there. Every
    band and tier gets its own field, since one inherited field can stand in for several of them at different fresh
    rates. None for a row with a tier table or a time window, which the per-field cap handles"""
    if rates.get(_TIERS) is not None or any(rates.get(window) is not None for window in _TIME_WINDOWS):
        return None
    cells: Final = _cells(rates)
    billed: Final = _quotes(rates, provider, cells)
    return dict(
        itertools.chain.from_iterable(
            _pinned_meter(rates, own, provider, cells, billed, cache_read).items()
            for cache_read in _ONLINE_TEXT_CACHE_READS
        )
    )


def _pinned_meter(
    rates: Mapping[str, object],
    own: Mapping[str, object],
    provider: str | None,
    cells: tuple[_Cell, ...],
    billed: Mapping[_Cell, RustQuote],
    cache_read: str,
) -> Mapping[str, object]:
    if not any(_is_online_text_cache_read(field) and field.startswith(cache_read) for field in rates):
        return {}
    own_fields: Final = frozenset(field for field in own if field.startswith(cache_read) and own.get(field) is not None)
    inherited_billed: Final = (
        _quotes({k: v for k, v in rates.items() if k not in own_fields}, provider, cells) if own_fields else billed
    )
    inherited: Final = tuple(
        cell
        for cell in cells
        if _quoted_rate(billed[cell], cache_read) == _quoted_rate(inherited_billed[cell], cache_read)
    )
    if not any(_above(_quoted_rate(billed[cell], cache_read), billed[cell].input) for cell in inherited):
        return {}
    return {
        f"{cache_read}{band}{tier}": min(_quoted_rate(billed[(band, tier)], cache_read), billed[(band, tier)].input)
        for band, tier in inherited
    }


def _lowers(field: str, value: object, rates: Mapping[str, object], flat_input: float) -> bool:
    rate: Final = _rate_value(value)
    fresh: Final = _fresh_rate(rates, flat_input, field)
    return rate is not None and fresh is not None and _above(rate, fresh)


def _service_tier_fallbacks(rates: Mapping[str, object], flat_input: float) -> Mapping[str, object]:
    """The standard cached audio and image rates a service tier with a fresh rate of its own bills by falling back,
    written under the tier's fields before the standard rate is capped, so that tier's cached tokens stay as they
    were"""
    priced_tiers: Final = tuple(
        suffix for suffix in SERVICE_TIER_COST_KEY_SUFFIXES if rates.get(f"{_INPUT_RATE}{suffix}") is not None
    )
    capped_standard: Final = tuple(
        (field, value)
        for field, value in rates.items()
        if _is_standard_cache_read(field)
        and not _is_online_text_cache_read(field)
        and _lowers(field, value, rates, flat_input)
    )
    return {
        f"{field}{suffix}": value
        for (field, value), suffix in itertools.product(capped_standard, priced_tiers)
        if rates.get(f"{field}{suffix}") is None
    }


def _batch_fallback(rates: Mapping[str, object]) -> Mapping[str, object]:
    """The standard cache read rate a batch bills beside a batch input rate when no batch cache read rate is set,
    written under the batch field where it bills above that batch input rate, so it can be capped there while
    real-time cached tokens keep it"""
    batch_cache_read: Final = f"{_CACHE_READ}{_BATCH_SUFFIX}"
    batch_input: Final = _rate_value(rates.get(f"{_INPUT_RATE}{_BATCH_SUFFIX}"))
    standard: Final = _rate_value(rates.get(_CACHE_READ))
    if rates.get(batch_cache_read) is not None or batch_input is None or standard is None:
        return {}
    if not _above(standard, batch_input):
        return {}
    return {batch_cache_read: rates[_CACHE_READ]}


def _fresh_rate(rates: Mapping[str, object], flat_input: float, cache_read_field: str) -> float | None:
    """The rate a fresh token bills under the condition ``cache_read_field`` prices a cached one at (a prompt size,
    service tier, or batch), falling back the way the cost calculator does: a batch rate to the flat batch rate, any
    other rate to the same prompt size outside the tier, then to the tier's flat rate, and an audio or image rate to
    the text rate of the same condition"""
    pair: Final = _cache_read_and_fresh_rate(cache_read_field)
    if pair is None:
        return None
    cache_read, fresh = pair
    condition: Final = cache_read_field.removeprefix(cache_read)
    threshold_match: Final = _TOKEN_THRESHOLD.match(condition)
    threshold: Final = "" if threshold_match is None else threshold_match.group(0)
    suffix: Final = condition.removeprefix(threshold)
    batch: Final = suffix == _BATCH_SUFFIX
    conditions: Final = (condition, _BATCH_SUFFIX) if batch else (condition, threshold, suffix, "")
    candidates: Final = tuple(
        f"{rate}{fallback}" for rate, fallback in itertools.product(dict.fromkeys((fresh, _INPUT_RATE)), conditions)
    )
    flat: Final = flat_input * BATCH_DISCOUNT if batch else flat_input
    return next((rate for field in candidates if (rate := _rate_value(rates.get(field))) is not None), flat)


def _capped(field: str, value: object, rates: Mapping[str, object], flat_input: float) -> object:
    return _fresh_rate(rates, flat_input, field) if _lowers(field, value, rates, flat_input) else value


def _capped_tier(tier: Mapping[str, object], own: Mapping[str, object], flat_input: float) -> Mapping[str, object]:
    tier_input: Final = _rate_value(tier.get(_INPUT_RATE))
    fresh_input: Final = flat_input if tier_input is None else tier_input
    return {
        field: value if own.get(field) is not None else _capped(field, value, tier, fresh_input)
        for field, value in tier.items()
    }


def _capped_field(
    field: str, value: object, rates: Mapping[str, object], own: Mapping[str, object], flat_input: float
) -> object:
    if own.get(field) is not None:
        return value
    if field != _TIERS:
        return _capped(field, value, rates, flat_input)
    try:
        tiers: Final = _RATE_TIERS.validate_python(value)
    except ValueError:
        return value
    return [_capped_tier(tier, own, flat_input) for tier in tiers]


def cache_reads_capped_at_fresh_rates(
    rates: Mapping[str, object], own: Mapping[str, object], provider: str | None
) -> Mapping[str, object]:
    """``rates``, a billing row, with each cache read rate that ``own``, the prices the deployment or call sets, leaves
    unset lowered to the rate a fresh token of the same request bills, once ``own`` sets an input token rate of any
    prompt size, service tier, or batch. A price ``own`` sets stays as set"""
    sets_an_input_rate: Final = any(field.startswith(_INPUT_RATE) and value is not None for field, value in own.items())
    flat_input: Final = _rate_value(rates.get(_INPUT_RATE))
    if not sets_an_input_rate or flat_input is None:
        return rates
    pinned: Final = _pinned_online_cache_reads(rates, own, provider)
    with_fallbacks: Final = {
        **rates,
        **_service_tier_fallbacks(rates, flat_input),
        **_batch_fallback(rates),
        **(pinned or {}),
    }
    return {
        field: value
        if pinned is not None and _is_online_text_cache_read(field)
        else _capped_field(field, value, with_fallbacks, own, flat_input)
        for field, value in with_fallbacks.items()
    }
