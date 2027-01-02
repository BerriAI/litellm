"""Caps the cache read rates a custom-priced deployment inherits from the cost map at the rates its fresh tokens bill"""

import functools
import itertools
import math
import re
from collections.abc import Mapping
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm.cost.shared.batch_rates import BATCH_DISCOUNT, batch_text_rates
from litellm.cost.shared.billed_usage import call_context
from litellm.cost.shared.rate_keys import SERVICE_TIER_COST_KEY_SUFFIXES
from litellm.rust_bridge._rust import RustPrices, RustQuote

_INPUT_RATE: Final = "input_cost_per_token"
_CACHE_READ: Final = "cache_read_input_token_cost"
_EXPLICIT_CACHE_READ: Final = "explicit_cache_read_input_token_cost"
_BATCH_SUFFIX: Final = "_batches"
_DECISIONS_SUFFIX: Final = "_decisions"
_TIERS: Final = "tiered_pricing"
_OFF_PEAK: Final = "off_peak_pricing"
_TIME_WINDOWS: Final = (_OFF_PEAK, "scheduled_pricing")
_ONLINE_TEXT_CACHE_READS: Final = (_EXPLICIT_CACHE_READ, _CACHE_READ)
_FRESH_RATE_OF_CACHE_READ: Final = (
    (_EXPLICIT_CACHE_READ, _INPUT_RATE),
    ("cache_read_input_audio_token_cost", "input_cost_per_audio_token"),
    ("cache_read_input_image_token_cost", "input_cost_per_image_token"),
    (_CACHE_READ, _INPUT_RATE),
)
_TOKEN_THRESHOLD: Final = re.compile(r"_above_(\d+)(k?)_tokens")
_RATE_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_RATE_WINDOW: Final = TypeAdapter(Mapping[str, object])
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


@functools.cache
def _cache_read_and_fresh_rate(field: str) -> tuple[str, str] | None:
    return next(
        (
            (cache_read, fresh)
            for cache_read, fresh in _FRESH_RATE_OF_CACHE_READ
            if field == cache_read or field.startswith(f"{cache_read}_")
        ),
        None,
    )


def is_cache_read_rate(field: str) -> bool:
    """Whether ``field`` prices a cached token, of any modality, prompt size, service tier, or batch"""
    return _cache_read_and_fresh_rate(field) is not None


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


def _marked(value: object) -> object:
    """A price no inherited field can hold, so a cell whose quote moves with it is billed from the field it replaced"""
    rate: Final = _rate_value(value)
    return value if rate is None else rate * 2 + 1


def _above(rate: float, fresh: float) -> bool:
    return fresh >= 0 and rate > fresh * (1 + _FLOAT_SLACK)


def _capped_rate(rate: float, fresh: float) -> float:
    return fresh if _above(rate, fresh) else rate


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
    contexts: Final = {
        tier: call_context(tier.removeprefix("_") or None, None, None, None) for tier in {tier for _, tier in cells}
    }
    return {(band, tier): prices.quote(_band_floor(band) + 1, contexts[tier]) for band, tier in cells}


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
    own_marked: Final = (
        _quotes({k: _marked(v) if k in own_fields else v for k, v in rates.items()}, provider, cells)
        if own_fields
        else billed
    )
    inherited: Final = tuple(
        cell for cell in cells if _quoted_rate(billed[cell], cache_read) == _quoted_rate(own_marked[cell], cache_read)
    )
    fresh: Final = {
        cell: _quoted_fresh_rate(rates, f"{cache_read}{cell[0]}{cell[1]}", billed[cell]) for cell in inherited
    }
    if not any(_above(_quoted_rate(billed[cell], cache_read), fresh[cell]) for cell in inherited):
        return {}
    return {
        f"{cache_read}{band}{tier}": _capped_rate(_quoted_rate(billed[(band, tier)], cache_read), fresh[(band, tier)])
        for band, tier in inherited
    }


def _quoted_fresh_rate(rates: Mapping[str, object], cache_read_field: str, quote: RustQuote) -> float:
    """The fresh rate ``quote`` bills beside ``cache_read_field``, or, where it bills none, the negative rate ``rates``
    sets there, which the biller quotes as unpriced, so a negative price in force leaves the cached rate as it is on
    every surface. A positive rate another prompt band or tier bills there caps the cached rate"""
    if quote.input > 0:
        return quote.input
    row_rate: Final = _fresh_rate(rates, _rate_value(rates.get(_INPUT_RATE)) or 0.0, cache_read_field)
    return row_rate if row_rate is not None and row_rate < 0 else quote.input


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


def _is_batch_text_cache_read(field: str) -> bool:
    return (
        field.startswith(_CACHE_READ)
        and field.endswith(_BATCH_SUFFIX)
        and _TOKEN_THRESHOLD.sub("", field.removeprefix(_CACHE_READ).removesuffix(_BATCH_SUFFIX)) == ""
    )


def _batch_bands(rates: Mapping[str, object]) -> tuple[str, ...]:
    """The base band and every prompt band a text input or cache read rate of ``rates`` names, batch or real-time"""
    priced: Final = (field for field in rates if field.startswith((_INPUT_RATE, _CACHE_READ)))
    return tuple(
        sorted(
            {"", *(match.group(0) for field in priced if (match := _TOKEN_THRESHOLD.search(field)) is not None)},
            key=_band_floor,
        )
    )


def _batch_quotes(
    rates: Mapping[str, object], provider: str | None, bands: tuple[str, ...]
) -> Mapping[str, tuple[float | None, float | None]]:
    return {band: batch_text_rates(rates, _band_floor(band) + 1, provider) for band in bands}


def _capped_batch(billed: tuple[float | None, float | None], inherited: bool) -> float | None:
    fresh, cached = billed
    if cached is None or fresh is None or not inherited:
        return cached
    return _capped_rate(cached, fresh)


def _pinned_batch_cache_reads(
    rates: Mapping[str, object], own: Mapping[str, object], provider: str | None
) -> Mapping[str, object] | None:
    """The text cache read rate a batch bills in every prompt band, as the batch cost calculator bills it, lowered to that
    band's batch input rate where it bills above it and the deployment did not set the price in force there. Every band
    gets its own field once one is lowered, since a field added for one band moves the band a longer prompt reads. None
    for a row with a tier table or a time window, which the per-field cap handles"""
    if rates.get(_TIERS) is not None or any(rates.get(window) is not None for window in _TIME_WINDOWS):
        return None
    bands: Final = _batch_bands(rates)
    billed: Final = _batch_quotes(rates, provider, bands)
    own_fields: Final = frozenset(field for field in rates if field.startswith(_CACHE_READ) and _set_by(own, field))
    own_marked: Final = (
        _batch_quotes({k: _marked(v) if k in own_fields else v for k, v in rates.items()}, provider, bands)
        if own_fields
        else billed
    )
    capped: Final = {band: _capped_batch(billed[band], billed[band][1] == own_marked[band][1]) for band in bands}
    if all(capped[band] == billed[band][1] for band in bands):
        return {}
    return {f"{_CACHE_READ}{band}{_BATCH_SUFFIX}": rate for band, rate in capped.items() if rate is not None}


def _with_capped_off_peak_window(rates: Mapping[str, object], own: Mapping[str, object]) -> Mapping[str, object]:
    """``rates`` with the off-peak window the deployment sets billing cached tokens at no more than the window's
    input rate, when the window sets an input rate and no cache read rate, so its cached tokens would fall back to an
    inherited standard cache read rate above it"""
    if own.get(_OFF_PEAK) is None:
        return rates
    try:
        window: Final = _RATE_WINDOW.validate_python(rates.get(_OFF_PEAK))
    except ValueError:
        return rates
    window_input: Final = _rate_value(window.get(_INPUT_RATE))
    standard: Final = _rate_value(rates.get(_CACHE_READ))
    if window_input is None or standard is None or window.get(_CACHE_READ) is not None:
        return rates
    if own.get(_CACHE_READ) is not None or not _above(standard, window_input):
        return rates
    return {
        **rates,
        _OFF_PEAK: {
            **window,
            _CACHE_READ: window_input,
            **_window_explicit_cache_read(window, rates, own, window_input),
        },
    }


def _window_explicit_cache_read(
    window: Mapping[str, object], rates: Mapping[str, object], own: Mapping[str, object], window_input: float
) -> Mapping[str, object]:
    """The explicit cache read rate an off-peak window keeps once it gets an implicit one, since the biller reads a
    window's implicit rate for explicit cache reads it does not price, which would replace a listed explicit rate"""
    listed: Final = _rate_value(rates.get(_EXPLICIT_CACHE_READ))
    if listed is None or window.get(_EXPLICIT_CACHE_READ) is not None:
        return {}
    return {
        _EXPLICIT_CACHE_READ: listed
        if own.get(_EXPLICIT_CACHE_READ) is not None
        else _capped_rate(listed, window_input)
    }


def _fresh_rate_candidates(cache_read_field: str) -> tuple[tuple[str, ...], bool] | None:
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
    return (
        tuple(
            f"{rate}{fallback}" for rate, fallback in itertools.product(dict.fromkeys((fresh, _INPUT_RATE)), conditions)
        ),
        batch,
    )


def fresh_rate_fields(cache_read_field: str) -> tuple[str, ...]:
    """The fields a fresh token's rate is read from under the condition ``cache_read_field`` prices a cached one at (a
    prompt size, service tier, or batch), most specific first, falling back the way the cost calculator does: a batch
    rate to the flat batch rate, any other rate to the same prompt size outside the tier, then to the tier's flat rate,
    and an audio or image rate to the text rate of the same condition"""
    candidates: Final = _fresh_rate_candidates(cache_read_field)
    return () if candidates is None else candidates[0]


def _fresh_rate(rates: Mapping[str, object], flat_input: float, cache_read_field: str) -> float | None:
    candidates: Final = _fresh_rate_candidates(cache_read_field)
    if candidates is None:
        return None
    fields, batch = candidates
    flat: Final = flat_input * BATCH_DISCOUNT if batch else flat_input
    return next((rate for field in fields if (rate := _rate_value(rates.get(field))) is not None), flat)


def _capped(field: str, value: object, rates: Mapping[str, object], flat_input: float) -> object:
    return _fresh_rate(rates, flat_input, field) if _lowers(field, value, rates, flat_input) else value


def _capped_tier(tier: Mapping[str, object], own: Mapping[str, object], flat_input: float) -> Mapping[str, object]:
    tier_input: Final = _rate_value(tier.get(_INPUT_RATE))
    fresh_input: Final = flat_input if tier_input is None else tier_input
    return {
        field: value if own.get(field) is not None else _capped(field, value, tier, fresh_input)
        for field, value in tier.items()
    }


def _set_by(own: Mapping[str, object], field: str) -> bool:
    """Whether ``own`` sets ``field``, or, for a batch or Decisions rate, the real-time price it is read for or that
    meter's flat cache read price, since those rates of a price the deployment sets are the price's own, whichever row
    they were read from"""
    if own.get(field) is not None:
        return True
    real_time: Final = field.removesuffix(_BATCH_SUFFIX).removesuffix(_DECISIONS_SUFFIX)
    pair: Final = _cache_read_and_fresh_rate(real_time)
    if real_time == field or pair is None:
        return False
    return own.get(real_time) is not None or own.get(pair[0]) is not None


def _capped_field(
    field: str, value: object, rates: Mapping[str, object], own: Mapping[str, object], flat_input: float
) -> object:
    if _set_by(own, field):
        return value
    if field != _TIERS:
        return _capped(field, value, rates, flat_input) if is_cache_read_rate(field) else value
    try:
        tiers: Final = _RATE_TIERS.validate_python(value)
    except ValueError:
        return value
    return [_capped_tier(tier, own, flat_input) for tier in tiers]


def cache_reads_capped_at_fresh_rates(
    rates: Mapping[str, object], own: Mapping[str, object], provider: str | None, *, batches: bool = True
) -> Mapping[str, object]:
    """``rates``, a billing row, with each cache read rate that ``own``, the prices the deployment or call sets, leaves
    unset lowered to the rate a fresh token of the same request bills, once ``own`` sets an input token rate of any
    prompt size, service tier, or batch. A price ``own`` sets stays as set. ``batches`` False leaves batch rates to the
    per-field cap, for a single call's entry, which never bills a batch"""
    windowed: Final = _with_capped_off_peak_window(rates, own)
    sets_an_input_rate: Final = any(field.startswith(_INPUT_RATE) and value is not None for field, value in own.items())
    flat_input: Final = _rate_value(windowed.get(_INPUT_RATE))
    if not sets_an_input_rate or flat_input is None:
        return windowed
    pinned: Final = _pinned_online_cache_reads(windowed, own, provider)
    pinned_batch: Final = _pinned_batch_cache_reads(windowed, own, provider) if batches else None
    with_fallbacks: Final = {
        **windowed,
        **_service_tier_fallbacks(windowed, flat_input),
        **(pinned or {}),
        **(pinned_batch or {}),
    }
    return {
        field: value
        if _pinned_here(field, pinned is not None, pinned_batch is not None)
        else _capped_field(field, value, with_fallbacks, own, flat_input)
        for field, value in with_fallbacks.items()
    }


def _pinned_here(field: str, online_pinned: bool, batch_pinned: bool) -> bool:
    if _is_online_text_cache_read(field):
        return online_pinned
    return batch_pinned and _is_batch_text_cache_read(field)
