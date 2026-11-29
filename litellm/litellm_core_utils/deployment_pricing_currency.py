"""Deployment prices an administrator enters in USD, EUR or HUF with an explicit USD rate, normalized once into the USD
prices every cost and routing reader uses. The entered values stay on ``model_info.pricing_source`` for display and
edits and are never read to price a call. The administrator's rate is the only rate applied here: ECB reference rates
convert request-level price overrides and the Usage display, never deployment prices."""

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.ptu_pricing import CUSTOM_PRICING_FIELDS, SEARCH_CONTEXT_SIZES, zeroed_ptu_pricing
from litellm.types.utils import (
    ABOVE_THRESHOLD_COST_KEY_PATTERN,
    DEPLOYMENT_SCOPED_PRICING_FIELDS,
    CustomPricingLiteLLMParams,
    OffPeakPricing,
    is_server_derived_pricing_key,
)

PRICING_CURRENCY_KEY: Final = "pricing_currency"
USD_PER_CURRENCY_UNIT_KEY: Final = "usd_per_currency_unit"
PRICING_SOURCE_KEY: Final = "pricing_source"
MARKER_KEYS: Final = frozenset({PRICING_CURRENCY_KEY, USD_PER_CURRENCY_UNIT_KEY})
# Router-owned request metadata: the full USD price entry of the deployment a call was routed to, taken when the
# call was shaped, so later edits or reloads never change what an in-flight call is billed.
DEPLOYMENT_PRICE_ENTRY_METADATA: Final = "deployment_price_entry"


class PricingCurrency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    HUF = "HUF"


_TIERED_PRICING: Final = "tiered_pricing"
_OFF_PEAK_PRICING: Final = "off_peak_pricing"
_VIDEO_CLIP_PRICING: Final = "output_cost_per_video_clip"
_SEARCH_PRICE_TABLES: Final = frozenset({"search_context_cost_per_query", "search_queries_cost_per_query"})
_NESTED_PRICES: Final = frozenset({_TIERED_PRICING, _OFF_PEAK_PRICING, _VIDEO_CLIP_PRICING, *_SEARCH_PRICE_TABLES})
_SCALAR_PRICES: Final = (CUSTOM_PRICING_FIELDS - _NESTED_PRICES) | {"cost_per_ptu_per_hour"}
_LITELLM_PARAMS_PRICES: Final = frozenset(CustomPricingLiteLLMParams.model_fields)
_OFF_PEAK_SETTINGS: Final = frozenset({"hours_utc", "windows", "weekday_timezone"})
_OFF_PEAK_RATES: Final = frozenset(OffPeakPricing.__annotations__) - _OFF_PEAK_SETTINGS
_TIER_BOUNDS: Final = frozenset({"range", "max_results_range"})
_PRICE_LIKE_NAME: Final = re.compile(r"(?:^|_)cost(?:_|$)")
# Reaches a double's smallest subnormal (about 4.9e-324) and keeps a string such as "1e999999999" from being expanded
# or multiplied. Whether a price fits is decided on its USD value after conversion, and a rate by _usable_rate.
_MAX_DECIMAL_EXPONENT: Final = 324
_MAX_NUMBER_TEXT: Final = 64
_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_EMPTY: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class PricingCurrencyError:
    kind: Literal[
        "unsupported_currency",
        "invalid_rate",
        "conflicting_currency",
        "conflicting_price",
        "invalid_price",
        "out_of_range",
        "unsupported_field",
        "missing_prices",
        "currency_required",
        "invalid_source",
    ]
    message: str


class PricingSource(BaseModel):
    """What the administrator entered, per section, and the rate that turned it into the deployment's USD prices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: PricingCurrency
    usd_per_currency_unit: str
    litellm_params: Mapping[str, object]
    model_info: Mapping[str, object]
    revision: str


@dataclass(frozen=True, slots=True)
class DeploymentPricing:
    litellm_params: Mapping[str, object]
    model_info: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class PricingEdit:
    """The prices an edit stores. Every key in ``replaced`` leaves both sections before the USD values are written,
    except a deployment-scoped field (``off_peak_pricing``) in litellm_params, an ignored extra kept as sent, and
    ``source`` is the record that replaces the stored one (None drops it)."""

    replaced: frozenset[str]
    litellm_params: Mapping[str, object]
    model_info: Mapping[str, object]
    source: PricingSource | None


@dataclass(frozen=True, slots=True)
class _Record:
    litellm_params: Mapping[str, object]
    model_info: Mapping[str, object]

    def keys(self) -> frozenset[str]:
        return frozenset({*self.litellm_params, *self.model_info})


def is_price_key(key: str) -> bool:
    return key in _NESTED_PRICES or key in _SCALAR_PRICES or ABOVE_THRESHOLD_COST_KEY_PATTERN.search(key) is not None


def _unsupported_price_key(key: str) -> bool:
    return _PRICE_LIKE_NAME.search(key) is not None and not is_price_key(key)


def pricing_source(model_info: Mapping[str, object]) -> PricingSource | None:
    raw: Final = model_info.get(PRICING_SOURCE_KEY)
    if raw is None:
        return None
    try:
        return PricingSource.model_validate(raw)
    except ValidationError:
        return None


def detached_price_entry(entry: Mapping[str, object]) -> Mapping[str, object]:
    """A deep copy of a price entry, without the currency record, that no later edit of the source can reach."""
    return MappingProxyType({key: _plain(value) for key, value in entry.items() if key != PRICING_SOURCE_KEY})


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str | Decimal):
        return None
    text: Final = str(value).strip()
    if len(text) > _MAX_NUMBER_TEXT:
        return None
    try:
        parsed: Final = Decimal(text)
    except InvalidOperation:
        return None
    if not parsed.is_finite():
        return None
    return parsed if parsed.is_zero() or abs(parsed.adjusted()) <= _MAX_DECIMAL_EXPONENT else None


def _usd(field: str, value: object, rate: Decimal) -> float | PricingCurrencyError:
    amount: Final = _decimal(value)
    if amount is None or amount < 0:
        return PricingCurrencyError(
            "invalid_price", f"{field} must be a finite, non-negative number in range, got {value!r}"
        )
    with localcontext() as context:
        context.prec = 40
        product: Final = amount * rate
    usd: Final = float(product)
    if not math.isfinite(usd) or (amount > 0 and usd == 0.0):
        return PricingCurrencyError("out_of_range", f"{field} ({value!r}) cannot be represented as a USD price")
    return usd


def _first_error(values: Iterable[object]) -> PricingCurrencyError | None:
    return next((value for value in values if isinstance(value, PricingCurrencyError)), None)


def _converted_table(
    field: str, value: object, rate: Decimal, is_rate: Callable[[str], bool], kept: frozenset[str]
) -> Mapping[str, object] | PricingCurrencyError:
    """A price table with its rate entries in USD and its settings (bounds, schedules) as they were."""
    if not isinstance(value, Mapping):
        return PricingCurrencyError("invalid_price", f"{field} must be an object, got {value!r}")
    table: Final = _STR_MAPPING.validate_python(value)
    unsupported: Final = next(
        (key for key in table if key not in kept and not is_rate(key) and _PRICE_LIKE_NAME.search(key)), None
    )
    if unsupported is not None:
        return PricingCurrencyError("unsupported_field", f"{field}.{unsupported} has no supported currency conversion")
    converted: Final = {
        key: _usd(f"{field}.{key}", entry, rate) if entry is not None and key not in kept and is_rate(key) else entry
        for key, entry in table.items()
    }
    return _first_error(converted.values()) or converted


def _is_scalar_price(key: str) -> bool:
    return key in _SCALAR_PRICES or ABOVE_THRESHOLD_COST_KEY_PATTERN.search(key) is not None


def _any_label(_: str) -> bool:
    return True


def _is_off_peak_rate(key: str) -> bool:
    return key in _OFF_PEAK_RATES


def _is_search_size(key: str) -> bool:
    return key in SEARCH_CONTEXT_SIZES


def _converted_tiers(value: object, rate: Decimal) -> object:
    if isinstance(value, str) or not isinstance(value, Sequence):
        return PricingCurrencyError("invalid_price", f"{_TIERED_PRICING} must be a list of tiers, got {value!r}")
    tiers: Final = tuple(
        _converted_table(f"{_TIERED_PRICING}[{index}]", tier, rate, _is_scalar_price, _TIER_BOUNDS)
        for index, tier in enumerate(_ITEMS.validate_python(value))
    )
    return _first_error(tiers) or list(tiers)


def _converted_clip_rates(value: object, rate: Decimal) -> object:
    if not isinstance(value, Mapping):
        return PricingCurrencyError("invalid_price", f"{_VIDEO_CLIP_PRICING} must be an object, got {value!r}")
    converted: Final = {
        duration: _converted_table(f"{_VIDEO_CLIP_PRICING}.{duration}", resolutions, rate, _any_label, frozenset())
        for duration, resolutions in _STR_MAPPING.validate_python(value).items()
    }
    return _first_error(converted.values()) or converted


def _is_table(value: object) -> bool:
    return isinstance(value, Mapping)


def _converted(field: str, value: object, rate: Decimal) -> object:
    if field == _TIERED_PRICING:
        return _converted_tiers(value, rate)
    if field == _OFF_PEAK_PRICING:
        return _converted_table(field, value, rate, _is_off_peak_rate, _OFF_PEAK_SETTINGS)
    if field == _VIDEO_CLIP_PRICING:
        return _converted_clip_rates(value, rate)
    if field in _SEARCH_PRICE_TABLES and _is_table(value):
        return _converted_table(field, value, rate, _is_search_size, frozenset())
    return _usd(field, value, rate)


def _is_json_container(value: object) -> bool:
    return isinstance(value, Mapping | list | tuple)


def _plain(value: object) -> object:
    """``value`` as JSON reads it back, so stored and freshly converted prices compare equal: each mapping a new dict,
    each list or tuple a new list, any other value kept as it is. An explicit stack walks the containers, so nesting
    costs no Python frames, and a container inside itself is refused, as JSON refuses it."""
    pending: Final = list[tuple[object, dict[str, object] | list[object], frozenset[int]]]()

    def copied(entry: object, ancestors: frozenset[int]) -> object:
        if not _is_json_container(entry):
            return entry
        if id(entry) in ancestors:
            raise ValueError("a price value contains itself")
        target: Final = dict[str, object]() if _is_table(entry) else list[object]()
        pending.append((entry, target, ancestors | {id(entry)}))
        return target

    root: Final = copied(value, frozenset())
    while pending:
        source, target, ancestors = pending.pop()
        if isinstance(target, dict):
            entries = _STR_MAPPING.validate_python(source).items()
            target.update({key: copied(entry, ancestors) for key, entry in entries})
        else:
            target.extend(copied(entry, ancestors) for entry in _ITEMS.validate_python(source))
    return root


def _same(left: object, right: object) -> bool:
    return _plain(left) == _plain(right)


def _plain_mapping(section: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: _plain(value) for key, value in section.items()})


def _revision(currency: PricingCurrency, rate: str, record: _Record) -> str:
    canonical: Final = json.dumps(
        {
            "currency": currency.value,
            "rate": rate,
            "litellm_params": _plain(record.litellm_params),
            "model_info": _plain(record.model_info),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _usable_rate(rate: Decimal) -> bool:
    """A rate above 0 whose double is finite and above 0: the rates the dashboard's number field accepts, so an API
    rate is never one the dashboard cannot show or send back."""
    as_double: Final = float(rate)
    return rate > 0 and math.isfinite(as_double) and as_double > 0


def canonical_rate(rate: Decimal) -> str:
    """``rate`` written exactly, without the rounding of ``Decimal.normalize``: plain digits when they fit the
    accepted text length, else the shortest exponent form. Every accepted rate's form fits that length, since it is
    never longer than the plain digits, or the digits and exponent, the rate was written with."""
    sign, digits, exponent = rate.as_tuple()
    significant: Final = "".join(map(str, digits)).rstrip("0") or "0"
    exact: Final = Decimal(f"{'-' if sign else ''}{significant}E{int(exponent) + len(digits) - len(significant)}")
    plain: Final = format(exact, "f")
    if len(plain) <= _MAX_NUMBER_TEXT:
        return plain
    return min((str(exact), f"{significant}E{exact.as_tuple().exponent}"), key=len)


def _source(currency: PricingCurrency, rate: Decimal, record: _Record) -> PricingSource:
    rate_text: Final = canonical_rate(rate)
    return PricingSource(
        currency=currency,
        usd_per_currency_unit=rate_text,
        litellm_params=_plain_mapping(record.litellm_params),
        model_info=_plain_mapping(record.model_info),
        revision=_revision(currency, rate_text, record),
    )


def _section_marker(
    section: Mapping[str, object], inherited: tuple[PricingCurrency, Decimal] | None
) -> tuple[PricingCurrency, Decimal] | PricingCurrencyError | None:
    raw_currency: Final = section.get(PRICING_CURRENCY_KEY)
    raw_rate: Final = section.get(USD_PER_CURRENCY_UNIT_KEY)
    if raw_currency is None and raw_rate is None:
        return None
    currency: Final = raw_currency if raw_currency is not None else None if inherited is None else inherited[0]
    if not isinstance(currency, str) or currency not in PricingCurrency.__members__:
        supported: Final = ", ".join(member.value for member in PricingCurrency)
        return PricingCurrencyError("unsupported_currency", f"{PRICING_CURRENCY_KEY} must be one of {supported}")
    declared: Final = PricingCurrency(currency)
    if raw_rate is None:
        if declared is PricingCurrency.USD:
            return declared, Decimal(1)
        if inherited is not None and inherited[0] is declared:
            return inherited
        return PricingCurrencyError(
            "invalid_rate", f"{USD_PER_CURRENCY_UNIT_KEY} is required for {declared.value} prices"
        )
    rate: Final = _decimal(raw_rate)
    if rate is None or not _usable_rate(rate):
        return PricingCurrencyError(
            "invalid_rate",
            f"{USD_PER_CURRENCY_UNIT_KEY} must be a number above 0 that a double holds, from 5e-324 to "
            f"1.7976931348623157e308, got {raw_rate!r}",
        )
    if declared is PricingCurrency.USD and rate != 1:
        return PricingCurrencyError("invalid_rate", f"{USD_PER_CURRENCY_UNIT_KEY} must be 1 for USD prices")
    return declared, rate


def declared_marker(
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    inherited: tuple[PricingCurrency, Decimal] | None = None,
) -> tuple[PricingCurrency, Decimal] | PricingCurrencyError | None:
    """The currency and rate declared in either section, which must agree when both declare. ``inherited`` is the
    stored currency and rate of an edit's deployment: a new rate alone keeps the currency, and the stored currency
    alone keeps the rate. A new deployment has none."""
    in_params: Final = _section_marker(litellm_params, inherited)
    in_info: Final = _section_marker(model_info, inherited)
    if isinstance(in_params, PricingCurrencyError):
        return in_params
    if isinstance(in_info, PricingCurrencyError):
        return in_info
    if in_params is not None and in_info is not None and in_params != in_info:
        return PricingCurrencyError(
            "conflicting_currency", "litellm_params and model_info declare different currencies or rates"
        )
    return in_params or in_info


def _every_key(_: str) -> bool:
    return True


def _no_key(_: str) -> bool:
    return False


def _marks(section: Mapping[str, object]) -> bool:
    return any(section.get(key) is not None for key in MARKER_KEYS)


def _not_display_derived(key: str) -> bool:
    return not is_server_derived_pricing_key(key)


def _model_info_declares(model_info: Mapping[str, object], derived_are_echoes: bool) -> Callable[[str], bool]:
    """An API body's model_info carries the prices ``/model/info`` filled in for display. Those are entries only
    beside a model_info marker; model_info's own fields (off-peak, PTU) always are."""
    if not derived_are_echoes or _marks(model_info):
        return _every_key
    return _not_display_derived


def _declared_prices(
    section: Mapping[str, object], declares: Callable[[str], bool]
) -> Mapping[str, object] | PricingCurrencyError:
    unsupported: Final = next(
        (key for key, value in section.items() if value is not None and _unsupported_price_key(key)), None
    )
    if unsupported is not None:
        return PricingCurrencyError("unsupported_field", f"{unsupported} has no supported currency conversion")
    return MappingProxyType(
        {key: value for key, value in section.items() if value is not None and is_price_key(key) and declares(key)}
    )


def _record(params: Mapping[str, object], info: Mapping[str, object]) -> _Record | PricingCurrencyError:
    """The entries per section, without the model_info copies ``Deployment`` mirrors from litellm_params."""
    conflict: Final = next(
        (key for key, value in info.items() if key in params and not _same(value, params[key])), None
    )
    if conflict is not None:
        return PricingCurrencyError(
            "conflicting_price", f"{conflict} is set to different values in litellm_params and model_info"
        )
    return _Record(params, MappingProxyType({key: value for key, value in info.items() if key not in params}))


def _usd_sections(rate: Decimal, record: _Record) -> DeploymentPricing | PricingCurrencyError:
    """The record in USD. Custom pricing fields live on litellm_params, which every price reader checks first, and
    model_info keeps only the prices that have no litellm_params field (off-peak, PTU, threshold rows)."""
    params: Final = {key: _converted(key, value, rate) for key, value in record.litellm_params.items()}
    info: Final = {key: _converted(key, value, rate) for key, value in record.model_info.items()}
    error: Final = _first_error((*params.values(), *info.values()))
    if error is not None:
        return error
    return DeploymentPricing(
        MappingProxyType({**params, **{k: v for k, v in info.items() if k in _LITELLM_PARAMS_PRICES}}),
        MappingProxyType({k: v for k, v in info.items() if k not in _LITELLM_PARAMS_PRICES}),
    )


def _effective(key: str, params: Mapping[str, object], info: Mapping[str, object]) -> object:
    value: Final = None if key in DEPLOYMENT_SCOPED_PRICING_FIELDS else params.get(key)
    return value if value is not None else info.get(key)


def _params_prices(section: Mapping[str, object]) -> Mapping[str, object]:
    """A litellm_params-shaped section without the deployment-scoped pricing fields (``off_peak_pricing``), which are
    priced from model_info only: one sent in litellm_params is an accepted extra that pricing ignores, so it is
    neither converted, recorded nor compared."""
    return MappingProxyType(
        {key: value for key, value in section.items() if key not in DEPLOYMENT_SCOPED_PRICING_FIELDS}
    )


def _coherent(source: PricingSource, params: Mapping[str, object], info: Mapping[str, object]) -> bool:
    """Whether converting the record again gives exactly the USD prices it describes, wherever the API moved them and
    whatever ``Deployment`` mirrored, and the zeros a deployment's reserved capacity writes over it while PTU cost
    attribution applies. Prices outside the record are plain USD prices and stay as they are."""
    rate: Final = _decimal(source.usd_per_currency_unit)
    record: Final = _Record(source.litellm_params, source.model_info)
    if rate is None or not _usable_rate(rate):
        return False
    if source.revision != _revision(source.currency, source.usd_per_currency_unit, record):
        return False
    expected: Final = _usd_sections(rate, record)
    if isinstance(expected, PricingCurrencyError):
        return False
    zeroed: Final[Mapping[str, object]] = zeroed_ptu_pricing(info, params) or _EMPTY
    return all(
        _same(_effective(key, params, info), value)
        or (key in zeroed and _same(_effective(key, params, info), zeroed[key]))
        for key, value in {**expected.model_info, **expected.litellm_params}.items()
    )


def _without(section: Mapping[str, object], keys: Iterable[str]) -> Mapping[str, object]:
    dropped: Final = frozenset(keys)
    return MappingProxyType({key: value for key, value in section.items() if key not in dropped})


def _checked_source(
    params: Mapping[str, object], info: Mapping[str, object]
) -> DeploymentPricing | PricingCurrencyError:
    if info.get(PRICING_SOURCE_KEY) is None:
        return DeploymentPricing(params, info)
    source: Final = pricing_source(info)
    if source is None or not _coherent(source, params, info):
        return PricingCurrencyError(
            "invalid_source",
            f"model_info.{PRICING_SOURCE_KEY} does not describe this deployment's prices. Send the prices again with "
            f"{PRICING_CURRENCY_KEY} and {USD_PER_CURRENCY_UNIT_KEY}, or leave {PRICING_SOURCE_KEY} out",
        )
    return DeploymentPricing(params, info)


def normalize_deployment_pricing(
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    *,
    derived_are_echoes: bool = False,
) -> DeploymentPricing | PricingCurrencyError:
    """A deployment that declares a currency comes back with every declared price in USD, its markers removed and a
    fresh ``pricing_source``. Without a marker the sections come back as given (the same objects), once any
    ``pricing_source`` is checked to still describe the USD prices beside it."""
    marker: Final = declared_marker(litellm_params, model_info)
    if isinstance(marker, PricingCurrencyError):
        return marker
    if marker is None:
        return _checked_source(litellm_params, model_info)
    currency, rate = marker
    param_prices: Final = _declared_prices(_params_prices(litellm_params), _every_key)
    if isinstance(param_prices, PricingCurrencyError):
        return param_prices
    info_prices: Final = _declared_prices(model_info, _model_info_declares(model_info, derived_are_echoes))
    if isinstance(info_prices, PricingCurrencyError):
        return info_prices
    record: Final = _record(param_prices, info_prices)
    if isinstance(record, PricingCurrencyError):
        return record
    usd: Final = _usd_sections(rate, record)
    if isinstance(usd, PricingCurrencyError):
        return usd
    params_out: Final = MappingProxyType({**_without(litellm_params, MARKER_KEYS), **usd.litellm_params})
    info_base: Final = _without(
        model_info, (*MARKER_KEYS, PRICING_SOURCE_KEY, *info_prices, *(param_prices.keys() & model_info.keys()))
    )
    if not record.keys():
        return DeploymentPricing(params_out, info_base)
    source: Final = _source(currency, rate, record)
    info_out: Final = {**info_base, **usd.model_info, PRICING_SOURCE_KEY: source.model_dump(mode="json")}
    return DeploymentPricing(params_out, MappingProxyType(info_out))


def _stored_rate(source: PricingSource) -> tuple[PricingCurrency, Decimal] | None:
    rate: Final = _decimal(source.usd_per_currency_unit)
    return None if rate is None or rate <= 0 else (source.currency, rate)


def _kept_record(record: _Record, dropped: frozenset[str]) -> _Record:
    return _Record(_without(record.litellm_params, dropped), _without(record.model_info, dropped))


def _unmarked_edit(
    stored: PricingSource,
    stored_params: Mapping[str, object],
    stored_info: Mapping[str, object],
    patch: _Record,
    cleared: frozenset[str],
) -> PricingEdit | PricingCurrencyError | None:
    """An edit without a marker on a deployment with a currency record. Prices it sends unchanged (a read response
    sent back) leave everything as it is, and an explicit null still clears a price and its entry. A changed price
    is refused rather than read as USD or as the stored currency, since the request does not say which it is."""
    changed: Final = sorted(
        key
        for key, value in {**patch.model_info, **patch.litellm_params}.items()
        if not _same(value, _effective(key, stored_params, stored_info))
    )
    if changed:
        return PricingCurrencyError(
            "currency_required",
            f"{', '.join(changed)} changed on a deployment priced in {stored.currency.value}. "
            f"Send {PRICING_CURRENCY_KEY} "
            f"with the new prices in that currency ({USD_PER_CURRENCY_UNIT_KEY} too if the rate changes), or "
            f"{PRICING_CURRENCY_KEY}: null to keep the prices in USD from now on",
        )
    if not cleared:
        return None
    kept: Final = _kept_record(_Record(stored.litellm_params, stored.model_info), cleared)
    rate: Final = _decimal(stored.usd_per_currency_unit)
    if rate is None:
        return PricingCurrencyError("invalid_source", f"the stored {USD_PER_CURRENCY_UNIT_KEY} is not a usable rate")
    return PricingEdit(cleared, _EMPTY, _EMPTY, _source(stored.currency, rate, kept) if kept.keys() else None)


def _unmarked_model_info_changes(
    patch_info: Mapping[str, object], stored_params: Mapping[str, object], stored_info: Mapping[str, object]
) -> tuple[str, ...]:
    """model_info's own prices (off-peak, PTU) an edit changes without a model_info marker. Prices ``/model/info``
    fills in for display are read-back values, never changes."""
    if _marks(patch_info):
        return ()
    return tuple(
        sorted(
            key
            for key, value in patch_info.items()
            if value is not None
            and is_price_key(key)
            and _not_display_derived(key)
            and not _same(value, _effective(key, stored_params, stored_info))
        )
    )


def _sent_prices(
    patch_params: Mapping[str, object], patch_info: Mapping[str, object]
) -> _Record | PricingCurrencyError:
    """The prices an edit sends with a value. An edit's model_info is the read response sent back, USD prices
    included, so its prices are entered values only beside a model_info marker."""
    sent_params: Final = _declared_prices(_params_prices(patch_params), _every_key)
    if isinstance(sent_params, PricingCurrencyError):
        return sent_params
    sent_info: Final = _declared_prices(patch_info, _every_key if _marks(patch_info) else _no_key)
    if isinstance(sent_info, PricingCurrencyError):
        return sent_info
    return _record(sent_params, sent_info)


def _validated_patch(
    patch_params: Mapping[str, object],
    patch_info: Mapping[str, object],
    stored_params: Mapping[str, object],
    stored_info: Mapping[str, object],
) -> _Record | PricingCurrencyError:
    """The prices an edit sends, refused when a model_info price changes without saying its currency."""
    patch: Final = _sent_prices(patch_params, patch_info)
    if isinstance(patch, PricingCurrencyError):
        return patch
    unmarked_info: Final = _unmarked_model_info_changes(patch_info, stored_params, stored_info)
    if unmarked_info:
        return PricingCurrencyError(
            "currency_required",
            f"model_info.{', model_info.'.join(unmarked_info)} changed without {PRICING_CURRENCY_KEY} in model_info, "
            f"so its unit is unknown. Send {PRICING_CURRENCY_KEY} and {USD_PER_CURRENCY_UNIT_KEY} in model_info with "
            "the new value in that currency",
        )
    return patch


def edited_pricing(
    stored_params: Mapping[str, object],
    stored_info: Mapping[str, object],
    patch_params: Mapping[str, object],
    patch_info: Mapping[str, object],
    *,
    cleared: frozenset[str],
    opts_out: bool,
) -> PricingEdit | PricingCurrencyError | None:
    """How a partial edit changes the prices of a deployment with a currency record, or of one the edit opts in.
    None leaves the edit to the plain USD merge, which is all a deployment without a record and without a marker gets.

    - With a marker (a currency and rate, or a new rate alone, which keeps the stored currency), every price sent is a
      value in that currency. Recorded entries the edit leaves alone are converted again at the declared rate, and a
      new currency needs every recorded entry sent again or cleared.
    - Without one, prices sent back unchanged and explicit nulls behave as on any deployment, and a changed price
      needs a marker.
    - ``opts_out`` (an explicit null currency) drops the record and keeps the USD prices as they stand."""
    stored_source: Final = pricing_source(stored_info)
    stored_marker: Final = None if stored_source is None else _stored_rate(stored_source)
    marker: Final = declared_marker(patch_params, patch_info, inherited=stored_marker)
    if isinstance(marker, PricingCurrencyError):
        return marker
    every_cleared: Final = frozenset(key for key in cleared if is_price_key(key))
    if marker is None:
        if stored_source is None:
            return None
        if opts_out:
            return PricingEdit(frozenset(), _EMPTY, _EMPTY, None)
        unmarked: Final = _validated_patch(patch_params, patch_info, stored_params, stored_info)
        if isinstance(unmarked, PricingCurrencyError):
            return unmarked
        return _unmarked_edit(stored_source, stored_params, stored_info, unmarked, every_cleared)
    patch: Final = _validated_patch(patch_params, patch_info, stored_params, stored_info)
    if isinstance(patch, PricingCurrencyError):
        return patch
    currency, rate = marker
    stored_record: Final = (
        _Record(_EMPTY, _EMPTY)
        if stored_source is None
        else _Record(stored_source.litellm_params, stored_source.model_info)
    )
    resent: Final = patch.keys() | every_cleared
    if stored_source is not None and stored_source.currency != currency:
        missing: Final = sorted(stored_record.keys() - resent)
        if missing:
            return PricingCurrencyError(
                "missing_prices",
                f"changing the currency to {currency.value} needs a new value, or null, for {', '.join(missing)}",
            )
    base: Final = _kept_record(stored_record, resent)
    record: Final = _Record(
        MappingProxyType({**_without(base.litellm_params, patch.model_info), **patch.litellm_params}),
        MappingProxyType({**_without(base.model_info, patch.litellm_params), **patch.model_info}),
    )
    usd: Final = _usd_sections(rate, record)
    if isinstance(usd, PricingCurrencyError):
        return usd
    return PricingEdit(
        stored_record.keys() | resent,
        usd.litellm_params,
        usd.model_info,
        _source(currency, rate, record) if record.keys() else None,
    )
