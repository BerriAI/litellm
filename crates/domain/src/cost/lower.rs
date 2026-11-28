//! Lowers one price-catalog entry into `Prices` (spec §6.4 field mapping, §8.8).
//!
//! Only pricing fields are read. Malformed pricing is an error, never a silent default: a bad
//! number, a negative price, an unknown block key, a broken tier ladder or two spellings of one
//! price with different values all fail the whole entry.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

use jiff::civil::Weekday;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::Deserialize;
use serde_json::{Map, Number, Value};

use crate::cost::key::PriceKey;
use crate::cost::meter::{Feature, InputUnit, Meter, OutputUnit, TokenKind};
use crate::cost::price::{
    Adjustments, Band, BandEdge, Billing, CacheReadFallback, FreePeriod, FreeRequests, OffPeak,
    OffPeakRates, Price, Prices, TextUnit, TierScope, Uplift, WallClock, WebSearchUnit, When,
};
use crate::cost::schedule::{Schedule, UtcWindow, Window, parse_weekday, weekday_from_iso};
use crate::money::UnitPrice;
use crate::usage::{GuardrailUnitName, SearchTier};

const TIERED_PRICING: &str = "tiered_pricing";
const OFF_PEAK_PRICING: &str = "off_peak_pricing";
const SEARCH_CONTEXT: &str = "search_context_cost_per_query";
const GUARDRAIL: &str = "guardrail_cost_per_unit";
const SEARCH_FREE_REQUESTS: &str = "search_free_requests";
const WEB_SEARCH_BILLING_UNIT: &str = "web_search_billing_unit";

/// Pricing-looking keys that lowering reads outside the flat key grammar.
const CONSUMED_KEYS: [&str; 9] = [
    TIERED_PRICING,
    OFF_PEAK_PRICING,
    SEARCH_CONTEXT,
    GUARDRAIL,
    SEARCH_FREE_REQUESTS,
    WEB_SEARCH_BILLING_UNIT,
    Uplift::ALL[0].catalog_key(),
    Uplift::ALL[1].catalog_key(),
    Uplift::ALL[2].catalog_key(),
];

/// A key containing one of these is pricing; one outside the mapping is reported, not priced.
const PRICING_MARKERS: [&str; 5] = ["cost", "pricing", "uplift", "billing_unit", "free_requests"];

/// Divisor of the per-1k catalog fields; stored rates are per single unit.
const PER_THOUSAND: Decimal = Decimal::from_parts(1, 0, 0, false, 3);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PriceError {
    #[error("`{field}` is not a valid decimal number")]
    InvalidNumber { field: String },
    #[error("`{field}` has an invalid shape")]
    InvalidShape { field: String },
    #[error("`{field}` is a negative price")]
    NegativePrice { field: String },
    #[error("`{field}` is a price the entry's mode never bills")]
    UnbilledPrice { field: String },
    #[error("`{field}` conflicts with another spelling of the same price")]
    ConflictingPrice { field: String },
}

/// Pricing-looking keys of the entry that the mapping table does not cover.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoweringReport {
    pub unrecognized_pricing: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredEntry {
    pub prices: Prices,
    pub adjustments: Adjustments,
    pub report: LoweringReport,
}

/// One rate with the field that spelled it, for error messages.
struct Sourced {
    price: Price,
    rate: UnitPrice,
    field: String,
}

fn shape(field: &str) -> PriceError {
    PriceError::InvalidShape {
        field: field.to_owned(),
    }
}

fn invalid_number(field: &str) -> PriceError {
    PriceError::InvalidNumber {
        field: field.to_owned(),
    }
}

fn decimal(field: &str, n: &Number) -> Result<Decimal, PriceError> {
    let text = n.to_string();
    Decimal::from_str_exact(&text)
        .or_else(|_| Decimal::from_scientific(&text))
        .map_err(|_| invalid_number(field))
}

/// Parses a catalog price literal exactly, without going through `f64`.
pub fn parse_price(field: &str, n: &Number) -> Result<UnitPrice, PriceError> {
    UnitPrice::new(decimal(field, n)?).map_err(|_| PriceError::NegativePrice {
        field: field.to_owned(),
    })
}

fn present<'a>(entry: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    entry.get(key).filter(|value| !value.is_null())
}

fn non_null(fields: &Map<String, Value>) -> impl Iterator<Item = (&String, &Value)> {
    fields.iter().filter(|(_, value)| !value.is_null())
}

fn object_block<'a>(
    entry: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a Map<String, Value>>, PriceError> {
    present(entry, key)
        .map(|value| value.as_object().ok_or_else(|| shape(key)))
        .transpose()
}

fn string_attr<'a>(
    entry: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, PriceError> {
    present(entry, key)
        .map(|value| value.as_str().ok_or_else(|| shape(key)))
        .transpose()
}

/// Prices the catalog has no field for: only an override can name them.
fn is_override_only(meter: &Meter) -> bool {
    matches!(
        meter,
        Meter::Feature(Feature::TrainingToken | Feature::SandboxSecond | Feature::SandboxSession)
    )
}

fn is_per_thousand(meter: &Meter) -> bool {
    matches!(
        meter,
        Meter::Feature(
            Feature::FileSearchCall | Feature::ComputerUseTokenIn | Feature::ComputerUseTokenOut
        )
    )
}

fn rate_of(field: &str, meter: &Meter, value: &Value) -> Result<UnitPrice, PriceError> {
    let number = value.as_number().ok_or_else(|| shape(field))?;
    let rate = parse_price(field, number)?;
    if !is_per_thousand(meter) {
        return Ok(rate);
    }
    rate.scaled(PER_THOUSAND).or(Err(invalid_number(field)))
}

fn flat_price(field: &str, key: &PriceKey, value: &Value) -> Result<Sourced, PriceError> {
    let (channel, when) = key.channel_and_when();
    Ok(Sourced {
        price: Price {
            meter: key.meter.clone(),
            channel,
            when,
        },
        rate: rate_of(field, &key.meter, value)?,
        field: field.to_owned(),
    })
}

fn online_price(field: &str, meter: Meter, value: &Value) -> Result<Sourced, PriceError> {
    Ok(Sourced {
        rate: rate_of(field, &meter, value)?,
        price: Price::online(meter, When::default()),
        field: field.to_owned(),
    })
}

/// Lowers the pricing fields of a catalog entry; capabilities and other fields are not read. The
/// catalog has no field for the training token price: one that appears is reported unrecognised.
pub fn lower_entry(entry: &Map<String, Value>) -> Result<LoweredEntry, PriceError> {
    lower(entry, false)
}

/// Lowers an override entry by the rules of [`lower_entry`], except that it may price what the
/// catalog has no field for (the training token price).
pub fn lower_override_entry(entry: &Map<String, Value>) -> Result<LoweredEntry, PriceError> {
    lower(entry, true)
}

fn lower(entry: &Map<String, Value>, overrides: bool) -> Result<LoweredEntry, PriceError> {
    let mut sourced = Vec::new();
    let mut report = LoweringReport::default();
    for (key, value) in non_null(entry) {
        let parsed = PriceKey::parse(key);
        if let Some(price_key) = parsed
            .as_ref()
            .filter(|price_key| overrides || !is_override_only(&price_key.meter))
        {
            sourced.push(flat_price(key, price_key, value)?);
        } else if parsed.is_some()
            || (PRICING_MARKERS.iter().any(|marker| key.contains(marker))
                && !CONSUMED_KEYS.contains(&key.as_str()))
        {
            report.unrecognized_pricing.insert(key.clone());
        }
    }
    sourced.extend(tier_prices(entry)?);
    sourced.extend(block_prices(entry, SEARCH_CONTEXT, search_meter)?);
    sourced.extend(block_prices(entry, GUARDRAIL, |_, unit| {
        Ok(Meter::Guardrail(GuardrailUnitName::new(unit)))
    })?);
    let mode = string_attr(entry, "mode")?;
    resolve_output_seconds(&mut sourced, mode)?;
    resolve_chat_input_seconds(&mut sourced, mode);
    let rates = dedupe(&sourced)?;
    let billing = billing(entry, mode, &rates)?;
    reject_unbilled_wall_clock(&sourced, billing)?;
    let prices = Prices::new(rates, off_peak(entry)?, billing, free_requests(entry)?);
    Ok(LoweredEntry {
        prices,
        adjustments: adjustments(entry)?,
        report,
    })
}

/// `output_cost_per_second` parses as audio seconds; a video mode bills it as video seconds
/// (spec §6.4: audio vs video by mode), the same meter as `output_cost_per_video_per_second`.
/// A mode that is neither would leave the price without a unit, so it is an error.
fn resolve_output_seconds(sourced: &mut [Sourced], mode: Option<&str>) -> Result<(), PriceError> {
    let audio = Meter::Output(OutputUnit::AudioSecond);
    for item in sourced.iter_mut().filter(|item| item.price.meter == audio) {
        match mode {
            Some("audio_speech" | "audio_transcription") => {}
            Some("video_generation") => {
                item.price.meter = Meter::Output(OutputUnit::VideoSecond(None));
            }
            _ => return Err(shape(&item.field)),
        }
    }
    Ok(())
}

/// `input_cost_per_second` of a chat row (Bedrock commitment rows) is the provisioned
/// wall-clock price, a second spelling of `cost_per_second`; dedupe then rejects two different
/// values. Transcription and realtime rows keep it as audio seconds (spec §6.4).
fn resolve_chat_input_seconds(sourced: &mut [Sourced], mode: Option<&str>) {
    if mode != Some("chat") {
        return;
    }
    let seconds = Meter::Input(InputUnit::Second);
    for item in sourced
        .iter_mut()
        .filter(|item| item.price.meter == seconds)
    {
        item.price.meter = Meter::WallClockSecond;
    }
}

/// A wall-clock price on a mode that never bills by wall clock would be dropped silently
/// and under-bill, so the entry is rejected (spec §6.4: no silent price drop).
fn reject_unbilled_wall_clock(sourced: &[Sourced], billing: Billing) -> Result<(), PriceError> {
    let unbilled = sourced
        .iter()
        .find(|item| item.price.meter == Meter::WallClockSecond);
    match unbilled {
        Some(item) if billing.wall_clock == WallClock::Never => Err(PriceError::UnbilledPrice {
            field: item.field.clone(),
        }),
        _ => Ok(()),
    }
}

/// Two spellings of one price must agree; the first one is not allowed to win silently.
fn dedupe(sourced: &[Sourced]) -> Result<BTreeMap<Price, UnitPrice>, PriceError> {
    let mut rates = BTreeMap::new();
    for item in sourced {
        if let Some(first) = rates.insert(item.price.clone(), item.rate)
            && first != item.rate
        {
            return Err(PriceError::ConflictingPrice {
                field: item.field.clone(),
            });
        }
    }
    Ok(rates)
}

fn search_meter(field: &str, name: &str) -> Result<Meter, PriceError> {
    match name {
        "search_context_size_low" => Ok(Meter::WebSearch(SearchTier::Low)),
        "search_context_size_medium" => Ok(Meter::WebSearch(SearchTier::Medium)),
        "search_context_size_high" => Ok(Meter::WebSearch(SearchTier::High)),
        _ => Err(shape(field)),
    }
}

/// Prices of an object block whose keys name the meter (`search_context_*`, guardrail units).
fn block_prices(
    entry: &Map<String, Value>,
    block: &str,
    meter_of: impl Fn(&str, &str) -> Result<Meter, PriceError>,
) -> Result<Vec<Sourced>, PriceError> {
    let Some(fields) = object_block(entry, block)? else {
        return Ok(Vec::new());
    };
    non_null(fields)
        .map(|(name, value)| {
            let field = format!("{block}.{name}");
            online_price(&field, meter_of(&field, name)?, value)
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Basis {
    PromptTokens,
    Results,
}

struct TierRow {
    field: String,
    basis: Basis,
    range: [u64; 2],
    prices: Vec<Sourced>,
}

/// A non-negative whole number; catalog ranges are written as `256000.0` as well as `256000`.
fn count(field: &str, value: &Value) -> Result<u64, PriceError> {
    let number = value.as_number().ok_or_else(|| shape(field))?;
    Some(decimal(field, number)?)
        .filter(|parsed| parsed.fract().is_zero())
        .and_then(|parsed| parsed.to_u64())
        .ok_or_else(|| shape(field))
}

fn bounds(field: &str, value: &Value) -> Result<[u64; 2], PriceError> {
    match value.as_array().map(Vec::as_slice) {
        Some([start, end]) => Ok([count(field, start)?, count(field, end)?]),
        _ => Err(shape(field)),
    }
}

fn tiered_meter(
    field: &str,
    basis: Basis,
    meter: Meter,
    start: u64,
) -> Result<(Meter, Band), PriceError> {
    match (basis, meter) {
        (Basis::PromptTokens, meter) => Ok((meter, Band::over_prompt_tokens(start))),
        (Basis::Results, Meter::Input(InputUnit::Query { over_results: None })) => Ok((
            Meter::Input(InputUnit::Query {
                over_results: NonZeroU64::new(start.saturating_sub(1)),
            }),
            Band::Base,
        )),
        (Basis::Results, _) => Err(shape(field)),
    }
}

fn tier_row(index: usize, value: &Value) -> Result<TierRow, PriceError> {
    let field = format!("{TIERED_PRICING}[{index}]");
    let fields = value.as_object().ok_or_else(|| shape(&field))?;
    let (mut tokens, mut results, mut flats) = (None, None, Vec::new());
    for (name, value) in non_null(fields) {
        let child = format!("{field}.{name}");
        match name.as_str() {
            "range" => tokens = Some(bounds(&child, value)?),
            "max_results_range" => results = Some(bounds(&child, value)?),
            _ => {
                let key = PriceKey::parse(name)
                    .filter(|key| !key.has_suffix())
                    .ok_or_else(|| shape(&child))?;
                flats.push((child, key, value));
            }
        }
    }
    let (basis, range) = match (tokens, results) {
        (Some(range), None) => (Basis::PromptTokens, range),
        (None, Some(range)) => (Basis::Results, range),
        _ => return Err(shape(&field)),
    };
    let prices = flats
        .into_iter()
        .map(|(child, key, value)| {
            let (meter, band) = tiered_meter(&child, basis, key.meter, range[0])?;
            Ok(Sourced {
                rate: rate_of(&child, &meter, value)?,
                price: Price::online(
                    meter,
                    When {
                        band,
                        ..When::default()
                    },
                ),
                field: child,
            })
        })
        .collect::<Result<_, PriceError>>()?;
    Ok(TierRow {
        field,
        basis,
        range,
        prices,
    })
}

/// Rows must tile the axis: token ranges share their boundary, result ranges are consecutive.
fn check_ladder(basis: Basis, rows: &[TierRow]) -> Result<(), PriceError> {
    let step = match basis {
        Basis::PromptTokens => 0,
        Basis::Results => 1,
    };
    let mut previous_end: Option<u64> = None;
    for row in rows {
        let [start, end] = row.range;
        let tiles = match previous_end {
            None => start <= step,
            Some(previous) => previous.checked_add(step) == Some(start),
        };
        if end < start || !tiles {
            return Err(shape(&row.field));
        }
        previous_end = Some(end);
    }
    Ok(())
}

fn tier_prices(entry: &Map<String, Value>) -> Result<Vec<Sourced>, PriceError> {
    let Some(value) = present(entry, TIERED_PRICING) else {
        return Ok(Vec::new());
    };
    let mut rows = value
        .as_array()
        .ok_or_else(|| shape(TIERED_PRICING))?
        .iter()
        .enumerate()
        .map(|(index, row)| tier_row(index, row))
        .collect::<Result<Vec<_>, _>>()?;
    let Some(basis) = rows.first().map(|row| row.basis) else {
        return Ok(Vec::new());
    };
    if rows.iter().any(|row| row.basis != basis) {
        return Err(shape(TIERED_PRICING));
    }
    if basis == Basis::PromptTokens
        && let Some(banded) = non_null(entry)
            .map(|(key, _)| key)
            .find(|key| PriceKey::parse(key).is_some_and(|parsed| parsed.band != Band::Base))
    {
        return Err(shape(banded));
    }
    rows.sort_by_key(|row| row.range[0]);
    check_ladder(basis, &rows)?;
    Ok(rows.into_iter().flat_map(|row| row.prices).collect())
}

fn billing(
    entry: &Map<String, Value>,
    mode: Option<&str>,
    rates: &BTreeMap<Price, UnitPrice>,
) -> Result<Billing, PriceError> {
    let provider = string_attr(entry, "litellm_provider")?;
    let prices_meter = |priced: fn(&Meter) -> bool| rates.keys().any(|price| priced(&price.meter));
    let prices_tokens = prices_meter(|meter| {
        matches!(
            meter,
            Meter::Input(InputUnit::Token(_)) | Meter::Output(OutputUnit::Token(_))
        )
    });
    let prices_characters = prices_meter(|meter| {
        matches!(
            meter,
            Meter::Input(InputUnit::Character) | Meter::Output(OutputUnit::Character)
        )
    });
    let prices_cache_read = prices_meter(|meter| {
        matches!(
            meter,
            Meter::CacheRead {
                kind: TokenKind::Text,
                ..
            }
        )
    });
    Ok(Billing {
        text_unit: if prices_characters && !prices_tokens {
            TextUnit::Character
        } else {
            TextUnit::Token
        },
        band_edge: if provider == Some("xai") {
            BandEdge::Inclusive
        } else {
            BandEdge::Exclusive
        },
        cache_read_fallback: if provider == Some("fireworks_ai") && !prices_cache_read {
            CacheReadFallback::HalfInputRate
        } else {
            CacheReadFallback::InputRate
        },
        wall_clock: match mode {
            None | Some("chat" | "completion" | "embedding" | "responses") => {
                WallClock::ResponseTime
            }
            Some("audio_transcription") => WallClock::AudioFile,
            Some(_) => WallClock::Never,
        },
        web_search: match string_attr(entry, WEB_SEARCH_BILLING_UNIT)? {
            Some("per_prompt") => WebSearchUnit::PerPrompt,
            Some("per_query") => WebSearchUnit::PerQuery,
            None if serves_gemini(provider) => WebSearchUnit::PerPrompt,
            None => WebSearchUnit::PerQuery,
            Some(_) => return Err(shape(WEB_SEARCH_BILLING_UNIT)),
        },
        tier_scope: if provider == Some("dashscope") && present(entry, TIERED_PRICING).is_some() {
            TierScope::WholeCall
        } else {
            TierScope::PerMeter
        },
    })
}

/// Providers whose web search Python prices with `gemini/cost_calculator.py`, which bills once
/// per grounded prompt when `web_search_billing_unit` is absent: `gemini`, and `vertex_ai*`
/// except Claude on Vertex AI (`llms/__init__.py` routes `claude` models to the per-search
/// Anthropic calculator; every catalog Claude row on Vertex is `vertex_ai-anthropic_models`).
fn serves_gemini(provider: Option<&str>) -> bool {
    provider.is_some_and(|provider| {
        provider == "gemini"
            || (provider.starts_with("vertex_ai") && provider != "vertex_ai-anthropic_models")
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FreeRequestsWire {
    count: u64,
    period: FreePeriod,
    shared_group: Option<String>,
}

fn free_requests(entry: &Map<String, Value>) -> Result<Option<FreeRequests>, PriceError> {
    present(entry, SEARCH_FREE_REQUESTS)
        .map(|value| {
            let wire =
                FreeRequestsWire::deserialize(value).map_err(|_| shape(SEARCH_FREE_REQUESTS))?;
            Ok(FreeRequests {
                count: wire.count,
                period: wire.period,
                shared_group: wire.shared_group,
            })
        })
        .transpose()
}

fn multiplier(field: &str, value: &Value) -> Result<Decimal, PriceError> {
    let number = value.as_number().ok_or_else(|| shape(field))?;
    decimal(field, number)
}

fn adjustments(entry: &Map<String, Value>) -> Result<Adjustments, PriceError> {
    let mut found = Vec::new();
    for uplift in Uplift::ALL {
        let key = uplift.catalog_key();
        if let Some(value) = present(entry, key) {
            found.push((uplift, multiplier(key, value)?));
        }
    }
    Adjustments::new(&found)
}

fn weekday(field: &str, value: &Value) -> Result<Weekday, PriceError> {
    match value {
        Value::Number(number) => number.as_u64().and_then(weekday_from_iso),
        Value::String(name) => parse_weekday(name),
        _ => None,
    }
    .ok_or_else(|| shape(field))
}

fn hours(field: &str, value: &Value) -> Result<Vec<UtcWindow>, PriceError> {
    let texts = match value {
        Value::String(text) => vec![text.as_str()],
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_str().ok_or_else(|| shape(field)))
            .collect::<Result<_, _>>()?,
        _ => return Err(shape(field)),
    };
    if texts.is_empty() {
        return Err(shape(field));
    }
    texts
        .into_iter()
        .map(|text| UtcWindow::parse(text).ok_or_else(|| shape(field)))
        .collect()
}

fn listed_window(field: &str, value: &Value) -> Result<Window, PriceError> {
    let fields = value.as_object().ok_or_else(|| shape(field))?;
    let (mut utc, mut days) = (None, None);
    for (name, value) in non_null(fields) {
        let child = format!("{field}.{name}");
        match name.as_str() {
            "hours_utc" => utc = Some(hours(&child, value)?),
            "weekdays" => {
                let listed = value.as_array().filter(|items| !items.is_empty());
                let listed = listed.ok_or_else(|| shape(&child))?;
                days = Some(
                    listed
                        .iter()
                        .map(|day| weekday(&child, day))
                        .collect::<Result<_, _>>()?,
                );
            }
            _ => return Err(shape(&child)),
        }
    }
    Ok(Window {
        hours: utc.ok_or_else(|| shape(field))?,
        weekdays: days,
    })
}

fn listed_windows(field: &str, value: &Value) -> Result<Vec<Window>, PriceError> {
    let items = value
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or_else(|| shape(field))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| listed_window(&format!("{field}[{index}]"), item))
        .collect()
}

fn timezone(field: &str, value: &Value) -> Result<jiff::tz::TimeZone, PriceError> {
    value
        .as_str()
        .and_then(|name| jiff::tz::TimeZone::get(name).ok())
        .ok_or_else(|| shape(field))
}

fn off_peak(entry: &Map<String, Value>) -> Result<Option<OffPeak>, PriceError> {
    let Some(block) = object_block(entry, OFF_PEAK_PRICING)? else {
        return Ok(None);
    };
    let (mut every_day, mut listed, mut zone, mut sourced) = (None, None, None, Vec::new());
    for (name, value) in non_null(block) {
        let field = format!("{OFF_PEAK_PRICING}.{name}");
        match name.as_str() {
            "hours_utc" => {
                every_day = Some(Window {
                    hours: hours(&field, value)?,
                    weekdays: None,
                });
            }
            "windows" => listed = Some(listed_windows(&field, value)?),
            "weekday_timezone" => zone = Some(timezone(&field, value)?),
            _ => {
                let key = PriceKey::parse(name)
                    .filter(|key| !key.has_suffix())
                    .ok_or_else(|| shape(&field))?;
                sourced.push(flat_price(&field, &key, value)?);
            }
        }
    }
    if every_day.is_none() && listed.is_none() {
        return Err(shape(OFF_PEAK_PRICING));
    }
    dedupe(&sourced)?;
    let mut rates = OffPeakRates::default();
    for item in &sourced {
        if !rates.set(&item.price.meter, item.rate) {
            return Err(shape(&item.field));
        }
    }
    let schedule = Schedule {
        windows: every_day
            .into_iter()
            .chain(listed.into_iter().flatten())
            .collect(),
        weekday_timezone: zone,
    };
    OffPeak::new(schedule, rates)
        .map(Some)
        .ok_or_else(|| shape(OFF_PEAK_PRICING))
}
