//! Applies catalog prices to a call's usage (spec §6.4 `Cost = price.apply(usage)`).
//!
//! Every non-zero meter either becomes a priced line or is listed in `price_missing`; a meter
//! is never billed at zero for lack of a price. All arithmetic is checked `Decimal` with no
//! intermediate rounding, and overflow is an error.

use std::collections::BTreeSet;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::cost::meter::{
    CacheReadMode, CacheTtl, Feature, InputUnit, Meter, OutputUnit, TokenKind,
};
use crate::cost::price::{
    Adjustments, Band, Channel, ChannelRate, Markup, Prices, RateTier, Residency, Uplift,
    WebSearchUnit,
};
use crate::cost::version::PriceVersion;
use crate::money::{Money, MoneyError, Quantity, UnitPrice};
use crate::usage::normalize::UsageError;
use crate::usage::{RegionClass, ServerToolKind, ServiceUnit, Usage};

/// Call facts pricing reads besides usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PricingContext {
    /// The operation's `event_at`; selects off-peak rates (spec §6.4).
    pub at: jiff::Timestamp,
    /// The request used Gemini `cachedContent`, so cache reads are explicit (spec §6.4).
    pub explicit_cache: bool,
    pub price_version: PriceVersion,
}

/// One priced meter. `unit_price` is the rate billed, region uplift included, so
/// `amount = quantity × unit_price` exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostLine {
    pub meter: Meter,
    pub quantity: Quantity,
    pub unit_price: UnitPrice,
    pub amount: Money,
}

/// The meter collections are sets on purpose: the writer never emits a meter twice, so
/// deduplication on read is intended and lossless.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostBreakdown {
    /// Sum of the line amounts; excludes every meter in `price_missing`. Once settled, a breakdown
    /// with a meter in `price_missing` has no lines and totals the operation's reservation (user
    /// ruling 2026-12-05).
    pub total: Money,
    pub lines: Vec<CostLine>,
    /// Non-zero meters the entry has no price for (spec §6.4: flagged, never billed as 0).
    pub price_missing: BTreeSet<Meter>,
    /// Meters priced on the online channel because the requested batch or decisions channel
    /// has no price (spec §8.18.6.4 `price_tier_fallback`).
    pub price_tier_fallback: BTreeSet<Meter>,
    pub price_version: PriceVersion,
}

impl CostBreakdown {
    /// Whether every non-zero meter was priced.
    pub fn is_complete(&self) -> bool {
        self.price_missing.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CostError {
    #[error(transparent)]
    Money(#[from] MoneyError),
    #[error(transparent)]
    Usage(#[from] UsageError),
}

/// How a usage field's quantity is billed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Billed {
    /// Billed per unit; no price means `price_missing`.
    PerUnit,
    /// A server tool call; billed once per prompt unless the row bills per query.
    ServerTool,
    /// `requests`: present on every call, billed only when the row has a per-request price.
    Surcharge,
}

/// The single usage-field → meter table (the reverse of spec §6.4 "目录字段 → 计量单位映射").
/// `text_read` is the mode of `cache_read`: explicit when the request used Gemini
/// `cachedContent`.
pub(crate) fn metered(usage: &Usage, text_read: CacheReadMode) -> Vec<(Meter, Quantity, Billed)> {
    let text = |kind| Meter::CacheWrite {
        kind: TokenKind::Text,
        ttl: kind,
    };
    let read = |kind| Meter::CacheRead {
        kind,
        mode: CacheReadMode::Implicit,
    };
    let tokens = [
        (Meter::TEXT_INPUT, usage.input_uncached),
        (
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: text_read,
            },
            usage.cache_read,
        ),
        (text(CacheTtl::Default), usage.cache_write_5m),
        (text(CacheTtl::OneHour), usage.cache_write_1h),
        (text(CacheTtl::TwelveHours), usage.cache_write_12h),
        (
            Meter::Output(OutputUnit::Token(TokenKind::Text)),
            usage.output_text,
        ),
        (
            Meter::Output(OutputUnit::ReasoningToken),
            usage.output_reasoning,
        ),
        (
            Meter::Input(InputUnit::Token(TokenKind::Audio)),
            usage.audio_in,
        ),
        (
            Meter::Output(OutputUnit::Token(TokenKind::Audio)),
            usage.audio_out,
        ),
        (
            Meter::Input(InputUnit::Token(TokenKind::Image)),
            usage.image_in,
        ),
        (
            Meter::Output(OutputUnit::Token(TokenKind::Image)),
            usage.image_out,
        ),
        (
            Meter::Input(InputUnit::Token(TokenKind::Video)),
            usage.video_in,
        ),
        (read(TokenKind::Audio), usage.cache_read_audio),
        (read(TokenKind::Image), usage.cache_read_image),
        (Meter::Feature(Feature::CitationToken), usage.citation),
    ]
    .into_iter()
    .map(|(meter, count)| (meter, count, Billed::PerUnit));
    let tools = usage
        .server_tool_calls
        .iter()
        .map(|(kind, count)| (server_tool_meter(kind), *count, Billed::ServerTool));
    let requests = [(
        Meter::Input(InputUnit::Request),
        usage.requests,
        Billed::Surcharge,
    )];
    let counted = tokens
        .chain(tools)
        .chain(requests)
        .map(|(meter, count, billed)| (meter, Quantity::from_u64(count), billed));
    let services = usage
        .service
        .iter()
        .map(|(unit, quantity)| (service_meter(unit), *quantity, Billed::PerUnit));
    counted
        .chain(services)
        .filter(|(_, quantity, _)| !quantity.value().is_zero())
        .collect()
}

fn server_tool_meter(kind: &ServerToolKind) -> Meter {
    match kind {
        ServerToolKind::WebSearch { tier } => Meter::WebSearch(*tier),
        ServerToolKind::GoogleMaps => Meter::Feature(Feature::GoogleMapsGroundingQuery),
    }
}

fn service_meter(unit: &ServiceUnit) -> Meter {
    let query = Meter::Input(InputUnit::Query { over_results: None });
    match unit {
        ServiceUnit::ImageCount { size, .. } => {
            Meter::Output(OutputUnit::Image(Some(size.clone())))
        }
        ServiceUnit::ImagePixels => Meter::Input(InputUnit::Pixel),
        ServiceUnit::AudioInSeconds => Meter::Input(InputUnit::AudioSecond),
        ServiceUnit::AudioOutSeconds => Meter::Output(OutputUnit::AudioSecond),
        ServiceUnit::TtsCharacters => Meter::Input(InputUnit::Character),
        ServiceUnit::VideoOutSeconds { resolution } => {
            Meter::Output(OutputUnit::VideoSecond(Some(resolution.clone())))
        }
        ServiceUnit::VideoInSeconds => Meter::Input(InputUnit::VideoSecond { over_seconds: None }),
        ServiceUnit::OcrPages => Meter::Feature(Feature::OcrPage),
        ServiceUnit::OcrAnnotationPages => Meter::Feature(Feature::AnnotationPage),
        ServiceUnit::OcrCredits => Meter::Feature(Feature::OcrCredit),
        ServiceUnit::SearchQueries { tier: Some(tier) } => Meter::WebSearch(*tier),
        ServiceUnit::SearchQueries { tier: None }
        | ServiceUnit::RerankQueries
        | ServiceUnit::RerankSearchUnits => query,
        ServiceUnit::StorageGbDays { kind } => Meter::Storage(*kind),
        ServiceUnit::CodeInterpreterSessions => Meter::Feature(Feature::CodeInterpreterSession),
        ServiceUnit::FileSearchCalls => Meter::Feature(Feature::FileSearchCall),
        ServiceUnit::ComputerUseTokensIn => Meter::Feature(Feature::ComputerUseTokenIn),
        ServiceUnit::ComputerUseTokensOut => Meter::Feature(Feature::ComputerUseTokenOut),
        ServiceUnit::TrainingTokens => Meter::Feature(Feature::TrainingToken),
        ServiceUnit::GuardrailUnits { unit } => Meter::Guardrail(unit.clone()),
        ServiceUnit::TextMessages => Meter::Input(InputUnit::TextMessage),
        ServiceUnit::SandboxSeconds => Meter::Feature(Feature::SandboxSecond),
        ServiceUnit::SandboxSessions => Meter::Feature(Feature::SandboxSession),
        ServiceUnit::ProvisionedSeconds => Meter::WallClockSecond,
        ServiceUnit::DbuTokensIn => Meter::Feature(Feature::DbuTokenIn),
        ServiceUnit::DbuTokensOut => Meter::Feature(Feature::DbuTokenOut),
        ServiceUnit::TextCharsIn => Meter::Input(InputUnit::Character),
        ServiceUnit::ImageInCount => Meter::Input(InputUnit::Image),
        ServiceUnit::ImageOutPixels => Meter::Output(OutputUnit::Pixel),
        ServiceUnit::Tasks => Meter::Input(InputUnit::Task),
    }
}

/// Whether the entry prices `meter` in quantity bands selected by a request fact usage does
/// not carry (search `max_results`, video embedding interval); billing the base band would
/// under-bill, so such a meter is unpriced.
fn band_unselectable(prices: &Prices, meter: &Meter) -> bool {
    match meter {
        Meter::Input(InputUnit::Query { over_results: None }) => prices.prices_any(|priced| {
            matches!(
                priced,
                Meter::Input(InputUnit::Query {
                    over_results: Some(_)
                })
            )
        }),
        Meter::Input(InputUnit::VideoSecond { over_seconds: None }) => {
            prices.prices_any(|priced| {
                matches!(
                    priced,
                    Meter::Input(InputUnit::VideoSecond {
                        over_seconds: Some(_)
                    })
                )
            })
        }
        _ => false,
    }
}

/// The amount multiplier for the call's region (spec §6.4 uplift fields).
fn uplift(adjustments: &Adjustments, region: Option<RegionClass>) -> Option<Decimal> {
    let uplift = match region? {
        RegionClass::Eu => Uplift::Residency(Residency::Eu),
        RegionClass::Us => Uplift::Residency(Residency::Us),
        RegionClass::Regional => Uplift::NonGlobalEndpoint,
    };
    adjustments.get(&uplift)
}

/// Prices `usage` under `prices` and `adjustments`. Channel and rate tier come from the
/// usage's service tier and one prompt band applies to the whole call. Each non-zero meter is
/// priced by `Prices::billed_rate` at `ctx.at` (off-peak overlay, tier and band fallback,
/// online fallback recorded in `price_tier_fallback`); a meter without a price is listed in
/// `price_missing` and adds nothing to the total. A region uplift scales every line's rate.
pub fn apply(
    prices: &Prices,
    adjustments: &Adjustments,
    usage: &Usage,
    ctx: &PricingContext,
) -> Result<CostBreakdown, CostError> {
    price_usage(
        prices,
        adjustments,
        usage,
        ctx,
        |meter, channel, tier, band| prices.billed_rate(meter, channel, tier, band, ctx.at),
    )
}

/// `apply` at the non-off-peak rates whatever `ctx.at` is: the off-peak overlay never lowers
/// the result, so the amount is an upper bound over the time of day (spec §6.4 CostBound).
pub fn apply_peak(
    prices: &Prices,
    adjustments: &Adjustments,
    usage: &Usage,
    ctx: &PricingContext,
) -> Result<CostBreakdown, CostError> {
    price_usage(
        prices,
        adjustments,
        usage,
        ctx,
        |meter, channel, tier, band| prices.peak_rate(meter, channel, tier, band),
    )
}

fn price_usage(
    prices: &Prices,
    adjustments: &Adjustments,
    usage: &Usage,
    ctx: &PricingContext,
    rate_of: impl Fn(&Meter, Channel, RateTier, Band) -> Option<ChannelRate>,
) -> Result<CostBreakdown, CostError> {
    let (channel, tier): (Channel, RateTier) = usage.service_tier.into();
    let band = prices.band(tier, usage.prompt_total()?);
    let factor = uplift(adjustments, usage.region_class);
    let markup = adjustments.markup().map(Markup::factor).transpose()?;
    let per_query = prices.billing().web_search == WebSearchUnit::PerQuery;
    let mut breakdown = CostBreakdown {
        total: Money::ZERO,
        lines: Vec::new(),
        price_missing: BTreeSet::new(),
        price_tier_fallback: BTreeSet::new(),
        price_version: ctx.price_version,
    };
    let text_read = if ctx.explicit_cache {
        CacheReadMode::Explicit
    } else {
        CacheReadMode::Implicit
    };
    for (meter, quantity, billed) in metered(usage, text_read) {
        let rate = (!band_unselectable(prices, &meter))
            .then(|| rate_of(&meter, channel, tier, band))
            .flatten();
        let Some(rate) = rate else {
            if billed != Billed::Surcharge {
                breakdown.price_missing.insert(meter);
            }
            continue;
        };
        if rate.served != channel {
            breakdown.price_tier_fallback.insert(meter.clone());
        }
        let quantity = match billed {
            Billed::ServerTool if !per_query => Quantity::from_u64(1),
            _ => quantity,
        };
        let unit_price = match factor {
            Some(factor) => rate.price.scaled(factor)?,
            None => rate.price,
        };
        let unit_price = match markup {
            Some(factor) => unit_price.scaled(factor)?,
            None => unit_price,
        };
        let amount = unit_price.times(quantity)?;
        breakdown.total = breakdown.total.checked_add(amount)?;
        breakdown.lines.push(CostLine {
            meter,
            quantity,
            unit_price,
            amount,
        });
    }
    Ok(breakdown)
}
