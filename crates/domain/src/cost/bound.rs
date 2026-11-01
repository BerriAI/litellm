//! Cost upper bounds for hard-budget admission (spec §6.4 "CostBound 规则"): the per-unit
//! quantity bound, and the amount a bounded usage prices to at the non-off-peak rates.

use std::collections::BTreeMap;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::cost::apply::{PricingContext, apply};
use crate::cost::meter::{Meter, OutputUnit};
use crate::cost::price::{Adjustments, Prices};
use crate::cost::version::PriceVersion;
use crate::money::{Money, Quantity};
use crate::usage::{ImageQuality, ImageSize, ServiceUnit, Usage};

/// Why a cost cannot be bounded; a hard-budget scope rejects the call at admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cannot bound {unit}: {reason}")]
pub struct Unboundable {
    pub unit: &'static str,
    pub reason: &'static str,
}

const MISSING_INPUT: &str = "missing_input";
const OVERFLOW: &str = "overflow";
const BYTES_PER_SECOND_DIVISOR: Decimal = Decimal::ONE_THOUSAND;
const RERANK_DOCUMENTS_PER_UNIT: u64 = 100;

/// The image tier a request selects; `Auto` bills the highest tier of the entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageTierBound {
    Exact(ImageSize, ImageQuality),
    Auto,
}

/// What each unit's bound is derived from; the caller resolves every fallback chain
/// (exact count -> tokenizer -> context capacity, model maximum, ...) to one final value.
/// `None` means the fact is not declared, which makes the unit unboundable.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BoundInputs {
    pub input_tokens: Option<u64>,
    /// The output cap actually sent upstream.
    pub output_cap: Option<u64>,
    pub n: u32,
    pub image_n: Option<u32>,
    pub image_tier: Option<ImageTierBound>,
    pub image_pixels: Option<(u32, u32)>,
    /// Duration from the container header.
    pub audio_seconds: Option<Decimal>,
    /// Payload size, used at 8 kbps when the header has no duration.
    pub audio_bytes: Option<u64>,
    /// The provider's maximum audio duration.
    pub audio_max_seconds: Option<Decimal>,
    pub tts_chars: Option<u64>,
    pub video_out_seconds: Option<Decimal>,
    pub ocr_pages: Option<u64>,
    pub ocr_max_credit_per_page: Option<Decimal>,
    pub queries: Option<u64>,
    pub rerank_documents: Option<u64>,
    pub file_search_max_calls: Option<u64>,
    pub training_tokens_times_epochs: Option<u64>,
    pub guardrail_chars: Option<u64>,
    pub guardrail_unit_chars: Option<u64>,
    pub guardrail_checks: Option<u64>,
    pub text_messages: Option<u64>,
    pub sandbox_max_session_seconds: Option<u64>,
    pub provisioned_timeout_seconds: Option<Decimal>,
    pub streaming: bool,
}

/// A bounded dimension: the token groups and one per `ServiceUnit` kind, plus `requests`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundUnit {
    InputTokens,
    OutputTokens,
    ImageCount,
    ImagePixels,
    AudioInSeconds,
    TtsCharacters,
    VideoOutSeconds,
    OcrPages,
    OcrAnnotationPages,
    OcrCredits,
    SearchQueries,
    RerankQueries,
    RerankSearchUnits,
    StorageGbDays,
    CodeInterpreterSessions,
    FileSearchCalls,
    TrainingTokens,
    GuardrailUnits,
    TextMessages,
    SandboxSeconds,
    SandboxSessions,
    ProvisionedSeconds,
    Requests,
}

impl BoundUnit {
    pub fn name(&self) -> &'static str {
        match self {
            BoundUnit::InputTokens => "input_uncached",
            BoundUnit::OutputTokens => "output_text",
            BoundUnit::ImageCount => "image_count",
            BoundUnit::ImagePixels => "image_pixels",
            BoundUnit::AudioInSeconds => "audio_in_seconds",
            BoundUnit::TtsCharacters => "tts_characters",
            BoundUnit::VideoOutSeconds => "video_out_seconds",
            BoundUnit::OcrPages => "ocr_pages",
            BoundUnit::OcrAnnotationPages => "ocr_annotation_pages",
            BoundUnit::OcrCredits => "ocr_credits",
            BoundUnit::SearchQueries => "search_queries",
            BoundUnit::RerankQueries => "rerank_queries",
            BoundUnit::RerankSearchUnits => "rerank_search_units",
            BoundUnit::StorageGbDays => "storage_gb_days",
            BoundUnit::CodeInterpreterSessions => "code_interpreter_sessions",
            BoundUnit::FileSearchCalls => "file_search_calls",
            BoundUnit::TrainingTokens => "training_tokens",
            BoundUnit::GuardrailUnits => "guardrail_units",
            BoundUnit::TextMessages => "text_messages",
            BoundUnit::SandboxSeconds => "sandbox_seconds",
            BoundUnit::SandboxSessions => "sandbox_sessions",
            BoundUnit::ProvisionedSeconds => "provisioned_seconds",
            BoundUnit::Requests => "requests",
        }
    }

    fn fail(&self, reason: &'static str) -> Unboundable {
        Unboundable {
            unit: self.name(),
            reason,
        }
    }

    fn need<T>(&self, fact: Option<T>) -> Result<T, Unboundable> {
        fact.ok_or_else(|| self.fail(MISSING_INPUT))
    }

    fn mul(&self, a: u64, b: u64) -> Result<u64, Unboundable> {
        a.checked_mul(b).ok_or_else(|| self.fail(OVERFLOW))
    }

    fn decimal(&self, value: Decimal) -> Result<Quantity, Unboundable> {
        Quantity::new(value).map_err(|_| self.fail("negative"))
    }
}

/// The upper bound of one unit's quantity. `StorageGbDays` is not reserved (it accrues, §8.18.7.5).
pub fn unit_upper_bound(unit: BoundUnit, inp: &BoundInputs) -> Result<Quantity, Unboundable> {
    let count = |n: u64| Ok(Quantity::from_u64(n));
    match unit {
        BoundUnit::InputTokens => count(unit.need(inp.input_tokens)?),
        BoundUnit::OutputTokens => {
            let cap = unit.need(inp.output_cap)?;
            if inp.n == 0 {
                return Err(unit.fail("invalid_n"));
            }
            count(unit.mul(cap, u64::from(inp.n))?)
        }
        BoundUnit::ImageCount => count(u64::from(unit.need(inp.image_n)?)),
        BoundUnit::ImagePixels => {
            let (width, height) = unit.need(inp.image_pixels)?;
            let pixels = unit.mul(u64::from(width), u64::from(height))?;
            count(unit.mul(u64::from(unit.need(inp.image_n)?), pixels)?)
        }
        BoundUnit::AudioInSeconds => audio_seconds(unit, inp),
        BoundUnit::TtsCharacters => count(unit.need(inp.tts_chars)?),
        BoundUnit::VideoOutSeconds => unit.decimal(unit.need(inp.video_out_seconds)?),
        BoundUnit::OcrPages | BoundUnit::OcrAnnotationPages => count(unit.need(inp.ocr_pages)?),
        BoundUnit::OcrCredits => {
            let pages = Decimal::from(unit.need(inp.ocr_pages)?);
            let per_page = unit.need(inp.ocr_max_credit_per_page)?;
            let credits = pages
                .checked_mul(per_page)
                .ok_or_else(|| unit.fail(OVERFLOW))?;
            unit.decimal(credits)
        }
        BoundUnit::SearchQueries | BoundUnit::RerankQueries => count(unit.need(inp.queries)?),
        BoundUnit::RerankSearchUnits => {
            let documents = unit.need(inp.rerank_documents)?;
            let queries = unit.need(inp.queries)?;
            count(unit.mul(documents.div_ceil(RERANK_DOCUMENTS_PER_UNIT), queries)?)
        }
        BoundUnit::StorageGbDays => count(0),
        BoundUnit::CodeInterpreterSessions | BoundUnit::SandboxSessions | BoundUnit::Requests => {
            count(1)
        }
        BoundUnit::FileSearchCalls => count(unit.need(inp.file_search_max_calls)?),
        BoundUnit::TrainingTokens => count(unit.need(inp.training_tokens_times_epochs)?),
        BoundUnit::GuardrailUnits => {
            let chars = unit.need(inp.guardrail_chars)?;
            let unit_chars = unit.need(inp.guardrail_unit_chars)?;
            let checks = unit.need(inp.guardrail_checks)?;
            if unit_chars == 0 {
                return Err(unit.fail("zero_unit"));
            }
            count(unit.mul(chars.div_ceil(unit_chars), checks)?)
        }
        BoundUnit::TextMessages => count(unit.need(inp.text_messages)?),
        BoundUnit::SandboxSeconds => count(unit.need(inp.sandbox_max_session_seconds)?),
        BoundUnit::ProvisionedSeconds => {
            if inp.streaming {
                return Err(unit.fail("streaming"));
            }
            unit.decimal(unit.need(inp.provisioned_timeout_seconds)?)
        }
    }
}

/// The container-header duration, else `bytes x 8 / 8000` (8 kbps), capped by the provider maximum.
fn audio_seconds(unit: BoundUnit, inp: &BoundInputs) -> Result<Quantity, Unboundable> {
    let seconds = match (inp.audio_seconds, inp.audio_bytes) {
        (Some(seconds), _) => seconds,
        (None, Some(bytes)) => Decimal::from(bytes) / BYTES_PER_SECOND_DIVISOR,
        (None, None) => return Err(unit.fail(MISSING_INPUT)),
    };
    unit.decimal(
        inp.audio_max_seconds
            .map_or(seconds, |max| seconds.min(max)),
    )
}

/// The `ImageCount` service unit a request's image tier selects; `Auto` takes the entry's
/// highest-priced size (the quality has no price dimension, so it is labelled `auto`).
pub fn image_service_unit(prices: &Prices, inp: &BoundInputs) -> Result<ServiceUnit, Unboundable> {
    let unit = BoundUnit::ImageCount;
    match unit.need(inp.image_tier.as_ref())? {
        ImageTierBound::Exact(size, quality) => Ok(ServiceUnit::ImageCount {
            size: size.clone(),
            quality: quality.clone(),
        }),
        ImageTierBound::Auto => {
            let size = prices
                .online_base_rates()
                .filter_map(|(meter, rate)| match meter {
                    Meter::Output(OutputUnit::Image(Some(size))) => Some((size, rate)),
                    _ => None,
                })
                .max_by_key(|(_, rate)| *rate)
                .map(|(size, _)| size.clone())
                .ok_or_else(|| unit.fail("no_image_tier"))?;
            Ok(ServiceUnit::ImageCount {
                size,
                quality: ImageQuality::new("auto"),
            })
        }
    }
}

/// Stored as `billing_operations.bound_units`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpperBound {
    pub amount: Money,
    #[serde(with = "crate::serde_pairs")]
    pub units: BTreeMap<Meter, Quantity>,
    pub price_version: PriceVersion,
}

/// A coarse, stable name of a meter for `Unboundable::unit`.
pub fn meter_label(meter: &Meter) -> &'static str {
    match meter {
        Meter::Input(_) => "input",
        Meter::Output(_) => "output",
        Meter::CacheRead { .. } => "cache_read",
        Meter::CacheWrite { .. } => "cache_write",
        Meter::Feature(_) => "feature",
        Meter::WallClockSecond => "wall_clock_second",
        Meter::WebSearch(_) => "web_search",
        Meter::Guardrail(_) => "guardrail",
        Meter::Storage(_) => "storage",
    }
}

/// Prices the bounded `units` at the non-off-peak rates (an upper bound never assumes the
/// off-peak discount, whatever `ctx.at` is). A non-zero meter without a price makes the cost
/// unboundable: a hard-budget scope rejects the call at admission.
pub fn price_upper_bound(
    prices: &Prices,
    adjustments: &Adjustments,
    units: &Usage,
    ctx: &PricingContext,
) -> Result<UpperBound, Unboundable> {
    let breakdown =
        apply(&prices.without_off_peak(), adjustments, units, ctx).map_err(|_| Unboundable {
            unit: "cost",
            reason: OVERFLOW,
        })?;
    if let Some(meter) = breakdown.price_missing.iter().next() {
        return Err(Unboundable {
            unit: meter_label(meter),
            reason: "price_missing",
        });
    }
    Ok(UpperBound {
        amount: breakdown.total,
        units: breakdown
            .lines
            .into_iter()
            .map(|line| (line.meter, line.quantity))
            .collect(),
        price_version: breakdown.price_version,
    })
}
