//! Cost upper bounds for hard-budget admission (spec §6.4 "CostBound 规则"): the per-unit
//! quantity bound, and the amount a bounded usage prices to at the non-off-peak rates.

use std::collections::{BTreeMap, BTreeSet};

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::cost::apply::{Billed, CostError, PricingContext, apply_peak, metered};
use crate::cost::meter::{CacheReadMode, Feature, InputUnit, Meter, OutputUnit, TokenKind};
use crate::cost::price::{Adjustments, Prices, WebSearchUnit};
use crate::cost::version::PriceVersion;
use crate::money::{Money, MoneyError, Quantity};
use crate::usage::normalize::UsageError;
use crate::usage::{ImageQuality, ImageSize, ServiceUnit, Usage};

/// Why a cost cannot be bounded: admission refuses the call under every scope when
/// [`Unboundable::refused_under_every_scope`] holds, and otherwise under any hard budget of its
/// scopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cannot bound {unit}: {reason}")]
pub struct Unboundable {
    pub unit: &'static str,
    pub reason: &'static str,
}

/// The reason of a call whose deployment is billed only under a catalog price the catalog does
/// not have (an agent platform without its per-request price, user ruling 2026-12-04): such a
/// call is refused at admission under every scope, not only under a hard budget.
pub const PRICE_REQUIRED: &str = "price_required";

/// The reason of a realtime window the gateway cannot bound although every meter it bills is priced
/// (the model's context or the session's output cap is unknown, user ruling 2026-12-04): refused at
/// admission under every scope, as [`PRICE_REQUIRED`] is.
pub const BOUND_REQUIRED: &str = "bound_required";

/// The reason of a unit the call is billed by that has no price (a non-zero meter `apply` lists in
/// `price_missing`). Refused at admission under every scope, with or without a hard budget, so a
/// call is never admitted on a zero reservation and settled at 0 (user ruling 2026-12-06, ruling
/// 71). A free service states its unit price as an explicit 0.0, which prices the unit.
pub const PRICE_MISSING: &str = "price_missing";

impl Unboundable {
    /// Whether admission refuses the call whatever the budgets of its scopes are: a missing price
    /// ([`PRICE_MISSING`], [`PRICE_REQUIRED`]) or a bound the gateway cannot compute although every
    /// meter it bills is priced ([`BOUND_REQUIRED`]). Any other reason is refused under a hard
    /// budget only.
    pub fn refused_under_every_scope(&self) -> bool {
        self.reason == PRICE_MISSING
            || self.reason == PRICE_REQUIRED
            || self.reason == BOUND_REQUIRED
    }

    /// The refusal that decides a call with several: one refused under every scope wins over one
    /// refused under a hard budget only, else the first stands. A call that combines a missing
    /// price with any other refusal is therefore never admitted on a zero bound.
    pub fn stricter(held: Option<Unboundable>, next: Unboundable) -> Unboundable {
        match held {
            Some(held) if held.refused_under_every_scope() || !next.refused_under_every_scope() => {
                held
            }
            _ => next,
        }
    }
}

const MISSING_INPUT: &str = "missing_input";
const OVERFLOW: &str = "overflow";
const BYTES_PER_SECOND_DIVISOR: Decimal = Decimal::ONE_THOUSAND;
const RERANK_DOCUMENTS_PER_UNIT: u64 = 100;
const REQUESTS_PER_CALL: u64 = 1;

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
    /// Characters of the request text a character-priced chat model reads.
    pub text_chars: Option<u64>,
    /// Images the request sends in (edit and variation inputs).
    pub image_in_n: Option<u64>,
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
    /// The request allows audio output tokens (they share `output_cap`).
    pub audio_output: bool,
    /// The request allows image output tokens (they share `output_cap`).
    pub image_output: bool,
    /// The most calls the request allows per declared server tool (web search, maps grounding).
    pub server_tool_max_calls: Option<u64>,
}

/// A bounded dimension: the token groups and one per `ServiceUnit` kind, plus `requests`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundUnit {
    InputUncached,
    CacheRead,
    CacheWrite5m,
    CacheWrite1h,
    CacheWrite12h,
    OutputText,
    OutputReasoning,
    AudioIn,
    AudioOut,
    ImageIn,
    ImageOut,
    VideoIn,
    CacheReadAudio,
    CacheReadImage,
    Citation,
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
    ServerToolCalls,
    TrainingTokens,
    GuardrailUnits,
    TextMessages,
    SandboxSeconds,
    SandboxSessions,
    ProvisionedSeconds,
    AudioOutSeconds,
    VideoInSeconds,
    ComputerUseTokensIn,
    ComputerUseTokensOut,
    DbuTokensIn,
    DbuTokensOut,
    TextCharsIn,
    ImageInCount,
    ImageOutPixels,
    Tasks,
    Requests,
}

impl BoundUnit {
    pub fn name(&self) -> &'static str {
        match self {
            BoundUnit::InputUncached => "input_uncached",
            BoundUnit::CacheRead => "cache_read",
            BoundUnit::CacheWrite5m => "cache_write_5m",
            BoundUnit::CacheWrite1h => "cache_write_1h",
            BoundUnit::CacheWrite12h => "cache_write_12h",
            BoundUnit::OutputText => "output_text",
            BoundUnit::OutputReasoning => "output_reasoning",
            BoundUnit::AudioIn => "audio_in",
            BoundUnit::AudioOut => "audio_out",
            BoundUnit::ImageIn => "image_in",
            BoundUnit::ImageOut => "image_out",
            BoundUnit::VideoIn => "video_in",
            BoundUnit::CacheReadAudio => "cache_read_audio",
            BoundUnit::CacheReadImage => "cache_read_image",
            BoundUnit::Citation => "citation",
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
            BoundUnit::ServerToolCalls => "server_tool_calls",
            BoundUnit::TrainingTokens => "training_tokens",
            BoundUnit::GuardrailUnits => "guardrail_units",
            BoundUnit::TextMessages => "text_messages",
            BoundUnit::SandboxSeconds => "sandbox_seconds",
            BoundUnit::SandboxSessions => "sandbox_sessions",
            BoundUnit::ProvisionedSeconds => "provisioned_seconds",
            BoundUnit::AudioOutSeconds => "audio_out_seconds",
            BoundUnit::VideoInSeconds => "video_in_seconds",
            BoundUnit::ComputerUseTokensIn => "computer_use_tokens_in",
            BoundUnit::ComputerUseTokensOut => "computer_use_tokens_out",
            BoundUnit::DbuTokensIn => "dbu_tokens_in",
            BoundUnit::DbuTokensOut => "dbu_tokens_out",
            BoundUnit::TextCharsIn => "text_chars_in",
            BoundUnit::ImageInCount => "image_in_count",
            BoundUnit::ImageOutPixels => "image_out_pixels",
            BoundUnit::Tasks => "tasks",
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
        // Input groups share `input_tokens`; each member alone is bounded by the whole count.
        BoundUnit::InputUncached
        | BoundUnit::CacheWrite5m
        | BoundUnit::CacheWrite1h
        | BoundUnit::CacheWrite12h => count(unit.need(inp.input_tokens)?),
        // A cache read can only lower the cost of the input it replaces.
        BoundUnit::CacheRead | BoundUnit::CacheReadAudio | BoundUnit::CacheReadImage => count(0),
        BoundUnit::OutputText | BoundUnit::OutputReasoning => count(output_tokens(unit, inp)?),
        BoundUnit::AudioOut => count(modal_output_tokens(unit, inp, inp.audio_output)?),
        BoundUnit::ImageOut => count(modal_output_tokens(unit, inp, inp.image_output)?),
        // No rule yet: the adapters define these bounds in P3/P5 (D24-a).
        BoundUnit::AudioIn
        | BoundUnit::ImageIn
        | BoundUnit::VideoIn
        | BoundUnit::Citation
        | BoundUnit::VideoInSeconds
        | BoundUnit::ComputerUseTokensIn
        | BoundUnit::ComputerUseTokensOut
        | BoundUnit::DbuTokensIn
        | BoundUnit::DbuTokensOut => Err(unit.fail("no_rule")),
        BoundUnit::ImageCount => count(u64::from(unit.need(inp.image_n)?)),
        BoundUnit::ImagePixels | BoundUnit::ImageOutPixels => {
            let (width, height) = unit.need(inp.image_pixels)?;
            let pixels = unit.mul(u64::from(width), u64::from(height))?;
            count(unit.mul(u64::from(unit.need(inp.image_n)?), pixels)?)
        }
        // A transcription priced on its output seconds too is billed for the audio it reads.
        BoundUnit::AudioInSeconds | BoundUnit::AudioOutSeconds => audio_seconds(unit, inp),
        BoundUnit::TtsCharacters => count(unit.need(inp.tts_chars)?),
        BoundUnit::TextCharsIn => count(unit.need(inp.text_chars)?),
        BoundUnit::ImageInCount => count(unit.need(inp.image_in_n)?),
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
        // One call starts one session or one agent task.
        BoundUnit::CodeInterpreterSessions | BoundUnit::SandboxSessions | BoundUnit::Tasks => {
            count(1)
        }
        BoundUnit::Requests => count(REQUESTS_PER_CALL),
        BoundUnit::FileSearchCalls => count(unit.need(inp.file_search_max_calls)?),
        BoundUnit::ServerToolCalls => count(unit.need(inp.server_tool_max_calls)?),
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

/// The output cap a request reserves and sends upstream (appendix A.3.3.1 D-T3): the request's
/// `max_tokens`, else the model group's `default_max_output_tokens`, else the served model's
/// context (output) capacity; with none of them the output is unboundable, so a hard-budget
/// scope rejects the call. A known context capacity also caps the chosen value: the model never
/// produces more, so neither the reservation nor the cap sent upstream exceeds it. The request
/// pipeline refuses a client cap above the requested group's capacity with 400 naming the limit
/// before it gets here (user ruling 2026-12-06, ruling 77).
pub fn output_cap(
    max_tokens: Option<u64>,
    group_default: Option<u64>,
    context_capacity: Option<u64>,
) -> Result<u64, Unboundable> {
    let cap = BoundUnit::OutputText.need(max_tokens.or(group_default).or(context_capacity))?;
    Ok(context_capacity.map_or(cap, |context| cap.min(context)))
}

/// An estimated input count (an estimating count_tokens, design §7.3.8 note 1) widened by
/// `permille`/1000 and rounded up, so the bound stays an upper bound (E-T10-1 ①).
pub fn apply_estimate_margin(tokens: u64, permille: u32) -> Result<u64, Unboundable> {
    let unit = BoundUnit::InputUncached;
    let margin = u128::from(tokens)
        .checked_mul(u128::from(permille))
        .map(|scaled| scaled.div_ceil(1000))
        .and_then(|margin| u64::try_from(margin).ok())
        .ok_or_else(|| unit.fail(OVERFLOW))?;
    tokens
        .checked_add(margin)
        .ok_or_else(|| unit.fail(OVERFLOW))
}

/// `output_cap x n`, the output the request can produce.
fn output_tokens(unit: BoundUnit, inp: &BoundInputs) -> Result<u64, Unboundable> {
    let cap = unit.need(inp.output_cap)?;
    if inp.n == 0 {
        return Err(unit.fail("invalid_n"));
    }
    unit.mul(cap, u64::from(inp.n))
}

/// Audio or image output tokens: the output bound when the request allows the modality, else 0.
fn modal_output_tokens(
    unit: BoundUnit,
    inp: &BoundInputs,
    allowed: bool,
) -> Result<u64, Unboundable> {
    if allowed {
        output_tokens(unit, inp)
    } else {
        Ok(0)
    }
}

/// The calls to record per declared server tool (D24-b). A row that bills a server tool once per
/// prompt costs 1 call per tool whatever the request does; a per-query row costs the request's
/// maximum, and without one the call is unboundable. The caller puts the count into
/// `server_tool_calls` for each declared tool. `file_search` is a service unit with its own
/// `FileSearchCalls` rule.
pub fn server_tool_calls_bound(
    prices: &Prices,
    inp: &BoundInputs,
) -> Result<Quantity, Unboundable> {
    match prices.billing().web_search {
        WebSearchUnit::PerPrompt => Ok(Quantity::from_u64(1)),
        WebSearchUnit::PerQuery => unit_upper_bound(BoundUnit::ServerToolCalls, inp),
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

/// The `ImageCount` service unit a request's image tier selects. `Auto` takes the highest of the
/// entry's base-tier online image rates, sized and flat (`output_cost_per_image`) alike; the
/// quality has no price dimension and is labelled `auto`, and so is the size when the flat rate
/// wins (an unpriced size label bills at the flat rate). Tier and band variants of a rate are
/// not considered.
///
/// An entry with no online image rate leaves the unit unpriced: `Auto` is then refused with
/// [`PRICE_MISSING`] under every scope ([协调方按推荐裁定 2026-12-06：ruling 118]), not with a
/// reason a soft budget admits.
pub fn image_service_unit(prices: &Prices, inp: &BoundInputs) -> Result<ServiceUnit, Unboundable> {
    let unit = BoundUnit::ImageCount;
    match unit.need(inp.image_tier.as_ref())? {
        ImageTierBound::Exact(size, quality) => Ok(ServiceUnit::ImageCount {
            size: size.clone(),
            quality: quality.clone(),
        }),
        ImageTierBound::Auto => {
            let (size, _) = prices
                .online_base_rates()
                .filter_map(|(meter, rate)| match meter {
                    Meter::Output(OutputUnit::Image(size)) => Some((size, rate)),
                    _ => None,
                })
                .max_by_key(|(_, rate)| *rate)
                .ok_or_else(|| unit.fail(PRICE_MISSING))?;
            Ok(ServiceUnit::ImageCount {
                size: size.clone().unwrap_or_else(|| ImageSize::new("auto")),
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

impl UpperBound {
    /// The bound of two phases of one operation: amounts and units add. Bounds priced under
    /// different versions do not add, because their amounts are not comparable.
    pub fn checked_plus(&self, other: &UpperBound) -> Result<UpperBound, Unboundable> {
        if self.price_version != other.price_version {
            return Err(Unboundable {
                unit: "cost",
                reason: "price_version_mismatch",
            });
        }
        let overflow = |_| Unboundable {
            unit: "cost",
            reason: OVERFLOW,
        };
        let units = other
            .units
            .iter()
            .try_fold(self.units.clone(), |mut sum, (meter, quantity)| {
                let current = sum.get(meter).map_or(Decimal::ZERO, Quantity::value);
                let total = current
                    .checked_add(quantity.value())
                    .ok_or(MoneyError::Overflow)
                    .and_then(Quantity::new)?;
                sum.insert(meter.clone(), total);
                Ok::<_, MoneyError>(sum)
            })
            .map_err(overflow)?;
        Ok(UpperBound {
            amount: self.amount.checked_add(other.amount).map_err(overflow)?,
            units,
            price_version: self.price_version,
        })
    }
}

type Setter = fn(&mut Usage, u64);

const INPUT_GROUP: [Setter; 4] = [
    |usage, n| usage.input_uncached = n,
    |usage, n| usage.cache_write_5m = n,
    |usage, n| usage.cache_write_1h = n,
    |usage, n| usage.cache_write_12h = n,
];

/// Fills a usage with the bound of the token groups that share one upstream cap (D24-a). Each
/// group's whole cap goes to the member whose assignment prices highest: every candidate is
/// priced with `price_upper_bound` (the same non-off-peak lookup as the final pricing, at the
/// call's tier and at the prompt band the input total selects), ties go to the first member, and
/// an allowed member without a price makes the group unboundable. Input is `input_tokens` over
/// uncached and cache-write tokens (a cache read only lowers the cost, so it is bound as 0);
/// output is `output_cap x n` over text, reasoning and, when the request allows the modality,
/// audio and image tokens. `call` supplies the call's `service_tier` and `region_class`; its
/// token fields are ignored.
///
/// This covers only those token fields and `requests`. The caller must also bound every other
/// modality the request carries (`AudioIn`, `ImageIn`, `VideoIn`, ...) with `unit_upper_bound`
/// and add the quantities to the usage, or they are silently left out of the bound.
pub fn token_bound_usage(
    prices: &Prices,
    adjustments: &Adjustments,
    inp: &BoundInputs,
    call: &Usage,
    ctx: &PricingContext,
) -> Result<Usage, Unboundable> {
    let mut usage = Usage {
        service_tier: call.service_tier,
        region_class: call.region_class,
        ..Usage::estimated()
    };
    usage.requests = REQUESTS_PER_CALL;
    let input = BoundUnit::InputUncached.need(inp.input_tokens)?;
    let pricing = GroupPricing {
        prices,
        adjustments,
        ctx,
    };
    assign_group(
        &pricing,
        BoundUnit::InputUncached,
        input,
        &INPUT_GROUP.map(|set| (set, true)),
        &mut usage,
    )?;
    let output = output_tokens(BoundUnit::OutputText, inp)?;
    let output_group: [(Setter, bool); 4] = [
        (|usage, n| usage.output_text = n, true),
        (|usage, n| usage.output_reasoning = n, true),
        (|usage, n| usage.audio_out = n, inp.audio_output),
        (|usage, n| usage.image_out = n, inp.image_output),
    ];
    assign_group(
        &pricing,
        BoundUnit::OutputText,
        output,
        &output_group,
        &mut usage,
    )?;
    Ok(usage)
}

struct GroupPricing<'a> {
    prices: &'a Prices,
    adjustments: &'a Adjustments,
    ctx: &'a PricingContext,
}

fn assign_group(
    pricing: &GroupPricing<'_>,
    group: BoundUnit,
    quantity: u64,
    members: &[(Setter, bool)],
    usage: &mut Usage,
) -> Result<(), Unboundable> {
    if quantity == 0 {
        return Ok(());
    }
    let mut dearest: Option<(Money, Setter)> = None;
    for (set, _) in members.iter().filter(|(_, allowed)| *allowed) {
        let mut candidate = usage.clone();
        set(&mut candidate, quantity);
        let bound =
            price_upper_bound(pricing.prices, pricing.adjustments, &candidate, pricing.ctx)?;
        if dearest.is_none_or(|(best, _)| bound.amount > best) {
            dearest = Some((bound.amount, *set));
        }
    }
    let (_, set) = dearest.ok_or_else(|| group.fail(PRICE_MISSING))?;
    set(usage, quantity);
    Ok(())
}

impl From<CostError> for Unboundable {
    fn from(error: CostError) -> Unboundable {
        let reason = match error {
            CostError::Money(MoneyError::Overflow) | CostError::Usage(UsageError::Overflow) => {
                OVERFLOW
            }
            CostError::Money(MoneyError::Negative) => "negative",
            CostError::Usage(_) => "invalid_usage",
        };
        Unboundable {
            unit: "cost",
            reason,
        }
    }
}

/// A static label of a meter for `Unboundable::unit`: one per unit variant, without the
/// dynamic payloads (sizes, tiers, thresholds).
pub fn meter_label(meter: &Meter) -> &'static str {
    match meter {
        Meter::Input(unit) => match unit {
            InputUnit::Token(TokenKind::Text) => "input_text_tokens",
            InputUnit::Token(TokenKind::Audio) => "input_audio_tokens",
            InputUnit::Token(TokenKind::Image) => "input_image_tokens",
            InputUnit::Token(TokenKind::Video) => "input_video_tokens",
            InputUnit::Character => "input_characters",
            InputUnit::Image => "input_images",
            InputUnit::Pixel => "input_pixels",
            InputUnit::Query { .. } => "input_queries",
            InputUnit::Request => "input_requests",
            InputUnit::Second => "input_seconds",
            InputUnit::TextMessage => "input_text_messages",
            InputUnit::AudioSecond => "input_audio_seconds",
            InputUnit::VideoSecond { .. } => "input_video_seconds",
            InputUnit::Task => "input_tasks",
        },
        Meter::Output(unit) => match unit {
            OutputUnit::Token(TokenKind::Text) => "output_text_tokens",
            OutputUnit::Token(TokenKind::Audio) => "output_audio_tokens",
            OutputUnit::Token(TokenKind::Image) => "output_image_tokens",
            OutputUnit::Token(TokenKind::Video) => "output_video_tokens",
            OutputUnit::ReasoningToken => "output_reasoning_tokens",
            OutputUnit::Character => "output_characters",
            OutputUnit::Image(_) => "output_images",
            OutputUnit::Pixel => "output_pixels",
            OutputUnit::AudioSecond => "output_audio_seconds",
            OutputUnit::VideoSecond(_) => "output_video_seconds",
        },
        Meter::CacheRead { kind, .. } => match kind {
            TokenKind::Text => "cache_read_text",
            TokenKind::Audio => "cache_read_audio",
            TokenKind::Image => "cache_read_image",
            TokenKind::Video => "cache_read_video",
        },
        Meter::CacheWrite { kind, .. } => match kind {
            TokenKind::Text => "cache_write_text",
            TokenKind::Audio => "cache_write_audio",
            TokenKind::Image => "cache_write_image",
            TokenKind::Video => "cache_write_video",
        },
        Meter::Feature(feature) => match feature {
            Feature::AnnotationPage => "annotation_page",
            Feature::CitationToken => "citation_token",
            Feature::CodeInterpreterSession => "code_interpreter_session",
            Feature::GoogleMapsGroundingQuery => "google_maps_grounding_query",
            Feature::OcrCredit => "ocr_credit",
            Feature::OcrPage => "ocr_page",
            Feature::BrowserOpen => "browser_open",
            Feature::AdditionalResult => "additional_result",
            Feature::FileSearchCall => "file_search_call",
            Feature::ComputerUseTokenIn => "computer_use_token_in",
            Feature::ComputerUseTokenOut => "computer_use_token_out",
            Feature::DbuTokenIn => "dbu_token_in",
            Feature::DbuTokenOut => "dbu_token_out",
            Feature::TrainingToken => "training_token",
            Feature::SandboxSecond => "sandbox_second",
            Feature::SandboxSession => "sandbox_session",
        },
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
    priced_upper_bound(prices, adjustments, units, ctx).map(|(bound, _)| bound)
}

/// As [`price_upper_bound`], with the meters that were priced on the online channel because the
/// requested batch or decisions channel has no price (`price_tier_fallback`, spec §8.18.6.4).
pub fn priced_upper_bound(
    prices: &Prices,
    adjustments: &Adjustments,
    units: &Usage,
    ctx: &PricingContext,
) -> Result<(UpperBound, BTreeSet<Meter>), Unboundable> {
    let breakdown = apply_peak(prices, adjustments, units, ctx)?;
    if let Some(meter) = breakdown.price_missing.iter().next() {
        return Err(Unboundable {
            unit: meter_label(meter),
            reason: PRICE_MISSING,
        });
    }
    let bound = UpperBound {
        amount: breakdown.total,
        units: breakdown
            .lines
            .into_iter()
            .map(|line| (line.meter, line.quantity))
            .collect(),
        price_version: breakdown.price_version,
    };
    Ok((bound, breakdown.price_tier_fallback))
}

/// The units a call's family bills, one of each, named before any quantity is known: what
/// [`require_prices`] checks (ruling 118).
#[derive(Debug, Clone, PartialEq)]
pub struct BilledUnits {
    probe: Usage,
}

impl BilledUnits {
    /// No unit yet, at the call's `service_tier` and `region_class`; its quantities are ignored.
    pub fn of(call: &Usage) -> BilledUnits {
        BilledUnits {
            probe: Usage {
                service_tier: call.service_tier,
                region_class: call.region_class,
                ..Usage::estimated()
            },
        }
    }

    /// The input group [`token_bound_usage`] puts the input cap on: uncached input and every
    /// cache-write member (a cache read only lowers the cost and is never bound).
    pub fn input_tokens(mut self) -> BilledUnits {
        for set in INPUT_GROUP {
            set(&mut self.probe, 1);
        }
        self
    }

    /// The output group [`token_bound_usage`] puts the output cap on: text and reasoning tokens.
    /// Audio and image output tokens, which a request allows on its own, are priced by
    /// [`token_bound_usage`] itself.
    pub fn output_tokens(mut self) -> BilledUnits {
        self.probe.output_text = 1;
        self.probe.output_reasoning = 1;
        self
    }

    /// Image input tokens, for a call that bills the images it reads as tokens.
    pub fn image_in_tokens(mut self) -> BilledUnits {
        self.probe.image_in = 1;
        self
    }

    /// Audio input tokens, for a call that bills the audio it reads as tokens.
    pub fn audio_in_tokens(mut self) -> BilledUnits {
        self.probe.audio_in = 1;
        self
    }

    /// One service unit.
    pub fn service(mut self, unit: ServiceUnit) -> BilledUnits {
        self.probe.service.insert(unit, Quantity::from_u64(1));
        self
    }
}

/// The price check a bound runs right after it resolves the catalog entry and before any quantity
/// or protocol check ([协调方按推荐裁定 2026-12-06：ruling 118]). Each unit of `billed` is priced at
/// one unit by the lookup [`price_upper_bound`] uses (channel, tier and meter fallbacks included),
/// so a unit without a rate is refused with [`PRICE_MISSING`] under every scope and is never
/// masked by a softer reason (`missing_input`, `protocol_not_served`, `output_cap_not_enforced`,
/// ...) that a later check returns first.
pub fn require_prices(
    prices: &Prices,
    adjustments: &Adjustments,
    billed: &BilledUnits,
    ctx: &PricingContext,
) -> Result<(), Unboundable> {
    price_upper_bound(prices, adjustments, &billed.probe, ctx).map(|_| ())
}

/// The unit a bound and a usage are compared in by [`exceeds`]. The meters of one upstream cap
/// form one family (D24-a): the bound puts the whole cap on the dearest member, so the actual
/// split between members is free and only the family total is bound. Prompt text covers uncached
/// input, cache reads and cache writes; output tokens cover every output token kind and
/// reasoning; image and video output cover every size and resolution label (the bound may name
/// another label than the one the upstream reports).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Family {
    PromptText,
    OutputTokens,
    OutputImages,
    OutputVideoSeconds,
    Meter(Meter),
}

fn family(meter: &Meter) -> Family {
    match meter {
        Meter::Input(InputUnit::Token(TokenKind::Text))
        | Meter::CacheRead {
            kind: TokenKind::Text,
            ..
        }
        | Meter::CacheWrite {
            kind: TokenKind::Text,
            ..
        } => Family::PromptText,
        Meter::Output(OutputUnit::Token(_) | OutputUnit::ReasoningToken) => Family::OutputTokens,
        Meter::Output(OutputUnit::Image(_)) => Family::OutputImages,
        Meter::Output(OutputUnit::VideoSecond(_)) => Family::OutputVideoSeconds,
        other => Family::Meter(other.clone()),
    }
}

/// The meters of `usage` beyond the operation's bound (§8.2 contract overage, R8): for every
/// family whose metered total exceeds the bound's total of that family (a family the bound does
/// not name is bound at 0), its non-zero meters, by family and then in usage order. Only per-unit meters are
/// compared: `requests` is one per call, and a server tool billed once per prompt is bound at
/// one call whatever the upstream ran, so neither can tell an overage apart from the usage alone.
pub fn exceeds(bound: &UpperBound, usage: &Usage) -> Vec<Meter> {
    let mut allowed: BTreeMap<Family, Decimal> = BTreeMap::new();
    for (meter, quantity) in &bound.units {
        let total = allowed.entry(family(meter)).or_default();
        *total = total.saturating_add(quantity.value());
    }
    let mut used: BTreeMap<Family, (Decimal, Vec<Meter>)> = BTreeMap::new();
    for (meter, quantity, billed) in metered(usage, CacheReadMode::Implicit) {
        if billed != Billed::PerUnit {
            continue;
        }
        let (total, meters) = used.entry(family(&meter)).or_default();
        *total = total.saturating_add(quantity.value());
        meters.push(meter);
    }
    used.into_iter()
        .filter(|(family, (total, _))| *total > allowed.get(family).copied().unwrap_or_default())
        .flat_map(|(_, (_, meters))| meters)
        .collect()
}
