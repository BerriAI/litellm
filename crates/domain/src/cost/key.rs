//! Catalog price-key grammar (spec §6.4):
//! `{meter}[_above_{N}k_tokens|_above_{N}_tokens|_above_{N}s_interval][_{tier}]`.
//! `_above_1hr` and `_above_12hr` belong to the base name (cache write TTL tiers).

use std::num::NonZeroU64;

use crate::cost::meter::{
    CacheReadMode, CacheTtl, Feature, InputUnit, Meter, OutputUnit, TokenKind,
};
use crate::cost::price::{Band, Channel, RateTier, When};
use crate::usage::{ImageSize, StorageKind, VideoResolution};

/// The base-name part of a key: the meter it prices.
pub type BaseField = Meter;

/// A parsed `_above_` suffix; zero thresholds are the base band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threshold {
    PromptTokens(u64),
    VideoSeconds(u64),
}

/// The trailing tier word of a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierSuffix {
    Service(RateTier),
    Batches,
    Decisions,
}

/// A flat catalog price key split into its four parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PriceKey {
    pub meter: BaseField,
    pub band: Band,
    pub tier: Option<TierSuffix>,
    /// Cache-write TTL tier; `Some` exactly for `Meter::CacheWrite`.
    pub cache_ttl: Option<CacheTtl>,
}

impl PriceKey {
    /// `None` when the field is outside the grammar.
    pub fn parse(field: &str) -> Option<PriceKey> {
        let (rest, tier) = split_tier(field);
        let (base, threshold) = split_above(rest)?;
        let mut meter = base_meter(base)?;
        let mut band = Band::Base;
        match (threshold, &mut meter) {
            (None, _) => {}
            (Some(Threshold::PromptTokens(tokens)), _) => band = Band::over_prompt_tokens(tokens),
            (
                Some(Threshold::VideoSeconds(seconds)),
                Meter::Input(InputUnit::VideoSecond { over_seconds }),
            ) => *over_seconds = NonZeroU64::new(seconds),
            (Some(Threshold::VideoSeconds(_)), _) => return None,
        }
        let cache_ttl = match meter {
            Meter::CacheWrite { ttl, .. } => Some(ttl),
            _ => None,
        };
        Some(PriceKey {
            meter,
            band,
            tier,
            cache_ttl,
        })
    }

    /// Whether the key carries a band or tier suffix.
    pub fn has_suffix(&self) -> bool {
        self.band != Band::Base || self.tier.is_some()
    }

    /// Batch and decisions suffixes pick a channel; service tiers pick a rate tier.
    pub fn channel_and_when(&self) -> (Channel, When) {
        let (channel, tier) = match self.tier {
            None => (Channel::Online, RateTier::Standard),
            Some(TierSuffix::Service(tier)) => (Channel::Online, tier),
            Some(TierSuffix::Batches) => (Channel::Batch, RateTier::Standard),
            Some(TierSuffix::Decisions) => (Channel::Decisions, RateTier::Standard),
        };
        (
            channel,
            When {
                tier,
                band: self.band,
            },
        )
    }
}

fn split_tier(key: &str) -> (&str, Option<TierSuffix>) {
    let Some((head, tail)) = key.rsplit_once('_') else {
        return (key, None);
    };
    let tier = match tail {
        "priority" => TierSuffix::Service(RateTier::Priority),
        "flex" => TierSuffix::Service(RateTier::Flex),
        "ultrafast" => TierSuffix::Service(RateTier::Ultrafast),
        "balanced" => TierSuffix::Service(RateTier::Balanced),
        "batches" => TierSuffix::Batches,
        "decisions" => TierSuffix::Decisions,
        _ => return (key, None),
    };
    (head, Some(tier))
}

fn split_above(key: &str) -> Option<(&str, Option<Threshold>)> {
    let Some((head, tail)) = key.rsplit_once("_above_") else {
        return Some((key, None));
    };
    if tail == "1hr" || tail == "12hr" {
        return Some((key, None));
    }
    if let Some(thousands) = tail.strip_suffix("k_tokens") {
        let tokens = number(thousands)?.checked_mul(1000)?;
        return Some((head, Some(Threshold::PromptTokens(tokens))));
    }
    if let Some(tokens) = tail.strip_suffix("_tokens") {
        return Some((head, Some(Threshold::PromptTokens(number(tokens)?))));
    }
    let seconds = tail.strip_suffix("s_interval")?;
    Some((head, Some(Threshold::VideoSeconds(number(seconds)?))))
}

fn number(digits: &str) -> Option<u64> {
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn base_meter(base: &str) -> Option<Meter> {
    if let Some(fixed) = fixed_meter(base) {
        return Some(fixed);
    }
    if let Some(unit) = base.strip_prefix("input_cost_per_") {
        return input_unit(unit).map(Meter::Input);
    }
    if let Some(unit) = base.strip_prefix("output_cost_per_") {
        return output_unit(unit).map(Meter::Output);
    }
    if let Some(kind) = base
        .strip_prefix("cache_read_input_")
        .and_then(|rest| rest.strip_suffix("_cost"))
    {
        return Some(Meter::CacheRead {
            kind: token_kind(kind)?,
            mode: CacheReadMode::Implicit,
        });
    }
    let rest = base.strip_prefix("cache_creation_input_")?;
    let (kind, ttl) = if let Some(kind) = rest.strip_suffix("_cost_above_1hr") {
        (kind, CacheTtl::OneHour)
    } else if let Some(kind) = rest.strip_suffix("_cost_above_12hr") {
        (kind, CacheTtl::TwelveHours)
    } else {
        (rest.strip_suffix("_cost")?, CacheTtl::Default)
    };
    Some(Meter::CacheWrite {
        kind: token_kind(kind)?,
        ttl,
    })
}

/// Base names that map to one meter without further parsing.
fn fixed_meter(base: &str) -> Option<Meter> {
    let meter = match base {
        "cost_per_second" => Meter::WallClockSecond,
        "input_cost_per_token_cache_hit" => Meter::CacheRead {
            kind: TokenKind::Text,
            mode: CacheReadMode::Implicit,
        },
        "explicit_cache_read_input_token_cost" => Meter::CacheRead {
            kind: TokenKind::Text,
            mode: CacheReadMode::Explicit,
        },
        "annotation_cost_per_page" => Meter::Feature(Feature::AnnotationPage),
        "sandbox_cost_per_second" => Meter::Feature(Feature::SandboxSecond),
        "sandbox_cost_per_session" => Meter::Feature(Feature::SandboxSession),
        "citation_cost_per_token" => Meter::Feature(Feature::CitationToken),
        "code_interpreter_cost_per_session" => Meter::Feature(Feature::CodeInterpreterSession),
        "google_maps_grounding_cost_per_query" => Meter::Feature(Feature::GoogleMapsGroundingQuery),
        "ocr_cost_per_credit" => Meter::Feature(Feature::OcrCredit),
        "ocr_cost_per_page" => Meter::Feature(Feature::OcrPage),
        "browser_open_cost_per_request" => Meter::Feature(Feature::BrowserOpen),
        "cost_per_additional_result" => Meter::Feature(Feature::AdditionalResult),
        "file_search_cost_per_1k_calls" => Meter::Feature(Feature::FileSearchCall),
        "computer_use_input_cost_per_1k_tokens" => Meter::Feature(Feature::ComputerUseTokenIn),
        "computer_use_output_cost_per_1k_tokens" => Meter::Feature(Feature::ComputerUseTokenOut),
        "input_dbu_cost_per_token" => Meter::Feature(Feature::DbuTokenIn),
        "output_dbu_cost_per_token" => Meter::Feature(Feature::DbuTokenOut),
        "training_cost_per_token" => Meter::Feature(Feature::TrainingToken),
        "file_search_cost_per_gb_per_day" => Meter::Storage(StorageKind::FileSearch),
        "vector_store_cost_per_gb_per_day" => Meter::Storage(StorageKind::VectorStore),
        _ => return None,
    };
    Some(meter)
}

fn token_kind(unit: &str) -> Option<TokenKind> {
    match unit {
        "token" => Some(TokenKind::Text),
        "audio_token" => Some(TokenKind::Audio),
        "image_token" => Some(TokenKind::Image),
        "video_token" => Some(TokenKind::Video),
        _ => None,
    }
}

fn input_unit(unit: &str) -> Option<InputUnit> {
    if let Some(kind) = token_kind(unit) {
        return Some(InputUnit::Token(kind));
    }
    match unit {
        "character" => Some(InputUnit::Character),
        "image" => Some(InputUnit::Image),
        "pixel" => Some(InputUnit::Pixel),
        "query" => Some(InputUnit::Query { over_results: None }),
        "request" => Some(InputUnit::Request),
        "second" => Some(InputUnit::Second),
        "text_message" => Some(InputUnit::TextMessage),
        "task" => Some(InputUnit::Task),
        "audio_per_second" => Some(InputUnit::AudioSecond),
        "video_per_second" => Some(InputUnit::VideoSecond { over_seconds: None }),
        _ => None,
    }
}

fn output_unit(unit: &str) -> Option<OutputUnit> {
    if let Some(kind) = token_kind(unit) {
        return Some(OutputUnit::Token(kind));
    }
    match unit.split_once('_') {
        Some(("image", label)) => {
            return image_label(label).then(|| OutputUnit::Image(Some(ImageSize::new(label))));
        }
        Some(("second", label)) => {
            return resolution_label(label)
                .then(|| OutputUnit::VideoSecond(Some(VideoResolution::new(label))));
        }
        _ => {}
    }
    match unit {
        "reasoning_token" => Some(OutputUnit::ReasoningToken),
        "character" => Some(OutputUnit::Character),
        "image" => Some(OutputUnit::Image(None)),
        "pixel" => Some(OutputUnit::Pixel),
        "second" => Some(OutputUnit::AudioSecond),
        "video_per_second" => Some(OutputUnit::VideoSecond(None)),
        _ => None,
    }
}

/// `512`, `1024`, `0.5K`, `1K`, ...: a number with an optional `K`.
fn image_label(label: &str) -> bool {
    let number = label.strip_suffix('K').unwrap_or(label);
    let (whole, fraction) = number.split_once('.').unwrap_or((number, "0"));
    is_digits(whole) && is_digits(fraction)
}

/// `480p`, `720p`, `2k`, `4k`: a number with a `p` or `k` suffix.
fn resolution_label(label: &str) -> bool {
    label.strip_suffix(['p', 'k']).is_some_and(is_digits)
}

fn is_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}
