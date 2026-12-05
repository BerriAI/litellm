//! Billable meters a catalog price can attach to (spec §6.4 field mapping).

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use crate::usage::{GuardrailUnitName, ImageSize, SearchTier, StorageKind, VideoResolution};

/// One billable dimension of a call.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Meter {
    Input(InputUnit),
    Output(OutputUnit),
    CacheRead {
        kind: TokenKind,
        mode: CacheReadMode,
    },
    CacheWrite {
        kind: TokenKind,
        ttl: CacheTtl,
    },
    Feature(Feature),
    WallClockSecond,
    WebSearch(SearchTier),
    Guardrail(GuardrailUnitName),
    Storage(StorageKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenKind {
    Text,
    Audio,
    Image,
    Video,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputUnit {
    Token(TokenKind),
    Character,
    Image,
    Pixel,
    Query {
        over_results: Option<NonZeroU64>,
    },
    Request,
    Second,
    TextMessage,
    AudioSecond,
    VideoSecond {
        over_seconds: Option<NonZeroU64>,
    },
    /// `input_cost_per_task`: one agent task a call starts (manus, [用户裁定 2026-12-04：ruling 28]).
    Task,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputUnit {
    Token(TokenKind),
    ReasoningToken,
    Character,
    Image(Option<ImageSize>),
    Pixel,
    /// `output_cost_per_second` of an audio mode (spec §6.4 `AudioOutSeconds`).
    AudioSecond,
    /// `output_cost_per_video_per_second` (no resolution) and `output_cost_per_second_{res}`
    /// (spec §6.4 `VideoOutSeconds{resolution}`); `output_cost_per_second` of a video mode too.
    VideoSecond(Option<VideoResolution>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheReadMode {
    Implicit,
    Explicit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheTtl {
    Default,
    OneHour,
    TwelveHours,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Feature {
    AnnotationPage,
    CitationToken,
    CodeInterpreterSession,
    GoogleMapsGroundingQuery,
    OcrCredit,
    OcrPage,
    /// `browser_open_cost_per_request` (Groq `browser.open`).
    BrowserOpen,
    /// `cost_per_additional_result` (results past those the query price includes).
    AdditionalResult,
    /// `file_search_cost_per_1k_calls`, stored per call.
    FileSearchCall,
    /// `computer_use_input_cost_per_1k_tokens`, stored per token.
    ComputerUseTokenIn,
    /// `computer_use_output_cost_per_1k_tokens`, stored per token.
    ComputerUseTokenOut,
    /// `input_dbu_cost_per_token` (Databricks).
    DbuTokenIn,
    /// `output_dbu_cost_per_token` (Databricks).
    DbuTokenOut,
    /// `training_cost_per_token`: no catalog field, priced only by an override (spec §6.4).
    TrainingToken,
    /// Sandbox `price_per_second`: priced only by an override (spec §6.4, §8.23.6).
    SandboxSecond,
    /// Sandbox `price_per_session`: priced only by an override (spec §6.4, §8.23.6).
    SandboxSession,
}

impl Meter {
    pub const TEXT_INPUT: Meter = Meter::Input(InputUnit::Token(TokenKind::Text));

    /// Whether this meter's `_above_` prices decide the prompt band of a call.
    pub fn sets_prompt_band(&self) -> bool {
        matches!(
            self,
            Meter::Input(InputUnit::Token(TokenKind::Text))
                | Meter::Output(OutputUnit::Token(TokenKind::Text))
                | Meter::CacheRead {
                    kind: TokenKind::Text,
                    mode: CacheReadMode::Implicit,
                }
                | Meter::CacheWrite {
                    kind: TokenKind::Text,
                    ..
                }
        )
    }

    /// The meter whose price stands in when this one has none. A text cache read or default
    /// cache write borrows the input price and a long-TTL cache write the default write price
    /// (REF `meter.rs`); a reasoning token bills at the output price (spec §6.4); a video
    /// second of a given resolution falls to the resolution-free price (design decision,
    /// Task 16 fix round 1). An explicit cache read bills the regular cache-read price
    /// (Python `utils.py` `effective_cache_read_cost`); an image of a given size the flat image
    /// price (Python `fal_ai/cost_calculator.py` `_passthrough_cost_per_image`); an annotation
    /// page the OCR page price (spec §6.4); an audio second `input_cost_per_second`, the other
    /// catalog spelling of `AudioInSeconds` (spec §6.4). No other meter has a stand-in.
    pub fn fallback(&self) -> Option<Meter> {
        match self {
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Implicit,
            }
            | Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            } => Some(Meter::TEXT_INPUT),
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::OneHour | CacheTtl::TwelveHours,
            } => Some(Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            }),
            Meter::Output(OutputUnit::ReasoningToken) => {
                Some(Meter::Output(OutputUnit::Token(TokenKind::Text)))
            }
            Meter::Output(OutputUnit::VideoSecond(Some(_))) => {
                Some(Meter::Output(OutputUnit::VideoSecond(None)))
            }
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Explicit,
            } => Some(Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Implicit,
            }),
            Meter::Output(OutputUnit::Image(Some(_))) => {
                Some(Meter::Output(OutputUnit::Image(None)))
            }
            Meter::Feature(Feature::AnnotationPage) => Some(Meter::Feature(Feature::OcrPage)),
            Meter::Input(InputUnit::AudioSecond) => Some(Meter::Input(InputUnit::Second)),
            _ => None,
        }
    }
}
