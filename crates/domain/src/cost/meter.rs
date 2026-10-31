//! Billable meters a catalog price can attach to (spec §6.4 field mapping).

use std::num::NonZeroU64;

use crate::usage::{GuardrailUnitName, ImageSize, SearchTier, StorageKind, VideoResolution};

/// One billable dimension of a call.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TokenKind {
    Text,
    Audio,
    Image,
    Video,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputUnit {
    Token(TokenKind),
    Character,
    Image,
    Pixel,
    Query { over_results: Option<NonZeroU64> },
    Request,
    Second,
    TextMessage,
    AudioSecond,
    VideoSecond { over_seconds: Option<NonZeroU64> },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OutputUnit {
    Token(TokenKind),
    ReasoningToken,
    Character,
    Image(Option<ImageSize>),
    Pixel,
    Second(Option<VideoResolution>),
    VideoSecond,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheReadMode {
    Implicit,
    Explicit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheTtl {
    Default,
    OneHour,
    TwelveHours,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
}
