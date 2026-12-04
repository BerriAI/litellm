//! Disjoint usage metering fields and provider normalization (spec §6.4).

pub mod detail;
pub mod event;
pub mod normalize;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::money::Quantity;
use normalize::UsageError;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ServiceTier {
    #[default]
    Standard,
    Batch,
    Flex,
    Priority,
    Ultrafast,
    Balanced,
    Decisions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionClass {
    Eu,
    Us,
    Regional,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    #[default]
    Upstream,
    Estimated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchTier {
    Low,
    Medium,
    High,
}

/// Tools that run inside a model call (distinct from `ServiceUnit::SearchQueries`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerToolKind {
    WebSearch { tier: SearchTier },
    GoogleMaps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageKind {
    VectorStore,
    FileSearch,
    Container,
}

macro_rules! define_label {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Box<str>);

        impl $name {
            pub fn new(label: &str) -> $name {
                $name(label.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
    };
}

define_label!(
    /// Image size tier, normalized by the adapter to a catalog tier.
    ImageSize
);
define_label!(
    /// Image quality tier, normalized by the adapter to a catalog tier.
    ImageQuality
);
define_label!(
    /// Video resolution tier (`480p`, `720p`, ...).
    VideoResolution
);
define_label!(
    /// Guardrail counter name (Bedrock `*Units`, Azure Prompt Shield records).
    GuardrailUnitName
);

/// Non-token metering units (§6.4 "Usage 的服务计量扩展").
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceUnit {
    ImageCount {
        size: ImageSize,
        quality: ImageQuality,
    },
    ImagePixels,
    AudioInSeconds,
    AudioOutSeconds,
    TtsCharacters,
    VideoOutSeconds {
        resolution: VideoResolution,
    },
    VideoInSeconds,
    OcrPages,
    OcrAnnotationPages,
    OcrCredits,
    SearchQueries {
        tier: Option<SearchTier>,
    },
    RerankQueries,
    RerankSearchUnits,
    StorageGbDays {
        kind: StorageKind,
    },
    CodeInterpreterSessions,
    FileSearchCalls,
    ComputerUseTokensIn,
    ComputerUseTokensOut,
    TrainingTokens,
    GuardrailUnits {
        unit: GuardrailUnitName,
    },
    TextMessages,
    SandboxSeconds,
    SandboxSessions,
    ProvisionedSeconds,
    DbuTokensIn,
    DbuTokensOut,
    TextCharsIn,
    ImageInCount,
    ImageOutPixels,
    /// Agent tasks a call starts, priced `input_cost_per_task` ([用户裁定 2026-12-04：ruling 28]).
    Tasks,
}

/// Disjoint metering fields: any token is counted in exactly one field.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Usage {
    pub input_uncached: u64,
    pub cache_read: u64,
    pub cache_write_5m: u64,
    pub cache_write_1h: u64,
    pub cache_write_12h: u64,
    pub output_text: u64,
    pub output_reasoning: u64,
    pub audio_in: u64,
    pub audio_out: u64,
    pub image_in: u64,
    pub image_out: u64,
    pub video_in: u64,
    pub cache_read_audio: u64,
    pub cache_read_image: u64,
    pub citation: u64,
    #[serde(with = "crate::serde_pairs")]
    pub server_tool_calls: BTreeMap<ServerToolKind, u64>,
    pub requests: u64,
    #[serde(with = "crate::serde_pairs")]
    pub service: BTreeMap<ServiceUnit, Quantity>,
    pub service_tier: ServiceTier,
    pub region_class: Option<RegionClass>,
    pub usage_source: UsageSource,
}

impl Usage {
    /// All-zero usage for a gateway-side estimate; no upstream figure backs it.
    pub fn estimated() -> Usage {
        Usage {
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        }
    }

    /// Total input-side tokens, the basis of `_above_Nk_tokens` price bands.
    pub fn prompt_total(&self) -> Result<u64, UsageError> {
        [
            self.input_uncached,
            self.cache_read,
            self.cache_write_5m,
            self.cache_write_1h,
            self.cache_write_12h,
            self.audio_in,
            self.image_in,
            self.video_in,
            self.cache_read_audio,
            self.cache_read_image,
        ]
        .into_iter()
        .try_fold(0u64, |acc, n| acc.checked_add(n))
        .ok_or(UsageError::Overflow)
    }
}
