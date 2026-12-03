use crate::call::{InferenceGeo, Speed};
use crate::web_search::WebSearchUse;

/// Billed quantities of a token call, with the overlap between cached and per-modality counts already removed
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct TokenUsage {
    /// Prompt size as reported, cache included. Only picks the band
    pub prompt_tokens: u64,
    /// Uncached prompt tokens
    pub input: Modalities,
    pub cache_read: CacheReads,
    pub cache_write: CacheWrites,
    /// Completion tokens, reasoning excluded
    pub output: Modalities,
    pub reasoning: u64,
    pub input_characters: u64,
    pub input_images: u64,
    pub input_audio_seconds: f64,
    pub input_video_seconds: f64,
    pub queries: u64,
    /// `server_tool_use.web_search_requests` when the usage reports it, zero included
    pub web_search: Option<WebSearchUse>,
    pub speed: Option<Speed>,
    pub inference_geo: Option<InferenceGeo>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct Modalities {
    pub text: u64,
    pub audio: u64,
    pub image: u64,
    pub video: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct CacheReads {
    pub text: u64,
    pub audio: u64,
    pub image: u64,
    /// The reads hit a cache the caller created
    pub explicit: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct CacheWrites {
    /// Every write not reported as 1h or 12h
    pub default: u64,
    pub one_hour: u64,
    pub twelve_hours: u64,
}

impl TokenUsage {
    /// Every cache read, whatever its modality
    pub fn cache_read_total(&self) -> u64 {
        self.cache_read.text + self.cache_read.audio + self.cache_read.image
    }

    pub fn cache_write_total(&self) -> u64 {
        self.cache_write.default + self.cache_write.one_hour + self.cache_write.twelve_hours
    }

    /// Completion tokens, reasoning included
    pub fn completion_total(&self) -> u64 {
        self.output.total() + self.reasoning
    }
}

impl Modalities {
    pub fn total(self) -> u64 {
        self.text + self.audio + self.image + self.video
    }
}
