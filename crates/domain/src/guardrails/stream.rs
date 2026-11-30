//! Streaming check policies (§8.20.2).

use serde_json::Value;

pub const DEFAULT_SAMPLING_EVERY: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamPolicy {
    Sampled { every: u32 },
    BufferUntilModerated,
    Holdback { chars: u32 },
    EndOfStreamOnly,
    IncrementalDiff,
    Reversible { holdback_chars: u32 },
}

impl Default for StreamPolicy {
    fn default() -> StreamPolicy {
        StreamPolicy::Sampled {
            every: DEFAULT_SAMPLING_EVERY,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StreamPolicyError {
    #[error("sampling interval must be at least 1 chunk")]
    ZeroSampling,
    #[error("holdback must cover at least 1 character")]
    ZeroHoldback,
}

/// An instance's `stream_policy` column and parameters that name no policy or give it a wrong
/// number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StreamPolicyParseError {
    #[error("unknown stream policy")]
    Unknown,
    #[error("stream policy parameter `{0}` is missing or invalid")]
    Param(&'static str),
    #[error(transparent)]
    Invalid(#[from] StreamPolicyError),
}

fn count(params: &Value, key: &'static str) -> Result<Option<u32>, StreamPolicyParseError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|count| u32::try_from(count).ok())
            .map(Some)
            .ok_or(StreamPolicyParseError::Param(key)),
    }
}

impl StreamPolicy {
    /// The policy an instance runs on a stream: its `stream_policy` column, with `sampling_rate`
    /// and `stream_holdback_chars` from its parameters. A holdback has no default length.
    pub fn from_config(
        name: Option<&str>,
        params: &Value,
    ) -> Result<StreamPolicy, StreamPolicyParseError> {
        let holdback = || {
            count(params, "stream_holdback_chars")?
                .ok_or(StreamPolicyParseError::Param("stream_holdback_chars"))
        };
        let policy = match name {
            None => StreamPolicy::default(),
            Some("sampled") => StreamPolicy::Sampled {
                every: count(params, "sampling_rate")?.unwrap_or(DEFAULT_SAMPLING_EVERY),
            },
            Some("buffer_until_moderated") => StreamPolicy::BufferUntilModerated,
            Some("holdback") => StreamPolicy::Holdback { chars: holdback()? },
            Some("end_of_stream_only") => StreamPolicy::EndOfStreamOnly,
            Some("incremental_diff") => StreamPolicy::IncrementalDiff,
            Some("reversible") => StreamPolicy::Reversible {
                holdback_chars: holdback()?,
            },
            Some(_) => return Err(StreamPolicyParseError::Unknown),
        };
        Ok(policy.validate()?)
    }

    pub fn validate(self) -> Result<StreamPolicy, StreamPolicyError> {
        match self {
            StreamPolicy::Sampled { every: 0 } => Err(StreamPolicyError::ZeroSampling),
            StreamPolicy::Holdback { chars: 0 }
            | StreamPolicy::Reversible { holdback_chars: 0 } => {
                Err(StreamPolicyError::ZeroHoldback)
            }
            valid => Ok(valid),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamScope {
    Streaming,
    NonStreaming,
    Both,
}

impl StreamScope {
    pub fn applies(self, streaming: bool) -> bool {
        match self {
            StreamScope::Both => true,
            StreamScope::Streaming => streaming,
            StreamScope::NonStreaming => !streaming,
        }
    }
}
