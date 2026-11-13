//! Streaming check policies (§8.20.2).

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

impl StreamPolicy {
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
