//! Guardrail framework domain rules (§8.20): the check input, verdicts, failure folding,
//! stream policies, mount resolution and the CEL cost estimator.

pub mod block;
pub mod cel_cost;
pub mod driver_kind;
pub mod failure;
pub mod input;
pub mod mounts;
pub mod stream;
pub mod verdict;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mode {
    PreCall,
    PostCall,
    DuringCall,
    LoggingOnly,
    PreMcpCall,
    DuringMcpCall,
    PostMcpCall,
    RealtimeInputTranscription,
}

persisted_names!(Mode, name, {
    PreCall => "pre_call",
    PostCall => "post_call",
    DuringCall => "during_call",
    LoggingOnly => "logging_only",
    PreMcpCall => "pre_mcp_call",
    DuringMcpCall => "during_mcp_call",
    PostMcpCall => "post_mcp_call",
    RealtimeInputTranscription => "realtime_input_transcription",
});

impl Mode {
    pub const ALL: [Mode; 8] = [
        Mode::PreCall,
        Mode::PostCall,
        Mode::DuringCall,
        Mode::LoggingOnly,
        Mode::PreMcpCall,
        Mode::DuringMcpCall,
        Mode::PostMcpCall,
        Mode::RealtimeInputTranscription,
    ];
}
