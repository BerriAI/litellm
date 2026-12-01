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

/// A legacy driver name that is retired on purpose: no driver is registered for it and an
/// instance naming it is refused at save time with `code`, which names the replacement when
/// there is one. The list is checked against `not_implemented.toml` by the guardrail manifest
/// test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredDriver {
    pub name: &'static str,
    /// The registered driver that took over, when the vendor's own API moved to one.
    pub replacement: Option<&'static str>,
    pub code: &'static str,
}

pub const RETIRED_DRIVERS: [RetiredDriver; 4] = [
    RetiredDriver {
        name: "pangea",
        replacement: None,
        code: "driver_retired_service_ended",
    },
    RetiredDriver {
        name: "crowdstrike_aidr",
        replacement: None,
        code: "driver_retired_service_ended",
    },
    RetiredDriver {
        name: "lakera",
        replacement: Some("lakera_v2"),
        code: "driver_retired_use_lakera_v2",
    },
    RetiredDriver {
        name: "noma",
        replacement: Some("noma_v2"),
        code: "driver_retired_use_noma_v2",
    },
];

pub fn retired_driver(name: &str) -> Option<&'static RetiredDriver> {
    RETIRED_DRIVERS.iter().find(|retired| retired.name == name)
}
