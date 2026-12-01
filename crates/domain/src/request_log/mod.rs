//! The request log rules (design §8.26): what a record holds, how a request's outcome is named,
//! which requests are logged in detail, and what of a body may be kept. Pure functions only.

pub mod client_kind;
pub mod outcome;
pub mod record;
pub mod redaction;
pub mod retention;
pub mod rollup;
pub mod sampling;

pub use client_kind::{ClientKind, classify_client};
pub use outcome::{Outcome, OutcomeInput, Stage, classify_outcome};
pub use record::{RequestLogRecord, RollupKey, RouteFamily, Surface, truncate_text};
pub use redaction::{
    BodyDecision, BodyRedactor, GuardrailEffect, body_decision, redact_error_message,
    stored_headers, truncate_body,
};
pub use retention::{PatternLimits, RetentionError, RetentionPolicy};
pub use rollup::{Drained, RollupAccumulator, RollupCounts, ToolCounts, ToolRollupKey};
pub use sampling::{AuthFailureDetailLimiter, SampleDecision, decide_sample};
