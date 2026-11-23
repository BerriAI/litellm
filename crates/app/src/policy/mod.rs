//! The policy engine on the request path (design §8.23.2): which policies apply to a request, the
//! guardrails they mount, and the pipelines that run guardrails step by step.

pub mod admin;
pub mod pipeline;
pub mod preview;
pub mod resolver;
pub mod source;
pub mod templates;

pub use pipeline::{PipelineExecutor, PipelinePlugin};
pub use resolver::{DraftCache, PolicyResolver, ResolvedPolicies, ResolvedPolicy};
pub use source::SnapshotPolicySource;
