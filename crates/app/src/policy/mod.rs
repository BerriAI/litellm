//! The policy engine on the request path (design §8.23.2): which policies apply to a request, and
//! the guardrails they mount.

pub mod resolver;
pub mod source;

pub use resolver::{DraftCache, PolicyResolver, ResolvedPolicies, ResolvedPolicy};
pub use source::SnapshotPolicySource;
