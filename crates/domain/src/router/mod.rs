//! Router rules (§8.3): cooldown trigger rules, the deployment health FSM, the fixed
//! candidate-selection pipeline with its strategies, continuity domains and affinity keys, and
//! retry, fallback, deadline, all-unavailable and streaming commit-point rules.

pub mod affinity;
pub mod budget_window;
pub mod commit;
pub mod continuation;
pub mod continuity;
pub mod cooldown;
pub mod error_class;
pub mod fallback;
pub mod health;
pub mod lar1;
pub mod policy;
pub mod priority_queue;
pub mod retry;
pub mod select;
pub mod strategy;
pub mod tag_filter;
pub mod timeouts;
pub mod unavailable;

pub use continuity::ContinuityDomain;
pub use error_class::UpstreamErrorClass;
pub use fallback::FallbackPolicy;
pub use timeouts::Timeouts;
