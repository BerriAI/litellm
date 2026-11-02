//! Router rules (§8.3): cooldown trigger rules, the deployment health FSM and the fixed
//! candidate-selection pipeline with its strategies, continuity domains and affinity keys.

pub mod affinity;
pub mod continuity;
pub mod cooldown;
pub mod health;
pub mod select;
pub mod strategy;

pub use continuity::ContinuityDomain;
