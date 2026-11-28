//! Skills stored by the gateway (design §8.23.4): upload, scoped reads, semantic search and the
//! public index.

mod discovery;
mod edge;
mod service;

pub use edge::{GateVerdict, SkillEdge, SkillsGate, SkillsThrottle};
pub use litellm_ports::blob::BlobError;
pub use litellm_ports::platform::Skill;
pub use service::{
    SKILL_SEARCH_TOP_K_DEFAULT, SKILL_SEARCH_TOP_K_MAX, SkillDeps, SkillError, SkillListing,
    SkillService, SkillUpload,
};
