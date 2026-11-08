#![deny(warnings)]
#![forbid(unsafe_code)]
//! Anthropic provider adapters (design §7.3.8): the skills API.

mod skills;

pub use skills::{ANTHROPIC, AnthropicDeps, SkillsAdapter};
