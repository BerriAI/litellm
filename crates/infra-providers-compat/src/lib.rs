#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI-compatible provider adapters driven by declarative specs (design §7.4).

pub mod adapter;
pub mod bound;
pub mod params;
pub mod quirks;
pub mod spec;
pub mod validate;

/// The built-in specs as `(id, TOML)`, compiled in (§7.4.1) and pinned with each activated price
/// catalog version (D28).
pub const BUILTIN_SPECS: &[(&str, &str)] = &[
    ("mistral", include_str!("../specs/mistral.toml")),
    ("deepseek", include_str!("../specs/deepseek.toml")),
    ("xai", include_str!("../specs/xai.toml")),
    ("groq", include_str!("../specs/groq.toml")),
    ("fireworks_ai", include_str!("../specs/fireworks_ai.toml")),
    ("together_ai", include_str!("../specs/together_ai.toml")),
];
