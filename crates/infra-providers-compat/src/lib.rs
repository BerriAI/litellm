#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI-compatible provider adapters driven by declarative specs (design §7.4). The adapter,
//! parameter matrix, cost bound and spec validator are shared infrastructure in
//! `infra-providers-core` and re-exported here.

pub use litellm_infra_providers_core::{adapter, bound, params, spec};

pub mod quirks;
pub mod services;
pub mod spec_loader;
pub mod validate;

/// The built-in specs as `(id, TOML)`, compiled in (§7.4.1) and pinned with each activated price
/// catalog version (D28). The first six are served by this crate's adapters, `openai` and `azure`
/// by `infra-providers-openai`, which reads the same two files.
pub const BUILTIN_SPECS: &[(&str, &str)] = &[
    ("mistral", include_str!("../specs/mistral.toml")),
    ("deepseek", include_str!("../specs/deepseek.toml")),
    ("xai", include_str!("../specs/xai.toml")),
    ("groq", include_str!("../specs/groq.toml")),
    ("fireworks_ai", include_str!("../specs/fireworks_ai.toml")),
    ("together_ai", include_str!("../specs/together_ai.toml")),
    (
        "openai",
        include_str!("../../infra-providers-openai/specs/openai.toml"),
    ),
    (
        "azure",
        include_str!("../../infra-providers-openai/specs/azure.toml"),
    ),
];

/// One adapter per spec of the set.
pub fn all(
    deps: &adapter::CompatDeps,
    specs: &validate::SpecSet,
) -> Result<Vec<litellm_ports::provider::ProviderPorts>, adapter::UnregisteredQuirk> {
    specs
        .iter()
        .map(|spec| {
            adapter::CompatAdapter::new(deps.clone(), std::sync::Arc::clone(spec))
                .map(adapter::CompatAdapter::ports)
        })
        .collect()
}
