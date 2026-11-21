#![deny(warnings)]
#![forbid(unsafe_code)]
//! Providers with native, non-OpenAI-shaped APIs: ollama, cohere and the prompt-only REST providers
//! petals, replicate and triton (design §7.3.8).

pub mod cohere;
pub mod ollama;
pub mod petals;
mod prompt;
pub mod replicate;
pub mod rest;
pub mod triton;

/// Every native provider: ollama, cohere, petals, replicate and triton.
pub fn all(
    ollama: ollama::OllamaDeps,
    cohere: cohere::CohereDeps,
    rest: rest::RestDeps,
) -> Vec<litellm_ports::provider::ProviderPorts> {
    vec![
        ollama::OllamaAdapter::new(ollama).ports(),
        cohere::CohereAdapter::new(cohere).ports(),
        petals::adapter(rest.clone()).ports(),
        replicate::adapter(rest.clone()).ports(),
        triton::adapter(rest).ports(),
    ]
}
