#![deny(warnings)]
#![forbid(unsafe_code)]
//! Providers with native, non-OpenAI-shaped APIs: ollama and cohere (design §7.3.8).

pub mod cohere;
pub mod ollama;

/// Every native provider: ollama and cohere.
pub fn all(
    ollama: ollama::OllamaDeps,
    cohere: cohere::CohereDeps,
) -> Vec<litellm_ports::provider::ProviderPorts> {
    vec![
        ollama::OllamaAdapter::new(ollama).ports(),
        cohere::CohereAdapter::new(cohere).ports(),
    ]
}
