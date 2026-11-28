#![deny(warnings)]
#![forbid(unsafe_code)]
//! Providers with native, non-OpenAI-shaped APIs: ollama, cohere and the prompt-only REST providers
//! petals, replicate, triton, nlp_cloud, predibase, oci, sagemaker and sap (design §7.3.8).

pub mod cohere;
pub mod nlp_cloud;
pub mod oci;
pub mod ollama;
pub mod petals;
pub mod predibase;
mod prompt;
pub mod replicate;
pub mod rest;
pub mod sagemaker;
pub mod sap;
pub mod triton;

/// Every native provider: ollama, cohere, petals, replicate, triton, nlp_cloud, predibase, oci, sagemaker and sap.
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
        triton::adapter(rest.clone()).ports(),
        nlp_cloud::adapter(rest.clone()).ports(),
        predibase::adapter(rest.clone()).ports(),
        oci::adapter(rest.clone()).ports(),
        sagemaker::adapter(rest.clone()).ports(),
        sap::adapter(rest).ports(),
    ]
}
