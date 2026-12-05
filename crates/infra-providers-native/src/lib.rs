#![deny(warnings)]
#![forbid(unsafe_code)]
//! Providers with native, non-OpenAI-shaped APIs: ollama, cohere and the prompt-only REST providers
//! petals, reducto, replicate, triton, nlp_cloud, predibase, gigachat, oci, sagemaker, sap, scaledown, watsonx and watsonx_text (design §7.3.8), and the manus agent tasks and files (§7.3.5); the ragflow vector stores join the compat `ragflow` adapter (`ragflow::joined`).

pub mod cohere;
pub mod gigachat;
pub mod manus;
pub mod nlp_cloud;
pub mod oci;
pub mod ollama;
pub mod petals;
pub mod predibase;
mod prompt;
pub mod ragflow;
pub mod reducto;
pub mod replicate;
pub mod rest;
pub mod sagemaker;
pub mod sap;
pub mod scaledown;
pub mod triton;
pub mod watsonx;

/// Every native provider: ollama, cohere, manus, petals, reducto, replicate, triton, nlp_cloud, predibase, gigachat, oci, sagemaker, sap, scaledown, watsonx and watsonx_text.
pub fn all(
    ollama: ollama::OllamaDeps,
    cohere: cohere::CohereDeps,
    rest: rest::RestDeps,
) -> Vec<litellm_ports::provider::ProviderPorts> {
    vec![
        ollama::OllamaAdapter::new(ollama).ports(),
        cohere::CohereAdapter::new(cohere).ports(),
        gigachat::adapter(rest.clone()).ports(),
        manus::adapter(rest.clone()).ports(),
        petals::adapter(rest.clone()).ports(),
        reducto::adapter(rest.clone()).ports(),
        replicate::adapter(rest.clone()).ports(),
        triton::adapter(rest.clone()).ports(),
        nlp_cloud::adapter(rest.clone()).ports(),
        predibase::adapter(rest.clone()).ports(),
        oci::adapter(rest.clone()).ports(),
        sagemaker::adapter(rest.clone()).ports(),
        sap::adapter(rest.clone()).ports(),
        scaledown::adapter(rest.clone()).ports(),
        watsonx::adapter(rest.clone()).ports(),
        watsonx::text_adapter(rest).ports(),
    ]
}
