//! The providers this crate serves Decisions for, and the config each one uses

use litellm_llms::{
    azure::decisions::transformation::AZURE_DECISIONS_CONFIG,
    azure_ai::decisions::transformation::AZURE_AI_DECISIONS_CONFIG,
    base_llm::decisions::transformation::{BaseDecisionsConfig, HostCredential},
    bespoke::decisions::transformation::BESPOKE_DECISIONS_CONFIG,
    bivia::decisions::transformation::BIVIA_DECISIONS_CONFIG,
    cloudflare::decisions::transformation::CLOUDFLARE_DECISIONS_CONFIG,
    databricks::decisions::transformation::DATABRICKS_DECISIONS_CONFIG,
    eevo::decisions::transformation::EEVO_DECISIONS_CONFIG,
    empiriolabs::decisions::transformation::EMPIRIOLABS_DECISIONS_CONFIG,
    eu_jev::decisions::transformation::EU_JEV_DECISIONS_CONFIG,
    fireworks_ai::decisions::transformation::FIREWORKS_AI_DECISIONS_CONFIG,
    gemini::decisions::transformation::GEMINI_DECISIONS_CONFIG,
    hosted_vllm::decisions::transformation::HOSTED_VLLM_DECISIONS_CONFIG,
    laya::decisions::transformation::LAYA_DECISIONS_CONFIG,
    litellm_proxy::decisions::transformation::LITELLM_PROXY_DECISIONS_CONFIG,
    lm_studio::decisions::transformation::LM_STUDIO_DECISIONS_CONFIG,
    nace::decisions::transformation::NaceDecisionsConfig,
    ollama::decisions::transformation::OLLAMA_DECISIONS_CONFIG,
    openai::decisions::transformation::OPENAI_DECISIONS_CONFIG,
    openrouter::decisions::transformation::OPENROUTER_DECISIONS_CONFIG,
    parallel_ai::decisions::transformation::PARALLEL_AI_DECISIONS_CONFIG,
    perplexity::decisions::transformation::PERPLEXITY_DECISIONS_CONFIG,
    strands_decider::decisions::transformation::STRANDS_DECIDER_DECISIONS_CONFIG,
    typesafe::decisions::transformation::TYPESAFE_DECISIONS_CONFIG,
    vercel_ai_gateway::decisions::transformation::VERCEL_AI_GATEWAY_DECISIONS_CONFIG,
    vertex_ai::decisions::transformation::VERTEX_AI_DECISIONS_CONFIG,
};

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr, strum::VariantArray,
)]
pub enum DecisionsProvider {
    #[strum(serialize = "azure")]
    Azure,
    #[strum(serialize = "azure_ai")]
    AzureAi,
    #[strum(serialize = "bespoke")]
    Bespoke,
    #[strum(serialize = "bivia")]
    Bivia,
    #[strum(serialize = "cloudflare")]
    Cloudflare,
    #[strum(serialize = "databricks")]
    Databricks,
    #[strum(serialize = "eevo")]
    Eevo,
    #[strum(serialize = "empiriolabs")]
    EmpirioLabs,
    #[strum(serialize = "eu_jev")]
    EuJev,
    #[strum(serialize = "fireworks_ai")]
    FireworksAi,
    #[strum(serialize = "gemini")]
    Gemini,
    #[strum(serialize = "hosted_vllm")]
    HostedVllm,
    #[strum(serialize = "laya")]
    Laya,
    #[strum(serialize = "litellm_proxy")]
    LiteLlmProxy,
    #[strum(serialize = "lm_studio")]
    LmStudio,
    #[strum(serialize = "nace")]
    Nace,
    #[strum(serialize = "ollama")]
    Ollama,
    #[strum(serialize = "openai")]
    OpenAi,
    #[strum(serialize = "openrouter")]
    OpenRouter,
    #[strum(serialize = "parallel_ai")]
    ParallelAi,
    #[strum(serialize = "perplexity")]
    Perplexity,
    #[strum(serialize = "strands_decider")]
    StrandsDecider,
    #[strum(serialize = "typesafe")]
    TypeSafe,
    #[strum(serialize = "vercel_ai_gateway")]
    VercelAiGateway,
    #[strum(serialize = "vertex_ai")]
    VertexAi,
}

impl DecisionsProvider {
    /// The credential Python makes for a call to this provider that has no key
    pub fn host_credential(self) -> Option<HostCredential> {
        self.config("").host_credential()
    }

    /// The config for an OpenAI-format call to `model`. A System One call uses its
    /// `systemone_config`
    pub fn config(self, model: &str) -> &'static dyn BaseDecisionsConfig {
        match self {
            Self::Azure => &AZURE_DECISIONS_CONFIG,
            Self::AzureAi => &AZURE_AI_DECISIONS_CONFIG,
            Self::Bespoke => &BESPOKE_DECISIONS_CONFIG,
            Self::Bivia => &BIVIA_DECISIONS_CONFIG,
            Self::Cloudflare => &CLOUDFLARE_DECISIONS_CONFIG,
            Self::Databricks => &DATABRICKS_DECISIONS_CONFIG,
            Self::Eevo => &EEVO_DECISIONS_CONFIG,
            Self::EmpirioLabs => &EMPIRIOLABS_DECISIONS_CONFIG,
            Self::EuJev => &EU_JEV_DECISIONS_CONFIG,
            Self::FireworksAi => &FIREWORKS_AI_DECISIONS_CONFIG,
            Self::Gemini => &GEMINI_DECISIONS_CONFIG,
            Self::HostedVllm => &HOSTED_VLLM_DECISIONS_CONFIG,
            Self::Laya => &LAYA_DECISIONS_CONFIG,
            Self::LiteLlmProxy => &LITELLM_PROXY_DECISIONS_CONFIG,
            Self::LmStudio => &LM_STUDIO_DECISIONS_CONFIG,
            Self::Nace => NaceDecisionsConfig::for_model(model),
            Self::Ollama => &OLLAMA_DECISIONS_CONFIG,
            Self::OpenAi => &OPENAI_DECISIONS_CONFIG,
            Self::OpenRouter => &OPENROUTER_DECISIONS_CONFIG,
            Self::ParallelAi => &PARALLEL_AI_DECISIONS_CONFIG,
            Self::Perplexity => &PERPLEXITY_DECISIONS_CONFIG,
            Self::StrandsDecider => &STRANDS_DECIDER_DECISIONS_CONFIG,
            Self::TypeSafe => &TYPESAFE_DECISIONS_CONFIG,
            Self::VercelAiGateway => &VERCEL_AI_GATEWAY_DECISIONS_CONFIG,
            Self::VertexAi => &VERTEX_AI_DECISIONS_CONFIG,
        }
    }

    /// Whether `model` is a Decisions model here. Only Vertex AI, which serves every Gemini model, is asked:
    /// the catalog's mode says so, and for a model it does not list, the name
    pub(crate) fn serves(self, model: &str, decisions_mode: Option<bool>) -> bool {
        self != Self::VertexAi
            || decisions_mode.unwrap_or_else(|| model.to_lowercase().contains("decision"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::{collections::BTreeSet, sync::Mutex};

    use futures_util::FutureExt;
    use litellm_cost::candidates::CostProvider;
    use litellm_env::Lookup;
    use rstest::rstest;
    use serde_json::json;
    use strum::VariantArray;

    use crate::{
        prepare,
        test_support::{request, systemone},
        types::DecisionsRequest,
    };

    /// The names a call with no connection of its own looks up, where `answers` says which are set
    fn read_names(provider: DecisionsProvider, answers: fn(&str) -> bool) -> BTreeSet<String> {
        let read = Mutex::new(BTreeSet::new());
        let secrets = |name: &str| {
            read.lock().unwrap().insert(name.to_owned());
            answers(name).then(|| "https://host.example".to_owned())
        };
        let secrets: &(dyn Lookup + Sync) = &secrets;
        let model = match provider {
            DecisionsProvider::Laya => "english",
            DecisionsProvider::Bespoke => "nimble",
            _ => "judge",
        };
        let call = DecisionsRequest {
            api_base: None,
            api_key: None,
            ..request(
                model,
                systemone(json!({
                    "model": model,
                    "state": "s",
                    "questions": {"q": {"type": "noul", "instructions": "?"}},
                })),
            )
        };
        let _ = prepare::prepare(call, provider, model.to_owned(), secrets, None)
            .now_or_never()
            .expect("nothing to wait for without a host");
        read.into_inner().unwrap()
    }

    /// Python asks an Ollama server for its model's info, so a call to one is left unpriced
    #[rstest]
    fn every_provider_but_ollama_has_rows_the_cost_crate_reads() {
        let unpriced: Vec<_> = DecisionsProvider::VARIANTS
            .iter()
            .copied()
            .filter(|provider| <&str>::from(provider).parse::<CostProvider>().is_err())
            .collect();

        assert_eq!(unpriced, [DecisionsProvider::Ollama]);
    }

    #[rstest]
    fn a_provider_names_every_secret_its_connection_reads() {
        let unnamed: Vec<_> = DecisionsProvider::VARIANTS
            .iter()
            .flat_map(|provider| {
                let names = provider.config("").secret_names();
                let answers: [fn(&str) -> bool; 3] = [
                    |_| false,
                    |_| true,
                    |name| name.ends_with("_BASE") || name.contains("CLIENT"),
                ];
                answers
                    .into_iter()
                    .flat_map(|answers| read_names(*provider, answers))
                    .filter(move |name| !names.contains(&name.as_str()))
                    .map(move |name| (*provider, name))
            })
            .collect();

        assert_eq!(unnamed, []);
    }

    #[rstest]
    #[case::cloudflare(DecisionsProvider::Cloudflare, |_: &str| false, &["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_BASE", "CLOUDFLARE_API_KEY"])]
    #[case::laya(DecisionsProvider::Laya, |_: &str| true, &["LAYA_API_BASE", "LAYA_API_KEY"])]
    #[case::databricks(
        DecisionsProvider::Databricks,
        |name: &str| name.ends_with("_BASE") || name.contains("CLIENT"),
        &["DATABRICKS_API_BASE", "DATABRICKS_API_KEY", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET", "DATABRICKS_TOKEN"]
    )]
    fn a_call_reads_the_names_only_its_provider_has(
        #[case] provider: DecisionsProvider,
        #[case] answers: fn(&str) -> bool,
        #[case] read: &[&str],
    ) {
        assert!(read_names(provider, answers).iter().eq(read));
    }
}
