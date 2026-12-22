//! The providers this crate serves Decisions for, and the config each one uses

use litellm_llms::{
    azure::decisions::transformation::AZURE_DECISIONS_CONFIG,
    azure_ai::decisions::transformation::AZURE_AI_DECISIONS_CONFIG,
    base_llm::decisions::transformation::BaseDecisionsConfig,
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
    vertex_ai::decisions::transformation::{GOOGLE_CLOUD_PROJECT_ENV, VERTEX_AI_DECISIONS_CONFIG},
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
    /// Every environment name the provider's connection reads
    pub fn secret_names(self) -> Vec<&'static str> {
        let config = self.config("");
        let extra: &[&'static str] = match self {
            Self::Bespoke => &["BESPOKE_API_BASE", "BESPOKE_API_KEY"],
            Self::Cloudflare => &["CLOUDFLARE_ACCOUNT_ID"],
            Self::Databricks => &["DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"],
            Self::Laya => &["LAYA_API_BASE", "LAYA_API_KEY"],
            Self::VertexAi => &[GOOGLE_CLOUD_PROJECT_ENV],
            _ => &[],
        };
        config
            .api_key_env()
            .iter()
            .chain(config.api_base_env())
            .chain(extra)
            .chain(match self {
                Self::VertexAi => litellm_auth_gcp::secret_names(),
                _ => &[],
            })
            .copied()
            .collect()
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

    use rstest::rstest;

    #[rstest]
    #[case::openai(
        DecisionsProvider::OpenAi,
        &["OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"]
    )]
    #[case::laya(DecisionsProvider::Laya, &["LAYA_API_BASE", "LAYA_API_KEY"])]
    #[case::cloudflare(DecisionsProvider::Cloudflare, &["CLOUDFLARE_ACCOUNT_ID"])]
    #[case::azure(
        DecisionsProvider::Azure,
        &["AZURE_OPENAI_API_KEY", "AZURE_API_KEY", "AZURE_API_BASE"]
    )]
    #[case::databricks(
        DecisionsProvider::Databricks,
        &["DATABRICKS_API_KEY", "DATABRICKS_TOKEN", "DATABRICKS_API_BASE", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"]
    )]
    #[case::nace(DecisionsProvider::Nace, &["NACE_API_KEY", "NACE_API_BASE", "NACE_BASE_URL"])]
    fn a_provider_fetches_every_secret_its_connection_reads(
        #[case] provider: DecisionsProvider,
        #[case] read: &[&str],
    ) {
        let names = provider.secret_names();

        assert!(read.iter().all(|name| names.contains(name)), "{names:?}");
    }
}
