//! The providers this crate serves Decisions for, and the config each one uses

use litellm_llms::{
    base_llm::decisions::transformation::BaseDecisionsConfig,
    bespoke::decisions::transformation::BESPOKE_DECISIONS_CONFIG,
    cloudflare::decisions::transformation::CLOUDFLARE_DECISIONS_CONFIG,
    empiriolabs::decisions::transformation::EMPIRIOLABS_DECISIONS_CONFIG,
    eu_jev::decisions::transformation::EU_JEV_DECISIONS_CONFIG,
    fireworks_ai::decisions::transformation::FIREWORKS_AI_DECISIONS_CONFIG,
    hosted_vllm::decisions::transformation::HOSTED_VLLM_DECISIONS_CONFIG,
    laya::decisions::transformation::LAYA_DECISIONS_CONFIG,
    litellm_proxy::decisions::transformation::LITELLM_PROXY_DECISIONS_CONFIG,
    lm_studio::decisions::transformation::LM_STUDIO_DECISIONS_CONFIG,
    ollama::decisions::transformation::OLLAMA_DECISIONS_CONFIG,
    openai::decisions::transformation::OPENAI_DECISIONS_CONFIG,
    openrouter::decisions::transformation::OPENROUTER_DECISIONS_CONFIG,
    perplexity::decisions::transformation::PERPLEXITY_DECISIONS_CONFIG,
    vercel_ai_gateway::decisions::transformation::VERCEL_AI_GATEWAY_DECISIONS_CONFIG,
};

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr, strum::VariantArray,
)]
pub enum DecisionsProvider {
    #[strum(serialize = "bespoke")]
    Bespoke,
    #[strum(serialize = "cloudflare")]
    Cloudflare,
    #[strum(serialize = "empiriolabs")]
    EmpirioLabs,
    #[strum(serialize = "eu_jev")]
    EuJev,
    #[strum(serialize = "fireworks_ai")]
    FireworksAi,
    #[strum(serialize = "hosted_vllm")]
    HostedVllm,
    #[strum(serialize = "laya")]
    Laya,
    #[strum(serialize = "litellm_proxy")]
    LiteLlmProxy,
    #[strum(serialize = "lm_studio")]
    LmStudio,
    #[strum(serialize = "ollama")]
    Ollama,
    #[strum(serialize = "openai")]
    OpenAi,
    #[strum(serialize = "openrouter")]
    OpenRouter,
    #[strum(serialize = "perplexity")]
    Perplexity,
    #[strum(serialize = "vercel_ai_gateway")]
    VercelAiGateway,
}

impl DecisionsProvider {
    /// Every environment name the provider's connection reads
    pub fn secret_names(self) -> Vec<&'static str> {
        let config = self.config();
        let extra: &[&'static str] = match self {
            Self::Bespoke => &["BESPOKE_API_BASE", "BESPOKE_API_KEY"],
            Self::Cloudflare => &["CLOUDFLARE_ACCOUNT_ID"],
            Self::Laya => &["LAYA_API_BASE", "LAYA_API_KEY"],
            _ => &[],
        };
        config
            .api_key_env()
            .iter()
            .chain(config.api_base_env())
            .chain(extra)
            .copied()
            .collect()
    }

    /// The config for an OpenAI-format call. A System One call uses its `systemone_config`
    pub fn config(self) -> &'static dyn BaseDecisionsConfig {
        match self {
            Self::Bespoke => &BESPOKE_DECISIONS_CONFIG,
            Self::Cloudflare => &CLOUDFLARE_DECISIONS_CONFIG,
            Self::EmpirioLabs => &EMPIRIOLABS_DECISIONS_CONFIG,
            Self::EuJev => &EU_JEV_DECISIONS_CONFIG,
            Self::FireworksAi => &FIREWORKS_AI_DECISIONS_CONFIG,
            Self::HostedVllm => &HOSTED_VLLM_DECISIONS_CONFIG,
            Self::Laya => &LAYA_DECISIONS_CONFIG,
            Self::LiteLlmProxy => &LITELLM_PROXY_DECISIONS_CONFIG,
            Self::LmStudio => &LM_STUDIO_DECISIONS_CONFIG,
            Self::Ollama => &OLLAMA_DECISIONS_CONFIG,
            Self::OpenAi => &OPENAI_DECISIONS_CONFIG,
            Self::OpenRouter => &OPENROUTER_DECISIONS_CONFIG,
            Self::Perplexity => &PERPLEXITY_DECISIONS_CONFIG,
            Self::VercelAiGateway => &VERCEL_AI_GATEWAY_DECISIONS_CONFIG,
        }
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
    fn a_provider_fetches_every_secret_its_connection_reads(
        #[case] provider: DecisionsProvider,
        #[case] read: &[&str],
    ) {
        let names = provider.secret_names();

        assert!(read.iter().all(|name| names.contains(name)), "{names:?}");
    }
}
