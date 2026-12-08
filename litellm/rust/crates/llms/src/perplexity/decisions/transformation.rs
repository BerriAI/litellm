use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::BaseDecisionsConfig;

pub struct PerplexityDecisionsConfig;

pub const PERPLEXITY_DECISIONS_CONFIG: PerplexityDecisionsConfig = PerplexityDecisionsConfig;

impl BaseDecisionsConfig for PerplexityDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["PERPLEXITYAI_API_KEY", "PERPLEXITY_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["PERPLEXITY_API_BASE"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://api.perplexity.ai".to_owned())
    }
}
