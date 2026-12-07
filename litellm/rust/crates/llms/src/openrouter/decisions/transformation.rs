use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::DecisionsIRResponse;

use crate::base_llm::decisions::transformation::{BaseDecisionsConfig, usage_reported_cost};

pub struct OpenRouterDecisionsConfig;

pub const OPENROUTER_DECISIONS_CONFIG: OpenRouterDecisionsConfig = OpenRouterDecisionsConfig;

impl BaseDecisionsConfig for OpenRouterDecisionsConfig {
    fn path(&self) -> &'static str {
        "/alpha/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["OPENROUTER_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["OPENROUTER_API_BASE"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://openrouter.ai/api".to_owned())
    }

    fn provider_reported_cost(&self, response: &DecisionsIRResponse) -> Option<f64> {
        usage_reported_cost(response)
    }
}
