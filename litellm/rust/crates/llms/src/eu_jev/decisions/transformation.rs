use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::BaseDecisionsConfig;

pub struct EuJevDecisionsConfig;

pub const EU_JEV_DECISIONS_CONFIG: EuJevDecisionsConfig = EuJevDecisionsConfig;

impl BaseDecisionsConfig for EuJevDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["EU_JEV_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["EU_JEV_API_BASE"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://eu-jev.com".to_owned())
    }
}
