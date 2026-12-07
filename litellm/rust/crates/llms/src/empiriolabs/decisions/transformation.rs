use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::BaseDecisionsConfig;

pub struct EmpirioLabsDecisionsConfig;

pub const EMPIRIOLABS_DECISIONS_CONFIG: EmpirioLabsDecisionsConfig = EmpirioLabsDecisionsConfig;

impl BaseDecisionsConfig for EmpirioLabsDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["EMPIRIOLABS_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["EMPIRIOLABS_API_BASE"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://api.empiriolabs.ai".to_owned())
    }
}
