use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, resolve_api_key_without_placeholder,
};

pub struct OllamaDecisionsConfig;

pub const OLLAMA_DECISIONS_CONFIG: OllamaDecisionsConfig = OllamaDecisionsConfig;

impl BaseDecisionsConfig for OllamaDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["OLLAMA_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["OLLAMA_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("http://localhost:11434".to_owned())
    }

    fn resolve_api_key(&self, api_key: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        resolve_api_key_without_placeholder(api_key, self.api_key_env(), secrets)
    }
}
