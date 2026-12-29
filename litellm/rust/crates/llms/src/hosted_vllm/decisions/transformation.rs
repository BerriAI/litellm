use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, resolve_api_key_without_placeholder,
};

pub struct HostedVllmDecisionsConfig;

pub const HOSTED_VLLM_DECISIONS_CONFIG: HostedVllmDecisionsConfig = HostedVllmDecisionsConfig;

impl BaseDecisionsConfig for HostedVllmDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["HOSTED_VLLM_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["HOSTED_VLLM_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn resolve_api_key(&self, api_key: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        resolve_api_key_without_placeholder(api_key, self.api_key_env(), secrets)
    }
}
