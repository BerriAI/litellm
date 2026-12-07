use indexmap::IndexMap;
use serde_json::Map;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{ChoiceQuestion, DecisionsJson, SystemOneQuestion};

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

    fn health_check_questions(&self) -> IndexMap<String, SystemOneQuestion> {
        IndexMap::from([(
            "reachable".to_owned(),
            SystemOneQuestion::Choice(ChoiceQuestion {
                instructions: Some(DecisionsJson::from("Is the service reachable?")),
                criteria: IndexMap::from([("yes".to_owned(), None), ("no".to_owned(), None)]),
                extra: Map::new(),
            }),
        )])
    }

    fn resolve_api_key(&self, api_key: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        resolve_api_key_without_placeholder(api_key, self.api_key_env(), secrets)
    }
}
