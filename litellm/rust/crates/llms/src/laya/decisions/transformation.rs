use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest,
};
use crate::oss_decision::{OssDecisionProvider, oss_connection, validate_oss_model};

pub struct LayaDecisionsConfig;

pub const LAYA_DECISIONS_CONFIG: LayaDecisionsConfig = LayaDecisionsConfig;

impl BaseDecisionsConfig for LayaDecisionsConfig {
    fn api_key_required(&self) -> bool {
        false
    }

    fn secret_names(&self) -> Vec<&'static str> {
        OssDecisionProvider::Laya.secret_names()
    }

    fn resolve_connection(
        &self,
        api_base: Option<&str>,
        api_key: Option<&str>,
        secrets: &dyn Lookup,
    ) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
        oss_connection(OssDecisionProvider::Laya, api_base, api_key, secrets)
    }

    fn canonical_model(&self, model: &str) -> Result<String, UnsupportedDecisionsRequest> {
        validate_oss_model(OssDecisionProvider::Laya, model)
    }
}
