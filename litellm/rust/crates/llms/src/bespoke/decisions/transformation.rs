use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest,
};
use crate::oss_decision::{OssDecisionProvider, oss_connection, validate_oss_model};

pub struct BespokeDecisionsConfig;

pub const BESPOKE_DECISIONS_CONFIG: BespokeDecisionsConfig = BespokeDecisionsConfig;

impl BaseDecisionsConfig for BespokeDecisionsConfig {
    fn api_key_required(&self) -> bool {
        false
    }

    fn secret_names(&self) -> Vec<&'static str> {
        OssDecisionProvider::Bespoke.secret_names()
    }

    fn resolve_connection(
        &self,
        api_base: Option<&str>,
        api_key: Option<&str>,
        secrets: &dyn Lookup,
    ) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
        oss_connection(OssDecisionProvider::Bespoke, api_base, api_key, secrets)
    }

    fn canonical_model(&self, model: &str) -> Result<String, UnsupportedDecisionsRequest> {
        validate_oss_model(OssDecisionProvider::Bespoke, model)
    }
}
