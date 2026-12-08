use serde_json::Value;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{DecisionsIRRequest, DecisionsIRResponse};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, parse_systemone_response,
};

pub struct FireworksAiDecisionsConfig;

pub const FIREWORKS_AI_DECISIONS_CONFIG: FireworksAiDecisionsConfig = FireworksAiDecisionsConfig;

impl BaseDecisionsConfig for FireworksAiDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["FIREWORKS_API_KEY", "FIREWORKS_AI_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["FIREWORKS_API_BASE"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://api.fireworks.ai/inference/v1".to_owned())
    }

    /// Fireworks reports cache hits as `usage.cached_input_tokens`
    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let mut response = parse_systemone_response(self.unwrap_response(payload), request)?;
        if let Some(usage) = response.usage.as_mut()
            && let Some(cached) = usage
                .extra
                .get("cached_input_tokens")
                .and_then(Value::as_u64)
        {
            usage.cached_tokens = cached;
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    #[rstest]
    #[case::count(json!(7), 7)]
    #[case::text(json!("7"), 0)]
    #[case::boolean(json!(true), 0)]
    fn cached_input_tokens_count_as_cached_tokens(#[case] cached: Value, #[case] read: u64) {
        let request = systemone_request_to_ir(
            serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}})).unwrap(),
        );

        let response = FireworksAiDecisionsConfig
            .parse_response(
                json!({"answers": {}, "usage": {"input_tokens": 9, "cached_input_tokens": cached}}),
                &request,
            )
            .unwrap();

        assert_eq!(response.usage.unwrap().cached_tokens, read);
    }
}
