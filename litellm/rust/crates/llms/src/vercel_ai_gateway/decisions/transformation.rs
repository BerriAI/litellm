//! Vercel AI Gateway Decisions: the OpenAI wire, with the gateway's charge and the serving
//! provider's cache counts read from `provider_metadata`

use serde::Deserialize;
use serde_json::{Map, Value};
use serde_with::serde_as;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsIRRequest, DecisionsIRResponse, DecisionsIRUsage, OpenAIDecisionInputTokensDetails,
    OpenAIDecisionResponse,
};
use litellm_llms_types::serde_compat::FiniteF64;
use litellm_python_compat::pydantic::ValidatedU64;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, UnsupportedDecisionsRequest, usage_reported_cost,
};
use crate::openai::decisions::transformation::{openai_request_body, openai_response_to_ir};

pub struct VercelAiGatewayDecisionsConfig;

pub const VERCEL_AI_GATEWAY_DECISIONS_CONFIG: VercelAiGatewayDecisionsConfig =
    VercelAiGatewayDecisionsConfig;

impl BaseDecisionsConfig for VercelAiGatewayDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["VERCEL_AI_GATEWAY_API_BASE"]
    }

    fn supports_safety_identifier(&self) -> bool {
        true
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://ai-gateway.vercel.sh/v1".to_owned())
    }

    fn provider_reported_cost(&self, response: &DecisionsIRResponse) -> Option<f64> {
        usage_reported_cost(response)
    }

    fn supports_audio_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn supports_video_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn supports_pdf_input(&self, _deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        false
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        openai_request_body(self.request_model(model), request)
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let mut openai: OpenAIDecisionResponse = serde_json::from_value(payload)?;
        let metadata = openai.extra.remove("provider_metadata");
        let mut response = openai_response_to_ir(openai, request)?;
        if let (Some(Value::Object(metadata)), Some(usage)) = (metadata, response.usage.as_mut()) {
            gateway_usage(usage, &metadata);
        }
        Ok(response)
    }
}

#[derive(Default, Deserialize)]
struct ProviderAttempt {
    #[serde(default)]
    provider: Option<String>,
    #[serde(default, rename = "credentialType")]
    credential_type: Option<String>,
    #[serde(default)]
    success: bool,
}

#[derive(Default, Deserialize)]
struct ModelAttempt {
    #[serde(default, rename = "providerAttempts")]
    provider_attempts: Vec<ProviderAttempt>,
}

#[derive(Default, Deserialize)]
struct Routing {
    #[serde(default, rename = "modelAttempts")]
    model_attempts: Vec<ModelAttempt>,
}

#[derive(Default, Deserialize)]
struct GatewayRouting {
    #[serde(default)]
    routing: Routing,
}

#[serde_as]
#[derive(Deserialize)]
struct GatewayCharge {
    #[serde_as(deserialize_as = "FiniteF64")]
    cost: f64,
    #[serde_as(deserialize_as = "Option<FiniteF64>")]
    #[serde(default, rename = "marketCost")]
    market_cost: Option<f64>,
}

#[serde_as]
#[derive(Deserialize)]
struct UpstreamUsage {
    #[serde_as(deserialize_as = "ValidatedU64")]
    input_tokens: u64,
    input_tokens_details: OpenAIDecisionInputTokensDetails,
}

#[derive(Deserialize)]
struct UpstreamReport {
    usage: UpstreamUsage,
}

/// The first provider attempt that succeeded
fn served_by(gateway: Option<&Value>) -> Option<ProviderAttempt> {
    let routing = serde_json::from_value::<GatewayRouting>(gateway?.clone()).ok()?;
    routing
        .routing
        .model_attempts
        .into_iter()
        .flat_map(|model| model.provider_attempts)
        .find(|attempt| attempt.success)
}

/// A bring-your-own-key call is billed the gateway's fee plus the market price
fn billed_cost(charge: &GatewayCharge, served_by: Option<&ProviderAttempt>) -> f64 {
    match (charge.market_cost, served_by) {
        (Some(market_cost), Some(attempt))
            if attempt.credential_type.as_deref() == Some("byok") =>
        {
            charge.cost + market_cost
        }
        _ => charge.cost,
    }
}

fn gateway_usage(usage: &mut DecisionsIRUsage, metadata: &Map<String, Value>) {
    let gateway = metadata.get("gateway");
    let served_by = served_by(gateway);
    if let Some(charge) =
        gateway.and_then(|gateway| serde_json::from_value::<GatewayCharge>(gateway.clone()).ok())
    {
        usage.extra.insert(
            "cost".to_owned(),
            Value::from(billed_cost(&charge, served_by.as_ref())),
        );
    }
    let upstream = served_by
        .and_then(|attempt| attempt.provider)
        .and_then(|provider| metadata.get(&provider).cloned())
        .and_then(|report| serde_json::from_value::<UpstreamReport>(report).ok())
        .map(|report| report.usage);
    if let Some(upstream) = upstream.filter(|upstream| upstream.input_tokens == usage.input_tokens)
    {
        usage.cached_tokens = upstream.input_tokens_details.cached_tokens;
        usage.cache_write_tokens = upstream.input_tokens_details.cache_write_tokens;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    fn usage_after(metadata: Value) -> DecisionsIRUsage {
        let request = systemone_request_to_ir(
            serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}})).unwrap(),
        );
        VercelAiGatewayDecisionsConfig
            .parse_response(
                json!({
                    "model": "m",
                    "answers": [],
                    "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101},
                    "provider_metadata": metadata,
                }),
                &request,
            )
            .unwrap()
            .usage
            .unwrap()
    }

    fn routing(credential_type: &str) -> Value {
        json!({"modelAttempts": [{"providerAttempts": [
            {"provider": "failed", "success": false},
            {"provider": "openai", "credentialType": credential_type, "success": true},
        ]}]})
    }

    #[rstest]
    #[case::system_credentials("system", json!(0.5), json!(2.0), 0.5)]
    #[case::own_key("byok", json!(0.5), json!(2.0), 2.5)]
    #[case::padded_text("byok", json!(" 0.5 "), json!("1"), 1.5)]
    #[case::amounts_as_text("byok", json!("0.000021"), json!("0.5"), 0.500021)]
    #[case::no_market_cost("byok", json!("0.5"), json!(null), 0.5)]
    fn the_gateway_charge_is_the_reported_cost(
        #[case] credential_type: &str,
        #[case] charge: Value,
        #[case] market_cost: Value,
        #[case] cost: f64,
    ) {
        let usage = usage_after(json!({
            "gateway": {"cost": charge, "marketCost": market_cost, "routing": routing(credential_type)},
        }));

        assert_eq!(usage.extra.get("cost"), Some(&json!(cost)));
    }

    #[rstest]
    #[case::same_input(json!(100), 40)]
    #[case::a_whole_float(json!(100.0), 40)]
    #[case::text(json!("100"), 40)]
    #[case::different_input(json!(99), 0)]
    fn the_serving_providers_cache_counts_apply_when_its_input_matches(
        #[case] upstream_input: Value,
        #[case] cached: u64,
    ) {
        let usage = usage_after(json!({
            "gateway": {"routing": routing("system")},
            "openai": {"usage": {"input_tokens": upstream_input, "input_tokens_details": {"cached_tokens": 40}}},
        }));

        assert_eq!(usage.cached_tokens, cached);
        assert_eq!(usage.extra.get("cost"), None);
    }
}
