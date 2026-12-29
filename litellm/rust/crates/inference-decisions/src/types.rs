//! What a Decisions call takes in and gives back: the caller's body, the deployment it goes to,
//! and the reply in the caller's format

use std::time::Duration;

use litellm_auth::VertexParams;
use litellm_secret_value::SecretValue;

use litellm_llms_types::formats::decisions::{
    DecisionsIRUsage, OpenAIDecisionRequest, OpenAIDecisionResponse, SystemOneRequest,
    SystemOneResponse,
};
use litellm_llms_types::headers::ProviderSpecificHeaders;

/// The request as the caller sent it, in one of the two formats
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsBody {
    SystemOne(SystemOneRequest),
    OpenAi(OpenAIDecisionRequest),
}

/// A deployment's own `model_info` flags, which win over the model catalog
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeploymentCapabilities {
    pub mode: Option<String>,
    pub supports_box_questions: Option<bool>,
    pub supports_audio_input: Option<bool>,
    pub supports_video_input: Option<bool>,
    pub supports_pdf_input: Option<bool>,
}

/// What the model catalog says about the deployment's model
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CatalogFacts {
    /// The catalog lists the model with a decisions mode
    pub decisions_mode: Option<bool>,
    pub supports_box_questions: bool,
    pub supports_audio_input: bool,
    pub supports_video_input: bool,
    pub supports_pdf_input: bool,
    /// The Vertex AI locations the model is served in
    pub supported_regions: Vec<String>,
}

/// One Decisions call: the caller's body and the deployment it goes to
#[derive(Clone, PartialEq, veil::Redact)]
pub struct DecisionsRequest {
    pub body: DecisionsBody,
    /// The deployment's model, which may carry its provider as a `provider/` prefix
    pub model: String,
    pub custom_llm_provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key: Option<SecretValue>,
    #[redact(with = "[REDACTED]")]
    pub extra_headers: Vec<(String, String)>,
    /// Headers the proxy forwards from the client, each scoped to the providers it is for
    #[redact(with = "[REDACTED]")]
    pub provider_specific_header: Option<ProviderSpecificHeaders>,
    pub timeout: Option<Duration>,
    /// How long opening the connection may take, for a call with a `timeout`. The HTTP client's own limit when `None`
    pub connect_timeout: Option<Duration>,
    /// The caller's own `drop_params`, which a LiteLLM proxy hop passes on
    pub caller_drop_params: bool,
    /// `drop_params` from the caller or from the proxy's settings
    pub drop_params: bool,
    pub deployment: DeploymentCapabilities,
    pub catalog: CatalogFacts,
    /// The deployment's Google credentials, project and location, which only Vertex AI reads
    pub vertex: VertexParams,
    pub pricing: Option<litellm_inference::pricing::PricingIdentity>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsResponseBody {
    SystemOne(SystemOneResponse),
    OpenAi(OpenAIDecisionResponse),
}

/// The response for the caller and what the call cost and used
#[derive(Clone, PartialEq, veil::Redact)]
pub struct DecisionsReply {
    pub body: DecisionsResponseBody,
    pub custom_llm_provider: &'static str,
    /// The base the call was sent to, the provider's own when the request named none
    #[redact(with = "[REDACTED]")]
    pub api_base: String,
    /// The model the call was sent to, after the provider's own naming
    pub model: String,
    /// The model the provider says served the call
    pub response_model: Option<String>,
    pub usage: Option<DecisionsIRUsage>,
    /// What the provider says the call cost, when it says so
    pub provider_cost: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    fn a_request_hides_its_key_and_headers_from_debug() {
        let request = DecisionsRequest {
            body: DecisionsBody::SystemOne(
                serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}}))
                    .unwrap(),
            ),
            model: "hosted_vllm/m".to_owned(),
            custom_llm_provider: None,
            api_base: None,
            api_key: Some(SecretValue::new("credential-value")),
            extra_headers: vec![("x-upstream-auth".to_owned(), "header-credential".to_owned())],
            provider_specific_header: None,
            timeout: None,
            connect_timeout: None,
            caller_drop_params: false,
            drop_params: false,
            deployment: DeploymentCapabilities::default(),
            catalog: CatalogFacts::default(),
            vertex: VertexParams::default(),
            pricing: None,
        };

        let debug = format!("{request:?}");

        assert!(!debug.contains("credential-value"), "{debug}");
        assert!(!debug.contains("header-credential"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }
}
