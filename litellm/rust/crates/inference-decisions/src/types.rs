//! What a Decisions call takes in and gives back: the caller's body, the deployment it goes to,
//! and the reply in the caller's format

use std::time::Duration;

use litellm_auth::VertexParams;
use litellm_model_catalog::Catalog;
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value};

use litellm_llms_types::formats::decisions::{
    DecisionsIRUsage, OpenAIDecisionRequest, OpenAIDecisionResponse, SystemOneRequest,
    SystemOneResponse,
};
use litellm_llms_types::headers::ProviderSpecificHeaders;

use crate::{provider::DecisionsProvider, validate};

/// The two request formats a caller writes, each answered in kind
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum CallerFormat {
    SystemOne,
    #[serde(rename = "openai")]
    #[strum(serialize = "openai")]
    OpenAi,
}

/// The request as the caller sent it, in one of the two formats
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsBody {
    SystemOne(SystemOneRequest),
    OpenAi(OpenAIDecisionRequest),
}

impl DecisionsBody {
    pub fn read(format: CallerFormat, body: Value) -> Result<Self, serde_json::Error> {
        match format {
            CallerFormat::SystemOne => serde_json::from_value(body).map(Self::SystemOne),
            CallerFormat::OpenAi => serde_json::from_value(body).map(Self::OpenAi),
        }
    }

    /// Whether the body passes every rule of its format, before any `drop_params` leniency
    pub fn is_valid(&self) -> bool {
        if !validate::keeps_its_formats_rules(self) {
            return false;
        }
        match self {
            Self::SystemOne(body) => {
                body.images
                    .iter()
                    .all(|image| validate::is_well_formed_image(image.into()))
                    && body
                        .assets
                        .iter()
                        .all(|(reference, asset)| validate::asset(reference, asset).is_ok())
                    && body
                        .extra
                        .get("safety_identifier")
                        .is_none_or(|identifier| identifier.is_null() || identifier.is_string())
            }
            Self::OpenAi(body) => {
                validate::has_known_prompt_cache_fields(body)
                    && body
                        .prompt_cache_key
                        .as_ref()
                        .is_none_or(|key| validate::is_prompt_cache_key(key))
            }
        }
    }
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

impl DeploymentCapabilities {
    pub fn read(model_info: &Map<String, Value>) -> Self {
        let flag = |name: &str| model_info.get(name).and_then(Value::as_bool);
        Self {
            mode: model_info
                .get("mode")
                .and_then(Value::as_str)
                .map(str::to_owned),
            supports_box_questions: flag("supports_box_questions"),
            supports_audio_input: flag("supports_audio_input"),
            supports_video_input: flag("supports_video_input"),
            supports_pdf_input: flag("supports_pdf_input"),
        }
    }
}

/// What the model catalog says about the deployment's model
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CatalogFacts {
    /// The catalog lists the model with a decisions mode
    pub decisions_mode: Option<bool>,
    /// What a Decisions row says the model takes. A row of another mode describes that mode
    pub supports_box_questions: bool,
    pub supports_audio_input: bool,
    pub supports_video_input: bool,
    pub supports_pdf_input: bool,
    /// The Vertex AI locations the model is served in
    pub supported_regions: Vec<String>,
}

/// The catalog's row of a model, read under `provider/model` first and the bare model second, as
/// Python's model info lookup reads it
pub fn catalog_row<'a>(
    catalog: &'a Catalog,
    model: &str,
    provider: Option<&str>,
) -> Option<&'a Map<String, Value>> {
    let bare = bare_model(model, provider);
    provider
        .and_then(|provider| catalog.get(&format!("{provider}/{bare}")))
        .or_else(|| catalog.get(bare))
}

fn bare_model<'a>(model: &'a str, provider: Option<&str>) -> &'a str {
    model
        .split_once('/')
        .filter(|(prefix, _)| Some(*prefix) == provider)
        .map_or(model, |(_, rest)| rest)
}

impl CatalogFacts {
    /// Read by the name the provider's config knows the model under
    pub fn read(catalog: &Catalog, model: &str, provider: Option<&str>) -> Self {
        let bare = bare_model(model, provider);
        let canonical = provider
            .and_then(|provider| provider.parse::<DecisionsProvider>().ok())
            .and_then(|provider| provider.config(bare).canonical_model(bare).ok());
        let Some(fields) = catalog_row(catalog, canonical.as_deref().unwrap_or(model), provider)
        else {
            return Self::default();
        };
        let decisions_mode = fields
            .get("mode")
            .and_then(Value::as_str)
            .map(|mode| matches!(mode, "decisions" | "evaluation"));
        let flag = |name: &str| {
            decisions_mode == Some(true) && fields.get(name).and_then(Value::as_bool) == Some(true)
        };
        Self {
            decisions_mode,
            supports_box_questions: flag("supports_box_questions"),
            supports_audio_input: flag("supports_audio_input"),
            supports_video_input: flag("supports_video_input"),
            supports_pdf_input: flag("supports_pdf_input"),
            supported_regions: fields
                .get("supported_regions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|region| region.as_str().map(str::to_owned))
                .collect(),
        }
    }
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

    #[rstest]
    #[case::cloudflare_short_name("clef-omni", Some("cloudflare"))]
    #[case::cloudflare_prefixed("cloudflare/clef-omni", Some("cloudflare"))]
    #[case::cloudflare_full_name("@cf/cloudflare/clef-omni", Some("cloudflare"))]
    fn the_catalog_is_read_by_the_providers_own_name_for_the_model(
        #[case] model: &str,
        #[case] provider: Option<&str>,
    ) {
        let catalog = Catalog::parse(
            json!({"cloudflare/@cf/cloudflare/clef-omni": {
                "litellm_provider": "cloudflare", "mode": "decisions", "supports_audio_input": true,
            }})
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value;

        assert!(CatalogFacts::read(&catalog, model, provider).supports_audio_input);
    }

    #[rstest]
    #[case::decisions(json!("decisions"), true)]
    #[case::evaluation(json!("evaluation"), true)]
    #[case::chat(json!("chat"), false)]
    #[case::unnamed(json!(null), false)]
    fn only_a_decisions_row_says_what_the_model_takes(#[case] mode: Value, #[case] takes: bool) {
        let catalog = Catalog::parse(
            json!({"typesafe/jev": {
                "litellm_provider": "typesafe",
                "mode": mode,
                "supports_box_questions": true,
                "supports_audio_input": true,
                "supports_video_input": true,
                "supports_pdf_input": true,
            }})
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value;

        let facts = CatalogFacts::read(&catalog, "jev", Some("typesafe"));

        assert_eq!(
            [
                facts.supports_box_questions,
                facts.supports_audio_input,
                facts.supports_video_input,
                facts.supports_pdf_input,
            ],
            [takes; 4]
        );
    }

    #[rstest]
    #[case::string(json!("user-1"), true)]
    #[case::null(json!(null), true)]
    #[case::number(json!(7), false)]
    fn a_systemone_safety_identifier_is_text(#[case] identifier: Value, #[case] valid: bool) {
        let body = DecisionsBody::read(
            CallerFormat::SystemOne,
            json!({
                "model": "m",
                "state": "s",
                "questions": {"q": {"type": "noul", "instructions": "i"}},
                "safety_identifier": identifier,
            }),
        )
        .unwrap();

        assert_eq!(body.is_valid(), valid);
    }

    #[rstest]
    #[case::plain(json!({"mode": "explicit"}), json!({"mode": "implicit"}), true)]
    #[case::known_ttls(json!({"mode": "explicit", "ttl": "30m"}), json!({"ttl": "12h"}), true)]
    #[case::breakpoint_ttl(json!({"mode": "explicit", "ttl": "7d"}), json!({}), false)]
    #[case::breakpoint_field(json!({"mode": "explicit", "scope": "org"}), json!({}), false)]
    #[case::option_mode(json!({"mode": "explicit"}), json!({"mode": "auto"}), false)]
    #[case::option_ttl(json!({"mode": "explicit"}), json!({"ttl": "7d"}), false)]
    #[case::option_field(json!({"mode": "explicit"}), json!({"scope": "org"}), false)]
    fn unlisted_prompt_cache_fields_are_not_valid(
        #[case] breakpoint: Value,
        #[case] options: Value,
        #[case] valid: bool,
    ) {
        let body = DecisionsBody::read(
            CallerFormat::OpenAi,
            json!({
                "model": "m",
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": "t", "prompt_cache_breakpoint": breakpoint},
                ]}],
                "questions": [{"type": "predicate", "instructions": "i"}],
                "prompt_cache_options": options,
            }),
        )
        .unwrap();

        assert_eq!(body.is_valid(), valid);
    }
}
