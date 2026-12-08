//! Parallel Decisions: the System One wire in `fast` mode for the `decision` model, whose
//! refusals are dropped from the answers

use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Map, Value};
use url::Url;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{DecisionsIRRequest, DecisionsIRResponse};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, UnsupportedDecisionsRequest,
    api_key_header_environment, ir_to_systemone_request, parse_systemone_response, unversioned_url,
};

const PARALLEL_API_BASE: &str = "https://api.parallel.ai";
const DECISION_MODEL: &str = "decision";
const MAX_QUESTIONS: usize = 100;
const API_KEY_HEADER: &str = "x-api-key";

pub struct ParallelAiDecisionsConfig;

pub const PARALLEL_AI_DECISIONS_CONFIG: ParallelAiDecisionsConfig = ParallelAiDecisionsConfig;

impl ParallelAiDecisionsConfig {
    fn decisions_url(&self, api_base: Option<&str>) -> String {
        let url = self.get_complete_url(api_base.unwrap_or(PARALLEL_API_BASE), DECISION_MODEL);
        Url::parse(&url).map_or(url, String::from)
    }
}

impl BaseDecisionsConfig for ParallelAiDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["PARALLEL_AI_API_KEY", "PARALLEL_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["PARALLEL_AI_API_BASE"]
    }

    fn confidence_optional(&self) -> bool {
        true
    }

    fn openai_evidence_fields(&self) -> &'static [&'static str] {
        &["citations", "decision_id", "mode"]
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some(PARALLEL_API_BASE.to_owned())
    }

    fn resolve_connection(
        &self,
        api_base: Option<&str>,
        api_key: Option<&str>,
        secrets: &dyn Lookup,
    ) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
        let configured_base = self.resolve_api_base(None, secrets);
        let resolved_base = api_base
            .filter(|base| !base.is_empty())
            .map(str::to_owned)
            .or_else(|| configured_base.clone());
        if let Some(api_key) = api_key.filter(|key| !key.is_empty()) {
            return Ok((resolved_base, Some(api_key.to_owned())));
        }
        let destination = self.decisions_url(resolved_base.as_deref());
        if destination != self.decisions_url(None)
            && destination != self.decisions_url(configured_base.as_deref())
        {
            return Err(UnsupportedDecisionsRequest {
                reason: "Parallel Decisions requires an explicit api_key for a custom api_base unless the destination is configured in PARALLEL_AI_API_BASE".to_owned(),
            });
        }
        Ok((resolved_base, self.resolve_api_key(None, secrets)))
    }

    fn validate_environment(
        &self,
        headers: &[(String, String)],
        api_key: Option<&str>,
    ) -> Vec<(String, String)> {
        api_key_header_environment(headers, API_KEY_HEADER, api_key)
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        let trimmed = api_base.trim_end_matches('/');
        let trimmed = trimmed.strip_suffix("/v1/search").unwrap_or(trimmed);
        unversioned_url(
            trimmed.strip_suffix(self.path()).unwrap_or(trimmed),
            self.path(),
        )
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        if model != DECISION_MODEL {
            return Err(UnsupportedDecisionsRequest {
                reason: "Parallel Decisions supports the decision model".to_owned(),
            });
        }
        if request.questions.len() > MAX_QUESTIONS {
            return Err(UnsupportedDecisionsRequest {
                reason: format!("Parallel Decisions supports at most {MAX_QUESTIONS} questions"),
            });
        }
        let mut body = Map::from_iter([("mode".to_owned(), Value::from("fast"))]);
        if let Value::Object(fields) = serde_json::to_value(ir_to_systemone_request(model, request))
            .expect("System One requests serialize")
        {
            body.extend(fields.into_iter().filter(|(name, _)| name != "model"));
        }
        Ok(Value::Object(body))
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let response: ParallelResponse = serde_json::from_value(payload)?;
        let answers: Map<String, Value> = response
            .answers
            .into_iter()
            .filter(|(_, answer)| answer.get("type") != Some(&Value::from("refusal")))
            .map(|(name, answer)| (name, Value::Object(answer)))
            .collect();
        let systemone: Map<String, Value> = [
            ("mode".to_owned(), Value::String(response.mode)),
            ("answers".to_owned(), Value::Object(answers)),
        ]
        .into_iter()
        .chain(response.extra)
        .chain([("model".to_owned(), Value::from(DECISION_MODEL))])
        .collect();
        Ok(parse_systemone_response(Value::Object(systemone), request)?)
    }
}

#[derive(Deserialize)]
struct ParallelResponse {
    mode: String,
    answers: IndexMap<String, Map<String, Value>>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}
