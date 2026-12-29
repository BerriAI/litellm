//! Databricks Decisions: the `ai_decide` AI Function on the workspace, whose answers come wrapped
//! in `response`, or System One on a serving endpoint's `invocations`

use serde_json::{Map, Value};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::DecisionsIRRequest;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, HostCredential, UnsupportedDecisionsRequest, systemone_body,
};
use crate::url_utils::join_api_base;

const AI_DECIDE_MODEL: &str = "ai_decide";
const AI_DECIDE_PATH: &str = "/api/2.0/ai-functions/ai-decide";
const OAUTH_SECRET_NAMES: [&str; 2] = ["DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"];

pub struct DatabricksDecisionsConfig;

pub const DATABRICKS_DECISIONS_CONFIG: DatabricksDecisionsConfig = DatabricksDecisionsConfig;

impl BaseDecisionsConfig for DatabricksDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["DATABRICKS_API_KEY", "DATABRICKS_TOKEN"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["DATABRICKS_API_BASE"]
    }

    fn missing_api_base_message(&self, custom_llm_provider: &str) -> String {
        format!(
            "api_base is required for Decisions provider '{custom_llm_provider}': set DATABRICKS_API_BASE to https://<workspace-host>/serving-endpoints"
        )
    }

    fn host_credential(&self) -> Option<HostCredential> {
        Some(HostCredential::ApiKey)
    }

    fn secret_names(&self) -> Vec<&'static str> {
        [self.api_key_env(), self.api_base_env(), &OAUTH_SECRET_NAMES].concat()
    }

    fn needs_host_credential(&self, _api_base: &str, secrets: &dyn Lookup) -> bool {
        OAUTH_SECRET_NAMES
            .iter()
            .all(|name| secrets.get(name).is_some_and(|value| !value.is_empty()))
    }

    fn canonical_model(&self, model: &str) -> Result<String, UnsupportedDecisionsRequest> {
        if model == AI_DECIDE_MODEL || is_serving_endpoint_name(model) {
            return Ok(model.to_owned());
        }
        Err(UnsupportedDecisionsRequest {
            reason: format!(
                "Databricks decisions model must be '{AI_DECIDE_MODEL}' (the ai_decide AI Function) or a bare serving endpoint name (letters, digits, '-', '_' and '.', with no '/', '?', '#', spaces, or a leading '.'), e.g. databricks-openjev-qwen35-4b"
            ),
        })
    }

    fn get_complete_url(&self, api_base: &str, model: &str) -> String {
        if model == AI_DECIDE_MODEL {
            return join_api_base(workspace_host(api_base), AI_DECIDE_PATH);
        }
        join_api_base(api_base, &format!("{model}/invocations"))
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        let mut body = systemone_body(model, request);
        if model == AI_DECIDE_MODEL
            && let Some(fields) = body.as_object_mut()
        {
            fields.shift_remove("model");
        }
        Ok(body)
    }

    fn unwrap_response(&self, payload: Value) -> Value {
        match payload {
            Value::Object(fields) => ai_decide_response(fields),
            other => other,
        }
    }
}

fn is_serving_endpoint_name(model: &str) -> bool {
    let mut characters = model.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric() || matches!(first, '_' | '-'))
        && characters.all(|rest| rest.is_ascii_alphanumeric() || matches!(rest, '.' | '_' | '-'))
}

fn workspace_host(api_base: &str) -> &str {
    let trimmed = api_base.trim_end_matches('/');
    trimmed
        .strip_suffix("/serving-endpoints")
        .unwrap_or(trimmed)
}

/// An ai_decide reply with its `response` lifted to the top, as a System One response
fn ai_decide_response(payload: Map<String, Value>) -> Value {
    let Some(response) = payload
        .get("response")
        .and_then(Value::as_object)
        .filter(|response| response.get("answers").is_some_and(Value::is_object))
    else {
        return Value::Object(payload);
    };
    let mut lifted: Map<String, Value> = payload
        .iter()
        .filter(|(name, _)| *name != "response")
        .chain(response)
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if let Some(Value::Object(answers)) = lifted.get_mut("answers") {
        answers.values_mut().for_each(rename_noul_probability);
    }
    Value::Object(lifted)
}

fn rename_noul_probability(answer: &mut Value) {
    if let Value::Object(fields) = answer
        && fields.get("type") == Some(&Value::from("noul"))
        && let Some(probability) = fields.shift_remove("probability")
    {
        fields.insert("noul".to_owned(), probability);
    }
}
