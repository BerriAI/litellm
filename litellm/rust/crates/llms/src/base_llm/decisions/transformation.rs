//! Provider-independent request utilities and the decisions adapter contract.

use std::collections::BTreeSet;

use litellm_llms_types::formats::decisions::{
    DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse,
};
use serde_json::Value;

use crate::{Error, base_llm::auth::ValidatedEnvironment};

pub trait BaseDecisionsConfig: Sync {
    /// The secrets required when call arguments omit credentials or a base URL.
    fn secret_names(
        &self,
        api_key: Option<&str>,
        api_base: Option<&str>,
    ) -> &'static [&'static str];

    /// Validates credentials and builds provider authentication.
    fn validate_environment(
        &self,
        api_key: Option<&str>,
        api_base: Option<&str>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error>;

    /// Resolves the provider endpoint URL.
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> String;

    /// Converts a normalized request to the provider wire shape.
    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, Error>;

    /// Converts the provider reply to the normalized response shape.
    fn transform_decisions_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
        model: &str,
    ) -> Result<DecisionsIRResponse, Error>;
}

pub fn decisions_text(value: &Value) -> String {
    value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| serde_json::to_string(value).unwrap_or_default())
}

pub fn question_keys(questions: &[DecisionsIRQuestion]) -> Vec<String> {
    let names = questions
        .iter()
        .filter_map(|question| question.name.as_deref());
    let names = names.collect::<Vec<_>>();
    if names.len() == questions.len()
        && names.iter().copied().collect::<BTreeSet<_>>().len() == names.len()
    {
        names.into_iter().map(str::to_owned).collect()
    } else {
        (0..questions.len())
            .map(|index| index.to_string())
            .collect()
    }
}

pub fn choice_key(value: &Value) -> Option<String> {
    match value {
        Value::String(value) => Some(value.clone()),
        Value::Bool(value) => Some(value.to_string()),
        _ => None,
    }
}
