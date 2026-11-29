//! Request types for the ordered decisions and named systemone APIs.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

pub type DecisionInput = Value;
pub type DecisionQuestion = Value;

/// An ordered question list about an input value.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DecisionsRequest {
    pub model: String,
    pub input: DecisionInput,
    pub questions: Vec<DecisionQuestion>,
    #[serde(default)]
    pub safety_identifier: Option<String>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub prompt_cache_options: Option<Value>,
    #[serde(default)]
    pub audio: Option<Vec<Value>>,
    #[serde(default)]
    pub videos: Option<Vec<Value>>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Questions addressed by name about a state value.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: Value,
    pub questions: BTreeMap<String, DecisionQuestion>,
    #[serde(default)]
    pub images: Option<Vec<Value>>,
    #[serde(default)]
    pub assets: Option<Value>,
    #[serde(default)]
    pub audio: Option<Vec<Value>>,
    #[serde(default)]
    pub videos: Option<Vec<Value>>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::{DecisionsRequest, SystemOneRequest};

    #[rstest]
    #[case::text_input(r#"{"model":"decision-model","input":"ticket","questions":[{"name":"first"},{"name":"second"}]}"#)]
    #[case::message_input(r#"{"model":"decision-model","input":[{"role":"user","content":"ticket"}],"questions":[{"name":"first"},{"name":"second"}]}"#)]
    fn decisions_request_preserves_question_order(#[case] body: &str) {
        let request: DecisionsRequest = serde_json::from_str(body).unwrap();

        assert_eq!(request.questions.len(), 2);
        assert_eq!(request.questions[0]["name"], "first");
        assert_eq!(request.questions[1]["name"], "second");
    }

    #[rstest]
    #[case::text_state(r#"{"model":"decision-model","state":"ticket","questions":{"urgent":{"type":"noul"},"category":{"type":"choice"}}}"#)]
    #[case::json_state(r#"{"model":"decision-model","state":{"ticket":"ticket"},"questions":{"urgent":{"type":"noul"},"category":{"type":"choice"}}}"#)]
    fn systemone_request_preserves_question_names(#[case] body: &str) {
        let request: SystemOneRequest = serde_json::from_str(body).unwrap();

        assert_eq!(request.questions.len(), 2);
        assert_eq!(
            request.questions.get("urgent"),
            Some(&json!({"type": "noul"}))
        );
        assert_eq!(
            request.questions.get("category"),
            Some(&json!({"type": "choice"}))
        );
    }
}
