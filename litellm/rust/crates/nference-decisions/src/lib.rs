//! Request contracts for the decisions API routes.

use std::collections::BTreeMap;

use serde::Deserialize;

pub type DecisionInput = serde_json::Value;
pub type DecisionQuestion = serde_json::Value;

/// An ordered question list about an input value.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DecisionsRequest {
    pub model: String,
    pub input: DecisionInput,
    pub questions: Vec<DecisionQuestion>,
}

/// Questions addressed by name about a state value.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: serde_json::Value,
    pub questions: BTreeMap<String, DecisionQuestion>,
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
