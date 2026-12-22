use litellm_python_compat::pydantic::ValidatedU64;
use serde_json::{Map, Value};

use super::media::{DecisionsBox, DecisionsMedia, null_as_empty};

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PromptCacheBreakpointMode {
    Explicit,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIDecisionPromptCacheBreakpoint {
    pub mode: PromptCacheBreakpointMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIDecisionPromptCacheOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIDecisionInputText {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_breakpoint: Option<OpenAIDecisionPromptCacheBreakpoint>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIDecisionInputImage {
    pub image_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_breakpoint: Option<OpenAIDecisionPromptCacheBreakpoint>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIDecisionInputJson {
    pub data: OpenAIDecisionJsonData,
}

/// A PDF, as a data URL in `file_data` or an `http(s)` URL in `file_url`
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIDecisionInputFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
}

/// An object, or a list of objects
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum OpenAIDecisionJsonData {
    Object(Map<String, Value>),
    Objects(Vec<Map<String, Value>>),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIDecisionContentPart {
    InputText(OpenAIDecisionInputText),
    InputImage(OpenAIDecisionInputImage),
    InputFile(OpenAIDecisionInputFile),
    InputJson(OpenAIDecisionInputJson),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Default, Eq, strum::IntoStaticStr)]
#[serde(rename_all = "lowercase")]
pub enum OpenAIDecisionRole {
    #[default]
    #[strum(serialize = "user")]
    User,
    #[strum(serialize = "developer")]
    Developer,
    #[strum(serialize = "system")]
    System,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Default, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OpenAIDecisionMessageKind {
    #[default]
    Message,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum OpenAIDecisionContent {
    Text(String),
    Parts(Vec<OpenAIDecisionContentPart>),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIDecisionInputMessage {
    #[serde(default)]
    pub role: OpenAIDecisionRole,
    #[serde(rename = "type", default)]
    pub kind: OpenAIDecisionMessageKind,
    pub content: OpenAIDecisionContent,
}

impl OpenAIDecisionInputMessage {
    /// Python's rule that developer and system messages hold only input text
    pub fn has_only_text_where_required(&self) -> bool {
        match (&self.role, &self.content) {
            (OpenAIDecisionRole::User, _) | (_, OpenAIDecisionContent::Text(_)) => true,
            (_, OpenAIDecisionContent::Parts(parts)) => parts
                .iter()
                .all(|part| matches!(part, OpenAIDecisionContentPart::InputText(_))),
        }
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum OpenAIDecisionInput {
    Text(String),
    Messages(Vec<OpenAIDecisionInputMessage>),
}

/// A choice value. A boolean is sent to System One as `"true"` or `"false"`
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(untagged)]
pub enum OpenAIChoiceValue {
    Bool(bool),
    Text(String),
}

impl OpenAIChoiceValue {
    pub fn systemone_key(&self) -> &str {
        match self {
            Self::Bool(true) => "true",
            Self::Bool(false) => "false",
            Self::Text(text) => text,
        }
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIChoiceOption {
    pub value: OpenAIChoiceValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIScoreLevel {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIPredicateQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub instructions: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIChoiceQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub instructions: String,
    pub choices: Vec<OpenAIChoiceOption>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIScoreQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub instructions: String,
    pub levels: Vec<OpenAIScoreLevel>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct OpenAIBoxQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub instructions: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum OpenAIDecisionQuestion {
    Predicate(OpenAIPredicateQuestion),
    Choice(OpenAIChoiceQuestion),
    Score(OpenAIScoreQuestion),
    Box(OpenAIBoxQuestion),
}

/// An OpenAI-format request, as callers send it to `/v1/decisions` and as OpenAI receives it
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIDecisionRequest {
    pub model: String,
    pub input: OpenAIDecisionInput,
    pub questions: Vec<OpenAIDecisionQuestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<OpenAIDecisionPromptCacheOptions>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub audio: Vec<DecisionsMedia>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub videos: Vec<DecisionsMedia>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub documents: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIPredicateAnswer {
    #[serde(deserialize_with = "Option::deserialize")]
    pub name: Option<String>,
    pub probability: f64,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIChoiceProbability {
    pub value: OpenAIChoiceValue,
    pub probability: f64,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIChoiceAnswer {
    #[serde(deserialize_with = "Option::deserialize")]
    pub name: Option<String>,
    pub choice: OpenAIChoiceValue,
    pub probabilities: Vec<OpenAIChoiceProbability>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIScoreProbability {
    pub value: i64,
    pub label: String,
    pub probability: f64,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIScoreAnswer {
    #[serde(deserialize_with = "Option::deserialize")]
    pub name: Option<String>,
    pub score: f64,
    pub probabilities: Vec<OpenAIScoreProbability>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIBoxAnswer {
    #[serde(deserialize_with = "Option::deserialize")]
    pub name: Option<String>,
    #[serde(rename = "box", deserialize_with = "Option::deserialize")]
    pub region: Option<DecisionsBox>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found: Option<f64>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIRefusalAnswer {
    #[serde(deserialize_with = "Option::deserialize")]
    pub name: Option<String>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum OpenAIDecisionAnswer {
    Predicate(OpenAIPredicateAnswer),
    Choice(OpenAIChoiceAnswer),
    Score(OpenAIScoreAnswer),
    Box(OpenAIBoxAnswer),
    Refusal(OpenAIRefusalAnswer),
}

#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct OpenAIDecisionCacheWriteTokensDetails {
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub ttl_30m_tokens: u64,
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub ttl_12h_tokens: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct OpenAIDecisionInputTokensDetails {
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub cached_tokens: u64,
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub cache_write_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens_details: Option<OpenAIDecisionCacheWriteTokensDetails>,
}

#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct OpenAIDecisionOutputTokensDetails {
    #[serde(default)]
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub reasoning_tokens: u64,
}

#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIDecisionUsage {
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub input_tokens: u64,
    #[serde(default)]
    pub input_tokens_details: OpenAIDecisionInputTokensDetails,
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub output_tokens: u64,
    #[serde(default)]
    pub output_tokens_details: OpenAIDecisionOutputTokensDetails,
    #[serde_as(deserialize_as = "ValidatedU64")]
    pub total_tokens: u64,
}

/// An OpenAI-format response: one answer per question, in question order
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct OpenAIDecisionResponse {
    pub model: String,
    pub answers: Vec<OpenAIDecisionAnswer>,
    pub usage: OpenAIDecisionUsage,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    fn an_openai_usage_reads_its_counts_as_pydantic_reads_ints() {
        let usage: OpenAIDecisionUsage = serde_json::from_value(json!({
            "input_tokens": "1000",
            "input_tokens_details": {"cached_tokens": 4.0, "cache_write_tokens": "2"},
            "output_tokens": 3.0,
            "total_tokens": "1_003",
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_value(usage).unwrap(),
            json!({
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
                "output_tokens": 3,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 1003,
            })
        );
    }

    #[rstest]
    #[case::text(json!("Is this spam?"), json!("Is this spam?"))]
    #[case::messages(
        json!([
            {"role": "developer", "content": "Be strict"},
            {"content": [
                {"type": "input_text", "text": "Look", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}},
                {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "low"},
                {"type": "input_json", "data": [{"a": 1}]},
            ]},
        ]),
        json!([
            {"role": "developer", "type": "message", "content": "Be strict"},
            {"role": "user", "type": "message", "content": [
                {"type": "input_text", "text": "Look", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}},
                {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "low"},
                {"type": "input_json", "data": [{"a": 1}]},
            ]},
        ]),
    )]
    fn an_input_writes_what_was_sent_with_pythons_defaults(
        #[case] input: Value,
        #[case] written: Value,
    ) {
        let read: OpenAIDecisionInput = serde_json::from_value(input).unwrap();

        assert_eq!(serde_json::to_value(read).unwrap(), written);
    }

    #[rstest]
    #[case::user(OpenAIDecisionRole::User, "user")]
    #[case::developer(OpenAIDecisionRole::Developer, "developer")]
    #[case::system(OpenAIDecisionRole::System, "system")]
    fn a_role_names_itself_as_it_is_written(#[case] role: OpenAIDecisionRole, #[case] name: &str) {
        assert_eq!(<&'static str>::from(role), name);
        assert_eq!(serde_json::to_value(role).unwrap(), json!(name));
    }

    #[rstest]
    fn a_message_gets_pythons_default_role_and_type() {
        let read: OpenAIDecisionInputMessage =
            serde_json::from_value(json!({"content": "hi"})).unwrap();

        assert_eq!(
            serde_json::to_value(read).unwrap(),
            json!({"role": "user", "type": "message", "content": "hi"})
        );
    }

    #[rstest]
    #[case::unknown_part_key(json!({"content": [{"type": "input_text", "text": "a", "extra": 1}]}))]
    #[case::unknown_message_key(json!({"content": "a", "extra": 1}))]
    #[case::file_breakpoint(json!({"content": [{"type": "input_file", "file_url": "u", "prompt_cache_breakpoint": {"mode": "explicit"}}]}))]
    #[case::json_scalar(json!({"content": [{"type": "input_json", "data": 1}]}))]
    #[case::unknown_role(json!({"role": "assistant", "content": "a"}))]
    fn a_message_python_forbids_is_refused(#[case] message: Value) {
        assert!(serde_json::from_value::<OpenAIDecisionInputMessage>(message).is_err());
    }

    #[rstest]
    #[case::user_image(json!({"content": [{"type": "input_image", "image_url": "u"}]}), true)]
    #[case::system_text(json!({"role": "system", "content": [{"type": "input_text", "text": "a"}]}), true)]
    #[case::developer_string(json!({"role": "developer", "content": "a"}), true)]
    #[case::developer_image(json!({"role": "developer", "content": [{"type": "input_image", "image_url": "u"}]}), false)]
    #[case::system_file(json!({"role": "system", "content": [{"type": "input_file", "file_url": "u"}]}), false)]
    #[case::system_json(json!({"role": "system", "content": [{"type": "input_json", "data": {}}]}), false)]
    fn developer_and_system_messages_hold_only_text(#[case] message: Value, #[case] allowed: bool) {
        let read: OpenAIDecisionInputMessage = serde_json::from_value(message).unwrap();

        assert_eq!(read.has_only_text_where_required(), allowed);
    }

    #[rstest]
    #[case::text(json!("yes"), "yes")]
    #[case::true_value(json!(true), "true")]
    #[case::false_value(json!(false), "false")]
    fn a_choice_value_has_its_system_one_key(#[case] value: Value, #[case] key: &str) {
        let read: OpenAIChoiceValue = serde_json::from_value(value).unwrap();

        assert_eq!(read.systemone_key(), key);
    }

    #[rstest]
    fn a_response_writes_what_python_writes() {
        let response: OpenAIDecisionResponse = serde_json::from_value(json!({
            "model": "m",
            "answers": [
                {"type": "predicate", "name": null, "probability": 0.5},
                {"type": "choice", "name": "c", "choice": true, "probabilities": [{"value": true, "probability": 1}]},
                {"type": "refusal", "name": "r"},
            ],
            "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            r#"{"model":"m","answers":[{"type":"predicate","name":null,"probability":0.5},{"type":"choice","name":"c","choice":true,"probabilities":[{"value":true,"probability":1.0}],"confidence":null},{"type":"refusal","name":"r"}],"usage":{"input_tokens":1,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}}"#
        );
    }

    #[rstest]
    #[case::box_null_confidence(json!({"type": "box", "name": null, "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": null}), true)]
    #[case::box_missing_confidence(json!({"type": "box", "name": null, "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}), false)]
    #[case::box_not_found(json!({"type": "box", "name": null, "box": null, "confidence": null, "found": 0.03}), true)]
    #[case::box_missing_box(json!({"type": "box", "name": null, "confidence": null}), false)]
    #[case::box_missing_name(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": 0.5}), false)]
    #[case::predicate_missing_name(json!({"type": "predicate", "probability": 0.5}), false)]
    #[case::choice_missing_name(json!({"type": "choice", "choice": "a", "probabilities": []}), false)]
    #[case::choice_missing_confidence(json!({"type": "choice", "name": null, "choice": "a", "probabilities": []}), true)]
    #[case::score_missing_name(json!({"type": "score", "score": 1, "probabilities": []}), false)]
    #[case::score_missing_confidence(json!({"type": "score", "name": null, "score": 1, "probabilities": []}), true)]
    #[case::refusal_null_name(json!({"type": "refusal", "name": null}), true)]
    #[case::refusal_missing_name(json!({"type": "refusal"}), false)]
    fn an_answer_needs_the_keys_python_requires(#[case] answer: Value, #[case] reads: bool) {
        assert_eq!(
            serde_json::from_value::<OpenAIDecisionAnswer>(answer).is_ok(),
            reads
        );
    }
}
