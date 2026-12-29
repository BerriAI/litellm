//! Gemini Decisions: Google's own `/v1beta/decisions` wire, with questions keyed by name and the
//! input sent as text and inline image parts

use reqwest::header::HeaderMap;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use serde_with::serde_as;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsIRInput, DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse, DecisionsJson,
    DecisionsMedia, OpenAIDecisionContent, OpenAIDecisionContentPart, OpenAIDecisionInputMessage,
};
use litellm_python_compat::pydantic::ValidatedU64;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, SentRequest, UnsupportedDecisionsRequest,
    api_key_header_environment, is_remote, parse_systemone_response, read_decisions_response,
    systemone_body, systemone_keys,
};

const PDF_MEDIA_TYPE: &str = "application/pdf";
const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com";
const API_KEY_HEADER: &str = "x-goog-api-key";
const PREDICATE_INSTRUCTIONS: &str = "Does the input match the true rather than false criteria?";
const CHOICE_INSTRUCTIONS: &str = "Choose the option that best matches the input.";
const SCORE_INSTRUCTIONS: &str = "Rate the input against the ordered criteria.";

/// `names_unnamed_model_under` is the provider Python's `GeminiSystemOneConfig`, the config a System One
/// caller uses, names a model with when the answer names none
pub struct GeminiDecisionsConfig {
    pub(crate) names_unnamed_model_under: Option<&'static str>,
}

pub const GEMINI_DECISIONS_CONFIG: GeminiDecisionsConfig = GeminiDecisionsConfig {
    names_unnamed_model_under: None,
};

pub const GEMINI_SYSTEMONE_CONFIG: GeminiDecisionsConfig = GeminiDecisionsConfig {
    names_unnamed_model_under: Some("gemini"),
};

impl BaseDecisionsConfig for GeminiDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1beta/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["GEMINI_API_BASE"]
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn max_images(&self) -> Option<usize> {
        Some(16)
    }

    fn max_total_image_bytes(&self) -> Option<usize> {
        Some(20 * 1024 * 1024)
    }

    fn fetches_within_total_image_bytes(&self) -> bool {
        true
    }

    fn systemone_config(&self) -> Option<&'static dyn BaseDecisionsConfig> {
        Some(&GEMINI_SYSTEMONE_CONFIG)
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some(GEMINI_API_BASE.to_owned())
    }

    fn resolve_connection(
        &self,
        api_base: Option<&str>,
        api_key: Option<&str>,
        secrets: &dyn Lookup,
    ) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
        if api_base.is_some_and(|base| !base.is_empty()) && api_key.is_none_or(str::is_empty) {
            return Err(UnsupportedDecisionsRequest {
                reason: "When overriding api_base for Gemini Decisions, supply an explicit api_key to prevent sending the shared Google key to a custom host".to_owned(),
            });
        }
        Ok((
            self.resolve_api_base(api_base, secrets),
            self.resolve_api_key(api_key, secrets),
        ))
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
        format!(
            "{}{}",
            trimmed.strip_suffix("/v1beta").unwrap_or(trimmed),
            self.path()
        )
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        if request
            .questions
            .iter()
            .any(|question| matches!(question, DecisionsIRQuestion::Box(_)))
        {
            return Err(UnsupportedDecisionsRequest {
                reason: "Gemini Decisions does not support box questions".to_owned(),
            });
        }
        let parts: Vec<Value> = input_parts(&request.input)
            .into_iter()
            .chain(request.documents.iter().map(document))
            .chain(request.audio.iter().map(|audio| media(audio, "audio")))
            .chain(request.videos.iter().map(|video| media(video, "video")))
            .collect();
        let questions: Map<String, Value> = systemone_keys(&request.questions)
            .into_iter()
            .zip(request.questions.iter().map(question))
            .collect();
        Ok(json!({"model": model, "input": parts, "questions": questions}))
    }

    /// The System One form of the request, as Python logs it
    fn logged_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        Ok(systemone_body(model, request))
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let mut response: GeminiResponse = serde_json::from_value(payload)?;
        let blocked = match response.extra.get("prompt_feedback") {
            None | Some(Value::Null) => false,
            Some(feedback) => serde_json::from_value::<GeminiPromptFeedback>(feedback.clone())?
                .block_reason
                .is_some(),
        };
        if response.answers.is_none() && !blocked {
            return Err(DecisionsResponseError::Unreadable(
                serde::de::Error::custom(
                    "the response has neither answers nor a prompt_feedback block_reason",
                ),
            ));
        }
        let mut systemone = std::mem::take(&mut response.extra);
        systemone.insert(
            "answers".to_owned(),
            Value::Object(response.answers.unwrap_or_default()),
        );
        if let Some(usage) = response.usage {
            let (input, output) = (usage.total_input_tokens, usage.total_output_tokens);
            let counts: Map<String, Value> = [
                ("total_input_tokens".to_owned(), input.into()),
                ("total_output_tokens".to_owned(), output.into()),
            ]
            .into_iter()
            .chain(usage.extra)
            .chain([
                ("input_tokens".to_owned(), input.into()),
                ("output_tokens".to_owned(), output.into()),
            ])
            .collect();
            systemone.insert("usage".to_owned(), Value::Object(counts));
        }
        Ok(parse_systemone_response(Value::Object(systemone), request)?)
    }

    fn transform_decisions_response(
        &self,
        sent: &SentRequest<'_>,
        _headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let response = read_decisions_response(self, body, request)?;
        let named = self
            .names_unnamed_model_under
            .map(|provider| format!("{provider}/{}", sent.model));
        Ok(DecisionsIRResponse {
            model: response.model.or(named),
            ..response
        })
    }
}

#[serde_as]
#[derive(Deserialize)]
struct GeminiUsage {
    #[serde_as(deserialize_as = "ValidatedU64")]
    total_input_tokens: u64,
    #[serde_as(deserialize_as = "ValidatedU64")]
    #[serde(default)]
    total_output_tokens: u64,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

/// Python's `_GeminiPromptFeedback`: Google answers a blocked input with a 200 that carries no
/// `answers`, only a `prompt_feedback` naming why
#[derive(Deserialize)]
struct GeminiPromptFeedback {
    #[serde(default)]
    block_reason: Option<String>,
}

/// Python's `_GeminiResponse`: `answers` may be missing only beside a `prompt_feedback` with a
/// `block_reason`, and then the call answers nothing
#[derive(Deserialize)]
struct GeminiResponse {
    #[serde(default)]
    answers: Option<Map<String, Value>>,
    #[serde(default)]
    usage: Option<GeminiUsage>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn text(value: &DecisionsJson) -> Value {
    Value::String(value.text())
}

fn instructions(instructions: Option<&DecisionsJson>, default: &str) -> Value {
    instructions.map_or_else(|| Value::from(default), text)
}

fn description(description: Option<&DecisionsJson>) -> Value {
    description.map_or_else(|| Value::from(""), text)
}

fn question(question: &DecisionsIRQuestion) -> Value {
    match question {
        DecisionsIRQuestion::Predicate(question) => {
            let mut fields = Map::from_iter([
                ("type".to_owned(), Value::from("noul")),
                (
                    "instructions".to_owned(),
                    instructions(question.instructions.as_ref(), PREDICATE_INSTRUCTIONS),
                ),
            ]);
            if let Some(criteria) = &question.criteria {
                fields.insert(
                    "criteria".to_owned(),
                    criteria
                        .iter()
                        .map(|(key, value)| {
                            (
                                format!("{}_description", <&str>::from(key)),
                                description(value.as_ref()),
                            )
                        })
                        .collect::<Map<_, _>>()
                        .into(),
                );
            }
            Value::Object(fields)
        }
        DecisionsIRQuestion::Choice(question) => json!({
            "type": "choice",
            "instructions": instructions(question.instructions.as_ref(), CHOICE_INSTRUCTIONS),
            "criteria": question
                .choices
                .iter()
                .map(|option| (option.value.systemone_key().to_owned(), description(option.description.as_ref())))
                .collect::<Map<_, _>>(),
        }),
        DecisionsIRQuestion::Score(question) => json!({
            "type": "score",
            "instructions": instructions(question.instructions.as_ref(), SCORE_INSTRUCTIONS),
            "criteria": question
                .levels
                .iter()
                .map(|level| match &level.description {
                    None => level.label.text(),
                    Some(description) => format!("{}: {description}", level.label.text()),
                })
                .collect::<Vec<_>>(),
        }),
        DecisionsIRQuestion::Box(_) => json!({}),
    }
}

fn media(media: &DecisionsMedia, kind: &str) -> Value {
    match media {
        DecisionsMedia::Base64(media) => {
            json!({"type": kind, "data": media.base64, "mime_type": media.content_type})
        }
        DecisionsMedia::Url(url) => {
            let (header, data) = url.split_once(',').unwrap_or((url, ""));
            let mime_type = header.strip_prefix("data:").unwrap_or(header);
            let mime_type = mime_type.split(';').next().unwrap_or_default();
            json!({"type": kind, "data": data, "mime_type": mime_type})
        }
    }
}

fn document(document: &DecisionsMedia) -> Value {
    match document {
        DecisionsMedia::Url(url) => pdf(url),
        DecisionsMedia::Base64(_) => media(document, "document"),
    }
}

fn pdf(url: &str) -> Value {
    if is_remote(url) {
        return json!({"type": "document", "uri": url, "mime_type": PDF_MEDIA_TYPE});
    }
    let (_, data) = url.split_once(',').unwrap_or_default();
    json!({"type": "document", "data": data, "mime_type": PDF_MEDIA_TYPE})
}

fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn message_parts(message: &OpenAIDecisionInputMessage) -> Vec<Value> {
    match &message.content {
        OpenAIDecisionContent::Text(content) => vec![text_part(content)],
        OpenAIDecisionContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputText(part) => Some(text_part(&part.text)),
                OpenAIDecisionContentPart::InputImage(part) => {
                    Some(media(&DecisionsMedia::Url(part.image_url.clone()), "image"))
                }
                OpenAIDecisionContentPart::InputFile(part) => part
                    .file_url
                    .as_ref()
                    .or(part.file_data.as_ref())
                    .map(|url| pdf(url)),
                OpenAIDecisionContentPart::InputJson(_) => None,
            })
            .collect(),
    }
}

fn input_parts(input: &DecisionsIRInput) -> Vec<Value> {
    match input {
        DecisionsIRInput::State { state, images } => std::iter::once(text_part(&state.text()))
            .chain(images.iter().map(|image| media(image, "image")))
            .collect(),
        DecisionsIRInput::Messages(messages) => messages.iter().flat_map(message_parts).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    #[rstest]
    fn usage_counts_the_totals_and_keeps_them_before_the_providers_other_counts() {
        let request = systemone_request_to_ir(
            serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}})).unwrap(),
        );

        let usage = GEMINI_DECISIONS_CONFIG
            .parse_response(
                json!({"answers": {}, "usage": {"thinking_tokens": 2, "total_input_tokens": 9}}),
                &request,
            )
            .unwrap()
            .usage
            .unwrap();

        assert_eq!((usage.input_tokens, usage.output_tokens), (9, 0));
        assert_eq!(
            usage.extra.keys().collect::<Vec<_>>(),
            [
                "total_input_tokens",
                "total_output_tokens",
                "thinking_tokens"
            ]
        );
    }

    #[rstest]
    #[case::whole_floats(json!(9.0), json!(1.0), Some((9, 1)))]
    #[case::text(json!("9"), json!("1"), Some((9, 1)))]
    #[case::a_part_of_a_token(json!(9.5), json!(1), None)]
    fn counts_are_read_as_every_other_providers_are(
        #[case] input: Value,
        #[case] output: Value,
        #[case] expected: Option<(u64, u64)>,
    ) {
        let request = systemone_request_to_ir(
            serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}})).unwrap(),
        );

        let read = GEMINI_DECISIONS_CONFIG.parse_response(
            json!({"answers": {}, "usage": {"total_input_tokens": input, "total_output_tokens": output}}),
            &request,
        );

        assert_eq!(
            read.ok()
                .and_then(|response| response.usage)
                .map(|usage| (usage.input_tokens, usage.output_tokens)),
            expected
        );
    }

    #[rstest]
    #[case::blocked(json!({"prompt_feedback": {"block_reason": "SAFETY"}}), true)]
    #[case::blocked_with_null_answers(json!({"answers": null, "prompt_feedback": {"block_reason": "OTHER", "x": 1}}), true)]
    #[case::answered_beside_feedback_with_no_reason(json!({"answers": {}, "prompt_feedback": {}}), true)]
    #[case::answered_beside_null_feedback(json!({"answers": {}, "prompt_feedback": null}), true)]
    #[case::neither(json!({}), false)]
    #[case::feedback_with_no_reason(json!({"prompt_feedback": {"block_reason": null}}), false)]
    #[case::feedback_that_is_no_object(json!({"answers": {}, "prompt_feedback": "blocked"}), false)]
    #[case::a_reason_that_is_no_text(json!({"prompt_feedback": {"block_reason": 3}}), false)]
    fn a_blocked_input_answers_nothing_and_a_reply_with_neither_is_unreadable(
        #[case] payload: Value,
        #[case] readable: bool,
    ) {
        let request = systemone_request_to_ir(
            serde_json::from_value(json!({"model": "m", "state": "s", "questions": {}})).unwrap(),
        );

        let parsed = GEMINI_DECISIONS_CONFIG.parse_response(payload, &request);

        if readable {
            assert!(parsed.unwrap().answers.is_empty());
        } else {
            assert!(matches!(parsed, Err(DecisionsResponseError::Unreadable(_))));
        }
    }
}
