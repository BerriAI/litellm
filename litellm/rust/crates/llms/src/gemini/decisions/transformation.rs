//! Gemini Decisions endpoint, authentication, and wire transformations.

use std::collections::BTreeMap;

use litellm_auth::CredentialPlacement;
use litellm_llms_types::formats::decisions::{
    DecisionQuestionKind, DecisionsIRAnswer, DecisionsIRAnswerKind, DecisionsIRInput,
    DecisionsIRQuestion, DecisionsIRRequest, DecisionsIRResponse, DecisionsIRUsage,
};
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value, json};

use crate::{
    Error, ErrorDetail,
    base_llm::{
        auth::{AuthScheme, ValidatedEnvironment},
        decisions::transformation::{
            BaseDecisionsConfig, choice_key, decisions_text, question_keys,
        },
    },
};

pub const GEMINI_DECISIONS_PATH: &str = "/v1beta/decisions";
pub const GEMINI_DECISIONS_DEFAULT_API_BASE: &str = "https://generativelanguage.googleapis.com";

/// Gemini Decisions adapter configuration.
pub struct GeminiDecisionsConfig;

/// The Gemini Decisions adapter configuration used by inference routes.
pub const GEMINI_DECISIONS_CONFIG: GeminiDecisionsConfig = GeminiDecisionsConfig;

impl BaseDecisionsConfig for GeminiDecisionsConfig {
    fn secret_names(
        &self,
        api_key: Option<&str>,
        api_base: Option<&str>,
    ) -> &'static [&'static str] {
        match (
            api_key.is_some_and(|key| !key.is_empty()),
            api_base.is_some_and(|base| !base.is_empty()),
        ) {
            (true, true) => &[],
            (true, false) => &["GEMINI_API_BASE"],
            (false, true) => &[],
            (false, false) => &["GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_BASE"],
        }
    }

    fn validate_environment(
        &self,
        api_key: Option<&str>,
        api_base: Option<&str>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let explicit_key = api_key.filter(|key| !key.is_empty());
        if (api_base.is_some_and(|base| !base.is_empty())
            || lookup("GEMINI_API_BASE").is_some_and(|base| !base.is_empty()))
            && explicit_key.is_none()
        {
            return Err(litellm_auth::Error::MissingApiKey {
                provider: "Gemini",
                environment_variable: "GEMINI_API_KEY",
            }
            .into());
        }
        let key = explicit_key
            .map(str::to_owned)
            .or_else(|| lookup("GEMINI_API_KEY"))
            .or_else(|| lookup("GOOGLE_API_KEY"))
            .filter(|key| !key.is_empty())
            .ok_or(litellm_auth::Error::MissingApiKey {
                provider: "Gemini",
                environment_variable: "GEMINI_API_KEY",
            })?;
        Ok(ValidatedEnvironment {
            headers: litellm_http::request::with_default_headers(
                Vec::new(),
                &[("content-type", "application/json")],
            ),
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-goog-api-key"),
                secret: SecretValue::new(key),
            },
        })
    }

    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> String {
        let base = api_base
            .filter(|base| !base.is_empty())
            .map(str::to_owned)
            .or_else(|| lookup("GEMINI_API_BASE"))
            .unwrap_or_else(|| GEMINI_DECISIONS_DEFAULT_API_BASE.into());
        let base = base
            .trim_end_matches('/')
            .strip_suffix("/v1beta")
            .unwrap_or(base.trim_end_matches('/'));
        format!("{base}{GEMINI_DECISIONS_PATH}")
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, Error> {
        if request.safety_identifier.is_some()
            || request.prompt_cache_key.is_some()
            || request.prompt_cache_options.is_some()
        {
            return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                "Gemini Decisions does not support OpenAI safety or prompt-cache options",
            )));
        }
        if request
            .questions
            .iter()
            .any(|question| question.kind == DecisionQuestionKind::Box)
        {
            return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                "Gemini Decisions does not support box questions",
            )));
        }
        Ok(json!({
            "model": model,
            "input": gemini_input(&request.input)?,
            "questions": request.questions.iter().zip(question_keys(&request.questions)).map(|(question, key)| {
                Ok::<_, Error>((key, gemini_question(question)?))
            }).collect::<Result<BTreeMap<_, _>, _>>()?
        }))
    }

    fn transform_decisions_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
        model: &str,
    ) -> Result<DecisionsIRResponse, Error> {
        gemini_response(payload, request, model)
    }
}

fn gemini_input(input: &DecisionsIRInput) -> Result<Vec<Value>, Error> {
    match input {
        DecisionsIRInput::SystemOne(value) => Ok(vec![json!({"type":"text", "text":decisions_text(value)})]),
        DecisionsIRInput::OpenAi(input) => match input {
        Value::String(text) => Ok(vec![json!({"type":"text", "text":text})]),
        Value::Array(messages) => {
            Ok(messages
                .iter()
                .map(|message| {
                    let content = message.get("content").ok_or_else(input_error)?;
                    match content {
                        Value::String(text) => Ok(vec![json!({"type":"text", "text":text})]),
                        Value::Array(parts) => parts.iter().map(|part| {
                            match part.get("type").and_then(Value::as_str) {
                                Some("input_text") => part.get("text").and_then(Value::as_str)
                                    .map(|text| json!({"type":"text", "text":text}))
                                    .ok_or_else(input_error),
                                Some("input_image") => Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                                    "Gemini Decisions image inputs are not supported in this Rust slice",
                                ))),
                                _ => Err(input_error()),
                            }
                        }).collect(),
                        _ => Err(input_error()),
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?
                .into_iter()
                .flatten()
                .collect())
        }
        value => Ok(vec![json!({"type":"text", "text":decisions_text(value)})]),
        },
    }
}

fn input_error() -> Error {
    Error::InvalidRequest(ErrorDetail::Expected {
        subject: "decision input message content",
        expected: "text or supported input_text parts",
    })
}

fn gemini_question(question: &DecisionsIRQuestion) -> Result<Value, Error> {
    let instructions = question.instructions.as_ref().map(decisions_text);
    let response = match question.kind {
        DecisionQuestionKind::Predicate => {
            let criteria = question
                .criteria
                .as_ref()
                .and_then(Value::as_object)
                .map(|criteria| {
                    criteria
                        .iter()
                        .map(|(key, value)| {
                            (
                                format!("{key}_description"),
                                Value::String(decisions_text(value)),
                            )
                        })
                        .collect::<Map<_, _>>()
                });
            let mut result = Map::from_iter([
                ("type".into(), Value::String("noul".into())),
                (
                    "instructions".into(),
                    Value::String(instructions.unwrap_or_else(|| {
                        "Does the input match the true rather than false criteria?".into()
                    })),
                ),
            ]);
            if let Some(criteria) = criteria {
                result.insert("criteria".into(), Value::Object(criteria));
            }
            Value::Object(result)
        }
        DecisionQuestionKind::Choice => {
            if question.choices.len() < 2 {
                return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                    "Gemini Decisions requires at least two choice options",
                )));
            }
            let criteria = question
                .choices
                .iter()
                .map(|choice| {
                    let key = choice_key(&choice.value).ok_or_else(|| {
                        Error::InvalidRequest(ErrorDetail::Expected {
                            subject: "decision choice value",
                            expected: "a string or boolean",
                        })
                    })?;
                    Ok((
                        key,
                        Value::String(
                            choice
                                .description
                                .as_ref()
                                .map(decisions_text)
                                .unwrap_or_default(),
                        ),
                    ))
                })
                .collect::<Result<Map<_, _>, Error>>()?;
            json!({
                "type":"choice",
                "instructions":instructions.unwrap_or_else(|| "Choose the option that best matches the input.".into()),
                "criteria":criteria
            })
        }
        DecisionQuestionKind::Score => {
            if question.levels.len() < 2 {
                return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                    "Gemini Decisions requires at least two score levels",
                )));
            }
            json!({
                "type":"score",
                "instructions":instructions.unwrap_or_else(|| "Rate the input against the ordered criteria.".into()),
                "criteria":question.levels.iter().map(|level| {
                    let label = decisions_text(&level.label);
                    level.description.as_ref().map_or(label.clone(), |description| format!("{label}: {}", decisions_text(description)))
                }).collect::<Vec<_>>()
            })
        }
        DecisionQuestionKind::Box => Value::Object(Map::new()),
    };
    Ok(response)
}

fn gemini_response(
    payload: Value,
    request: &DecisionsIRRequest,
    model: &str,
) -> Result<DecisionsIRResponse, Error> {
    let object = payload
        .as_object()
        .ok_or_else(|| response_error("response must be an object"))?;
    let answers = object
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| response_error("answers must be an object"))?;
    let parsed = request
        .questions
        .iter()
        .zip(question_keys(&request.questions))
        .map(|(question, key)| {
            Ok(DecisionsIRAnswer {
                name: question.name.clone(),
                value: match answers.get(&key) {
                    Some(answer) => parse_answer(answer, &question.kind)?,
                    None => DecisionsIRAnswerKind::Refusal,
                },
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let usage = object
        .get("usage")
        .map(|usage| {
            let usage = usage
                .as_object()
                .ok_or_else(|| response_error("usage must be an object"))?;
            let input_tokens = usage
                .get("total_input_tokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| response_error("usage total_input_tokens must be an integer"))?;
            let output_tokens = usage
                .get("total_output_tokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| response_error("usage total_output_tokens must be an integer"))?;
            Ok::<DecisionsIRUsage, Error>(DecisionsIRUsage {
                input_tokens,
                output_tokens,
                ..DecisionsIRUsage::default()
            })
        })
        .transpose()?;
    let extra = object
        .iter()
        .filter(|(key, _)| !["model", "answers", "usage"].contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Ok(DecisionsIRResponse {
        model: object
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| Some(model.into())),
        answers: parsed,
        usage,
        extra,
    })
}

fn parse_answer(
    answer: &Value,
    expected: &DecisionQuestionKind,
) -> Result<DecisionsIRAnswerKind, Error> {
    let object = answer
        .as_object()
        .ok_or_else(|| response_error("each answer must be an object"))?;
    let kind = answer
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| response_error("each answer must have a string type"))?;
    if kind == "refusal" {
        return Ok(DecisionsIRAnswerKind::Refusal);
    }
    match (expected, kind) {
        (DecisionQuestionKind::Predicate, "noul") => Ok(DecisionsIRAnswerKind::Predicate {
            probability: answer
                .get("noul")
                .and_then(Value::as_f64)
                .filter(|probability| (0.0..=1.0).contains(probability))
                .ok_or_else(|| response_error("predicate probability must be between 0 and 1"))?,
        }),
        (DecisionQuestionKind::Choice, "choice") => {
            let choice = object
                .get("choice")
                .filter(|value| value.is_string() || value.is_boolean())
                .cloned()
                .ok_or_else(|| response_error("choice answer must be a string or boolean"))?;
            let probabilities = match object.get("probabilities") {
                None => BTreeMap::new(),
                Some(Value::Object(items)) => items
                    .iter()
                    .map(|(key, value)| {
                        let probability = value
                            .as_f64()
                            .filter(|value| (0.0..=1.0).contains(value))
                            .ok_or_else(|| {
                                response_error("choice probability must be between 0 and 1")
                            })?;
                        Ok((key.clone(), probability))
                    })
                    .collect::<Result<_, Error>>()?,
                Some(_) => return Err(response_error("choice probabilities must be an object")),
            };
            Ok(DecisionsIRAnswerKind::Choice {
                choice,
                confidence: gemini_confidence(object)?,
                probabilities,
            })
        }
        (DecisionQuestionKind::Score, "score") => {
            let score = object
                .get("score")
                .and_then(Value::as_f64)
                .ok_or_else(|| response_error("score answer must be numeric"))?;
            let legend = match object.get("legend") {
                None => BTreeMap::new(),
                Some(Value::Object(items)) => items
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                Some(_) => return Err(response_error("score legend must be an object")),
            };
            let probabilities = match object.get("probabilities") {
                None => BTreeMap::new(),
                Some(Value::Object(items)) => items
                    .iter()
                    .map(|(key, value)| {
                        let probability = value
                            .as_f64()
                            .filter(|value| (0.0..=1.0).contains(value))
                            .ok_or_else(|| {
                                response_error("score probability must be between 0 and 1")
                            })?;
                        Ok((key.clone(), probability))
                    })
                    .collect::<Result<_, Error>>()?,
                Some(_) => return Err(response_error("score probabilities must be an object")),
            };
            Ok(DecisionsIRAnswerKind::Score {
                score,
                confidence: gemini_confidence(object)?,
                legend,
                probabilities,
            })
        }
        _ => Err(response_error(
            "answer type must match its question or be refusal",
        )),
    }
}

fn gemini_confidence(object: &Map<String, Value>) -> Result<Option<f64>, Error> {
    match object.get("confidence") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|value| (0.0..=1.0).contains(value))
            .map(Some)
            .ok_or_else(|| response_error("confidence must be between 0 and 1")),
    }
}

fn response_error(message: &'static str) -> Error {
    Error::InvalidResponse(ErrorDetail::Expected {
        subject: "Gemini Decisions response",
        expected: message,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::{GEMINI_DECISIONS_CONFIG, gemini_input, parse_answer};
    use crate::base_llm::decisions::transformation::BaseDecisionsConfig;
    use crate::base_llm::decisions::transformation::decisions_text;
    use litellm_llms_types::formats::decisions::{
        DecisionQuestionKind, DecisionsIRInput, DecisionsIRRequest,
    };

    #[rstest]
    #[case::unknown_part(json!([{"content":[{"type":"input_json","json":{"x":1}}]}]))]
    #[case::missing_content(json!([{"role":"user"}]))]
    #[case::missing_text(json!([{"content":[{"type":"input_text"}]}]))]
    fn rejects_unsupported_gemini_input_parts(#[case] input: serde_json::Value) {
        assert!(gemini_input(&DecisionsIRInput::OpenAi(input)).is_err());
    }

    #[rstest]
    fn keeps_systemone_json_arrays_distinct_from_openai_messages() {
        let state = json!(["first", "second"]);
        assert_eq!(
            gemini_input(&DecisionsIRInput::SystemOne(state.clone())).unwrap(),
            vec![json!({"type":"text", "text":decisions_text(&state)})]
        );
        assert_eq!(
            gemini_input(&DecisionsIRInput::OpenAi(json!([{"content":"message"}]))).unwrap(),
            vec![json!({"type":"text", "text":"message"})]
        );
    }

    #[rstest]
    #[case::missing_score(json!({"type":"score"}), DecisionQuestionKind::Score)]
    #[case::malformed_choice_probabilities(json!({"type":"choice","choice":"yes","probabilities":{"yes":"bad"}}), DecisionQuestionKind::Choice)]
    fn rejects_malformed_provider_answers(
        #[case] answer: serde_json::Value,
        #[case] kind: DecisionQuestionKind,
    ) {
        assert!(parse_answer(&answer, &kind).is_err());
    }

    #[rstest]
    fn rejects_openai_only_request_options() {
        let request = DecisionsIRRequest {
            input: DecisionsIRInput::SystemOne(json!("state")),
            questions: Vec::new(),
            safety_identifier: None,
            prompt_cache_key: Some("cache".into()),
            prompt_cache_options: None,
        };

        assert!(
            GEMINI_DECISIONS_CONFIG
                .transform_decisions_request("model", &request)
                .is_err()
        );
    }
}
