//! OpenAI Decisions endpoint, authentication, and wire transformations.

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
        decisions::transformation::{BaseDecisionsConfig, choice_key, decisions_text},
    },
};

pub const OPENAI_DECISIONS_PATH: &str = "/v1/decisions";
pub const OPENAI_DECISIONS_DEFAULT_API_BASE: &str = "https://api.openai.com";

/// OpenAI Decisions adapter configuration.
pub struct OpenAiDecisionsConfig;

/// The OpenAI Decisions adapter configuration used by inference routes.
pub const OPENAI_DECISIONS_CONFIG: OpenAiDecisionsConfig = OpenAiDecisionsConfig;

impl BaseDecisionsConfig for OpenAiDecisionsConfig {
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
            (true, false) => &["OPENAI_BASE_URL", "OPENAI_API_BASE"],
            (false, true) => &["OPENAI_API_KEY"],
            (false, false) => &["OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"],
        }
    }

    fn validate_environment(
        &self,
        api_key: Option<&str>,
        _api_base: Option<&str>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = api_key
            .filter(|key| !key.is_empty())
            .map(str::to_owned)
            .or_else(|| lookup("OPENAI_API_KEY"))
            .filter(|key| !key.is_empty())
            .ok_or(litellm_auth::Error::MissingApiKey {
                provider: "OpenAI",
                environment_variable: "OPENAI_API_KEY",
            })?;
        Ok(ValidatedEnvironment {
            headers: litellm_http::request::with_default_headers(
                Vec::new(),
                &[("content-type", "application/json")],
            ),
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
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
            .or_else(|| lookup("OPENAI_BASE_URL"))
            .or_else(|| lookup("OPENAI_API_BASE"))
            .unwrap_or_else(|| OPENAI_DECISIONS_DEFAULT_API_BASE.into());
        format!("{}{OPENAI_DECISIONS_PATH}", base.trim_end_matches('/'))
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, Error> {
        let questions = request
            .questions
            .iter()
            .map(openai_question)
            .collect::<Result<Vec<_>, _>>()?;
        let mut body = Map::from_iter([
            ("model".into(), Value::String(model.into())),
            ("input".into(), openai_input(&request.input)),
            ("questions".into(), Value::Array(questions)),
        ]);
        if let Some(identifier) = &request.safety_identifier {
            body.insert(
                "safety_identifier".into(),
                Value::String(identifier.clone()),
            );
        }
        if let Some(key) = &request.prompt_cache_key {
            body.insert("prompt_cache_key".into(), Value::String(key.clone()));
        }
        if let Some(options) = &request.prompt_cache_options {
            body.insert("prompt_cache_options".into(), options.clone());
        }
        Ok(Value::Object(body))
    }

    fn transform_decisions_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
        _model: &str,
    ) -> Result<DecisionsIRResponse, Error> {
        openai_response(payload, request)
    }
}

fn openai_input(input: &DecisionsIRInput) -> Value {
    match input {
        DecisionsIRInput::OpenAi(input) => match input {
            Value::String(_) | Value::Array(_) => input.clone(),
            _ => Value::String(decisions_text(input)),
        },
        DecisionsIRInput::SystemOne(input) => Value::String(decisions_text(input)),
    }
}

fn openai_question(question: &DecisionsIRQuestion) -> Result<Value, Error> {
    let name = question
        .name
        .as_ref()
        .map(|name| ("name", Value::String(name.clone())));
    let instructions = question.instructions.as_ref().map(decisions_text);
    let value = match question.kind {
        DecisionQuestionKind::Predicate => {
            let criteria = question
                .criteria
                .as_ref()
                .and_then(Value::as_object)
                .map(|criteria| {
                    criteria
                        .iter()
                        .filter(|(_, value)| !value.is_null())
                        .map(|(key, value)| format!("Answer {key} when: {}", decisions_text(value)))
                        .collect::<Vec<_>>()
                        .join("\n\n")
                })
                .unwrap_or_default();
            let instructions = [instructions.unwrap_or_default(), criteria]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            json!({"type":"predicate", "instructions": if instructions.is_empty() { "Is this true of the input?".into() } else { instructions }})
        }
        DecisionQuestionKind::Choice => {
            if question.choices.len() < 2 {
                return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                    "OpenAI Decisions requires at least two choice options",
                )));
            }
            json!({
                "type":"choice",
                "instructions":instructions.unwrap_or_else(|| "Which choice best fits the input?".into()),
                "choices":question.choices.iter().map(|option| {
                    let mut choice = Map::from_iter([("value".into(), option.value.clone())]);
                    if let Some(description) = &option.description {
                        choice.insert("description".into(), Value::String(decisions_text(description)));
                    }
                    Value::Object(choice)
                }).collect::<Vec<_>>()
            })
        }
        DecisionQuestionKind::Score => {
            if question.levels.len() < 2 {
                return Err(Error::Declined(litellm_core_utils::decline::Decline::new(
                    "OpenAI Decisions requires at least two score levels",
                )));
            }
            json!({
                "type":"score",
                "instructions":instructions.unwrap_or_else(|| "Which level best fits the input?".into()),
                "levels":question.levels.iter().map(|level| {
                    let mut value = Map::from_iter([("label".into(), Value::String(decisions_text(&level.label)))]);
                    if let Some(description) = &level.description {
                        value.insert("description".into(), Value::String(decisions_text(description)));
                    }
                    Value::Object(value)
                }).collect::<Vec<_>>()
            })
        }
        DecisionQuestionKind::Box => json!({
            "type":"box",
            "instructions":instructions.ok_or_else(|| Error::MissingField("instructions"))?
        }),
    };
    let mut object = value.as_object().cloned().unwrap_or_default();
    if let Some((key, name)) = name {
        object.insert(key.into(), name);
    }
    Ok(Value::Object(object))
}

fn openai_response(
    payload: Value,
    request: &DecisionsIRRequest,
) -> Result<DecisionsIRResponse, Error> {
    let object = payload
        .as_object()
        .ok_or_else(|| response_error("response must be an object"))?;
    let answers = object
        .get("answers")
        .and_then(Value::as_array)
        .ok_or_else(|| response_error("answers must be an array"))?;
    let parsed = request
        .questions
        .iter()
        .enumerate()
        .map(|(index, question)| {
            let answer = question
                .name
                .as_ref()
                .and_then(|name| {
                    answers
                        .iter()
                        .find(|answer| answer.get("name").and_then(Value::as_str) == Some(name))
                })
                .or_else(|| answers.get(index));
            Ok(DecisionsIRAnswer {
                name: question.name.clone(),
                value: match answer {
                    Some(answer) => parse_answer(answer, &question.kind)?,
                    None => DecisionsIRAnswerKind::Refusal,
                },
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let usage = object.get("usage").map(openai_usage).transpose()?;
    let extra = object
        .iter()
        .filter(|(key, _)| !["model", "answers", "usage"].contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Ok(DecisionsIRResponse {
        model: object
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_owned),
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
        (DecisionQuestionKind::Predicate, "predicate") => Ok(DecisionsIRAnswerKind::Predicate {
            probability: answer
                .get("probability")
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
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|item| {
                        let key = item
                            .get("value")
                            .and_then(choice_key)
                            .ok_or_else(|| response_error("choice probability value is invalid"))?;
                        let probability = item
                            .get("probability")
                            .and_then(Value::as_f64)
                            .filter(|value| (0.0..=1.0).contains(value))
                            .ok_or_else(|| {
                                response_error("choice probability must be between 0 and 1")
                            })?;
                        Ok((key, probability))
                    })
                    .collect::<Result<_, Error>>()?,
                Some(_) => return Err(response_error("choice probabilities must be an array")),
            };
            Ok(DecisionsIRAnswerKind::Choice {
                choice,
                confidence: optional_probability(object, "confidence")?,
                probabilities,
            })
        }
        (DecisionQuestionKind::Score, "score") => {
            let score = object
                .get("score")
                .and_then(Value::as_f64)
                .ok_or_else(|| response_error("score answer must be numeric"))?;
            let probabilities = match object.get("probabilities") {
                None => BTreeMap::new(),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|item| {
                        let key = item
                            .get("value")
                            .and_then(Value::as_u64)
                            .ok_or_else(|| {
                                response_error("score probability value must be an index")
                            })?
                            .to_string();
                        let probability = item
                            .get("probability")
                            .and_then(Value::as_f64)
                            .filter(|value| (0.0..=1.0).contains(value))
                            .ok_or_else(|| {
                                response_error("score probability must be between 0 and 1")
                            })?;
                        Ok((key, probability))
                    })
                    .collect::<Result<_, Error>>()?,
                Some(_) => return Err(response_error("score probabilities must be an array")),
            };
            Ok(DecisionsIRAnswerKind::Score {
                score,
                confidence: optional_probability(object, "confidence")?,
                legend: BTreeMap::new(),
                probabilities,
            })
        }
        (DecisionQuestionKind::Box, "box") => Ok(DecisionsIRAnswerKind::Box {
            value: object
                .get("box")
                .cloned()
                .ok_or_else(|| response_error("box answer must include box"))?,
            confidence: optional_probability(object, "confidence")?,
        }),
        _ => Err(response_error(
            "answer type must match its question or be refusal",
        )),
    }
}

fn optional_probability(object: &Map<String, Value>, field: &str) -> Result<Option<f64>, Error> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|value| (0.0..=1.0).contains(value))
            .map(Some)
            .ok_or_else(|| response_error("confidence must be between 0 and 1")),
    }
}

fn openai_usage(value: &Value) -> Result<DecisionsIRUsage, Error> {
    let object = value
        .as_object()
        .ok_or_else(|| response_error("usage must be an object"))?;
    let input_tokens = object
        .get("input_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| response_error("usage input_tokens must be an integer"))?;
    let output_tokens = object
        .get("output_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| response_error("usage output_tokens must be an integer"))?;
    let optional_count = |path: &str| -> Result<u64, Error> {
        value.pointer(path).map_or(Ok(0), |count| {
            count
                .as_u64()
                .ok_or_else(|| response_error("usage detail must be an integer"))
        })
    };
    Ok(DecisionsIRUsage {
        input_tokens,
        output_tokens,
        cached_tokens: optional_count("/input_tokens_details/cached_tokens")?,
        cache_write_tokens: optional_count("/input_tokens_details/cache_write_tokens")?,
        reasoning_tokens: optional_count("/output_tokens_details/reasoning_tokens")?,
    })
}

fn response_error(message: &'static str) -> Error {
    Error::InvalidResponse(ErrorDetail::Expected {
        subject: "OpenAI Decisions response",
        expected: message,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::{openai_input, parse_answer};
    use litellm_llms_types::formats::decisions::{DecisionQuestionKind, DecisionsIRInput};

    #[rstest]
    #[case::missing_score(json!({"type":"score"}), DecisionQuestionKind::Score)]
    #[case::malformed_choice_probabilities(json!({"type":"choice","choice":"yes","probabilities":[{"value":"yes","probability":"bad"}]}), DecisionQuestionKind::Choice)]
    fn rejects_malformed_provider_answers(
        #[case] answer: serde_json::Value,
        #[case] kind: DecisionQuestionKind,
    ) {
        assert!(parse_answer(&answer, &kind).is_err());
    }

    #[rstest]
    fn preserves_systemone_json_array_as_state() {
        let state = json!(["first", "second"]);
        assert_eq!(
            openai_input(&DecisionsIRInput::SystemOne(state.clone())),
            serde_json::Value::String(crate::base_llm::decisions::transformation::decisions_text(
                &state
            ))
        );
        let messages = json!([{"role":"user","content":"message"}]);
        assert_eq!(
            openai_input(&DecisionsIRInput::OpenAi(messages.clone())),
            messages
        );
    }
}
