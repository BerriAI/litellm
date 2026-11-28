//! Decisions and extraction request formats (design §8.23.3, plan P9 Task 14). Two caller formats,
//! SystemOne and OpenAI Decisions, are read into one intermediate representation and written out
//! in whichever format the target provider speaks. The answers always come back in the caller's
//! format with the caller's keys and order. Everything here is a pure function of its input.

pub mod extraction;
pub mod ir;
pub mod openai;
pub mod systemone;

use serde_json::{Map, Value};

use ir::Json;

/// A request or a response that does not fit its format, or does not fit the question list.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DecisionsError {
    #[error("{path}: {reason}")]
    Invalid { path: String, reason: String },
    #[error("unknown top-level key `{key}`")]
    UnknownKey { key: String },
    #[error("{answers} answers for {questions} questions")]
    AnswerCount { questions: usize, answers: usize },
}

/// A request a provider cannot be sent, with the reason the caller is told.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{reason}")]
pub struct UnsupportedRequest {
    pub reason: &'static str,
}

pub(crate) fn invalid(path: &str, reason: impl Into<String>) -> DecisionsError {
    DecisionsError::Invalid {
        path: path.to_owned(),
        reason: reason.into(),
    }
}

pub(crate) fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

pub(crate) fn as_object<'a>(
    value: &'a Value,
    path: &str,
) -> Result<&'a Map<String, Value>, DecisionsError> {
    value
        .as_object()
        .ok_or_else(|| invalid(path, "must be an object"))
}

pub(crate) fn as_array<'a>(value: &'a Value, path: &str) -> Result<&'a Vec<Value>, DecisionsError> {
    value
        .as_array()
        .ok_or_else(|| invalid(path, "must be an array"))
}

pub(crate) fn as_str<'a>(value: &'a Value, path: &str) -> Result<&'a str, DecisionsError> {
    value
        .as_str()
        .ok_or_else(|| invalid(path, "must be a string"))
}

pub(crate) fn as_f64(value: &Value, path: &str) -> Result<f64, DecisionsError> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| invalid(path, "must be a finite number")),
        _ => Err(invalid(path, "must be a number")),
    }
}

pub(crate) fn as_i64(value: &Value, path: &str) -> Result<i64, DecisionsError> {
    value
        .as_i64()
        .ok_or_else(|| invalid(path, "must be an integer"))
}

pub(crate) fn as_bool(value: &Value, path: &str) -> Result<bool, DecisionsError> {
    value
        .as_bool()
        .ok_or_else(|| invalid(path, "must be a boolean"))
}

/// A string, an object or an array: the shapes a prompt text may take.
pub(crate) fn text_json(value: &Value, path: &str) -> Result<Json, DecisionsError> {
    match value {
        Value::String(_) | Value::Object(_) | Value::Array(_) => Ok(value.clone()),
        _ => Err(invalid(path, "must be a string, an object or an array")),
    }
}

/// A key that is absent or null reads as missing.
pub(crate) fn optional<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key).filter(|value| !value.is_null())
}

pub(crate) fn required<'a>(
    map: &'a Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<&'a Value, DecisionsError> {
    map.get(key)
        .ok_or_else(|| invalid(&join(path, key), "is required"))
}

pub(crate) fn opt_text_json(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<Json>, DecisionsError> {
    optional(map, key)
        .map(|value| text_json(value, &join(path, key)))
        .transpose()
}

pub(crate) fn opt_string(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<String>, DecisionsError> {
    optional(map, key)
        .map(|value| as_str(value, &join(path, key)).map(str::to_owned))
        .transpose()
}

pub(crate) fn forbid_unknown(
    map: &Map<String, Value>,
    allowed: &[&str],
    path: &str,
) -> Result<(), DecisionsError> {
    match map.keys().find(|key| !allowed.contains(&key.as_str())) {
        Some(key) => Err(invalid(&join(path, key), "is not a known field")),
        None => Ok(()),
    }
}

pub(crate) fn extras(map: &Map<String, Value>, known: &[&str]) -> Map<String, Value> {
    map.iter()
        .filter(|(key, _)| !known.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// `known` overrides `extra`: a field the format defines is never taken from an unknown key.
pub(crate) fn merged(extra: &Map<String, Value>, known: Vec<(&str, Value)>) -> Map<String, Value> {
    let mut map = extra.clone();
    map.extend(
        known
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value)),
    );
    map
}

pub(crate) fn float_json(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// Conversions between the caller's format and the provider's. The questions the caller asked
/// decide how the answers are keyed and in what order, whatever the provider's format is.
pub mod bridge {
    use super::ir::IrRequest;
    use super::openai::{OpenAiRequest, OpenAiResponse};
    use super::systemone::{SystemOneRequest, SystemOneResponse};
    use super::{DecisionsError, UnsupportedRequest, openai, systemone};
    use serde_json::Value;

    /// A SystemOne request as the body an OpenAI Decisions provider is sent.
    pub fn systemone_to_decisions(
        model: &str,
        request: &SystemOneRequest,
    ) -> Result<Value, UnsupportedRequest> {
        openai::from_ir(model, &systemone::to_ir(request))
    }

    /// An OpenAI Decisions request as the body a SystemOne provider is sent.
    pub fn decisions_to_systemone(model: &str, request: &OpenAiRequest) -> Value {
        systemone::from_ir(model, &openai::to_ir(request))
    }

    /// What an OpenAI Decisions provider answered, as the response to a SystemOne caller. A
    /// question the provider did not answer has no key.
    pub fn decisions_answers_to_systemone(
        response: &OpenAiResponse,
        caller: &SystemOneRequest,
    ) -> Result<SystemOneResponse, DecisionsError> {
        let ir_request: IrRequest = systemone::to_ir(caller);
        systemone::response_from_ir(&openai::response_to_ir(response, &ir_request), &ir_request)
    }

    /// What a SystemOne provider answered, as the response to an OpenAI Decisions caller. A
    /// question the provider did not answer is a refusal at its position.
    pub fn systemone_answers_to_decisions(
        response: &SystemOneResponse,
        caller: &OpenAiRequest,
        requested_model: &str,
    ) -> Result<OpenAiResponse, DecisionsError> {
        let ir_request: IrRequest = openai::to_ir(caller);
        openai::response_from_ir(
            &systemone::response_to_ir(response, &ir_request),
            &ir_request,
            requested_model,
        )
    }
}
