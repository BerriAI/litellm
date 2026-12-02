//! Databricks decisions (design §8.23.3): either the `ai_decide` AI Function at the workspace
//! root, or a serving endpoint named by the model, called at `{base}/{endpoint}/invocations`. The
//! `ai_decide` body carries no model and its answer wraps the SystemOne one in `response`, with
//! the `probability` of a `noul` answer under that name.

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use serde_json::{Map, Value};

use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const AI_DECIDE_MODEL: &str = "ai_decide";
const AI_DECIDE_PATH: &str = "/api/2.0/ai-functions/ai-decide";
const SERVING_ENDPOINTS: &str = "/serving-endpoints";
const INVOCATIONS: &str = "invocations";

pub(super) struct DatabricksDecisions;

fn is_ai_decide(model: &str) -> bool {
    model == AI_DECIDE_MODEL
}

/// A bare serving endpoint name: letters, digits, `-`, `_` and `.`, not starting with `.`.
fn is_endpoint_name(model: &str) -> bool {
    let mut chars = model.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric() || matches!(first, '-' | '_'))
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The `noul` answers of `answers` with `probability` renamed to `noul`.
fn systemone_answer(answer: Value) -> Value {
    match answer {
        Value::Object(mut fields)
            if fields.get("type").and_then(Value::as_str) == Some("noul")
                && fields.contains_key("probability") =>
        {
            if let Some(probability) = fields.remove("probability") {
                fields.insert("noul".to_owned(), probability);
            }
            Value::Object(fields)
        }
        other => other,
    }
}

/// The SystemOne answer inside an `ai_decide` response; any other payload is left as it is.
fn unwrapped(payload: Value) -> Value {
    let Value::Object(mut outer) = payload else {
        return payload;
    };
    let wrapped = matches!(
        outer.get("response"),
        Some(Value::Object(inner)) if inner.get("answers").is_some_and(Value::is_object)
    );
    if !wrapped {
        return Value::Object(outer);
    }
    let Some(Value::Object(inner)) = outer.remove("response") else {
        return Value::Object(outer);
    };
    outer.extend(inner);
    if let Some(Value::Object(answers)) = outer.remove("answers") {
        let renamed: Map<String, Value> = answers
            .into_iter()
            .map(|(name, answer)| (name, systemone_answer(answer)))
            .collect();
        outer.insert("answers".to_owned(), Value::Object(renamed));
    }
    Value::Object(outer)
}

impl ServiceImpl for DatabricksDecisions {
    fn service(&self) -> SpecService {
        SpecService::Decisions
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, mut request: Value) -> Result<Value, UpstreamError> {
        let ai_decide = request
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(is_ai_decide);
        if let (true, Some(fields)) = (ai_decide, request.as_object_mut()) {
            fields.remove("model");
        }
        Ok(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let value: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        serde_json::to_vec(&unwrapped(value))
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn serves_model(&self, model: &str) -> bool {
        is_ai_decide(model) || is_endpoint_name(model)
    }

    fn model_segments(&self, model: &str) -> Vec<String> {
        if is_ai_decide(model) {
            Vec::new()
        } else {
            vec![model.to_owned(), INVOCATIONS.to_owned()]
        }
    }

    fn absolute_path(&self, base_path: &str, model: &str) -> Option<String> {
        if !is_ai_decide(model) {
            return None;
        }
        let trimmed = base_path.trim_end_matches('/');
        let host_path = trimmed.strip_suffix(SERVING_ENDPOINTS).unwrap_or(trimmed);
        Some(format!("{host_path}{AI_DECIDE_PATH}"))
    }
}
