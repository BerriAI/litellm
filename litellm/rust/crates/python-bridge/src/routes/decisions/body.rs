//! Which bodies the route reads the way Python's pydantic models do

use litellm_host::raw_json;
use litellm_host_python::json_from_py;
use litellm_inference_decisions::{
    reads_documents,
    types::{CallerFormat, DecisionsBody},
};
use pyo3::prelude::*;
use serde_json::Value;

/// The body the route sends for `model`, or `None` for one Python has to read
pub(super) fn read(
    format: CallerFormat,
    body: Value,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> Option<DecisionsBody> {
    if holds_marked_text(&body)
        || !reads_documents(model, custom_llm_provider, body.get("documents"))
    {
        return None;
    }
    let read = DecisionsBody::read(format, body.clone()).ok()?;
    let seen = match &read {
        DecisionsBody::SystemOne(request) => serde_json::to_value(request),
        DecisionsBody::OpenAi(request) => serde_json::to_value(request),
    };
    (read.is_valid() && keeps_shape(&body, &seen.ok()?)).then_some(read)
}

/// A value JSON cannot hold arrives as marked text, which serde reads wherever text goes
fn holds_marked_text(value: &Value) -> bool {
    match value {
        Value::String(text) => raw_json::is_marked(text),
        Value::Array(items) => items.iter().any(holds_marked_text),
        Value::Object(fields) => fields
            .iter()
            .any(|(name, field)| raw_json::is_marked(name) || holds_marked_text(field)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// serde also takes a list for an object and a number for a `type`, which pydantic refuses
fn keeps_shape(sent: &Value, seen: &Value) -> bool {
    match (sent, seen) {
        (Value::Null, _) => true,
        (Value::Object(sent), Value::Object(seen)) => sent
            .iter()
            .all(|(name, field)| seen.get(name).is_none_or(|seen| keeps_shape(field, seen))),
        (Value::Array(sent), Value::Array(seen)) => {
            sent.len() == seen.len()
                && sent
                    .iter()
                    .zip(seen)
                    .all(|(sent, seen)| keeps_shape(sent, seen))
        }
        (sent, seen) => std::mem::discriminant(sent) == std::mem::discriminant(seen),
    }
}

/// Whether the route reads `body` and finds nothing in it to refuse or drop
#[pyfunction]
#[pyo3(signature = (system_one, body, model, custom_llm_provider))]
pub(crate) fn decisions_reads_body(
    system_one: bool,
    body: &Bound<'_, PyAny>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> bool {
    let format = if system_one {
        CallerFormat::SystemOne
    } else {
        CallerFormat::OpenAi
    };
    json_from_py(body).is_ok_and(|body| read(format, body, model, custom_llm_provider).is_some())
}
