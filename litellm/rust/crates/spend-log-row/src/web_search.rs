//! Anthropic web search results in stored responses.
//!
//! Each result's `encrypted_content` is a signed blob Anthropic checks byte for byte when a
//! `previous_response_id` follow-up replays the turn, so the row keeps it whole, but only where the
//! Anthropic chat transformation puts it. A lookalike dict anywhere else is sanitized as usual.

use litellm_python_compat::Value;

use crate::py::{as_str, lookup};

const RESULTS_PATH: [&str; 5] = [
    "choices",
    "message",
    "provider_specific_fields",
    "web_search_results",
    "content",
];

/// `_with_web_search_ciphertexts_kept(stored, sanitized)`.
pub(crate) fn with_web_search_ciphertexts_kept(stored: &Value, sanitized: Value) -> Value {
    kept_along(stored, sanitized, &RESULTS_PATH)
}

fn kept_along(stored: &Value, sanitized: Value, path: &[&str]) -> Value {
    match (stored, sanitized) {
        (Value::List(stored_items), Value::List(items)) if stored_items.len() == items.len() => {
            Value::List(
                stored_items
                    .iter()
                    .zip(items)
                    .map(|(stored_item, item)| kept_along(stored_item, item, path))
                    .collect(),
            )
        }
        (Value::Dict(stored_fields), Value::Dict(fields)) => match path.split_first() {
            None => Value::Dict(with_whole_ciphertext(stored_fields, fields)),
            Some((step, rest)) => match lookup(stored_fields, step) {
                None => Value::Dict(fields),
                Some(stored_step) => Value::Dict(
                    fields
                        .into_iter()
                        .map(|(key, value)| {
                            if as_str(&key) == Some(*step) {
                                let kept = kept_along(stored_step, value, rest);
                                (key, kept)
                            } else {
                                (key, value)
                            }
                        })
                        .collect(),
                ),
            },
        },
        (_, sanitized) => sanitized,
    }
}

fn with_whole_ciphertext(
    stored: &[(Value, Value)],
    fields: Vec<(Value, Value)>,
) -> Vec<(Value, Value)> {
    let is_result =
        matches!(lookup(stored, "type"), Some(Value::Str(kind)) if kind == "web_search_result");
    match (is_result, lookup(stored, "encrypted_content")) {
        (true, Some(ciphertext @ Value::Str(_))) => fields
            .into_iter()
            .map(|(key, value)| {
                if as_str(&key) == Some("encrypted_content") {
                    (key, ciphertext.clone())
                } else {
                    (key, value)
                }
            })
            .collect(),
        _ => fields,
    }
}
