//! One idempotency digest and header rule for every management write (design §8.11; plan P10
//! Task 5, D6, D28). The record itself is claimed and finished by the repository inside the
//! business transaction; this module decides what the header must be and what the request
//! digest is, so that every route and the key use cases agree.

use litellm_ports::idempotency::RequiredPolicy;
pub use litellm_ports::idempotency::principal_id;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::failure::AdminFailure;

/// Request members never part of the digest (D28: secrets are not digested).
pub const SECRET_FIELDS: [&str; 5] = ["key", "api_key", "secret", "token", "password"];
/// `idempotency_keys.key` length bounds (DDL CHECK).
pub const IDEMPOTENCY_KEY_MAX: usize = 255;

/// The digest of a request: sha256 of the canonical JSON of `{"op", "target", "body"}`. The
/// operation and the target are part of it, so one key reused for another operation or target is
/// a mismatch even with an identical body.
pub fn request_digest(op: &str, target: Option<&str>, body: &Value) -> [u8; 32] {
    let envelope = serde_json::json!({"op": op, "target": target, "body": body});
    let mut canonical = String::new();
    canonical_json(&envelope, &mut canonical);
    Sha256::digest(canonical.as_bytes()).into()
}

/// Canonical JSON (D28): object members sorted by name, secret members dropped, no whitespace.
fn canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut members: Vec<_> = map
                .iter()
                .filter(|(name, _)| !SECRET_FIELDS.contains(&name.as_str()))
                .collect();
            members.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (name, member)) in members.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(name.clone()).to_string());
                out.push(':');
                canonical_json(member, out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical_json(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The idempotency key of a request: `None` when the route does not require one and the caller
/// sent none; a key that is empty or longer than 255 bytes is refused as `invalid_request`, and a missing one on a required route is `IdempotencyKeyRequired`.
pub fn resolve(
    policy: RequiredPolicy,
    header: Option<&str>,
) -> Result<Option<String>, AdminFailure> {
    match (policy, header) {
        (RequiredPolicy::Required, None) => Err(AdminFailure::IdempotencyKeyRequired),
        (RequiredPolicy::Optional, None) => Ok(None),
        (_, Some(key)) if key.is_empty() || key.len() > IDEMPOTENCY_KEY_MAX => {
            Err(AdminFailure::InvalidRequest {
                reason: format!("Idempotency-Key must be 1 to {IDEMPOTENCY_KEY_MAX} bytes"),
            })
        }
        (_, Some(key)) => Ok(Some(key.to_owned())),
    }
}
