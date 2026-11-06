//! Provenance of the opaque values a call carries (design §8.15, ADR-024): the thinking
//! signatures and redacted-thinking data of Anthropic-shaped content. A value the gateway returned
//! is wrapped with the sealed provenance of the deployment family that issued it; a request that
//! replays such values is unwrapped before the upstream sees it, and its provenance becomes the
//! routing constraint. A value that fails to unwrap carries no provenance and never fails the
//! request.

use litellm_domain::continuity::Provenance;
use litellm_domain::ids::TeamId;
use litellm_domain::router::ContinuityDomain;
use litellm_ports::continuity::ProvenanceSealer;
use serde_json::Value;

use crate::router::provenance::{Unwrapped, unwrap, wrap};

const WRAPPED_PREFIX: &str = "lcp1:";

/// The string field that holds the opaque value of a content block of type `kind`.
fn opaque_field(kind: &str) -> Option<&'static str> {
    match kind {
        "thinking" => Some("signature"),
        "redacted_thinking" => Some("data"),
        "signature_delta" => Some("signature"),
        "reasoning" | "compaction" => Some("encrypted_content"),
        _ => None,
    }
}

/// A Responses item is opaque only when it carries the encrypted value; a reasoning item with a
/// summary alone replays on any family.
fn is_opaque_block(value: &Value) -> bool {
    match value.get("type").and_then(Value::as_str) {
        Some("thinking" | "redacted_thinking" | "signature_delta") => true,
        Some(kind @ ("reasoning" | "compaction")) => opaque_field(kind)
            .and_then(|field| value.get(field))
            .is_some_and(Value::is_string),
        _ => false,
    }
}

/// Applies `f` to every opaque value in `value`.
fn visit(value: &mut Value, f: &mut impl FnMut(&mut String)) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(|item| visit(item, f)),
        Value::Object(map) => {
            let field = map
                .get("type")
                .and_then(Value::as_str)
                .and_then(opaque_field);
            if let Some(Value::String(opaque)) = field.and_then(|name| map.get_mut(name)) {
                f(opaque);
            }
            map.values_mut().for_each(|member| visit(member, f));
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// Whether `value` holds replayable provider state; such a result is not cached (§8.5).
pub(super) fn carries_opaque(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(carries_opaque),
        Value::Object(map) => is_opaque_block(value) || map.values().any(carries_opaque),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => false,
    }
}

/// What unwrapping a request found.
pub(super) struct RequestProvenance {
    /// The newest provenance among the valid wrapped values.
    pub(super) domain: Option<ContinuityDomain>,
    /// Wrapped values that failed to unwrap (counted as `provenance_invalid`).
    pub(super) invalid: u32,
}

/// Replaces every wrapped opaque value in `body` by the original and reports the continuity
/// constraint the valid ones impose.
pub(super) fn unwrap_request(
    sealer: &dyn ProvenanceSealer,
    team: TeamId,
    body: &mut Value,
) -> RequestProvenance {
    let mut newest: Option<Provenance> = None;
    let mut invalid = 0;
    visit(body, &mut |opaque| match unwrap(sealer, team, opaque) {
        Unwrapped::Valid {
            provenance,
            opaque: original,
        } => {
            let original = original.to_owned();
            if newest
                .as_ref()
                .is_none_or(|n| provenance.issued_at_ms > n.issued_at_ms)
            {
                newest = Some(provenance);
            }
            *opaque = original;
        }
        Unwrapped::NoProvenance { opaque_or_raw } => {
            if opaque_or_raw.starts_with(WRAPPED_PREFIX) {
                invalid += 1;
            }
        }
    });
    RequestProvenance {
        domain: newest.map(|p| p.domain),
        invalid,
    }
}

/// Wraps every opaque value of a response with `provenance`; whether any was wrapped.
pub(super) fn wrap_response(
    sealer: &dyn ProvenanceSealer,
    provenance: &Provenance,
    body: &mut Value,
) -> bool {
    let mut wrapped = false;
    visit(body, &mut |opaque| {
        *opaque = wrap(sealer, provenance, opaque);
        wrapped = true;
    });
    wrapped
}

/// Removes the opaque content blocks of a request whose continuity constraint was dropped
/// (`strip`, §8.3): the signatures cannot replay on another family.
pub(super) fn strip_opaque(body: &mut Value) {
    match body {
        Value::Array(items) => {
            items.retain(|item| !is_opaque_block(item));
            items.iter_mut().for_each(strip_opaque);
        }
        Value::Object(map) => map.values_mut().for_each(strip_opaque),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}
