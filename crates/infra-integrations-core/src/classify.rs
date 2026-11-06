//! How a destination's answer is counted (§8.19.3, plan D6): the one table every driver and the
//! test send use, so a status means the same thing whichever destination returned it. Reasons
//! are fixed text, never a fragment of the destination's body.

use std::time::Duration;

use http::HeaderMap;
use http::header::RETRY_AFTER;
use jiff::Timestamp;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::egress::EgressResponse;
use serde_json::Value;

/// `Ok` for a 2xx answer, otherwise [`response`] with the answer's `Retry-After`.
pub fn outcome(answer: &EgressResponse, now: Timestamp) -> Result<(), DeliveryError> {
    if (200..300).contains(&answer.status) {
        return Ok(());
    }
    Err(response(
        answer.status,
        retry_after(&answer.headers, now),
        &answer.body,
    ))
}

/// The class of a non-success answer. 429, 408 and 5xx are retried, honouring `retry_after`.
/// 401, 403, 404 and every redirect (never followed) mean the destination is misconfigured.
/// 400, 413 and 422 reject the events, naming one when the body carries a numeric `index`.
pub fn response(status: u16, retry_after: Option<Duration>, body: &[u8]) -> DeliveryError {
    match status {
        408 | 429 | 500..=599 => DeliveryError::Retryable { retry_after },
        401 | 403 => DeliveryError::PermanentBatch {
            reason: "destination_unauthorized",
        },
        404 => DeliveryError::PermanentBatch {
            reason: "destination_not_found",
        },
        300..=399 => DeliveryError::PermanentBatch {
            reason: "redirect_refused",
        },
        400 | 413 | 422 => DeliveryError::PermanentEvent {
            index: rejected_index(body),
        },
        _ => DeliveryError::PermanentBatch {
            reason: "destination_rejected",
        },
    }
}

fn rejected_index(body: &[u8]) -> Option<usize> {
    serde_json::from_slice::<Value>(body)
        .ok()?
        .get("index")?
        .as_u64()
        .and_then(|index| usize::try_from(index).ok())
}

/// `Retry-After` as a wait: whole seconds, or an HTTP date counted from `now`. Anything else,
/// and a date that has passed, is ignored.
pub fn retry_after(headers: &HeaderMap, now: Timestamp) -> Option<Duration> {
    let value = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        return Some(Duration::from_secs(value.parse().unwrap_or(u64::MAX)));
    }
    let at = jiff::fmt::rfc2822::parse(value).ok()?.timestamp();
    Duration::try_from(at.duration_since(now))
        .ok()
        .filter(|wait| !wait.is_zero())
}
