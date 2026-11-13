//! What every webhook-style destination sends alongside its body (§8.19.9, §8.20.9): the
//! HMAC signature, one value per live secret so a rotation never breaks the receiver, and the
//! identifiers a receiver deduplicates on.

use http::header::HeaderName;
use litellm_domain::identity::webhook::{WebhookSigError, signature_header};
use litellm_domain::ids::EventId;
use litellm_util::secret::SecretValue;

pub const SIGNATURE: HeaderName = HeaderName::from_static("x-litellm-signature");
pub const IDEMPOTENCY_KEY: HeaderName = HeaderName::from_static("idempotency-key");
pub const EVENT_ID: HeaderName = HeaderName::from_static("x-litellm-event-id");

/// One `X-LiteLLM-Signature` value per secret: the current one, then the next one while a
/// rotation is under way. An empty secret fails the call, so a body is never sent unsigned.
pub fn sign(
    secret: &SecretValue,
    secret_next: Option<&SecretValue>,
    now: i64,
    body: &[u8],
) -> Result<Vec<(HeaderName, String)>, WebhookSigError> {
    std::iter::once(secret)
        .chain(secret_next)
        .map(|secret| {
            signature_header(secret.expose().as_bytes(), now, body).map(|value| (SIGNATURE, value))
        })
        .collect()
}

/// `Idempotency-Key` and `X-LiteLLM-Event-Id`, both the id of the first event of the batch, so
/// a redelivery after a crash carries the same values.
pub fn event_headers(first: EventId) -> [(HeaderName, String); 2] {
    let id = first.to_string();
    [(IDEMPOTENCY_KEY, id.clone()), (EVENT_ID, id)]
}
