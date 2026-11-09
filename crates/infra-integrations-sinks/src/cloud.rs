//! What the GCP and Azure sinks share (design §8.19.2): the rules for the names a tenant may
//! configure, the object path of an event, a bearer request and the reading of an answer. The
//! bearer token comes from the destination's own credential through [`CloudTokens`], an absent
//! secret is a missing one and host identity is never consulted.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderName, HeaderValue, Method, Request};
use jiff::Timestamp;
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_infra_integrations_core::{CloudTokens, DriverDeps, TokenError, classify};
use litellm_ports::egress::{EgressError, EgressResponse};
use litellm_ports::integration::{ConfigError, DeliveryCx};
use litellm_util::secret::SecretValue;

use crate::aws::{invalid, permanent};
use crate::tokens::SdkTokens;

pub(crate) const MAX_PREFIX: usize = 256;

pub(crate) fn tokens_of(deps: &DriverDeps) -> Arc<dyn CloudTokens> {
    deps.cloud_tokens
        .clone()
        .unwrap_or_else(|| Arc::new(SdkTokens::default()))
}

pub(crate) fn token_failure(error: TokenError) -> DeliveryError {
    match error {
        TokenError::Refused => permanent("token_credentials_refused"),
        TokenError::Unavailable => DeliveryError::Retryable { retry_after: None },
    }
}

pub(crate) fn secret<'a>(
    secrets: &'a BTreeMap<String, SecretValue>,
    name: &str,
) -> Result<&'a SecretValue, DeliveryError> {
    secrets
        .get(name)
        .filter(|value| !value.expose().is_empty())
        .ok_or_else(|| permanent("missing_secret"))
}

pub(crate) fn missing_secret(
    secrets: &BTreeMap<String, SecretValue>,
    names: &[&str],
) -> Result<(), ConfigError> {
    match names.iter().find(|name| secret(secrets, name).is_err()) {
        Some(name) => Err(ConfigError::MissingSecret {
            name: (*name).to_owned(),
        }),
        None => Ok(()),
    }
}

/// `text` is `min` to `max` bytes of ASCII letters, digits and the bytes of `extra`, and starts
/// with a letter or digit.
pub(crate) fn is_name(text: &str, min: usize, max: usize, extra: &[u8]) -> bool {
    (min..=max).contains(&text.len())
        && text
            .bytes()
            .next()
            .is_some_and(|first| first.is_ascii_alphanumeric())
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || extra.contains(&b))
}

pub(crate) fn named(text: String, path: &str, ok: bool) -> Result<String, ConfigError> {
    if ok { Ok(text) } else { Err(invalid(path)) }
}

/// A folder prefix of `/`-separated segments of letters, digits, `-`, `_` and inner dots,
/// never empty, `.` or `..`. Absent is the empty prefix.
pub(crate) fn prefix_of(text: Option<String>) -> Result<String, ConfigError> {
    let Some(text) = text else {
        return Ok(String::new());
    };
    let valid = text.len() <= MAX_PREFIX
        && text
            .split('/')
            .all(|segment| is_name(segment, 1, MAX_PREFIX, b"-_."));
    named(text, "prefix", valid)
}

pub(crate) fn event_time(event: &IntegrationEvent) -> Timestamp {
    Timestamp::try_from(event.event_id.ulid().datetime()).unwrap_or(Timestamp::UNIX_EPOCH)
}

fn day_of(event: &IntegrationEvent) -> String {
    event_time(event).strftime("%Y-%m-%d").to_string()
}

/// `{prefix/}{audit_logs/}{YYYY-MM-DD}/{event_id}.json`: the name depends on the event alone, so
/// a redelivered event overwrites the object it already wrote.
pub(crate) fn object_path(prefix: &str, event: &IntegrationEvent) -> String {
    let folder = if event.kind == EventKind::AdminAudit {
        "audit_logs/"
    } else {
        ""
    };
    let lead = if prefix.is_empty() {
        String::new()
    } else {
        format!("{prefix}/")
    };
    format!("{lead}{folder}{}/{}.json", day_of(event), event.event_id)
}

/// The events of `batch` of a consumed kind, with their positions. A consumed usage kind whose
/// body is no usage event is rejected by position.
pub(crate) fn selected<'a>(
    batch: &'a [IntegrationEvent],
    consumed: &[EventKind],
) -> Result<Vec<(usize, &'a IntegrationEvent)>, DeliveryError> {
    batch
        .iter()
        .enumerate()
        .filter(|(_, event)| consumed.contains(&event.kind))
        .map(|(index, event)| match (&event.kind, &event.body) {
            (EventKind::Usage | EventKind::UsageFailed, EventBody::Other(value))
                if serde_json::from_value::<litellm_domain::usage::event::UsageEvent>(
                    value.clone(),
                )
                .is_err() =>
            {
                Err(DeliveryError::PermanentEvent { index: Some(index) })
            }
            _ => Ok((index, event)),
        })
        .collect()
}

pub(crate) fn bearer_request(
    method: Method,
    url: &str,
    token: &SecretValue,
    content_type: Option<&str>,
    extra: &[(HeaderName, &'static str)],
    body: Vec<u8>,
) -> Result<Request<Bytes>, DeliveryError> {
    let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
        .map_err(|_| permanent("header_value_invalid"))?;
    value.set_sensitive(true);
    let mut builder = Request::builder()
        .method(method)
        .uri(url)
        .header(AUTHORIZATION, value);
    if let Some(content_type) = content_type {
        builder = builder.header(CONTENT_TYPE, content_type);
    }
    for (name, value) in extra {
        builder = builder.header(name.clone(), *value);
    }
    builder
        .body(Bytes::from(body))
        .map_err(|_| permanent("request_invalid"))
}

/// Success is a 2xx status. Anything else is counted by status and `Retry-After` alone: the body
/// of the answer takes no part, so the destination cannot steer which events are parked.
pub(crate) fn outcome(answer: &EgressResponse, now: Timestamp) -> Result<(), DeliveryError> {
    if (200..300).contains(&answer.status) {
        return Ok(());
    }
    Err(classify::response(
        answer.status,
        classify::retry_after(&answer.headers, now),
        &[],
    ))
}

pub(crate) async fn send(
    cx: &DeliveryCx<'_>,
    request: Request<Bytes>,
) -> Result<(), DeliveryError> {
    let answer = cx
        .egress
        .send(request)
        .await
        .map_err(EgressError::delivery_error)?;
    outcome(&answer, cx.now)
}

pub(crate) fn encoded(text: &str) -> String {
    url::form_urlencoded::byte_serialize(text.as_bytes()).collect()
}
