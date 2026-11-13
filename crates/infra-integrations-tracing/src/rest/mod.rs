//! The REST tracing drivers (design §8.19.2 A): each posts a vendor's own record format to the
//! base url the tenant named, authenticated by a secret of the destination's credential. What
//! they share is here: the url and header rules, one request, how an answer is counted and the
//! selection of the usage events a batch holds.

use std::collections::BTreeMap;

use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderName, HeaderValue, Method, Request};
use jiff::Timestamp;
use litellm_domain::integrations::{DeliveryError, EventKind, IntegrationEvent, IntegrationScope};
use litellm_infra_integrations_core::classify;
use litellm_infra_integrations_core::destination::{clean_endpoint, ensure_scope};
use litellm_ports::egress::{EgressError, EgressResponse};
use litellm_ports::integration::{ConfigError, DeliveryCx};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

pub mod argilla;
pub mod athina;
pub mod braintrust;
pub mod datadog_llm_obs;
pub mod deepeval;
pub mod galileo;
pub mod greenscale;
pub mod helicone;
pub mod langsmith;
pub mod literalai;
pub mod lunary;
pub mod opik;
pub mod posthog;
pub mod promptlayer;
pub mod run;

use run::Run;

pub const API_KEY: &str = "api_key";
pub const BATCH_EVENTS: usize = 512;
pub const BATCH_BYTES: usize = 4 * 1024 * 1024;
pub const BATCH_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

pub(crate) fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

/// A rejection that names no event, attributed to the event at `index` whose request it answered.
pub(crate) fn named(error: DeliveryError, index: usize) -> DeliveryError {
    match error {
        DeliveryError::PermanentEvent { index: None } => {
            DeliveryError::PermanentEvent { index: Some(index) }
        }
        other => other,
    }
}

pub(crate) fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

/// The base url of a vendor: `https` for every tenant scope, plain `http` for the platform's
/// own destinations only, and nothing but scheme, host, port and path.
pub(crate) fn base_url(text: &str, scope: &IntegrationScope) -> Result<Url, ConfigError> {
    clean_endpoint(text, scope)
}

/// `base` followed by `path`, joined by exactly one `/`.
pub(crate) fn join(base: &Url, path: &str) -> String {
    format!(
        "{}/{}",
        base.as_str().trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// A name that is safe inside a url path segment and a header value: it starts with a letter or
/// digit, so `.` and `..` are never one.
pub(crate) fn is_token(text: &str, max: usize) -> bool {
    text.bytes()
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && text.len() <= max
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// A free-text label: not empty, bounded and free of control characters.
pub(crate) fn is_label(text: &str, max: usize) -> bool {
    !text.is_empty() && text.len() <= max && !text.chars().any(char::is_control)
}

pub(crate) fn sampling_rate(rate: Option<f64>) -> Result<f64, ConfigError> {
    match rate {
        None => Ok(1.0),
        Some(rate) if rate.is_finite() && (0.0..=1.0).contains(&rate) => Ok(rate),
        Some(_) => Err(invalid("sampling_rate")),
    }
}

/// A secret of the destination's own credential. The host's environment is never consulted,
/// an absent or empty secret is a missing one.
pub(crate) fn secret<'a>(
    secrets: &'a BTreeMap<String, SecretValue>,
    name: &str,
) -> Result<&'a str, DeliveryError> {
    secrets
        .get(name)
        .map(SecretValue::expose)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| permanent("missing_secret"))
}

/// A header whose value is `prefix` and a secret, marked sensitive so no `Debug` output shows it.
pub(crate) fn secret_header(
    name: &'static str,
    prefix: &str,
    value: &str,
) -> Result<(HeaderName, HeaderValue), DeliveryError> {
    let mut header = HeaderValue::from_str(&format!("{prefix}{value}"))
        .map_err(|_| permanent("header_value_invalid"))?;
    header.set_sensitive(true);
    Ok((HeaderName::from_static(name), header))
}

pub(crate) fn plain_header(
    name: &'static str,
    value: &str,
) -> Result<(HeaderName, HeaderValue), DeliveryError> {
    HeaderValue::from_str(value)
        .map(|header| (HeaderName::from_static(name), header))
        .map_err(|_| permanent("header_value_invalid"))
}

pub(crate) fn request(
    method: Method,
    url: &str,
    headers: &[(HeaderName, HeaderValue)],
    body: &Value,
) -> Result<Request<Bytes>, DeliveryError> {
    let encoded = serde_json::to_vec(body).map_err(|_| permanent("unencodable_batch"))?;
    let mut builder = Request::builder()
        .method(method)
        .uri(url)
        .header(CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        builder = builder.header(name.clone(), value.clone());
    }
    builder
        .body(Bytes::from(encoded))
        .map_err(|_| permanent("request_invalid"))
}

pub(crate) async fn call(
    cx: &DeliveryCx<'_>,
    request: Request<Bytes>,
) -> Result<EgressResponse, DeliveryError> {
    cx.egress
        .send(request)
        .await
        .map_err(EgressError::delivery_error)
}

/// Success is a 2xx status. Anything else is counted by status and `Retry-After` alone: the
/// body of the answer takes no part, so the destination cannot steer which events are parked.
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

/// Sends one JSON request and counts its answer by [`outcome`].
pub(crate) async fn post(
    cx: &DeliveryCx<'_>,
    method: Method,
    url: &str,
    headers: &[(HeaderName, HeaderValue)],
    body: &Value,
) -> Result<(), DeliveryError> {
    let answer = call(cx, request(method, url, headers, body)?).await?;
    outcome(&answer, cx.now)
}

/// The usage events of a batch, each with its position, for a destination consuming `consumed`.
/// A batch holding an event outside the destination's scope is refused whole. An event of a
/// consumed kind whose body is no usage event is rejected by position.
pub(crate) fn runs(
    scope: &IntegrationScope,
    batch: &[IntegrationEvent],
    consumed: &[EventKind],
) -> Result<Vec<(usize, Run)>, DeliveryError> {
    ensure_scope(scope, batch)?;
    batch
        .iter()
        .enumerate()
        .filter(|(_, event)| consumed.contains(&event.kind))
        .map(|(index, event)| {
            Run::of(event)
                .map(|run| (index, run))
                .ok_or(DeliveryError::PermanentEvent { index: Some(index) })
        })
        .collect()
}

/// The first secret of `names` that `secrets` does not hold.
pub(crate) fn missing_secret(
    secrets: &BTreeMap<String, SecretValue>,
    names: &[&str],
) -> Option<String> {
    names
        .iter()
        .find(|name| {
            secrets
                .get(**name)
                .is_none_or(|value| value.expose().is_empty())
        })
        .map(|name| (*name).to_owned())
}
