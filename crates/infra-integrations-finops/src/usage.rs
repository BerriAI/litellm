//! What the usage billing drivers share: the usage event of an integration event, who it is
//! billed to, the decimal cost, and one request per event with the answer read by status.

use std::borrow::Cow;
use std::sync::Arc;

use bytes::Bytes;
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_domain::integrations::export::Cadence;
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationScope,
};
use litellm_domain::usage::event::UsageEvent;
use litellm_infra_integrations_core::{classify, destination};
use litellm_ports::egress::{EgressError, EgressProvider, EgressResponse};
use litellm_ports::integration::{ConfigError, DeliveryCx, ExportWindow};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

pub(crate) const API_KEY: &str = "api_key";

pub(crate) fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

pub(crate) fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

pub(crate) fn is_token(text: &str, max: usize) -> bool {
    !text.is_empty()
        && text.len() <= max
        && text
            .bytes()
            .next()
            .is_some_and(|first| first.is_ascii_alphanumeric())
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

pub(crate) fn missing_secret(
    secrets: &std::collections::BTreeMap<String, SecretValue>,
) -> Result<&SecretValue, DeliveryError> {
    secrets
        .get(API_KEY)
        .filter(|value| !value.expose().is_empty())
        .ok_or_else(|| permanent("missing_secret"))
}

pub(crate) fn name_event(error: DeliveryError, index: usize) -> DeliveryError {
    match error {
        DeliveryError::PermanentEvent { index: None } => {
            DeliveryError::PermanentEvent { index: Some(index) }
        }
        other => other,
    }
}

pub(crate) type Billed<'a> = (usize, &'a IntegrationEvent, Cow<'a, UsageEvent>);

/// The usage events of a batch that this destination bills (`usage`, not failures), with their
/// positions. A usage event whose body is no usage event is rejected by position.
pub(crate) fn billed(batch: &[IntegrationEvent]) -> Result<Vec<Billed<'_>>, DeliveryError> {
    batch
        .iter()
        .enumerate()
        .filter(|(_, event)| event.kind == EventKind::Usage)
        .map(|(index, event)| {
            let usage = match &event.body {
                EventBody::Usage(usage) => Some(Cow::Borrowed(usage.as_ref())),
                EventBody::Other(value) => {
                    serde_json::from_value(value.clone()).ok().map(Cow::Owned)
                }
            };
            usage
                .map(|usage| (index, event, usage))
                .ok_or(DeliveryError::PermanentEvent { index: Some(index) })
        })
        .collect()
}

/// The measures of a usage event, the cost as the decimal string it was priced to.
pub(crate) fn measures(usage: &UsageEvent) -> Value {
    use litellm_domain::usage::detail::UsageDetail;
    let (model, provider) = match &usage.detail {
        UsageDetail::Llm {
            requested_group,
            provider,
            ..
        } => (requested_group.to_string(), provider.clone()),
        UsageDetail::Service { provider, .. } => (String::new(), provider.clone()),
        _ => (String::new(), String::new()),
    };
    let metered = usage.detail.usage();
    let prompt = metered.map_or(0, |m| m.prompt_total().unwrap_or(u64::MAX));
    let completion = metered.map_or(0, |m| m.output_text.saturating_add(m.output_reasoning));
    json!({
        "model": model,
        "provider": provider,
        "cost": usage.cost.amount().to_string(),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt.saturating_add(completion),
    })
}

/// Adds the fields that mark a price adjustment: the event is a separate usage event, the
/// receiver's metering rules decide whether it counts.
pub(crate) fn mark_adjustment(data: &mut Value, usage: &UsageEvent) {
    if let (Some(adjusts), Value::Object(fields)) = (usage.adjusts_event_id, data) {
        fields.insert("adjustment".to_owned(), json!(true));
        fields.insert("adjusts_event_id".to_owned(), json!(adjusts.to_string()));
    }
}

pub(crate) fn post(
    url: &str,
    key: &SecretValue,
    content_type: &str,
    body: &Value,
) -> Result<Request<Bytes>, DeliveryError> {
    let mut bearer = HeaderValue::from_str(&format!("Bearer {}", key.expose()))
        .map_err(|_| permanent("header_value_invalid"))?;
    bearer.set_sensitive(true);
    Request::builder()
        .method(Method::POST)
        .uri(url)
        .header(AUTHORIZATION, bearer)
        .header(CONTENT_TYPE, content_type)
        .body(Bytes::from(
            serde_json::to_vec(body).map_err(|_| permanent("unencodable_batch"))?,
        ))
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

/// Success is a 2xx status, anything else is counted by status and `Retry-After`.
pub(crate) fn outcome(answer: &EgressResponse, now: jiff::Timestamp) -> Result<(), DeliveryError> {
    if (200..300).contains(&answer.status) {
        return Ok(());
    }
    Err(classify::response(
        answer.status,
        classify::retry_after(&answer.headers, now),
        &[],
    ))
}

/// The cadence and look-back an export destination may name. `hourly` is refused where the
/// destination keeps one object per day.
pub(crate) fn check_schedule(
    cadence: Option<&str>,
    backfill_days: Option<u32>,
    hourly_allowed: bool,
) -> Result<(), ConfigError> {
    let cadence_ok = cadence.is_none_or(|name| {
        Cadence::from_name(name)
            .is_some_and(|cadence| hourly_allowed || cadence.period().as_hours() >= 24)
    });
    if !cadence_ok {
        return Err(invalid("cadence"));
    }
    if backfill_days.is_some_and(|days| days > 31) {
        return Err(invalid("backfill_days"));
    }
    Ok(())
}

/// The UTC day a window starts on, `YYYY-MM-DD`.
pub(crate) fn day_of(window: &ExportWindow) -> String {
    window.from.strftime("%Y-%m-%d").to_string()
}

pub(crate) fn secret<'a>(
    cx: &'a DeliveryCx<'_>,
    name: &str,
) -> Result<&'a SecretValue, DeliveryError> {
    cx.cfg
        .secrets
        .get(name)
        .filter(|value| !value.expose().is_empty())
        .ok_or_else(|| permanent("missing_secret"))
}

/// A header value no `Debug` output shows.
pub(crate) fn sensitive(text: &str) -> Result<HeaderValue, DeliveryError> {
    let mut value = HeaderValue::from_str(text).map_err(|_| permanent("header_value_invalid"))?;
    value.set_sensitive(true);
    Ok(value)
}

pub(crate) fn bearer(key: &SecretValue) -> Result<HeaderValue, DeliveryError> {
    sensitive(&format!("Bearer {}", key.expose()))
}

fn is_gcs_host(host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == "storage.googleapis.com" || host.ends_with(".storage.googleapis.com")
}

/// The signed upload url a vendor answered with. It has to pass the scope's url rule, and a
/// tenant's destination may only be handed a Google Cloud Storage url, so a vendor answer
/// cannot move the upload to a host the tenant could not have named.
pub fn signed_target(text: &str, scope: &IntegrationScope) -> Result<Url, DeliveryError> {
    let target = destination::endpoint(text, scope).map_err(|_| permanent("upload_url_refused"))?;
    let gcs = target.host_str().is_some_and(is_gcs_host);
    if !matches!(scope, IntegrationScope::Global) && !gcs {
        return Err(permanent("upload_url_refused"));
    }
    Ok(target)
}

pub(crate) fn request_with(
    method: Method,
    url: &str,
    headers: Vec<(HeaderName, HeaderValue)>,
    content_type: &str,
    body: Vec<u8>,
) -> Result<Request<Bytes>, DeliveryError> {
    let mut builder = Request::builder()
        .method(method)
        .uri(url)
        .header(CONTENT_TYPE, content_type);
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder
        .body(Bytes::from(body))
        .map_err(|_| permanent("request_invalid"))
}

pub(crate) fn json_body(value: &Value) -> Result<Vec<u8>, DeliveryError> {
    serde_json::to_vec(value).map_err(|_| permanent("unencodable_batch"))
}

/// The body of an answer as JSON, an unreadable one is a permanent failure of the batch.
pub(crate) fn answer_json(answer: &EgressResponse) -> Result<Value, DeliveryError> {
    serde_json::from_slice(&answer.body).map_err(|_| permanent("answer_unreadable"))
}

/// The upload to a signed url goes through the egress the platform builds for that origin.
pub(crate) async fn put_signed(
    provider: Option<&Arc<dyn EgressProvider>>,
    cx: &DeliveryCx<'_>,
    target: &Url,
    headers: Vec<(HeaderName, HeaderValue)>,
    content_type: &str,
    body: Vec<u8>,
) -> Result<(), DeliveryError> {
    let provider = provider.ok_or_else(|| permanent("egress_unavailable"))?;
    let egress = provider
        .egress_for(&cx.cfg.scope, target, None)
        .map_err(EgressError::delivery_error)?;
    let request = request_with(Method::PUT, target.as_str(), headers, content_type, body)?;
    let answer = egress
        .send(request)
        .await
        .map_err(EgressError::delivery_error)?;
    outcome(&answer, cx.now)
}
