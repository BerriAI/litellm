//! What the log sinks share (design §8.19.2 B): the usage record of an event as a row, gzip,
//! the split of a batch into requests that fit a size limit, and the request builder of the
//! sinks that authenticate with a key header.

use std::borrow::Cow;
use std::io::Write;

use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use http::header::{CONTENT_ENCODING, CONTENT_TYPE};
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, UsageEvent};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

use crate::aws::permanent;

pub(crate) const USAGE_KINDS: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];

pub(crate) fn usage_of(event: &IntegrationEvent) -> Option<Cow<'_, UsageEvent>> {
    match &event.body {
        EventBody::Usage(usage) => Some(Cow::Borrowed(usage.as_ref())),
        EventBody::Other(value) => serde_json::from_value(value.clone()).ok().map(Cow::Owned),
    }
}

pub(crate) fn error_class(error: &ErrorClass) -> &'static str {
    match error {
        ErrorClass::Upstream(class) => class.name(),
        ErrorClass::Cancelled => "cancelled",
    }
}

pub(crate) struct Facts {
    pub requested_group: String,
    pub served_group: String,
    pub provider: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

pub(crate) fn facts(usage: &UsageEvent) -> Facts {
    let (requested_group, served_group, provider) = match &usage.detail {
        UsageDetail::Llm {
            requested_group,
            served_group,
            provider,
            ..
        } => (
            requested_group.to_string(),
            served_group.to_string(),
            provider.clone(),
        ),
        UsageDetail::Service { provider, .. } => (String::new(), String::new(), provider.clone()),
        _ => (String::new(), String::new(), String::new()),
    };
    let metered = usage.detail.usage();
    Facts {
        requested_group,
        served_group,
        provider,
        input_tokens: metered.map_or(0, |m| m.prompt_total().unwrap_or(u64::MAX)),
        output_tokens: metered.map_or(0, |m| m.output_text.saturating_add(m.output_reasoning)),
    }
}

/// The usage record of `event` as a flat row. Money is a decimal string, never a float. Content
/// columns exist only when the event carries content. A column with no value is `null` when
/// `explicit_nulls` is set and absent otherwise.
pub(crate) fn spend_row(
    event: &IntegrationEvent,
    usage: &UsageEvent,
    explicit_nulls: bool,
) -> Map<String, Value> {
    let facts = facts(usage);
    let mut row = Map::new();
    let mut put = |name: &str, value: Option<Value>| match value {
        Some(value) => {
            row.insert(name.to_owned(), value);
        }
        None if explicit_nulls => {
            row.insert(name.to_owned(), Value::Null);
        }
        None => {}
    };
    put("event_id", Some(json!(event.event_id.to_string())));
    put("request_id", Some(json!(usage.request_id.to_string())));
    put("kind", Some(json!(event.kind.as_str())));
    put("event_at", Some(json!(usage.event_at.to_string())));
    put("org_id", Some(json!(usage.org.to_string())));
    put("team_id", Some(json!(usage.team.to_string())));
    put("key_id", usage.key.map(|key| json!(key.to_string())));
    put("requested_group", Some(json!(facts.requested_group)));
    put("served_group", Some(json!(facts.served_group)));
    put("provider", Some(json!(facts.provider)));
    put("input_tokens", Some(json!(facts.input_tokens)));
    put("output_tokens", Some(json!(facts.output_tokens)));
    put("cost", Some(json!(usage.cost.amount().to_string())));
    put(
        "status",
        Some(json!(if usage.error.is_some() { "error" } else { "ok" })),
    );
    put(
        "error_class",
        usage.error.as_ref().map(|error| json!(error_class(error))),
    );
    put(
        "messages",
        event
            .content
            .as_ref()
            .map(|c| json!(c.messages.to_string())),
    );
    put(
        "response",
        event
            .content
            .as_ref()
            .map(|c| json!(c.response.to_string())),
    );
    row
}

pub(crate) fn gzip(bytes: &[u8]) -> Result<Vec<u8>, DeliveryError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .and_then(|()| encoder.finish())
        .map_err(|_| permanent("compression_failed"))
}

/// `pieces` (each a serialized JSON value with the position of its event) grouped, in order,
/// into requests of at most `max_items` pieces and `max_bytes` once framed as a JSON array.
/// A piece that does not fit alone is a rejected event.
pub(crate) fn chunked(
    pieces: Vec<(usize, Vec<u8>)>,
    max_items: usize,
    max_bytes: usize,
) -> Result<Vec<Vec<Vec<u8>>>, DeliveryError> {
    let mut groups: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut size = 0usize;
    for (index, piece) in pieces {
        if piece.len().saturating_add(2) > max_bytes {
            return Err(DeliveryError::PermanentEvent { index: Some(index) });
        }
        let fits = groups
            .last()
            .is_some_and(|group| group.len() < max_items && size + piece.len() < max_bytes);
        if fits {
            size += piece.len() + 1;
        } else {
            size = piece.len() + 2;
            groups.push(Vec::new());
        }
        if let Some(group) = groups.last_mut() {
            group.push(piece);
        }
    }
    Ok(groups)
}

pub(crate) fn json_array(group: &[Vec<u8>]) -> Vec<u8> {
    let mut body = vec![b'['];
    for (position, piece) in group.iter().enumerate() {
        if position > 0 {
            body.push(b',');
        }
        body.extend_from_slice(piece);
    }
    body.push(b']');
    body
}

pub(crate) fn ndjson(group: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    for piece in group {
        body.extend_from_slice(piece);
        body.push(b'\n');
    }
    body
}

pub(crate) fn key_header(
    name: &'static str,
    prefix: &str,
    value: &SecretValue,
) -> Result<(HeaderName, HeaderValue), DeliveryError> {
    let mut header = HeaderValue::from_str(&format!("{prefix}{}", value.expose()))
        .map_err(|_| permanent("header_value_invalid"))?;
    header.set_sensitive(true);
    Ok((HeaderName::from_static(name), header))
}

pub(crate) fn request(
    method: Method,
    url: &str,
    headers: &[(HeaderName, HeaderValue)],
    content_type: &str,
    gzipped: bool,
    body: Vec<u8>,
) -> Result<Request<Bytes>, DeliveryError> {
    let mut builder = Request::builder()
        .method(method)
        .uri(url)
        .header(CONTENT_TYPE, content_type);
    if gzipped {
        builder = builder.header(CONTENT_ENCODING, "gzip");
    }
    for (name, value) in headers {
        builder = builder.header(name.clone(), value.clone());
    }
    builder
        .body(Bytes::from(body))
        .map_err(|_| permanent("request_invalid"))
}
