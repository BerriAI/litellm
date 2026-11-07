//! The `generic_api` driver (§8.19.9): posts `IntegrationEvent` JSON to the destination the
//! tenant configured, as a JSON array, as newline-delimited JSON or one request per event. The
//! answer decides success by its status alone, its body is never read.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::{HeaderValue, Method, Request, header::CONTENT_TYPE};
use jiff::Timestamp;
use litellm_domain::ids::EventId;
use litellm_domain::integrations::{BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind};
use litellm_infra_integrations_core::{DriverDeps, classify, sink};
use litellm_ports::egress::{EgressError, EgressResponse};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};

use crate::config::{GenericApiConfig, LogFormat, RenderError};

const JSON: &str = "application/json";
const NDJSON: &str = "application/x-ndjson";
const MAX_EVENTS: usize = 512;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

pub struct GenericApiDriver;

impl GenericApiDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

struct Post {
    body: Vec<u8>,
    content_type: &'static str,
    first: EventId,
    /// The position in the delivered batch of the only event a `single` request carries.
    only: Option<usize>,
}

fn encode(
    format: LogFormat,
    selected: &[(usize, &IntegrationEvent)],
) -> Result<Vec<Post>, DeliveryError> {
    let unencodable = |_| permanent("unencodable_batch");
    let Some((_, head)) = selected.first() else {
        return Ok(Vec::new());
    };
    match format {
        LogFormat::JsonArray => {
            let events: Vec<&IntegrationEvent> = selected.iter().map(|(_, event)| *event).collect();
            Ok(vec![Post {
                body: serde_json::to_vec(&events).map_err(unencodable)?,
                content_type: JSON,
                first: head.event_id,
                only: None,
            }])
        }
        LogFormat::Ndjson => {
            let mut body = Vec::new();
            for (_, event) in selected {
                serde_json::to_writer(&mut body, event).map_err(unencodable)?;
                body.push(b'\n');
            }
            Ok(vec![Post {
                body,
                content_type: NDJSON,
                first: head.event_id,
                only: None,
            }])
        }
        LogFormat::Single => selected
            .iter()
            .map(|(index, event)| {
                Ok(Post {
                    body: serde_json::to_vec(event).map_err(unencodable)?,
                    content_type: JSON,
                    first: event.event_id,
                    only: Some(*index),
                })
            })
            .collect(),
    }
}

/// Success is a 2xx status. Anything else is counted by status and `Retry-After` alone: the
/// body of the answer takes no part, so the destination cannot steer which events are parked.
fn outcome(answer: &EgressResponse, now: Timestamp) -> Result<(), DeliveryError> {
    if (200..300).contains(&answer.status) {
        return Ok(());
    }
    Err(classify::response(
        answer.status,
        classify::retry_after(&answer.headers, now),
        &[],
    ))
}

fn config_error(error: &ConfigError) -> DeliveryError {
    match error {
        ConfigError::UrlRefused => permanent("endpoint_refused"),
        ConfigError::MissingSecret { .. } => permanent("missing_secret"),
        ConfigError::InvalidField { .. } | ConfigError::UnsupportedTransport => {
            permanent("config_invalid")
        }
    }
}

fn render_error(error: &RenderError) -> DeliveryError {
    match error {
        RenderError::MissingSecret(_) => permanent("missing_secret"),
        RenderError::IllegalValue => permanent("header_value_invalid"),
    }
}

fn request(
    config: &GenericApiConfig,
    headers: &[(http::HeaderName, HeaderValue)],
    cx: &DeliveryCx<'_>,
    post: Post,
) -> Result<Request<Bytes>, DeliveryError> {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(config.endpoint.as_str())
        .header(CONTENT_TYPE, post.content_type);
    for (name, value) in headers {
        builder = builder.header(name.clone(), value.clone());
    }
    if let Some(signing) = &config.signing {
        let secret = cx
            .cfg
            .secrets
            .get(&signing.secret_ref)
            .ok_or(permanent("missing_secret"))?;
        let next = signing
            .secret_next_ref
            .as_ref()
            .map(|name| cx.cfg.secrets.get(name).ok_or(permanent("missing_secret")))
            .transpose()?;
        let signed = sink::sign(secret, next, cx.now.as_second(), &post.body)
            .map_err(|_| permanent("signing_failed"))?;
        for (name, value) in signed {
            let value = HeaderValue::from_str(&value).map_err(|_| permanent("signing_failed"))?;
            builder = builder.header(name, value);
        }
    }
    for (name, value) in sink::event_headers(post.first) {
        let value = HeaderValue::from_str(&value).map_err(|_| permanent("request_invalid"))?;
        builder = builder.header(name, value);
    }
    builder
        .body(Bytes::from(post.body))
        .map_err(|_| permanent("request_invalid"))
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = GenericApiConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_error(&error))?;
    let headers = config
        .rendered_headers(&cx.cfg.secrets)
        .map_err(|error| render_error(&error))?;
    let selected: Vec<(usize, &IntegrationEvent)> = batch
        .iter()
        .enumerate()
        .filter(|(_, event)| config.accepts(event.kind))
        .collect();
    for post in encode(config.log_format, &selected)? {
        let only = post.only;
        let built = request(&config, &headers, cx, post)?;
        let answer = cx
            .egress
            .send(built)
            .await
            .map_err(EgressError::delivery_error)?;
        outcome(&answer, cx.now).map_err(|error| match (error, only) {
            (DeliveryError::PermanentEvent { .. }, Some(index)) => {
                DeliveryError::PermanentEvent { index: Some(index) }
            }
            (other, _) => other,
        })?;
    }
    Ok(())
}

impl IntegrationDriver for GenericApiDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::GenericApi
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_EVENTS,
            max_bytes: MAX_BYTES,
            max_linger: MAX_LINGER,
        }
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            let config = GenericApiConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match config.missing_secret(&cx.cfg.secrets) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
