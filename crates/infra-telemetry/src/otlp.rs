//! Platform OTLP trace export (design §8.9, §8.19.7). The `tracing` spans `request`, `admission`,
//! `router.attempt` and `provider.call` become OTLP spans over http/protobuf or http/json. What
//! leaves the process is decided by an allow-list: only the span names and the attribute keys of
//! [`ATTRIBUTES`] are exported and every other span or field is dropped, so a request or response
//! body, a prompt, a tool argument or a credential can never reach the collector through a span
//! field somebody adds later. Spans are queued without blocking and delivered by a background
//! task (`export`).

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwapOption;
use bytes::Bytes;
use http::{HeaderName, HeaderValue, Method, Request, header};
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundClient, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_util::secret::SecretValue;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, InstrumentationScope, KeyValue, any_value};
use opentelemetry_proto::tonic::resource::v1::Resource;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, ScopeSpans, Span as OtlpSpan};
use prost::Message;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::Subscriber;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing_subscriber::layer::Context;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{Layer, filter};
use url::Url;

use crate::export::{ExportQueue, ExportStats, bounded, deliver_batches};

const TRACES_PATH: &str = "/v1/traces";
const SCOPE_NAME: &str = "litellm.platform";
const MAX_TEXT_CHARS: usize = 128;
const MAX_RESOURCE_CHARS: usize = 128;
const QUEUE_CAPACITY: usize = 2048;
const BATCH_SPANS: usize = 256;
const BATCH_INTERVAL: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);
const POOL_PURPOSE: &str = "platform.otlp";
const EXPORTER: &str = "otlp";

/// Headers the exporter sets itself.
const RESERVED_HEADERS: [&str; 6] = [
    "host",
    "content-type",
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OtlpError {
    #[error("endpoint must be an http or https URL without userinfo, query or fragment")]
    Endpoint,
    #[error("unknown OTLP protocol, expected http/protobuf or http/json")]
    Protocol,
    #[error(
        "OTLP gRPC transport is not supported (design appendix A.3.1, row \"OTLP gRPC transport\"), use http/protobuf or http/json"
    )]
    UnsupportedTransport,
    #[error("OTLP {0} export is not supported")]
    UnsupportedSignal(&'static str),
    #[error("invalid OTLP header name or value")]
    Header,
    #[error(
        "service_name and environment must be 1 to {MAX_RESOURCE_CHARS} characters without control characters"
    )]
    Resource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpProtocol {
    HttpProtobuf,
    HttpJson,
}

impl OtlpProtocol {
    fn parse(text: &str) -> Result<OtlpProtocol, OtlpError> {
        match text {
            "http/protobuf" => Ok(OtlpProtocol::HttpProtobuf),
            "http/json" => Ok(OtlpProtocol::HttpJson),
            "grpc" => Err(OtlpError::UnsupportedTransport),
            _ => Err(OtlpError::Protocol),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            OtlpProtocol::HttpProtobuf => "application/x-protobuf",
            OtlpProtocol::HttpJson => "application/json",
        }
    }
}

/// Where traces go: the part of `[telemetry.otlp]` that is checked without any secret.
#[derive(Clone, PartialEq, Eq)]
pub struct OtlpTarget {
    endpoint: Url,
    protocol: OtlpProtocol,
}

/// Checks the protocol and the signals. `metrics` and `events` are refused when set, so that an
/// operator who asks for them is told instead of silently getting traces only.
pub fn check_options(
    protocol: &str,
    metrics: bool,
    events: bool,
) -> Result<OtlpProtocol, OtlpError> {
    let protocol = OtlpProtocol::parse(protocol)?;
    if metrics {
        return Err(OtlpError::UnsupportedSignal("metrics"));
    }
    if events {
        return Err(OtlpError::UnsupportedSignal("events"));
    }
    Ok(protocol)
}

impl OtlpTarget {
    /// Checks the endpoint together with the options of [`check_options`].
    pub fn parse(
        endpoint: &str,
        protocol: &str,
        metrics: bool,
        events: bool,
    ) -> Result<OtlpTarget, OtlpError> {
        let protocol = check_options(protocol, metrics, events)?;
        let endpoint = Url::parse(endpoint).map_err(|_| OtlpError::Endpoint)?;
        let plain = matches!(endpoint.scheme(), "http" | "https")
            && endpoint.host_str().is_some()
            && endpoint.username().is_empty()
            && endpoint.password().is_none()
            && endpoint.query().is_none()
            && endpoint.fragment().is_none();
        if !plain {
            return Err(OtlpError::Endpoint);
        }
        Ok(OtlpTarget { endpoint, protocol })
    }

    pub fn protocol(&self) -> OtlpProtocol {
        self.protocol
    }

    fn traces_url(&self) -> Result<Url, OtlpError> {
        let path = self.endpoint.path().trim_end_matches('/');
        if path.ends_with(TRACES_PATH) {
            return Ok(self.endpoint.clone());
        }
        self.endpoint
            .join(&format!("{path}{TRACES_PATH}"))
            .map_err(|_| OtlpError::Endpoint)
    }
}

impl fmt::Debug for OtlpTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OtlpTarget")
            .field("origin", &PoolKey::origin_of(&self.endpoint))
            .field("protocol", &self.protocol)
            .finish()
    }
}

/// The request headers of the collector connection (an API key, a team header). Values are
/// secrets: `Debug` shows the names only.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OtlpHeaders(Vec<(HeaderName, SecretValue)>);

impl OtlpHeaders {
    /// Checks a header name offline, before its value is resolved.
    pub fn check_name(name: &str) -> Result<HeaderName, OtlpError> {
        let name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| OtlpError::Header)?;
        if RESERVED_HEADERS.contains(&name.as_str()) {
            return Err(OtlpError::Header);
        }
        Ok(name)
    }

    pub fn new(
        pairs: impl IntoIterator<Item = (String, SecretValue)>,
    ) -> Result<OtlpHeaders, OtlpError> {
        pairs
            .into_iter()
            .map(|(name, value)| {
                let name = OtlpHeaders::check_name(&name)?;
                HeaderValue::from_str(value.expose()).map_err(|_| OtlpError::Header)?;
                Ok((name, value))
            })
            .collect::<Result<Vec<_>, OtlpError>>()
            .map(OtlpHeaders)
    }

    fn apply(&self, request: &mut Request<Bytes>) {
        for (name, value) in &self.0 {
            if let Ok(mut value) = HeaderValue::from_str(value.expose()) {
                value.set_sensitive(true);
                request.headers_mut().append(name.clone(), value);
            }
        }
    }
}

impl fmt::Debug for OtlpHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(name, _)| name.as_str()))
            .finish()
    }
}

/// A complete exporter configuration.
#[derive(Debug, Clone)]
pub struct OtlpConfig {
    target: OtlpTarget,
    headers: OtlpHeaders,
    service_name: String,
    environment: String,
}

impl OtlpConfig {
    pub fn new(
        target: OtlpTarget,
        headers: OtlpHeaders,
        service_name: &str,
        environment: &str,
    ) -> Result<OtlpConfig, OtlpError> {
        let fits = |text: &str| {
            !text.is_empty()
                && text.chars().count() <= MAX_RESOURCE_CHARS
                && !text.chars().any(char::is_control)
        };
        if !fits(service_name) || !fits(environment) {
            return Err(OtlpError::Resource);
        }
        Ok(OtlpConfig {
            target,
            headers,
            service_name: service_name.to_owned(),
            environment: environment.to_owned(),
        })
    }
}

/// An old `OTEL_*` environment variable and what it became.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyOtel {
    /// The `[telemetry.otlp]` key that replaces the variable.
    Key(&'static str),
    /// A variable with no counterpart.
    Unsupported,
}

/// The keys of `[telemetry.otlp]`.
pub const OTLP_KEYS: [&str; 7] = [
    "endpoint",
    "protocol",
    "headers",
    "service_name",
    "environment",
    "metrics",
    "events",
];

const LEGACY_KEYS: [(&str, &str); 10] = [
    ("OTEL_EXPORTER_OTLP_PROTOCOL", "protocol"),
    ("OTEL_EXPORTER", "protocol"),
    ("OTEL_EXPORTER_OTLP_ENDPOINT", "endpoint"),
    ("OTEL_ENDPOINT", "endpoint"),
    ("OTEL_EXPORTER_OTLP_HEADERS", "headers"),
    ("OTEL_HEADERS", "headers"),
    ("OTEL_SERVICE_NAME", "service_name"),
    ("OTEL_ENVIRONMENT_NAME", "environment"),
    ("LITELLM_OTEL_INTEGRATION_ENABLE_METRICS", "metrics"),
    ("LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS", "events"),
];

/// What an environment variable name means for `[telemetry.otlp]`; `None` when it is not an
/// OpenTelemetry variable of the old system at all. Every other `OTEL_*` or `LITELLM_OTEL_*`
/// name is reported as unsupported, never ignored silently.
pub fn legacy_otel(variable: &str) -> Option<LegacyOtel> {
    if let Some((_, key)) = LEGACY_KEYS.iter().find(|(name, _)| *name == variable) {
        return Some(LegacyOtel::Key(*key));
    }
    (variable.starts_with("OTEL_") || variable.starts_with("LITELLM_OTEL_"))
        .then_some(LegacyOtel::Unsupported)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Count,
}

struct Attribute {
    span: &'static str,
    field: &'static str,
    key: &'static str,
    kind: Kind,
}

const fn attribute(
    span: &'static str,
    field: &'static str,
    key: &'static str,
    kind: Kind,
) -> Attribute {
    Attribute {
        span,
        field,
        key,
        kind,
    }
}

/// The only spans and attributes that are exported (design §8.9). A span whose name has no
/// entry in [`SPAN_NAMES`] is never exported and a field without an entry here is discarded.
const ATTRIBUTES: [Attribute; 9] = [
    attribute("request", "request_id", "litellm.request_id", Kind::Text),
    attribute(
        "router.attempt",
        "attempt_index",
        "litellm.attempt",
        Kind::Count,
    ),
    attribute("provider.call", "attempt", "litellm.attempt", Kind::Count),
    attribute(
        "provider.call",
        "gen_ai.operation.name",
        "gen_ai.operation.name",
        Kind::Text,
    ),
    attribute(
        "provider.call",
        "gen_ai.provider.name",
        "gen_ai.provider.name",
        Kind::Text,
    ),
    attribute(
        "provider.call",
        "gen_ai.request.model",
        "gen_ai.request.model",
        Kind::Text,
    ),
    attribute(
        "provider.call",
        "gen_ai.response.id",
        "gen_ai.response.id",
        Kind::Text,
    ),
    attribute(
        "provider.call",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.input_tokens",
        Kind::Count,
    ),
    attribute(
        "provider.call",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.output_tokens",
        Kind::Count,
    ),
];

/// The span names of design §8.9: `request` -> `admission` / `router.attempt` -> `provider.call`.
pub const SPAN_NAMES: [&str; 4] = ["request", "admission", "router.attempt", "provider.call"];

fn span_kind(name: &str) -> SpanKind {
    match name {
        "request" => SpanKind::Server,
        "provider.call" => SpanKind::Client,
        _ => SpanKind::Internal,
    }
}

fn is_exported_span(metadata: &tracing::Metadata<'_>) -> bool {
    metadata.is_span() && SPAN_NAMES.contains(&metadata.name())
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AttrValue {
    Text(String),
    Count(i64),
}

#[derive(Debug, Clone)]
pub(crate) struct SpanRecord {
    trace_id: [u8; 16],
    span_id: [u8; 8],
    parent: Option<[u8; 8]>,
    name: &'static str,
    start: u64,
    end: u64,
    attributes: Vec<(&'static str, AttrValue)>,
}

struct LiveSpan {
    trace_id: [u8; 16],
    span_id: [u8; 8],
    parent: Option<[u8; 8]>,
    start: u64,
    attributes: Vec<(&'static str, AttrValue)>,
}

struct Collect<'a> {
    span: &'static str,
    attributes: &'a mut Vec<(&'static str, AttrValue)>,
}

impl Collect<'_> {
    fn keep(&mut self, field: &Field, kind: Kind, value: AttrValue) {
        let Some(rule) = ATTRIBUTES
            .iter()
            .find(|rule| rule.span == self.span && rule.field == field.name() && rule.kind == kind)
        else {
            return;
        };
        self.attributes.retain(|(key, _)| *key != rule.key);
        self.attributes.push((rule.key, value));
    }
}

fn clean(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control())
        .take(MAX_TEXT_CHARS)
        .collect()
}

impl Visit for Collect<'_> {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.keep(field, Kind::Text, AttrValue::Text(clean(value)));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.keep(
            field,
            Kind::Text,
            AttrValue::Text(clean(&format!("{value:?}"))),
        );
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.keep(
            field,
            Kind::Count,
            AttrValue::Count(i64::try_from(value).unwrap_or(i64::MAX)),
        );
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.keep(field, Kind::Count, AttrValue::Count(value));
    }
}

fn unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
        })
}

fn nonzero<const N: usize>(mut id: [u8; N]) -> [u8; N] {
    if let Some(last) = id.last_mut() {
        *last |= 1;
    }
    id
}

fn trace_id() -> [u8; 16] {
    nonzero(rand::random())
}

fn span_id() -> [u8; 8] {
    nonzero(rand::random())
}

type Slot = ArcSwapOption<ExportQueue<SpanRecord>>;

/// The place the exporter attaches to once the configuration is known. Until then the layer
/// does nothing.
#[derive(Clone, Default)]
pub struct OtlpSlot(Arc<Slot>);

impl OtlpSlot {
    fn attach(&self, queue: ExportQueue<SpanRecord>) {
        self.0.store(Some(Arc::new(queue)));
    }

    fn detach(&self) {
        self.0.store(None);
    }
}

/// The `tracing` layer that records the exported spans.
pub(crate) struct OtlpLayer {
    slot: OtlpSlot,
}

impl OtlpLayer {
    pub(crate) fn new(slot: OtlpSlot) -> OtlpLayer {
        OtlpLayer { slot }
    }

    /// Restricts the layer to the exported span names, whatever the log level is.
    pub(crate) fn filter() -> filter::FilterFn<fn(&tracing::Metadata<'_>) -> bool> {
        filter::filter_fn(is_exported_span as fn(&tracing::Metadata<'_>) -> bool)
    }
}

impl<S> Layer<S> for OtlpLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if self.slot.0.load().is_none() {
            return;
        }
        let Some(span) = ctx.span(id) else { return };
        let name = span.name();
        if !SPAN_NAMES.contains(&name) {
            return;
        }
        let parent = span.scope().skip(1).find_map(|ancestor| {
            ancestor
                .extensions()
                .get::<LiveSpan>()
                .map(|live| (live.trace_id, live.span_id))
        });
        let mut attributes = Vec::new();
        attrs.record(&mut Collect {
            span: name,
            attributes: &mut attributes,
        });
        span.extensions_mut().insert(LiveSpan {
            trace_id: parent.map_or_else(trace_id, |(trace, _)| trace),
            span_id: span_id(),
            parent: parent.map(|(_, span)| span),
            start: unix_nanos(),
            attributes,
        });
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let name = span.name();
        if let Some(live) = span.extensions_mut().get_mut::<LiveSpan>() {
            values.record(&mut Collect {
                span: name,
                attributes: &mut live.attributes,
            });
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(&id) else { return };
        let Some(live) = span.extensions_mut().remove::<LiveSpan>() else {
            return;
        };
        let guard = self.slot.0.load();
        let Some(queue) = guard.as_deref() else {
            return;
        };
        queue.offer(SpanRecord {
            trace_id: live.trace_id,
            span_id: live.span_id,
            parent: live.parent,
            name: span.name(),
            start: live.start,
            end: unix_nanos(),
            attributes: live.attributes,
        });
    }
}

fn key_value(key: &str, value: any_value::Value) -> KeyValue {
    KeyValue {
        key: key.to_owned(),
        value: Some(AnyValue { value: Some(value) }),
        ..Default::default()
    }
}

fn otlp_span(record: SpanRecord) -> OtlpSpan {
    OtlpSpan {
        trace_id: record.trace_id.to_vec(),
        span_id: record.span_id.to_vec(),
        parent_span_id: record.parent.map(|id| id.to_vec()).unwrap_or_default(),
        name: record.name.to_owned(),
        kind: span_kind(record.name) as i32,
        start_time_unix_nano: record.start,
        end_time_unix_nano: record.end.max(record.start),
        attributes: record
            .attributes
            .into_iter()
            .map(|(key, value)| match value {
                AttrValue::Text(text) => key_value(key, any_value::Value::StringValue(text)),
                AttrValue::Count(count) => key_value(key, any_value::Value::IntValue(count)),
            })
            .collect(),
        ..Default::default()
    }
}

struct Delivery {
    client: OutboundClient,
    url: Url,
    protocol: OtlpProtocol,
    headers: OtlpHeaders,
    resource: Resource,
    stats: Arc<ExportStats>,
    healthy: AtomicBool,
}

impl Delivery {
    fn encode(&self, spans: Vec<SpanRecord>) -> Option<Vec<u8>> {
        let request = ExportTraceServiceRequest {
            resource_spans: vec![ResourceSpans {
                resource: Some(self.resource.clone()),
                scope_spans: vec![ScopeSpans {
                    scope: Some(InstrumentationScope {
                        name: SCOPE_NAME.to_owned(),
                        ..Default::default()
                    }),
                    spans: spans.into_iter().map(otlp_span).collect(),
                    ..Default::default()
                }],
                ..Default::default()
            }],
        };
        match self.protocol {
            OtlpProtocol::HttpProtobuf => Some(request.encode_to_vec()),
            OtlpProtocol::HttpJson => serde_json::to_vec(&request).ok(),
        }
    }

    fn request(&self, body: Vec<u8>) -> Option<Request<Bytes>> {
        let mut request = Request::builder()
            .method(Method::POST)
            .uri(self.url.as_str())
            .header(header::CONTENT_TYPE, self.protocol.content_type())
            .body(Bytes::from(body))
            .ok()?;
        self.headers.apply(&mut request);
        Some(request)
    }

    async fn deliver(&self, spans: Vec<SpanRecord>) {
        let count = spans.len();
        let Some(request) = self.encode(spans).and_then(|body| self.request(body)) else {
            self.stats.record_failed(count);
            return;
        };
        match self.client.send(request).await {
            Ok(response) if response.status.is_success() => {
                self.stats.record_sent(count);
                self.recovered();
            }
            Ok(response) => {
                self.stats.record_failed(count);
                self.degraded(&format!("status {}", response.status.as_u16()));
            }
            Err(error) => {
                self.stats.record_failed(count);
                self.degraded(&error.to_string());
            }
        }
    }

    fn degraded(&self, reason: &str) {
        if self.healthy.swap(false, Ordering::Relaxed) {
            tracing::warn!(reason, "otlp_export_failed");
        }
    }

    fn recovered(&self) {
        if !self.healthy.swap(true, Ordering::Relaxed) {
            tracing::info!("otlp_export_recovered");
        }
    }
}

/// A running exporter. Dropping it without `shutdown` leaves the delivery task running.
pub struct OtlpExporter {
    stats: Arc<ExportStats>,
    slot: OtlpSlot,
    stop: CancellationToken,
    task: JoinHandle<()>,
}

fn resource(config: &OtlpConfig) -> Resource {
    let text =
        |key: &str, value: &str| key_value(key, any_value::Value::StringValue(value.to_owned()));
    Resource {
        attributes: vec![
            text("service.name", &config.service_name),
            text("deployment.environment.name", &config.environment),
        ],
        ..Default::default()
    }
}

impl OtlpExporter {
    /// Starts the delivery task and attaches the queue to `slot`. Must be called inside the
    /// runtime.
    pub fn start(
        config: &OtlpConfig,
        clients: &HttpClients,
        policy: UrlPolicy,
        slot: &OtlpSlot,
    ) -> Result<OtlpExporter, HttpError> {
        let url = config
            .target
            .traces_url()
            .map_err(|error| HttpError::Request(error.to_string()))?;
        let origin = PoolKey::origin_of(&url)
            .ok_or_else(|| HttpError::Request(OtlpError::Endpoint.to_string()))?;
        let client = clients.client_with(
            PoolKey {
                purpose: POOL_PURPOSE.to_owned(),
                origin,
                tls: TlsProfile::Default,
                credential: Some(POOL_PURPOSE.to_owned()),
            },
            policy,
            ClientTimeouts {
                connect: CONNECT_TIMEOUT,
                total: Some(REQUEST_TIMEOUT),
            },
            Egress::Configured,
        )?;
        let stats = ExportStats::new(EXPORTER);
        let (queue, receiver) = bounded(Arc::clone(&stats), QUEUE_CAPACITY);
        let delivery = Arc::new(Delivery {
            client,
            url,
            protocol: config.target.protocol,
            headers: config.headers.clone(),
            resource: resource(config),
            stats: Arc::clone(&stats),
            healthy: AtomicBool::new(true),
        });
        let stop = CancellationToken::new();
        let task = tokio::spawn(deliver_batches(
            receiver,
            BATCH_SPANS,
            BATCH_INTERVAL,
            stop.clone(),
            move |spans| {
                let delivery = Arc::clone(&delivery);
                async move { delivery.deliver(spans).await }
            },
        ));
        slot.attach(queue);
        Ok(OtlpExporter {
            stats,
            slot: slot.clone(),
            stop,
            task,
        })
    }

    pub fn stats(&self) -> &Arc<ExportStats> {
        &self.stats
    }

    /// Stops recording spans, sends what is queued (within a grace period) and ends the task.
    pub async fn shutdown(self) {
        self.slot.detach();
        self.stop.cancel();
        if tokio::time::timeout(SHUTDOWN_GRACE, self.task)
            .await
            .is_err()
        {
            tracing::warn!("otlp_shutdown_timed_out");
        }
    }
}
