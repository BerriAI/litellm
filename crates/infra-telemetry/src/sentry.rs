//! Platform error reporting to Sentry (design §8.19.2, row `sentry`): ERROR events and panics
//! become Sentry events, WARN and INFO events become breadcrumbs. Nothing is installed at run
//! time and nothing is sent unless `[telemetry.sentry] dsn` is set. What is sent is decided by an
//! allow-list: the event message passes through the secret redactor and then through
//! [`Sanitizer`] (SQL, URLs and connection strings, addresses and host names are cut), and of the
//! event fields only the closed tags of [`TAG_FIELDS`] with token-shaped values survive, so a raw
//! error value or a request body never leaves the process. Events are queued without blocking
//! and delivered by a background task (`export`).

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use arc_swap::ArcSwapOption;
use bytes::Bytes;
use http::{HeaderValue, Method, Request, header};
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundClient, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;
use regex::{Captures, Regex};
use serde_json::json;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::Context;
use tracing_subscriber::{Layer, filter};
use url::Url;

use crate::export::{ExportQueue, ExportStats, bounded, deliver_batches};

const QUEUE_CAPACITY: usize = 64;
const BREADCRUMBS: usize = 50;
const MAX_MESSAGE_CHARS: usize = 512;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);
const IDLE_FLUSH: Duration = Duration::from_secs(60);
const POOL_PURPOSE: &str = "platform.sentry";
const EXPORTER: &str = "sentry";
const OWN_TARGET: &str = "litellm_infra_telemetry";
const SDK_NAME: &str = "litellm-rust.platform";
const SDK_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The event fields that become tags; the rest are dropped.
pub const TAG_FIELDS: [&str; 7] = [
    "error_kind",
    "step",
    "startup_step",
    "role",
    "status",
    "component",
    "exit_code",
];

/// Extensions that keep a dotted token from being taken for a host name.
const FILE_EXTENSIONS: [&str; 11] = [
    "rs", "toml", "json", "yaml", "yml", "md", "sql", "lock", "txt", "log", "pem",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SentryError {
    #[error("invalid Sentry DSN")]
    Dsn,
    #[error("the sanitizer could not be built")]
    Sanitizer,
}

/// A parsed DSN. The public key and the host are secrets: `Debug` shows neither.
#[derive(Clone)]
pub struct SentryDsn {
    public_key: SecretValue,
    envelope_url: Url,
}

impl SentryDsn {
    /// `scheme://<public key>@<host>[:port][/<prefix>]/<project id>`; the error never echoes
    /// the text.
    pub fn parse(dsn: &SecretValue) -> Result<SentryDsn, SentryError> {
        let url = Url::parse(dsn.expose()).map_err(|_| SentryError::Dsn)?;
        if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
            return Err(SentryError::Dsn);
        }
        if url.username().is_empty() || url.query().is_some() || url.fragment().is_some() {
            return Err(SentryError::Dsn);
        }
        let segments: Vec<&str> = url
            .path_segments()
            .map(|segments| segments.filter(|segment| !segment.is_empty()).collect())
            .unwrap_or_default();
        let (project, prefix) = segments.split_last().ok_or(SentryError::Dsn)?;
        if !project.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(SentryError::Dsn);
        }
        let mut envelope_url = url.clone();
        envelope_url
            .set_username("")
            .and_then(|()| envelope_url.set_password(None))
            .map_err(|()| SentryError::Dsn)?;
        let mut path = prefix
            .iter()
            .fold(String::new(), |path, segment| format!("{path}/{segment}"));
        path.push_str(&format!("/api/{project}/envelope/"));
        envelope_url.set_path(&path);
        Ok(SentryDsn {
            public_key: SecretValue::new(url.username()),
            envelope_url,
        })
    }
}

impl fmt::Debug for SentryDsn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SentryDsn(<redacted>)")
    }
}

/// What is cut from free text before it is sent.
pub struct Sanitizer {
    redactor: SecretRedactor,
    sql: Regex,
    connect_to: Regex,
    keyed_host: Regex,
    url: Regex,
    ipv6: Regex,
    ipv4: Regex,
    bare_ipv6: Regex,
    host_port: Regex,
    host_name: Regex,
}

fn pattern(text: &str) -> Result<Regex, SentryError> {
    Regex::new(text).map_err(|_| SentryError::Sanitizer)
}

impl Sanitizer {
    pub fn new() -> Result<Sanitizer, SentryError> {
        Ok(Sanitizer {
            redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH)
                .map_err(|_| SentryError::Sanitizer)?,
            sql: pattern(
                r"(?is)\b(?:select\b.+?\bfrom\b|insert\s+into\b|delete\s+from\b|update\s+\S+\s+set\b|merge\s+into\b|alter\s+table\b|drop\s+table\b|create\s+table\b|truncate\s+table\b).*",
            )?,
            connect_to: pattern(
                r#"(?i)\b(connect(?:ing|ion)?\s+to|dial(?:ing)?|resolve)\s+[^\s,;)\]}>"']+"#,
            )?,
            keyed_host: pattern(
                r#"(?i)\b(host(?:name)?|server|addr(?:ess)?|endpoint|peer)(\s*[=:]\s*)[^\s,;)\]}>"']+"#,
            )?,
            url: pattern(r#"[A-Za-z][A-Za-z0-9+.\-]*://[^\s'"<>)\]]+"#)?,
            ipv6: pattern(r"\[[0-9A-Fa-f:.]{2,}\](?::\d{1,5})?")?,
            ipv4: pattern(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")?,
            bare_ipv6: pattern(r"\b[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{0,4}){2,7}\b")?,
            host_port: pattern(r"\b[A-Za-z0-9][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*:\d{2,5}\b")?,
            host_name: pattern(r"\b[A-Za-z0-9][A-Za-z0-9\-]*(?:\.[A-Za-z0-9\-]+)+\b")?,
        })
    }

    /// `text` with secrets, SQL, URLs and connection strings, addresses and host names cut, at
    /// most [`MAX_MESSAGE_CHARS`] characters.
    pub fn clean(&self, text: &str) -> String {
        let Ok(redacted) = self.redactor.try_redact(text) else {
            return "<redacted>".to_owned();
        };
        let text = self.sql.replace_all(&redacted, "<sql>");
        let text = self.connect_to.replace_all(&text, "${1} <host>");
        let text = self.keyed_host.replace_all(&text, "${1}${2}<host>");
        let text = self.url.replace_all(&text, "<url>");
        let text = self.ipv6.replace_all(&text, "<host>");
        let text = self.ipv4.replace_all(&text, "<host>");
        let text = self.bare_ipv6.replace_all(&text, "<host>");
        let text = self.host_port.replace_all(&text, "<host>");
        let text = self.host_name.replace_all(&text, |found: &Captures<'_>| {
            let token = found.get(0).map_or("", |found| found.as_str());
            let last = token.rsplit('.').next().unwrap_or_default();
            if !last.chars().any(|c| c.is_ascii_alphabetic())
                || FILE_EXTENSIONS.contains(&last.to_ascii_lowercase().as_str())
            {
                token.to_owned()
            } else {
                "<host>".to_owned()
            }
        });
        text.chars().take(MAX_MESSAGE_CHARS).collect()
    }
}

fn closed_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
}

fn severity(level: Level) -> &'static str {
    if level == Level::ERROR {
        "error"
    } else if level == Level::WARN {
        "warning"
    } else if level == Level::INFO {
        "info"
    } else {
        "debug"
    }
}

struct Crumb {
    at: String,
    level: Level,
    target: String,
    message: String,
}

/// The message and the allow-listed tags of one event.
#[derive(Default)]
struct EventFields {
    message: String,
    tags: BTreeMap<&'static str, String>,
}

impl EventFields {
    fn keep(&mut self, field: &Field, text: String) {
        if field.name() == "message" {
            self.message = text;
        } else if let Some(tag) = TAG_FIELDS.iter().find(|tag| **tag == field.name())
            && closed_token(&text)
        {
            self.tags.insert(*tag, text);
        }
    }
}

impl Visit for EventFields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.keep(field, value.to_owned());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.keep(field, format!("{value:?}"));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.keep(field, value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.keep(field, value.to_string());
    }
}

/// The sanitizer, the breadcrumb ring and the queue the layer and the panic hook share.
pub(crate) struct SentryCore {
    queue: ExportQueue<Vec<u8>>,
    sanitizer: Sanitizer,
    environment: String,
    crumbs: Mutex<VecDeque<Crumb>>,
}

fn now() -> String {
    jiff::Timestamp::now().to_string()
}

fn event_id() -> String {
    hex::encode(rand::random::<[u8; 16]>())
}

impl SentryCore {
    fn remember(&self, level: Level, target: &str, message: String) {
        let mut crumbs = self.crumbs.lock().unwrap_or_else(PoisonError::into_inner);
        if crumbs.len() >= BREADCRUMBS {
            crumbs.pop_front();
        }
        crumbs.push_back(Crumb {
            at: now(),
            level,
            target: target.to_owned(),
            message,
        });
    }

    fn breadcrumbs(&self) -> Vec<serde_json::Value> {
        let crumbs = self.crumbs.lock().unwrap_or_else(PoisonError::into_inner);
        crumbs
            .iter()
            .map(|crumb| {
                json!({
                    "timestamp": crumb.at,
                    "type": "default",
                    "category": crumb.target,
                    "level": severity(crumb.level),
                    "message": self.sanitizer.clean(&crumb.message),
                })
            })
            .collect()
    }

    fn envelope(&self, event: &serde_json::Value, id: &str) -> Vec<u8> {
        let payload = event.to_string();
        let header = json!({"event_id": id, "sent_at": now()});
        let item = json!({"type": "event", "length": payload.len()});
        format!("{header}\n{item}\n{payload}\n").into_bytes()
    }

    fn base_event(
        &self,
        id: &str,
        level: &str,
        message: &str,
        extra: Vec<(&str, serde_json::Value)>,
    ) -> serde_json::Value {
        let mut event = json!({
            "event_id": id,
            "timestamp": now(),
            "platform": "other",
            "level": level,
            "environment": self.environment,
            "release": SDK_VERSION,
            "message": self.sanitizer.clean(message),
            "sdk": {"name": SDK_NAME, "version": SDK_VERSION},
            "breadcrumbs": {"values": self.breadcrumbs()},
        });
        if let serde_json::Value::Object(map) = &mut event {
            map.extend(
                extra
                    .into_iter()
                    .map(|(key, value)| (key.to_owned(), value)),
            );
        }
        event
    }

    fn capture(&self, target: &str, fields: EventFields) {
        let id = event_id();
        let event = self.base_event(
            &id,
            "error",
            &fields.message,
            vec![("logger", json!(target)), ("tags", json!(fields.tags))],
        );
        self.queue.offer(self.envelope(&event, &id));
    }

    /// Queues an event for a panic with `message` at `file:line`. The path is reduced to its
    /// file name.
    pub fn capture_panic(&self, message: &str, location: Option<(&str, u32)>) {
        let id = event_id();
        let mut extra = vec![(
            "exception",
            json!({"values": [{
                "type": "panic",
                "value": self.sanitizer.clean(message),
                "mechanism": {"type": "panic", "handled": false},
            }]}),
        )];
        if let Some((file, line)) = location {
            let name = Path::new(file)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            extra.push(("tags", json!({"location": format!("{name}:{line}")})));
        }
        let event = self.base_event(&id, "fatal", message, extra);
        self.queue.offer(self.envelope(&event, &id));
    }
}

type Slot = ArcSwapOption<SentryCore>;

/// The place the client attaches to once the configuration is known. Until then the layer and
/// the panic hook do nothing.
#[derive(Clone, Default)]
pub struct SentrySlot(Arc<Slot>);

/// The `tracing` layer that turns ERROR events into Sentry events and INFO and WARN events into
/// breadcrumbs.
pub(crate) struct SentryLayer {
    slot: SentrySlot,
}

fn is_reported(metadata: &tracing::Metadata<'_>) -> bool {
    metadata.is_event()
        && *metadata.level() <= Level::INFO
        && !metadata.target().starts_with(OWN_TARGET)
}

impl SentryLayer {
    pub(crate) fn new(slot: SentrySlot) -> SentryLayer {
        SentryLayer { slot }
    }

    pub(crate) fn filter() -> filter::FilterFn<fn(&tracing::Metadata<'_>) -> bool> {
        filter::filter_fn(is_reported as fn(&tracing::Metadata<'_>) -> bool)
    }
}

impl<S: Subscriber> Layer<S> for SentryLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let guard = self.slot.0.load();
        let Some(core) = guard.as_deref() else { return };
        let metadata = event.metadata();
        let mut fields = EventFields::default();
        event.record(&mut fields);
        if *metadata.level() == Level::ERROR {
            core.capture(metadata.target(), fields);
        } else {
            core.remember(*metadata.level(), metadata.target(), fields.message);
        }
    }
}

/// Reports panics to the client attached to `slot`, then runs the hook that was installed before.
/// Call once, at startup.
pub fn install_panic_hook(slot: &SentrySlot) {
    let slot = slot.clone();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info.payload();
        let message = payload
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let guard = slot.0.load();
        if let Some(core) = guard.as_deref() {
            let location = info
                .location()
                .map(|location| (location.file(), location.line()));
            core.capture_panic(&message, location);
        }
        previous(info);
    }));
}

/// A complete client configuration.
#[derive(Debug, Clone)]
pub struct SentryConfig {
    dsn: SentryDsn,
    environment: String,
}

impl SentryConfig {
    pub fn new(dsn: SentryDsn, environment: &str) -> SentryConfig {
        SentryConfig {
            dsn,
            environment: environment.to_owned(),
        }
    }
}

struct Delivery {
    client: OutboundClient,
    url: Url,
    auth: SecretValue,
    stats: Arc<ExportStats>,
    healthy: AtomicBool,
}

impl Delivery {
    fn request(&self, envelope: Vec<u8>) -> Option<Request<Bytes>> {
        let auth = format!(
            "Sentry sentry_version=7, sentry_client={SDK_NAME}/{SDK_VERSION}, sentry_key={}",
            self.auth.expose()
        );
        let mut auth = HeaderValue::from_str(&auth).ok()?;
        auth.set_sensitive(true);
        Request::builder()
            .method(Method::POST)
            .uri(self.url.as_str())
            .header(header::CONTENT_TYPE, "application/x-sentry-envelope")
            .header("x-sentry-auth", auth)
            .body(Bytes::from(envelope))
            .ok()
    }

    async fn deliver(&self, batch: Vec<Vec<u8>>) {
        for envelope in batch {
            let Some(request) = self.request(envelope) else {
                self.stats.record_failed(1);
                continue;
            };
            match self.client.send(request).await {
                Ok(response) if response.status.is_success() => {
                    self.stats.record_sent(1);
                    self.recovered();
                }
                Ok(response) => {
                    self.stats.record_failed(1);
                    self.degraded(&format!("status {}", response.status.as_u16()));
                }
                Err(error) => {
                    self.stats.record_failed(1);
                    self.degraded(&error.to_string());
                }
            }
        }
    }

    fn degraded(&self, reason: &str) {
        if self.healthy.swap(false, Ordering::Relaxed) {
            tracing::warn!(reason, "sentry_export_failed");
        }
    }

    fn recovered(&self) {
        if !self.healthy.swap(true, Ordering::Relaxed) {
            tracing::info!("sentry_export_recovered");
        }
    }
}

/// A running client. Dropping it without `shutdown` leaves the delivery task running.
pub struct SentryClient {
    stats: Arc<ExportStats>,
    slot: SentrySlot,
    stop: CancellationToken,
    task: JoinHandle<()>,
}

impl SentryClient {
    /// Starts the delivery task and attaches the queue to `slot`. Must be called inside the
    /// runtime.
    pub fn start(
        config: &SentryConfig,
        clients: &HttpClients,
        policy: UrlPolicy,
        slot: &SentrySlot,
    ) -> Result<SentryClient, SentryStartError> {
        let url = config.dsn.envelope_url.clone();
        let origin = PoolKey::origin_of(&url).ok_or(SentryStartError::Sentry(SentryError::Dsn))?;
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
        slot.0.store(Some(Arc::new(SentryCore {
            queue,
            sanitizer: Sanitizer::new()?,
            environment: config.environment.clone(),
            crumbs: Mutex::new(VecDeque::new()),
        })));
        let delivery = Arc::new(Delivery {
            client,
            url,
            auth: config.dsn.public_key.clone(),
            stats: Arc::clone(&stats),
            healthy: AtomicBool::new(true),
        });
        let stop = CancellationToken::new();
        let task = tokio::spawn(deliver_batches(
            receiver,
            1,
            IDLE_FLUSH,
            stop.clone(),
            move |batch| {
                let delivery = Arc::clone(&delivery);
                async move { delivery.deliver(batch).await }
            },
        ));
        Ok(SentryClient {
            stats,
            slot: slot.clone(),
            stop,
            task,
        })
    }

    pub fn stats(&self) -> &Arc<ExportStats> {
        &self.stats
    }

    /// Stops reporting, sends what is queued (within a grace period) and ends the task.
    pub async fn shutdown(self) {
        self.slot.0.store(None);
        self.stop.cancel();
        if tokio::time::timeout(SHUTDOWN_GRACE, self.task)
            .await
            .is_err()
        {
            tracing::warn!("sentry_shutdown_timed_out");
        }
    }
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum SentryStartError {
    #[error(transparent)]
    Sentry(#[from] SentryError),
    #[error(transparent)]
    Http(#[from] HttpError),
}
