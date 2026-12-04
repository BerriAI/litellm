//! The `otel` driver (design §8.19.7): exports a request's trace to the OTLP/HTTP endpoint the
//! tenant named, as protobuf or protobuf JSON. OTLP over gRPC is not supported, a configuration
//! asking for it is refused with [`ConfigError::UnsupportedTransport`]. The same driver serves
//! the vendor presets of [`presets`], each registered under its own kind.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use http::{HeaderName, HeaderValue};
use jiff::Timestamp;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{
    RenderError, config_failure, render_failure, render_headers,
};
use litellm_ports::egress::Egress;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver, ResolvedConfig};
use litellm_util::secret::SecretValue;
use url::Url;

pub mod config;
pub mod encode;
pub mod export;
pub mod mapper;
pub mod metrics_out;
pub mod presets;
pub mod span;
pub mod span_synth;
pub mod token;

use config::{OtlpConfig, OtlpProtocol};
use export::ExporterPool;
use metrics_out::{aggregate, points as metric_points};
use presets::{Preset, PresetConfig};
use span::Span;
use span_synth::{SynthOptions, readable, synthesize};
use token::TokenCache;

pub use presets::{
    Agentops, Arize, ArizePhoenix, Langfuse, LangfuseOtel, Langtrace, Levo, Logfire, Mlflow,
    Newrelic, Signoz, Traceloop, WeaveOtel,
};

pub const CONSUMED: [EventKind; 3] = [
    EventKind::Usage,
    EventKind::UsageFailed,
    EventKind::RequestEnd,
];
const MAX_EVENTS: usize = 512;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);
const UNAUTHORIZED: &str = "destination_unauthorized";

pub struct OtlpDriver {
    kind: IntegrationKind,
    preset: Option<&'static Preset>,
    pool: ExporterPool,
    tokens: TokenCache,
}

enum Parsed {
    Otel(OtlpConfig),
    Preset(PresetConfig),
}

impl Parsed {
    fn endpoint(&self) -> &Url {
        match self {
            Parsed::Otel(config) => &config.endpoint,
            Parsed::Preset(config) => &config.endpoint,
        }
    }

    fn protocol(&self) -> OtlpProtocol {
        match self {
            Parsed::Otel(config) => config.protocol,
            Parsed::Preset(config) => config.protocol,
        }
    }

    fn synth_options(&self) -> SynthOptions {
        match self {
            Parsed::Otel(config) => SynthOptions {
                mapper: config.mapper,
                legacy_span_names: config.legacy_span_names,
            },
            Parsed::Preset(config) => SynthOptions {
                mapper: config.preset().mapper,
                legacy_span_names: false,
            },
        }
    }

    fn metrics_endpoint(&self) -> Option<&Url> {
        match self {
            Parsed::Otel(config) => config.metrics_endpoint.as_ref(),
            Parsed::Preset(_) => None,
        }
    }

    fn headers(
        &self,
        secrets: &BTreeMap<String, SecretValue>,
    ) -> Result<Vec<(HeaderName, HeaderValue)>, RenderError> {
        match self {
            Parsed::Otel(config) => render_headers(&config.headers, secrets),
            Parsed::Preset(config) => config.headers(secrets),
        }
    }

    fn exchange(&self) -> Option<(&Url, &'static str)> {
        match self {
            Parsed::Otel(_) => None,
            Parsed::Preset(config) => config.exchange(),
        }
    }

    fn check(&self, secrets: &BTreeMap<String, SecretValue>) -> Result<(), ConfigError> {
        match self {
            Parsed::Otel(config) => config
                .missing_secret(secrets)
                .map_or(Ok(()), |name| Err(ConfigError::MissingSecret { name })),
            Parsed::Preset(config) => {
                config.headers(secrets).map_err(|error| match error {
                    RenderError::MissingSecret(name) => ConfigError::MissingSecret { name },
                    RenderError::IllegalValue => ConfigError::InvalidField {
                        path: "headers".to_owned(),
                    },
                })?;
                match config.exchange() {
                    Some((_, secret)) if !secrets.contains_key(secret) => {
                        Err(ConfigError::MissingSecret {
                            name: secret.to_owned(),
                        })
                    }
                    _ => Ok(()),
                }
            }
        }
    }
}

fn bearer(
    headers: &[(HeaderName, HeaderValue)],
    token: &SecretValue,
) -> Result<Vec<(HeaderName, HeaderValue)>, DeliveryError> {
    let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
        .map_err(|_| render_failure(&RenderError::IllegalValue))?;
    value.set_sensitive(true);
    let mut with_token = headers.to_vec();
    with_token.push((http::header::AUTHORIZATION, value));
    Ok(with_token)
}

impl OtlpDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self {
            kind: IntegrationKind::Otel,
            preset: None,
            pool: ExporterPool::default(),
            tokens: TokenCache::default(),
        }
    }

    pub fn preset(preset: &'static Preset) -> Self {
        Self {
            kind: preset.kind,
            preset: Some(preset),
            pool: ExporterPool::default(),
            tokens: TokenCache::default(),
        }
    }

    pub fn exporters(&self) -> &ExporterPool {
        &self.pool
    }

    fn parse(&self, cfg: &ResolvedConfig) -> Result<Parsed, ConfigError> {
        match self.preset {
            None => OtlpConfig::parse(&cfg.config, &cfg.scope).map(Parsed::Otel),
            Some(preset) => {
                PresetConfig::parse(preset, &cfg.config, &cfg.scope).map(Parsed::Preset)
            }
        }
    }

    async fn post(
        &self,
        egress: &dyn Egress,
        parsed: &Parsed,
        headers: Vec<(HeaderName, HeaderValue)>,
        spans: &[Span],
        head: &IntegrationEvent,
        now: Timestamp,
    ) -> Result<(), DeliveryError> {
        self.pool
            .exporter(parsed.endpoint(), parsed.protocol(), headers)
            .export(egress, spans, head.event_id, now)
            .await
    }

    async fn post_with_token(
        &self,
        cx: &DeliveryCx<'_>,
        parsed: &Parsed,
        headers: &[(HeaderName, HeaderValue)],
        spans: &[Span],
        head: &IntegrationEvent,
        exchange: (&Url, &'static str),
    ) -> Result<(), DeliveryError> {
        let (auth, secret) = exchange;
        let api_key = cx.cfg.secrets.get(secret).ok_or_else(|| {
            config_failure(&ConfigError::MissingSecret {
                name: secret.to_owned(),
            })
        })?;
        let key = token::key_of(auth, api_key);
        let (token, kept) = match self.tokens.cached(&key, cx.now) {
            Some(token) => (token, true),
            None => (
                self.tokens.mint(cx.egress, auth, api_key, cx.now).await?,
                false,
            ),
        };
        let sent = self
            .post(
                cx.egress,
                parsed,
                bearer(headers, &token)?,
                spans,
                head,
                cx.now,
            )
            .await;
        if !(kept
            && matches!(
                sent,
                Err(DeliveryError::PermanentBatch {
                    reason: UNAUTHORIZED
                })
            ))
        {
            return sent;
        }
        self.tokens.forget(&key);
        let fresh = self.tokens.mint(cx.egress, auth, api_key, cx.now).await?;
        self.post(
            cx.egress,
            parsed,
            bearer(headers, &fresh)?,
            spans,
            head,
            cx.now,
        )
        .await
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let parsed = self.parse(cx.cfg).map_err(|error| config_failure(&error))?;
        let headers = parsed
            .headers(&cx.cfg.secrets)
            .map_err(|error| render_failure(&error))?;
        let opts = parsed.synth_options();
        let consumed: Vec<(usize, &IntegrationEvent)> = batch
            .iter()
            .enumerate()
            .filter(|(_, event)| CONSUMED.contains(&event.kind))
            .collect();
        if let Some((index, _)) = consumed.iter().find(|(_, event)| !readable(event)) {
            return Err(DeliveryError::PermanentEvent {
                index: Some(*index),
            });
        }
        let Some((_, head)) = consumed.first() else {
            return Ok(());
        };
        let spans: Vec<Span> = consumed
            .iter()
            .flat_map(|(_, event)| synthesize(event, &opts))
            .collect();
        if !spans.is_empty() {
            match parsed.exchange() {
                None => {
                    self.post(cx.egress, &parsed, headers.clone(), &spans, head, cx.now)
                        .await?
                }
                Some(exchange) => {
                    self.post_with_token(cx, &parsed, &headers, &spans, head, exchange)
                        .await?
                }
            }
        }
        let Some(metrics_endpoint) = parsed.metrics_endpoint() else {
            return Ok(());
        };
        let points = aggregate(
            consumed
                .iter()
                .flat_map(|(_, event)| metric_points(event))
                .collect(),
        );
        if points.is_empty() {
            return Ok(());
        }
        self.pool
            .exporter(metrics_endpoint, parsed.protocol(), headers)
            .export_metrics(cx.egress, &points, head.event_id, cx.now)
            .await
    }
}

impl IntegrationDriver for OtlpDriver {
    fn kind(&self) -> IntegrationKind {
        self.kind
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
        Box::pin(self.deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { self.parse(cx.cfg)?.check(&cx.cfg.secrets) })
    }
}
