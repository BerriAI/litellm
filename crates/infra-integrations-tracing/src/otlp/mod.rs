//! The `otel` driver (design §8.19.7): exports a request's trace to the OTLP/HTTP endpoint the
//! tenant named, as protobuf or protobuf JSON. OTLP over gRPC is not supported, a configuration
//! asking for it is refused with [`ConfigError::UnsupportedTransport`].

use futures_util::future::BoxFuture;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{
    config_failure, render_failure, render_headers,
};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};

pub mod config;
pub mod encode;
pub mod export;
pub mod span;
pub mod span_synth;

use config::OtlpConfig;
use export::ExporterPool;
use span::Span;
use span_synth::{SynthOptions, synthesize, usage_of};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const MAX_EVENTS: usize = 512;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

pub struct OtlpDriver {
    pool: ExporterPool,
}

impl OtlpDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self {
            pool: ExporterPool::default(),
        }
    }

    pub fn exporters(&self) -> &ExporterPool {
        &self.pool
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = OtlpConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let headers = render_headers(&config.headers, &cx.cfg.secrets)
            .map_err(|error| render_failure(&error))?;
        let opts = SynthOptions {
            mapper: config.mapper,
            legacy_span_names: config.legacy_span_names,
        };
        let consumed: Vec<(usize, &IntegrationEvent)> = batch
            .iter()
            .enumerate()
            .filter(|(_, event)| CONSUMED.contains(&event.kind))
            .collect();
        if let Some((index, _)) = consumed.iter().find(|(_, event)| usage_of(event).is_none()) {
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
        self.pool
            .exporter(&config.endpoint, config.protocol, headers)
            .export(cx.egress, &spans, head.event_id, cx.now)
            .await
    }
}

impl IntegrationDriver for OtlpDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Otel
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
        Box::pin(async move {
            let config = OtlpConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match config.missing_secret(&cx.cfg.secrets) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
