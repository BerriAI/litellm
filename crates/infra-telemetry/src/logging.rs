use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use tracing::Subscriber;
use tracing_subscriber::{
    EnvFilter, Layer, Registry, fmt::MakeWriter, layer::SubscriberExt, reload,
};

use crate::otlp::{OtlpLayer, OtlpSlot};
use crate::redact_layer::{RedactJsonLayer, SESSION_ID_PATTERN};
use crate::sentry::{SentryLayer, SentrySlot};

#[derive(Debug, thiserror::Error)]
pub enum TelemetryError {
    #[error("invalid log filter directive: {0}")]
    Filter(String),
    #[error("log level reload failed: {0}")]
    Reload(String),
    #[error("secret redactor unavailable: {0}")]
    Redactor(String),
    #[error("global subscriber already set: {0}")]
    Init(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogConfig {
    /// `EnvFilter` directive, for example `info` or `litellm=debug,warn`.
    pub level: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".to_owned(),
        }
    }
}

/// Hot-updates the log filter of the subscriber it came from.
#[derive(Clone)]
pub struct LogHandle {
    filter: reload::Handle<EnvFilter, Registry>,
    otlp: OtlpSlot,
    sentry: SentrySlot,
}

impl LogHandle {
    /// Where the platform OTLP exporter attaches once its configuration is known.
    pub fn otlp_slot(&self) -> &OtlpSlot {
        &self.otlp
    }

    /// Where the Sentry client attaches once its configuration is known.
    pub fn sentry_slot(&self) -> &SentrySlot {
        &self.sentry
    }

    pub fn set_level(&self, directive: &str) -> Result<(), TelemetryError> {
        let filter =
            EnvFilter::try_new(directive).map_err(|e| TelemetryError::Filter(e.to_string()))?;
        self.filter
            .reload(filter)
            .map_err(|e| TelemetryError::Reload(e.to_string()))
    }
}

pub fn build_subscriber<W>(
    cfg: &LogConfig,
    writer: W,
) -> Result<(impl Subscriber + Send + Sync, LogHandle), TelemetryError>
where
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    let filter =
        EnvFilter::try_new(&cfg.level).map_err(|e| TelemetryError::Filter(e.to_string()))?;
    let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH)
        .map_err(|e| TelemetryError::Redactor(e.to_string()))?;
    let session_id = regex::Regex::new(SESSION_ID_PATTERN)
        .map_err(|e| TelemetryError::Redactor(e.to_string()))?;
    let (filter_layer, filter_handle) = reload::Layer::new(filter);
    let otlp = OtlpSlot::default();
    let sentry = SentrySlot::default();
    let subscriber = Registry::default()
        .with(
            RedactJsonLayer {
                redactor,
                session_id,
                writer,
            }
            .with_filter(filter_layer),
        )
        .with(OtlpLayer::new(otlp.clone()).with_filter(OtlpLayer::filter()))
        .with(SentryLayer::new(sentry.clone()).with_filter(SentryLayer::filter()));
    Ok((
        subscriber,
        LogHandle {
            filter: filter_handle,
            otlp,
            sentry,
        },
    ))
}

/// Installs the JSON subscriber on stdout as the process-wide default.
pub fn init_global(cfg: &LogConfig) -> Result<LogHandle, TelemetryError> {
    let (subscriber, handle) = build_subscriber(cfg, std::io::stdout)?;
    tracing::subscriber::set_global_default(subscriber)
        .map_err(|e| TelemetryError::Init(e.to_string()))?;
    Ok(handle)
}
