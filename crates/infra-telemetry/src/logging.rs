use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use tracing::Subscriber;
use tracing_subscriber::{EnvFilter, Registry, fmt::MakeWriter, layer::SubscriberExt, reload};

use crate::redact_layer::RedactJsonLayer;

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
}

impl LogHandle {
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
    let (filter_layer, filter_handle) = reload::Layer::new(filter);
    let subscriber = Registry::default()
        .with(filter_layer)
        .with(RedactJsonLayer { redactor, writer });
    Ok((
        subscriber,
        LogHandle {
            filter: filter_handle,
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
