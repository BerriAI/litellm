//! Bootstrap configuration hot reload (plan D26): the file's sha256 is polled every 5 s; only
//! `log.level` is applied at runtime, every other change is reported and ignored until restart.

use std::path::PathBuf;
use std::time::Duration;

use litellm_infra_telemetry::LogHandle;
use sha2::{Digest, Sha256};
use tokio::time::{Instant, MissedTickBehavior};
use tokio_util::sync::CancellationToken;

use crate::config::{self, LoadedConfig};

const POLL_INTERVAL: Duration = Duration::from_secs(5);
/// The only key applied without a restart.
const HOT_KEY: &str = "log.level";

/// Watches the configuration file the server was started with.
pub(crate) struct ConfigWatcher {
    path: PathBuf,
    /// The file as the server started with it; restart-only keys are compared against it.
    running: toml::Table,
    applied_level: String,
    last_sha256: String,
    log: LogHandle,
}

impl ConfigWatcher {
    pub(crate) fn new(path: PathBuf, loaded: &LoadedConfig, log: LogHandle) -> ConfigWatcher {
        ConfigWatcher {
            path,
            running: loaded.raw.clone(),
            applied_level: loaded.config.log.config().level,
            last_sha256: loaded.sha256.clone(),
            log,
        }
    }

    pub(crate) async fn run(mut self, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval_at(Instant::now() + POLL_INTERVAL, POLL_INTERVAL);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = ticker.tick() => self.poll().await,
            }
        }
    }

    /// Re-reads the file; acts only when its content changed since the last poll.
    async fn poll(&mut self) {
        let bytes = match tokio::fs::read(&self.path).await {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(path = %self.path.display(), %error, "config_reload_failed");
                return;
            }
        };
        let sha256 = hex::encode(Sha256::digest(&bytes));
        if sha256 == self.last_sha256 {
            return;
        }
        self.last_sha256 = sha256;
        let parsed = std::str::from_utf8(&bytes)
            .map_err(|_| "the configuration file is not UTF-8".to_owned())
            .and_then(|text| config::parse(text).map_err(|error| error.to_string()));
        let (config, raw) = match parsed {
            Ok(parsed) => parsed,
            Err(error) => {
                tracing::warn!(%error, "config_reload_failed");
                return;
            }
        };
        let level = config.log.config().level;
        if level != self.applied_level {
            match self.log.set_level(&level) {
                Ok(()) => {
                    tracing::info!(%level, "log_level_updated");
                    self.applied_level = level;
                }
                Err(error) => tracing::warn!(%error, "config_reload_failed"),
            }
        }
        let mut changed = Vec::new();
        changed_keys(&self.running, &raw, "", &mut changed);
        changed.retain(|key| key != HOT_KEY);
        if !changed.is_empty() {
            tracing::warn!(keys = %changed.join(","), "config_change_requires_restart");
        }
    }
}

/// Dotted paths whose values differ between `old` and `new`.
fn changed_keys(old: &toml::Table, new: &toml::Table, prefix: &str, out: &mut Vec<String>) {
    let keys: std::collections::BTreeSet<&String> = old.keys().chain(new.keys()).collect();
    for key in keys {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match (old.get(key), new.get(key)) {
            (Some(toml::Value::Table(a)), Some(toml::Value::Table(b))) => {
                changed_keys(a, b, &path, out);
            }
            (a, b) if a == b => {}
            _ => out.push(path),
        }
    }
}
