//! Delivery of a rendered alert to one channel (design §8.22.3): a breaker per channel, bounded
//! retries with the shared backoff, the delivery log, and an `ops_alert_channel_down` alert each
//! time a breaker opens.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::ids::ChannelId;
use litellm_domain::integrations::{DeliveryError, backoff};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::resilience::{
    Admit, BreakerSnapshot, BreakerState, INTEGRATION_BREAKER, admit, begin_probe, record,
};
use litellm_ports::alerting::{
    AlertChannel, AlertDelivery, AlertRepo, ChannelCx, ChannelRow, CoreChannelRepo,
    EmailEventSettings, OpsAlert, OpsAlertWriter, RenderedAlert,
};
use litellm_ports::clock::Clock;
use litellm_ports::egress::Egress;
use litellm_ports::integration::RepoError;
use litellm_util::secret::SecretValue;
use serde_json::json;

use super::email_events::{channel_feature, event_mail_feature, event_of, is_email};
use crate::license::{RuntimeDecision, RuntimeGate};

pub const DELIVERED: &str = "delivered";
pub const FAILED: &str = "failed";
pub const CIRCUIT_OPEN: &str = "circuit_open";
pub const CHANNEL_UNAVAILABLE: &str = "channel_unavailable";
pub const NO_DRIVER: &str = "no_driver";
pub const RATE_LIMITED: &str = "rate_limited";
pub const REROUTED_UNLICENSED: &str = "rerouted_unlicensed";
pub const EMAIL_EVENT_DISABLED: &str = "email_event_disabled";
/// An SMTP event mail skipped because the license does not grant `email_events` (ruling 74).
pub const EMAIL_EVENTS_UNLICENSED: &str = "email_events_unlicensed";
pub const ALREADY_DELIVERED: &str = "already_delivered";

const RECENT_TTL_S: i64 = 30;

struct Gated {
    gate: Arc<dyn RuntimeGate>,
    core: Arc<dyn CoreChannelRepo>,
}

/// What a channel needs to send: a policy-bound egress and its opened secrets.
pub struct ChannelResources {
    pub egress: Arc<dyn Egress>,
    pub secrets: BTreeMap<String, SecretValue>,
}

pub trait ChannelEnv: Send + Sync {
    fn open<'a>(
        &'a self,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>>;
}

#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    /// Attempts after the first one.
    pub retries: u32,
    /// Multiplies the shared backoff; tests use 0 to retry at once.
    pub wait_scale: f64,
}

impl Default for RetryPolicy {
    fn default() -> RetryPolicy {
        RetryPolicy {
            retries: 2,
            wait_scale: 1.0,
        }
    }
}

pub struct ChannelSender {
    repo: Arc<dyn AlertRepo>,
    channels: Vec<Arc<dyn AlertChannel>>,
    env: Arc<dyn ChannelEnv>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    retry: RetryPolicy,
    breakers: Mutex<HashMap<ChannelId, BreakerSnapshot>>,
    gated: Option<Gated>,
    events: Option<Arc<dyn EmailEventSettings>>,
    recent: Mutex<HashMap<(AlertType, String, ChannelId), Timestamp>>,
}

impl ChannelSender {
    pub fn new(
        repo: Arc<dyn AlertRepo>,
        channels: Vec<Arc<dyn AlertChannel>>,
        env: Arc<dyn ChannelEnv>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        retry: RetryPolicy,
    ) -> ChannelSender {
        ChannelSender {
            repo,
            channels,
            env,
            ops,
            clock,
            retry,
            breakers: Mutex::new(HashMap::new()),
            gated: None,
            events: None,
            recent: Mutex::new(HashMap::new()),
        }
    }

    /// Channels of a licensed kind are skipped without the license and their alert goes to the
    /// platform core channels instead.
    pub fn with_license(
        mut self,
        gate: Arc<dyn RuntimeGate>,
        core: Arc<dyn CoreChannelRepo>,
    ) -> ChannelSender {
        self.gated = Some(Gated { gate, core });
        self
    }

    pub fn with_email_events(mut self, settings: Arc<dyn EmailEventSettings>) -> ChannelSender {
        self.events = Some(settings);
        self
    }

    fn seen(&self, channel: ChannelId, msg: &RenderedAlert) -> bool {
        let now = self.clock.now().as_second();
        let mut recent = self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        recent.retain(|_, at| now - at.as_second() < RECENT_TTL_S);
        recent.contains_key(&(msg.alert_type, msg.dedup_key.clone(), channel))
    }

    fn remember(&self, channel: ChannelId, msg: &RenderedAlert) {
        if self.gated.is_some() {
            self.recent
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(
                    (msg.alert_type, msg.dedup_key.clone(), channel),
                    self.clock.now(),
                );
        }
    }

    fn breaker(&self, channel: ChannelId) -> BreakerSnapshot {
        self.breakers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&channel)
            .copied()
            .unwrap_or_default()
    }

    fn set_breaker(&self, channel: ChannelId, snapshot: BreakerSnapshot) {
        self.breakers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(channel, snapshot);
    }

    /// Writes the delivery row of an attempt that was not made.
    pub async fn skip(
        &self,
        channel: ChannelId,
        msg: &RenderedAlert,
        result: &'static str,
    ) -> Result<&'static str, RepoError> {
        self.log(channel, msg, result).await?;
        Ok(result)
    }

    async fn log(
        &self,
        channel: ChannelId,
        msg: &RenderedAlert,
        result: &'static str,
    ) -> Result<(), RepoError> {
        self.repo
            .record_delivery(&AlertDelivery {
                channel,
                alert_type: msg.alert_type,
                dedup_key: msg.dedup_key.clone(),
                result,
                template: None,
                recipient_sha256: None,
                at: self.clock.now(),
            })
            .await
    }

    /// Sends `msg` to `channel` and says how it ended. Only a store failure is an error.
    pub async fn send(
        &self,
        channel: ChannelId,
        msg: &RenderedAlert,
    ) -> Result<&'static str, RepoError> {
        let Some(row) = self.repo.channel(channel).await?.filter(|row| row.active) else {
            return self.skip(channel, msg, CHANNEL_UNAVAILABLE).await;
        };
        if let Some(gated) = &self.gated
            && let Some(feature) = channel_feature(row.kind)
            && gated.gate.runtime(feature, &channel.to_string()) != RuntimeDecision::Allowed
        {
            return self.reroute(gated, channel, msg).await;
        }
        if let Some(feature) = event_mail_feature(row.kind, msg.alert_type)
            && !self.licensed(feature, channel)
        {
            tracing::info!(
                channel = %channel,
                alert_type = msg.alert_type.name(),
                feature = feature.id(),
                reason = EMAIL_EVENTS_UNLICENSED,
                "event mail not sent: the license does not grant the feature"
            );
            return self.skip(channel, msg, EMAIL_EVENTS_UNLICENSED).await;
        }
        self.dispatch(&row, msg).await
    }

    /// Whether `feature` is licensed for `channel` now; without a license gate nothing is (fail
    /// closed). An unlicensed use is counted and alerted by the gate.
    fn licensed(&self, feature: FeatureId, channel: ChannelId) -> bool {
        self.gated.as_ref().is_some_and(|gated| {
            gated.gate.runtime(feature, &channel.to_string()) == RuntimeDecision::Allowed
        })
    }

    /// Delivers to the platform core channels the alert would have reached anyway, each once.
    async fn reroute(
        &self,
        gated: &Gated,
        channel: ChannelId,
        msg: &RenderedAlert,
    ) -> Result<&'static str, RepoError> {
        for target in gated.core.core_channels(msg.level).await? {
            let Some(row) = self.repo.channel(target).await?.filter(|row| row.active) else {
                continue;
            };
            if channel_feature(row.kind).is_none() {
                self.dispatch(&row, msg).await?;
            }
        }
        self.skip(channel, msg, REROUTED_UNLICENSED).await
    }

    async fn dispatch(
        &self,
        row: &ChannelRow,
        msg: &RenderedAlert,
    ) -> Result<&'static str, RepoError> {
        let channel = row.id;
        if self.seen(channel, msg) {
            return self.skip(channel, msg, ALREADY_DELIVERED).await;
        }
        if let Some(events) = &self.events
            && is_email(row.kind)
            && let Some(event) = event_of(msg.alert_type)
            && !events.enabled(row.owner_org, event).await?
        {
            return self.skip(channel, msg, EMAIL_EVENT_DISABLED).await;
        }
        let Some(driver) = self.channels.iter().find(|c| c.kind() == row.kind) else {
            return self.skip(channel, msg, NO_DRIVER).await;
        };
        let now = self.clock.now();
        let before = self.breaker(channel);
        let admitted = match admit(&before, now, &INTEGRATION_BREAKER) {
            Admit::Yes => before,
            Admit::Probe => begin_probe(before, now, &INTEGRATION_BREAKER),
            Admit::No { .. } => return self.skip(channel, msg, CIRCUIT_OPEN).await,
        };
        let delivered = self.attempt(driver.as_ref(), row, msg).await;
        let after = record(admitted, self.clock.now(), delivered, &INTEGRATION_BREAKER);
        self.set_breaker(channel, after);
        if after.state == BreakerState::Open && before.state != BreakerState::Open {
            self.raise_channel_down(row).await;
        }
        if delivered {
            self.remember(channel, msg);
        }
        let result = if delivered { DELIVERED } else { FAILED };
        self.log(channel, msg, result).await?;
        Ok(result)
    }

    async fn attempt(
        &self,
        driver: &dyn AlertChannel,
        row: &ChannelRow,
        msg: &RenderedAlert,
    ) -> bool {
        let resources = match self.env.open(row).await {
            Ok(resources) => resources,
            Err(error) => {
                tracing::warn!(channel = %row.id, %error, "alert channel could not be opened");
                return false;
            }
        };
        for attempt in 0..=self.retry.retries {
            let cx = ChannelCx {
                channel: row.id,
                config: &row.config,
                secrets: &resources.secrets,
                egress: resources.egress.as_ref(),
                now: self.clock.now(),
            };
            match driver.send(&cx, msg).await {
                Ok(()) => return true,
                Err(DeliveryError::Retryable { retry_after }) if attempt < self.retry.retries => {
                    let wait = backoff(attempt, retry_after, 0).mul_f64(self.retry.wait_scale);
                    tokio::time::sleep(wait).await;
                }
                Err(error) => {
                    tracing::warn!(channel = %row.id, %error, "alert delivery failed");
                    return false;
                }
            }
        }
        false
    }

    async fn raise_channel_down(&self, row: &ChannelRow) {
        let alert = OpsAlert {
            alert_type: AlertType::OpsAlertChannelDown,
            level: Level::Medium,
            org: row.owner_org,
            summary: format!("alert channel {} is down", row.id),
            detail: json!({ "channel": row.id.to_string(), "kind": row.kind.name() }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::warn!(%error, "channel down alert was not written");
        }
    }
}

impl super::admin::ChannelTester for ChannelSender {
    fn send_test<'a>(
        &'a self,
        row: &'a ChannelRow,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            let driver = self
                .channels
                .iter()
                .find(|driver| driver.kind() == row.kind)
                .ok_or(DeliveryError::PermanentBatch {
                    reason: "no_driver",
                })?;
            let resources = self.env.open(row).await?;
            let cx = ChannelCx {
                channel: row.id,
                config: &row.config,
                secrets: &resources.secrets,
                egress: resources.egress.as_ref(),
                now: self.clock.now(),
            };
            driver.send(&cx, msg).await
        })
    }
}
