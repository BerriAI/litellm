//! Configuration and end-user change subscription over PostgreSQL `LISTEN` (design §8.12; plan
//! D16, R5).

use std::str::FromStr;
use std::sync::Arc;

use litellm_ports::config::{
    ConfigNotification, ConfigSubscription, NOTIFY_CHANNEL, SnapshotError, SubscriptionEvent,
};
use litellm_ports::end_users::{self, EndUserNotification};
use litellm_ports::telemetry::PlatformMetrics;
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgListener, PgNotification, PgPoolOptions};

use crate::pool_auth::PgCredential;
use crate::revision::revision_age;

/// A dedicated connection listening on `litellm_config` and `litellm_end_users`. Once it
/// reports `Lost` it stays dead: the caller reloads everything and subscribes again.
pub struct PgConfigSubscription {
    listener: PgListener,
    dead: bool,
    clock: PgPool,
    metrics: Arc<dyn PlatformMetrics>,
}

impl std::fmt::Debug for PgConfigSubscription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgConfigSubscription")
            .field("dead", &self.dead)
            .finish_non_exhaustive()
    }
}

impl PgConfigSubscription {
    /// Opens a direct connection named `application_name` and issues both `LISTEN`s before
    /// returning, so every notification committed afterwards is delivered. `clock` reads the
    /// database time that each configuration notification's latency is measured against.
    pub(crate) async fn connect(
        url: &SecretValue,
        credential: &PgCredential,
        application_name: &str,
        clock: PgPool,
        metrics: Arc<dyn PlatformMetrics>,
    ) -> Result<PgConfigSubscription, SnapshotError> {
        let options = PgConnectOptions::from_str(url.expose())
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?
            .application_name(application_name);
        // A token is issued per subscription: a lost one is replaced by a new `connect`.
        let options = credential
            .options(options)
            .await
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?;
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .min_connections(0)
            .connect_lazy_with(options);
        let mut listener = PgListener::connect_with(&pool)
            .await
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?;
        listener
            .listen_all([NOTIFY_CHANNEL, end_users::NOTIFY_CHANNEL])
            .await
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?;
        Ok(PgConfigSubscription {
            listener,
            dead: false,
            clock,
            metrics,
        })
    }

    /// Measures `parsed` against the database clock off the receive path: `next` must stay
    /// cancel-safe, so nothing is awaited between receiving a notification and returning it.
    fn observe_latency(&self, parsed: ConfigNotification) {
        let clock = self.clock.clone();
        let metrics = Arc::clone(&self.metrics);
        tokio::spawn(async move {
            match revision_age(&clock, &parsed.scope, parsed.revision).await {
                Ok(Some(took)) => metrics.config_notify_latency(took),
                Ok(None) => {}
                Err(error) => tracing::warn!(%error, "config_notify_latency_unavailable"),
            }
        });
    }

    fn lose(&mut self) -> SubscriptionEvent {
        self.dead = true;
        SubscriptionEvent::Lost
    }

    /// The event of one notification; `None` drops it (an unreadable end-user payload or an
    /// unknown channel). Only an unreadable configuration payload loses the subscription.
    fn dispatch(&mut self, notification: &PgNotification) -> Option<SubscriptionEvent> {
        let payload = notification.payload();
        match notification.channel() {
            NOTIFY_CHANNEL => match ConfigNotification::from_payload(payload) {
                Ok(parsed) => {
                    self.observe_latency(parsed);
                    Some(SubscriptionEvent::Notification(parsed))
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        payload,
                        "unreadable configuration notification; forcing a full reload"
                    );
                    Some(self.lose())
                }
            },
            end_users::NOTIFY_CHANNEL => match EndUserNotification::from_payload(payload) {
                Ok(parsed) => Some(SubscriptionEvent::EndUser(parsed)),
                Err(error) => {
                    // The payload carries the external end-user identifier (PII), and so may the
                    // error text: log the error kind and the payload size only.
                    tracing::warn!(
                        error_kind = error.kind(),
                        payload_len = payload.len(),
                        "unreadable end-user notification; dropped"
                    );
                    None
                }
            },
            channel => {
                tracing::warn!(channel, "notification on an unexpected channel; ignored");
                None
            }
        }
    }
}

impl ConfigSubscription for PgConfigSubscription {
    /// Cancel-safe: `PgListener::try_recv` only awaits `recv_unchecked`, which sqlx-postgres
    /// 0.8.6 documents as cancel-safe (it leaves the read buffer untouched until a whole
    /// message has arrived), and a notification is either returned or dropped in the same poll
    /// that consumes it.
    async fn next(&mut self) -> SubscriptionEvent {
        loop {
            if self.dead {
                return SubscriptionEvent::Lost;
            }
            match self.listener.try_recv().await {
                Ok(Some(notification)) => {
                    if let Some(event) = self.dispatch(&notification) {
                        return event;
                    }
                }
                Ok(None) => {
                    tracing::warn!("configuration listener connection lost");
                    return self.lose();
                }
                Err(error) => {
                    tracing::warn!(%error, "configuration listener failed");
                    return self.lose();
                }
            }
        }
    }
}
