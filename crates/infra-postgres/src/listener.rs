//! Configuration change subscription over PostgreSQL `LISTEN`.

use std::str::FromStr;

use litellm_ports::config::{
    ConfigNotification, ConfigSubscription, NOTIFY_CHANNEL, SnapshotError, SubscriptionEvent,
};
use litellm_util::secret::SecretValue;
use sqlx::postgres::{PgConnectOptions, PgListener, PgPoolOptions};

/// A dedicated `LISTEN` connection on `litellm_config`. Once it reports `Lost` it stays dead:
/// the caller reloads everything and subscribes again.
#[derive(Debug)]
pub struct PgConfigSubscription {
    listener: PgListener,
    dead: bool,
}

impl PgConfigSubscription {
    /// Opens a direct connection named `application_name` and issues `LISTEN` before returning,
    /// so every notification committed afterwards is delivered.
    pub(crate) async fn connect(
        url: &SecretValue,
        application_name: &str,
    ) -> Result<PgConfigSubscription, SnapshotError> {
        let options = PgConnectOptions::from_str(url.expose())
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?
            .application_name(application_name);
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .min_connections(0)
            .connect_lazy_with(options);
        let mut listener = PgListener::connect_with(&pool)
            .await
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?;
        listener
            .listen(NOTIFY_CHANNEL)
            .await
            .map_err(|e| SnapshotError::Subscribe(e.to_string()))?;
        Ok(PgConfigSubscription {
            listener,
            dead: false,
        })
    }

    fn lose(&mut self) -> SubscriptionEvent {
        self.dead = true;
        SubscriptionEvent::Lost
    }
}

impl ConfigSubscription for PgConfigSubscription {
    /// Cancel-safe: `PgListener::try_recv` only awaits `recv_unchecked`, which sqlx-postgres
    /// 0.8.6 documents as cancel-safe (it leaves the read buffer untouched until a whole
    /// message has arrived), and a notification is returned in the same poll that consumes it.
    async fn next(&mut self) -> SubscriptionEvent {
        if self.dead {
            return SubscriptionEvent::Lost;
        }
        match self.listener.try_recv().await {
            Ok(Some(notification)) => {
                match ConfigNotification::from_payload(notification.payload()) {
                    Ok(parsed) => SubscriptionEvent::Notification(parsed),
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            payload = notification.payload(),
                            "unreadable configuration notification; forcing a full reload"
                        );
                        self.lose()
                    }
                }
            }
            Ok(None) => {
                tracing::warn!("configuration listener connection lost");
                self.lose()
            }
            Err(error) => {
                tracing::warn!(%error, "configuration listener failed");
                self.lose()
            }
        }
    }
}
