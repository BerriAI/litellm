//! The PostgreSQL health feed (plan D8, R6): the server's probe loop sends every probe result,
//! and billing recovery reads when PostgreSQL last came back from being unavailable, to hold off
//! taking over dispatched operations for one lease TTL after that.

use std::time::Instant;

use tokio::sync::watch;

use crate::ops::readiness::PostgresHealth;

/// The latest probe result and the last unavailable → available transition.
#[derive(Debug, Clone)]
struct PgHealthState {
    health: PostgresHealth,
    last_recovery: Option<Instant>,
}

/// Creates the feed.
#[derive(Debug, Clone, Copy)]
pub struct PgHealthFeed;

impl PgHealthFeed {
    /// A connected sender and receiver; the feed starts at `Ok` with no recovery seen.
    pub fn channel() -> (PgHealthSender, PgHealthReceiver) {
        let (tx, rx) = watch::channel(PgHealthState {
            health: PostgresHealth::Ok,
            last_recovery: None,
        });
        (PgHealthSender(tx), PgHealthReceiver(rx))
    }
}

/// The probe side of the feed.
#[derive(Debug)]
pub struct PgHealthSender(watch::Sender<PgHealthState>);

impl PgHealthSender {
    /// Publishes a probe result. A `ProbeFailed` or `SyncReplicationUnavailable` followed by
    /// `Ok` records the moment of recovery.
    pub fn send(&self, h: PostgresHealth) {
        self.0.send_modify(|state| {
            if state.health != PostgresHealth::Ok && h == PostgresHealth::Ok {
                state.last_recovery = Some(Instant::now());
            }
            state.health = h;
        });
    }
}

/// The consumer side of the feed.
#[derive(Debug, Clone)]
pub struct PgHealthReceiver(watch::Receiver<PgHealthState>);

impl PgHealthReceiver {
    /// When PostgreSQL last went from unavailable to available, if ever.
    pub fn last_recovery(&self) -> Option<Instant> {
        self.0.borrow().last_recovery
    }

    /// Whether the latest probe result is `Ok`.
    pub fn is_healthy(&self) -> bool {
        self.0.borrow().health == PostgresHealth::Ok
    }
}
