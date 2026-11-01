//! Instance heartbeats (design §8.13, §8.16): the per-instance loop that reports this
//! instance's KEKs, applied revisions and readiness, and the leader-elected cleanup of expired
//! rows.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::InstanceId;

use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError};
use tokio::sync::watch;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::config::SnapshotHandle;
use crate::jobs::{Job, Schedule};
use crate::ops::readiness::ReadinessWriter;

const CLEANUP_JOB: JobName = JobName("heartbeat_cleanup");
const CLEANUP_PERIOD: Duration = Duration::from_secs(60);

/// Smallest heartbeat period; `tokio::time::interval` rejects a zero period.
const MIN_INTERVAL: Duration = Duration::from_millis(1);

/// The per-instance heartbeat loop (not leader-elected).
#[derive(Debug, Clone, Copy)]
pub struct HeartbeatLoop;

impl HeartbeatLoop {
    /// Beats at once and then every `interval` until `shutdown`, each time reporting
    /// `heartbeat.kek_ids`, the current snapshot's revisions and the current value of `ready`.
    /// When the row is gone (cleaned up after this instance was unreachable for longer than the
    /// TTL), it registers `heartbeat` again with the fresh revisions and readiness, so the
    /// instance rejoins the KEK rotation gate. That registration is guarded like the one at
    /// startup ([`InstanceRegistry::register`]): if the instance no longer holds the active KEK
    /// or a KEK in use, it stays unregistered and `readiness` marks the KEK check
    /// `registration_refused` (not ready; ERROR `heartbeat_reregister_refused` when that state
    /// begins, DEBUG on later refusals) until a later registration succeeds. A failed beat or
    /// registration is logged and retried on the next tick.
    pub async fn run<R: InstanceRegistry>(
        registry: R,
        heartbeat: InstanceHeartbeat,
        snapshot: SnapshotHandle,
        ready: watch::Receiver<bool>,
        readiness: Arc<ReadinessWriter>,
        interval: Duration,
        shutdown: CancellationToken,
    ) {
        let mut ticker = tokio::time::interval(interval.max(MIN_INTERVAL));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let instance = heartbeat.instance;
        let mut refused = false;
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = ticker.tick() => {}
            }
            let revisions = snapshot.load().revisions.clone();
            let is_ready = *ready.borrow();
            match registry
                .beat(instance, &heartbeat.kek_ids, &revisions, is_ready)
                .await
            {
                Ok(()) => {}
                Err(RegistryError::NotRegistered(_)) => {
                    let fresh = InstanceHeartbeat {
                        applied_revisions: revisions,
                        ready: is_ready,
                        ..heartbeat.clone()
                    };
                    let outcome = registry.register(&fresh).await;
                    refused = record_registration(outcome, instance, refused, &readiness);
                }
                Err(error) => {
                    tracing::warn!(event = "heartbeat_failed", %instance, %error);
                }
            }
        }
    }
}

/// Logs a re-registration outcome and keeps the readiness mark in step; returns whether the
/// instance is now refused.
fn record_registration(
    outcome: Result<(), RegistryError>,
    instance: InstanceId,
    was_refused: bool,
    readiness: &ReadinessWriter,
) -> bool {
    match outcome {
        Ok(()) => {
            tracing::warn!(event = "heartbeat_reregistered", %instance);
            if was_refused {
                readiness.set_registration_refused(false);
            }
            false
        }
        // A rotation activated a KEK this instance does not hold, or a KEK it lacks still wraps
        // data keys, while its row was gone: it must not rejoin and must not serve.
        Err(RegistryError::KekNotLoaded(error)) => {
            if was_refused {
                tracing::debug!(event = "heartbeat_reregister_refused", %instance, %error);
            } else {
                tracing::error!(event = "heartbeat_reregister_refused", %instance, %error);
                readiness.set_registration_refused(true);
            }
            true
        }
        Err(error) => {
            tracing::warn!(event = "heartbeat_failed", %instance, %error);
            was_refused
        }
    }
}

/// Deletes heartbeats not refreshed within `ttl` (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct HeartbeatCleanupJob<R> {
    pub registry: R,
    pub ttl: Duration,
}

impl<R: InstanceRegistry> Job for HeartbeatCleanupJob<R> {
    fn name(&self) -> JobName {
        CLEANUP_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(CLEANUP_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        match self.registry.delete_expired(lease, self.ttl).await {
            Ok(deleted) => {
                if deleted > 0 {
                    tracing::info!(event = "heartbeat_cleanup", deleted);
                }
                Ok(())
            }
            Err(RegistryError::Fenced(fenced)) => Err(fenced),
            Err(error) => Err(JobError::Job(format!("heartbeat_cleanup_failed: {error}"))),
        }
    }
}
