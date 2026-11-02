//! Billing leases (design §8.7; plan D7): the lease settings check and the keeper that renews a
//! request's operations while its gateway works on them.

use std::time::Duration;

use litellm_domain::ids::OperationId;
use litellm_ports::billing::{BillingError, BillingRepo, Lease};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

/// Smallest renewal period; `tokio::time::interval` rejects a zero period.
const MIN_INTERVAL: Duration = Duration::from_millis(1);
/// Lease renewals per lease TTL (D7: every TTL / 5).
const RENEWALS_PER_TTL: u32 = 5;

/// The renewal period of a lease of `lease_ttl` (D7: TTL / 5); the one derivation of it from
/// `billing.lease_ttl` (E-FR-1 ⑦).
pub fn lease_renewal(lease_ttl: Duration) -> Duration {
    lease_ttl / RENEWALS_PER_TTL
}

/// The lease settings of `[billing]` (D7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseSettings {
    /// Lease length granted by admission, dispatch, renewal and take-over.
    pub lease_ttl: Duration,
    /// The upper bound of a PostgreSQL failover (§8.7: the TTL must exceed it).
    pub pg_failover_rto: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A lease could expire during a failover, before its holder can renew it.
    #[error(
        "lease_ttl_not_above_rto: billing.lease_ttl ({lease_ttl:?}) must exceed \
         billing.pg_failover_rto ({rto:?})"
    )]
    LeaseTtlNotAboveRto { lease_ttl: Duration, rto: Duration },
}

/// Checks `lease_ttl > pg_failover_rto` (D7).
pub fn validate(cfg: &LeaseSettings) -> Result<(), ConfigError> {
    if cfg.lease_ttl > cfg.pg_failover_rto {
        Ok(())
    } else {
        Err(ConfigError::LeaseTtlNotAboveRto {
            lease_ttl: cfg.lease_ttl,
            rto: cfg.pg_failover_rto,
        })
    }
}

/// Renews the lease of one request's operations in the background.
#[derive(Debug, Clone, Copy)]
pub struct LeaseKeeper;

impl LeaseKeeper {
    /// Renews `ops` under `lease` every `interval` (the TTL / 5, D7) until stopped. A failed
    /// renewal is logged (WARN) and retried on the next tick; it never cancels the call. A lost
    /// lease (`LeaseLost`) is logged, published on [`LeaseKeeperHandle::lost`] and ends the
    /// keeper: the holder then settles a late result with `submit_evidence`.
    pub fn spawn<R>(
        repo: R,
        ops: Vec<OperationId>,
        lease: Lease,
        interval: Duration,
    ) -> LeaseKeeperHandle
    where
        R: BillingRepo + 'static,
    {
        let stop = CancellationToken::new();
        let (lost_tx, lost_rx) = watch::channel(false);
        let task = tokio::spawn(keep(repo, ops, lease, interval, stop.clone(), lost_tx));
        LeaseKeeperHandle {
            stop,
            lost: lost_rx,
            task: Some(task),
        }
    }
}

async fn keep<R: BillingRepo>(
    repo: R,
    ops: Vec<OperationId>,
    lease: Lease,
    interval: Duration,
    stop: CancellationToken,
    lost: watch::Sender<bool>,
) {
    let period = interval.max(MIN_INTERVAL);
    let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticker.tick() => {}
        }
        match repo.renew(&ops, lease).await {
            Ok(until) => {
                tracing::debug!(event = "billing_lease_renewed", generation = lease.generation, %until);
            }
            Err(BillingError::LeaseLost) => {
                tracing::warn!(
                    event = "billing_lease_lost",
                    owner = %lease.owner,
                    generation = lease.generation,
                    ops = ops.len()
                );
                lost.send_replace(true);
                return;
            }
            Err(error) => {
                tracing::warn!(
                    event = "billing_lease_renew_failed",
                    owner = %lease.owner,
                    generation = lease.generation,
                    %error
                );
            }
        }
    }
}

/// Controls a running [`LeaseKeeper`]; dropping it stops the keeper.
#[derive(Debug)]
pub struct LeaseKeeperHandle {
    stop: CancellationToken,
    lost: watch::Receiver<bool>,
    task: Option<JoinHandle<()>>,
}

impl LeaseKeeperHandle {
    /// Stops renewing and waits until no renewal is in flight.
    pub async fn stop(mut self) {
        self.stop.cancel();
        if let Some(task) = self.task.take()
            && let Err(error) = task.await
        {
            tracing::error!(event = "billing_lease_keeper_failed", %error);
        }
    }

    /// `true` once the lease was lost.
    pub fn lost(&self) -> watch::Receiver<bool> {
        self.lost.clone()
    }
}

impl Drop for LeaseKeeperHandle {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}
