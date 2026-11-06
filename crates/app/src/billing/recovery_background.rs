//! The two recoveries of a background Response (design §8.18.4.1). `BackgroundRecovery` hangs on
//! the billing recovery loop: when the lease of the operation that generates a response expires,
//! the resource ends with it. `CancelSweeper` is a local loop of every instance: a cancel request
//! the executor has not answered for too long ends the resource as cancelled without
//! confirmation. A resource that already reached a terminal state is never changed by either.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::responses::background::loss_of;
use litellm_ports::billing::{ExpireOutcome, ExpiredOp};
use litellm_ports::responses::ResponseRow;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::recovery::{ExpiredOpHook, RecoveryHookError};
use crate::responses::ResponseStore;
use crate::responses::background::{BackgroundConfig, Close, close_generating};

/// Ends the background Response of an operation whose executor was lost.
pub struct BackgroundRecovery {
    store: Arc<dyn ResponseStore>,
    page: u32,
}

impl BackgroundRecovery {
    pub fn new(store: Arc<dyn ResponseStore>, cfg: &BackgroundConfig) -> BackgroundRecovery {
        BackgroundRecovery {
            store,
            page: cfg.page,
        }
    }
}

/// Ends `row` as its generation state says (a cancel was requested or not); whether this call
/// ended it.
async fn end(
    store: &dyn ResponseStore,
    row: &ResponseRow,
    page: u32,
) -> Result<bool, RecoveryHookError> {
    let Some(loss) = loss_of(row.status, row.cancel_requested_at.is_some()) else {
        return Ok(false);
    };
    close_generating(store, row, Close::Lost(loss), page)
        .await
        .map_err(|error| RecoveryHookError(error.to_string()))
}

impl ExpiredOpHook for BackgroundRecovery {
    fn on_expired<'a>(
        &'a self,
        op: &'a ExpiredOp,
        outcome: ExpireOutcome,
    ) -> BoxFuture<'a, Result<(), RecoveryHookError>> {
        Box::pin(async move {
            let Some(id) = op.response else {
                return Ok(());
            };
            let Some(row) = self
                .store
                .get(&id)
                .await
                .map_err(|error| RecoveryHookError(error.to_string()))?
                .filter(|row| row.background)
            else {
                return Ok(());
            };
            if end(&*self.store, &row, self.page).await? {
                tracing::warn!(
                    event = "background_response_ended_by_recovery",
                    response = %id,
                    operation = %op.id,
                    ?outcome,
                    cancel_requested = row.cancel_requested_at.is_some()
                );
            }
            Ok(())
        })
    }
}

/// Ends the background Responses whose cancel request nobody answered.
pub struct CancelSweeper {
    store: Arc<dyn ResponseStore>,
    cfg: BackgroundConfig,
}

impl CancelSweeper {
    pub fn new(store: Arc<dyn ResponseStore>, cfg: BackgroundConfig) -> CancelSweeper {
        CancelSweeper { store, cfg }
    }

    /// Sweeps every `cfg.sweep_interval` until `shutdown`.
    pub async fn run(self, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval(
            self.cfg
                .sweep_interval
                .max(std::time::Duration::from_millis(1)),
        );
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = ticker.tick() => {}
            }
            self.sweep().await;
        }
    }

    /// One sweep: ends the resources whose cancel request is older than the grace; how many this
    /// call ended. The operation is left to the lease: recovery moves it to uncertain when its
    /// lease expires, since nothing proves the upstream stopped.
    pub async fn sweep(&self) -> usize {
        let overdue = match self
            .store
            .cancel_overdue(self.cfg.cancel_grace, self.cfg.page)
            .await
        {
            Ok(rows) => rows,
            Err(error) => {
                tracing::warn!(event = "background_cancel_sweep_failed", %error);
                return 0;
            }
        };
        let mut ended = 0;
        for row in &overdue {
            match end(&*self.store, row, self.cfg.page).await {
                Ok(true) => {
                    ended += 1;
                    tracing::warn!(event = "background_cancel_unconfirmed", response = %row.id);
                }
                Ok(false) => {}
                Err(error) => {
                    tracing::warn!(event = "background_cancel_sweep_failed", response = %row.id, %error);
                }
            }
        }
        ended
    }
}
