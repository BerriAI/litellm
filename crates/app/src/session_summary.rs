//! The session summary (design §8.26.3): after a call is served and settled, its request count,
//! cost and served model group are added to the tally of the session it belongs to, off the
//! request's path. The tally is readable only by the principal that owns the session.

use std::sync::Arc;

pub use litellm_ports::session_summary::SessionSummary;
use litellm_ports::session_summary::{
    SessionDelta, SessionKey, SessionOwner, SessionSummaryFallback, SessionSummaryStore,
};
use litellm_ports::telemetry::ServiceMetrics;
use rust_decimal::Decimal;
use tokio::sync::Semaphore;
use tokio_util::task::TaskTracker;

use crate::auth::Principal;

/// Writes that may be in flight at once; further ones are dropped and counted, so that a slow
/// store cannot grow the instance's memory.
const MAX_PENDING_WRITES: usize = 1024;

/// The store could not answer; the caller learns nothing about the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("session summary unavailable")]
pub struct SessionSummaryUnavailable;

pub struct SessionSummaries {
    store: Arc<dyn SessionSummaryStore>,
    fallback: Arc<dyn SessionSummaryFallback>,
    metrics: Arc<dyn ServiceMetrics>,
    tasks: TaskTracker,
    pending: Arc<Semaphore>,
}

fn key_of(principal: &Principal, session_id: &str) -> Option<SessionKey> {
    let owner = principal
        .user
        .map(SessionOwner::User)
        .or_else(|| principal.key.map(SessionOwner::Key))?;
    SessionKey::new(principal.team, owner, session_id)
}

impl SessionSummaries {
    pub fn new(
        store: Arc<dyn SessionSummaryStore>,
        fallback: Arc<dyn SessionSummaryFallback>,
        metrics: Arc<dyn ServiceMetrics>,
        tasks: TaskTracker,
    ) -> SessionSummaries {
        SessionSummaries {
            store,
            fallback,
            metrics,
            tasks,
            pending: Arc::new(Semaphore::new(MAX_PENDING_WRITES)),
        }
    }

    /// Adds one served request to the session `principal` named. Never waits and never fails the
    /// call: a call without a session id, a principal without an owner, or a write that cannot
    /// be made is only logged and counted.
    pub fn note(
        &self,
        principal: &Principal,
        session_id: Option<&str>,
        served_model: &str,
        cost: Decimal,
    ) {
        let Some(key) = session_id.and_then(|id| key_of(principal, id)) else {
            return;
        };
        let delta = SessionDelta::new(cost, served_model);
        let Ok(permit) = Arc::clone(&self.pending).try_acquire_owned() else {
            tracing::warn!(event = "session_summary_write_dropped", reason = "backlog");
            self.metrics.session_summary_write_failed();
            return;
        };
        let store = Arc::clone(&self.store);
        let metrics = Arc::clone(&self.metrics);
        self.tasks.spawn(async move {
            let _permit = permit;
            if let Err(error) = store.record(&key, &delta).await {
                tracing::warn!(event = "session_summary_write_failed", %error);
                metrics.session_summary_write_failed();
            }
        });
    }

    /// The summary of `session_id` when `principal` owns it. An unknown, expired, foreign or
    /// malformed session id all answer `None`.
    pub async fn read(
        &self,
        principal: &Principal,
        session_id: &str,
    ) -> Result<Option<SessionSummary>, SessionSummaryUnavailable> {
        let Some(key) = key_of(principal, session_id) else {
            return Ok(None);
        };
        match self.store.get(&key).await {
            Ok(Some(summary)) => Ok(Some(summary)),
            Ok(None) => Ok(self.fallback.rebuild(&key).await),
            Err(error) => {
                tracing::warn!(event = "session_summary_read_failed", %error);
                Err(SessionSummaryUnavailable)
            }
        }
    }
}
