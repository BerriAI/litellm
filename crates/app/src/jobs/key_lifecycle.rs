//! Key lifecycle job (design §8.16 "key 生命周期", §6.1; A.3.10 #13; D27, D36; ruling E-T16-1):
//! every minute, rotating keys past their grace period, pending claims past their window and
//! active or blocked keys past `expires_at` expire, and keys due for periodic rotation get one
//! pending claim. The writes are job writes: a `key_lifecycle` outbox event each, no audit row.

use std::num::NonZeroU32;
use std::time::Duration;

use litellm_domain::ids::{ApiKeyId, EventId};
use litellm_domain::keys::{RotationPolicy, lifecycle_due, rotation_due};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::keys::{DueKey, KeyError, KeyRepo};

use super::{Job, RunFailure, Schedule};

const KEY_LIFECYCLE: JobName = JobName("key_lifecycle");
const KEY_LIFECYCLE_PERIOD: Duration = Duration::from_secs(60);
/// What the job did with one due key.
enum Handled {
    Changed,
    Unchanged,
}

/// Applies the time-based key transitions and periodic rotation (leader-elected, admin only).
/// Business time comes from `clock` (D36).
#[derive(Debug, Clone)]
pub struct KeyLifecycle<K, C, G> {
    pub repo: K,
    pub clock: C,
    pub ids: G,
    pub policy: RotationPolicy,
    /// Due keys read per page; a run pages through every due key.
    pub batch: NonZeroU32,
}

impl<K: KeyRepo, C: Clock, G: IdGen> KeyLifecycle<K, C, G> {
    async fn handle(
        &self,
        key: &DueKey,
        lease: &LeaderLease,
        now: jiff::Timestamp,
    ) -> Result<Handled, KeyError> {
        let changed = if let Some(event) = lifecycle_due(&key.state, &key.times, now) {
            let id = EventId::new(self.ids.ulid());
            self.repo
                .apply_lifecycle(id, key.id, event, lease, now)
                .await?
        } else if rotation_due(&key.state, &key.times, now) && !key.has_pending {
            let claim_expires_at = now
                .checked_add(self.policy.claim_window)
                .map_err(|e| KeyError::Validation(e.to_string()))?;
            let event = EventId::new(self.ids.ulid());
            let successor = ApiKeyId::new(self.ids.ulid());
            self.repo
                .create_pending(event, key.id, successor, claim_expires_at, lease, now)
                .await?
        } else {
            false
        };
        Ok(if changed {
            Handled::Changed
        } else {
            Handled::Unchanged
        })
    }
}

impl<K: KeyRepo, C: Clock, G: IdGen> Job for KeyLifecycle<K, C, G> {
    fn name(&self) -> JobName {
        KEY_LIFECYCLE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(KEY_LIFECYCLE_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    /// A key whose predecessor is no longer active, whose owner or parents are unavailable or
    /// that is gone is logged and skipped; other per-key failures fail the run after every due
    /// key was tried; a fenced write ends the run at once.
    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        let (mut due, mut changed, mut skipped, mut failed) = (0usize, 0usize, 0usize, 0usize);
        let mut after = None;
        loop {
            // Pages by `(due_at, id)`, so keys skipped below never hide the ones after them.
            let page = match self.repo.due_keys(now, after, self.batch.get()).await {
                Ok(page) => page,
                Err(error) => {
                    return Err(RunFailure::failed(error).into_job_error("key_lifecycle_failed"));
                }
            };
            for key in &page {
                match self.handle(key, lease, now).await {
                    Ok(Handled::Changed) => changed += 1,
                    Ok(Handled::Unchanged) => {}
                    Err(KeyError::Fenced(fenced)) => return Err(fenced),
                    Err(
                        error @ (KeyError::InvalidTransition(_)
                        | KeyError::OwnerUnavailable
                        | KeyError::NotFound),
                    ) => {
                        skipped += 1;
                        tracing::warn!(event = "key_lifecycle_skipped", key = %key.id, %error);
                    }
                    Err(error) => {
                        failed += 1;
                        tracing::error!(event = "key_lifecycle_key_failed", key = %key.id, %error);
                    }
                }
            }
            due += page.len();
            match page.last() {
                Some(last)
                    if page.len() >= usize::try_from(self.batch.get()).unwrap_or(usize::MAX) =>
                {
                    after = Some((last.due_at, last.id));
                }
                _ => break,
            }
        }
        if changed > 0 || skipped > 0 {
            tracing::info!(event = "key_lifecycle", due, changed, skipped);
        }
        if failed > 0 {
            let reason = format!("{failed} of {due} due keys failed");
            return Err(RunFailure::failed(reason).into_job_error("key_lifecycle_failed"));
        }
        Ok(())
    }
}
