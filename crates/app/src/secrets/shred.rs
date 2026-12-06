//! Deferred crypto-shred of team data keys (design §6.1, §8.16): after a team is deleted its
//! data key is destroyed, which makes everything sealed under it unreadable, once no billing
//! operation of the team is open and every managed resource of it is `deleted` or `orphaned`.
//! The repository checks the preconditions and destroys the key in one transaction. After a
//! deleted organization's teams are all shredded, the same job crypto-shreds every credential the
//! organization owns (its ciphertext and wrapped data key are erased).

use std::time::Duration;

use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::secrets::{DekShredRepo, ShredOutcome};

use crate::jobs::{Job, RunFailure, Schedule};

const SHRED_JOB: JobName = JobName("dek_crypto_shred");
const SHRED_PERIOD: Duration = Duration::from_secs(3600);

/// Shreds the data key of every deleted team whose obligations are settled, then the credentials
/// of every deleted organization whose teams are all shredded (leader-elected, admin only). Teams
/// and organizations still blocked are retried on the next run.
#[derive(Debug, Clone)]
pub struct DekCryptoShred<R> {
    pub repo: R,
    pub batch: u32,
}

impl<R: DekShredRepo> DekCryptoShred<R> {
    async fn sweep(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let mut after = None;
        loop {
            let teams = self.repo.pending(lease, after, self.batch).await?;
            let Some(last) = teams.last().copied() else {
                return Ok(());
            };
            for team in teams {
                match self.repo.shred(lease, team).await? {
                    ShredOutcome::Shredded => {
                        tracing::info!(event = "team_dek_shredded", team = %team);
                    }
                    ShredOutcome::AlreadyDone => {}
                    ShredOutcome::Blocked(block) => {
                        tracing::debug!(event = "team_dek_shred_blocked", team = %team, ?block);
                    }
                }
            }
            after = Some(last);
        }
    }

    /// Runs after [`Self::sweep`], so an organization whose last team was shredded in this run
    /// is shredded in the same run.
    async fn sweep_orgs(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let mut after = None;
        loop {
            let orgs = self.repo.pending_orgs(lease, after, self.batch).await?;
            let Some(last) = orgs.last().copied() else {
                return Ok(());
            };
            for org in orgs {
                match self.repo.shred_org_credentials(lease, org).await? {
                    ShredOutcome::Shredded => {
                        tracing::info!(event = "org_credentials_shredded", org = %org);
                    }
                    ShredOutcome::AlreadyDone => {}
                    ShredOutcome::Blocked(block) => {
                        tracing::debug!(event = "org_credentials_shred_blocked", org = %org, ?block);
                    }
                }
            }
            after = Some(last);
        }
    }
}

impl<R: DekShredRepo> Job for DekCryptoShred<R> {
    fn name(&self) -> JobName {
        SHRED_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(SHRED_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.sweep(lease)
            .await
            .map_err(|failure| failure.into_job_error("dek_crypto_shred_failed"))?;
        self.sweep_orgs(lease)
            .await
            .map_err(|failure| failure.into_job_error("org_credential_shred_failed"))
    }
}
