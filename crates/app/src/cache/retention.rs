//! Where the retention limits of an organization and a team come from (§8.5, §8.26.4): the
//! `request_log_retention_days` and `body_retention_days` columns of the configuration snapshot,
//! with the platform default when a column is unset.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::cache::RetentionLimits;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::cache::{RetentionError, RetentionSource};

use crate::config::SnapshotHandle;

const SECONDS_PER_DAY: u64 = 86_400;

/// The retention applied to an organization or team that sets none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionDefaults {
    pub request_log_days: u32,
    pub body_days: u32,
}

/// Reads the limits from the current snapshot. An organization or team the snapshot does not
/// hold is unreadable, so the caller writes nothing.
#[derive(Debug, Clone)]
pub struct SnapshotRetention {
    snapshot: SnapshotHandle,
    defaults: RetentionDefaults,
}

impl SnapshotRetention {
    pub fn new(snapshot: SnapshotHandle, defaults: RetentionDefaults) -> SnapshotRetention {
        SnapshotRetention { snapshot, defaults }
    }
}

fn days(days: u32) -> Duration {
    Duration::from_secs(u64::from(days) * SECONDS_PER_DAY)
}

impl RetentionSource for SnapshotRetention {
    fn limits<'a>(
        &'a self,
        org: OrgId,
        team: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            let config = snapshot.orgs.get(&org).ok_or(RetentionError::Unavailable)?;
            let row = config
                .teams
                .iter()
                .find(|row| row.id == team)
                .ok_or(RetentionError::Unavailable)?;
            Ok(RetentionLimits {
                org: Some(days(
                    config
                        .org
                        .request_log_retention_days
                        .unwrap_or(self.defaults.request_log_days),
                )),
                team: Some(days(
                    row.body_retention_days.unwrap_or(self.defaults.body_days),
                )),
            })
        })
    }
}
