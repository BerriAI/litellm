//! Gauges of the published configuration snapshot (design §8.9): its global revision and how long
//! ago it was last confirmed against the database. The age compares two readings of the one
//! clock that stamped the confirmation, so it does not depend on the clock of any other host.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::clock::Clock;
use litellm_ports::telemetry::{GaugeSample, ScrapeSource};
use rust_decimal::prelude::ToPrimitive;

use super::snapshot::{SnapshotHandle, SyncState};

/// `litellm_config_snapshot_revision` and `litellm_config_snapshot_age_seconds`. The age is the
/// time since the last confirmation while the snapshot is synced, and since it stopped being
/// confirmed while it is stale. Before the first load there is no snapshot and no age.
pub struct ConfigSnapshotSource {
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
}

impl ConfigSnapshotSource {
    pub fn new(snapshot: SnapshotHandle, clock: Arc<dyn Clock>) -> ConfigSnapshotSource {
        ConfigSnapshotSource { snapshot, clock }
    }
}

fn plain(name: &'static str, value: f64) -> GaugeSample {
    GaugeSample {
        name,
        labels: Vec::new(),
        value,
    }
}

impl ScrapeSource for ConfigSnapshotSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let since = match self.snapshot.sync_state() {
                SyncState::Starting => return Vec::new(),
                SyncState::Synced { confirmed_at } => confirmed_at,
                SyncState::Stale { since, .. } => since,
            };
            let age = self
                .clock
                .now()
                .duration_since(since)
                .as_secs_f64()
                .max(0.0);
            let revision = self.snapshot.load().revisions.global;
            vec![
                plain(
                    "litellm_config_snapshot_revision",
                    revision.to_f64().unwrap_or(f64::MAX),
                ),
                plain("litellm_config_snapshot_age_seconds", age),
            ]
        })
    }
}
