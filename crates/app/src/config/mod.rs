//! Sharded configuration snapshots and their reloader (design §5.3, §8.12).

mod metrics;
mod reloader;
pub mod seed;
mod snapshot;

pub use metrics::ConfigSnapshotSource;
pub use reloader::{ReloadConfig, ReloadError, ReloadOutcome, Reloader, ReloaderEvent};
pub(crate) use reloader::{VersionedPrices, versioned_prices};
pub use snapshot::{
    Invalidation, InvalidationScope, Snapshot, SnapshotHandle, StaleReason, SyncState,
};
