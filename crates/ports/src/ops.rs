//! Process roles and instance heartbeats (design §8.13, §8.16).

use std::collections::BTreeSet;
use std::future::Future;
use std::str::FromStr;
use std::time::Duration;

use litellm_domain::UnknownVariant;
use litellm_domain::ids::InstanceId;
use serde::{Deserialize, Serialize};

use crate::config::RevisionVector;
use crate::jobs::{JobError, LeaderLease};
use crate::secrets::{KekId, KekReadinessError};

/// The role an instance is started with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    All,
    DataPlane,
    Admin,
}

impl Role {
    pub fn name(&self) -> &'static str {
        match self {
            Self::All => "all",
            Self::DataPlane => "data-plane",
            Self::Admin => "admin",
        }
    }

    /// Whether this role elects and runs admin-only background jobs.
    pub fn runs_admin_jobs(&self) -> bool {
        matches!(self, Self::All | Self::Admin)
    }
}

impl FromStr for Role {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<Role, UnknownVariant> {
        [Self::All, Self::DataPlane, Self::Admin]
            .into_iter()
            .find(|role| role.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

/// What an instance reports about itself in `instance_heartbeats`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceHeartbeat {
    pub instance: InstanceId,
    pub role: Role,
    pub binary_version: String,
    pub schema_sha256: String,
    /// The KEKs this instance holds; the KEK rotation gate reads them.
    pub kek_ids: BTreeSet<KekId>,
    /// The revision vector of the configuration snapshot the instance serves.
    pub applied_revisions: RevisionVector,
    pub ready: bool,
    pub started_at: jiff::Timestamp,
    pub last_seen_at: jiff::Timestamp,
}

/// Why a heartbeat read or write failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    /// The lease is no longer the job's current epoch (or could not be checked); nothing was
    /// written.
    #[error("heartbeat write fenced: {0}")]
    Fenced(JobError),
    /// `beat` found no row for the instance (it expired and was cleaned up).
    #[error("instance {0} has no heartbeat row")]
    NotRegistered(InstanceId),
    /// `register` refused the heartbeat: the instance lacks the active KEK or a KEK still in use;
    /// nothing was written.
    #[error("instance refused: {0}")]
    KekNotLoaded(KekReadinessError),
    #[error("database error: {0}")]
    Db(String),
}

/// The `instance_heartbeats` table. A heartbeat is live while `last_seen_at > now() - ttl`,
/// judged by the database clock.
pub trait InstanceRegistry: Send + Sync {
    /// Inserts (or replaces) the heartbeat row of `hb.instance`; `last_seen_at` is the
    /// database's `now()`, `hb.last_seen_at` is ignored. Guarded (D16, D42): in one transaction
    /// it holds `kek_state` `FOR SHARE`, checks `hb.kek_ids` with [`check_loaded`]
    /// against the active KEK and the KEKs in use, and writes the row only when that passes
    /// (`KekNotLoaded` otherwise). A KEK transition, which locks the row `FOR UPDATE`, is
    /// therefore ordered before or after the registration: an activation either sees the new
    /// heartbeat in its gate or the registration sees the new active KEK.
    ///
    /// [`check_loaded`]: crate::secrets::check_loaded
    fn register(
        &self,
        hb: &InstanceHeartbeat,
    ) -> impl Future<Output = Result<(), RegistryError>> + Send;

    /// Refreshes the reported state and sets `last_seen_at` to the database's `now()`.
    fn beat(
        &self,
        instance: InstanceId,
        kek_ids: &BTreeSet<KekId>,
        revisions: &RevisionVector,
        ready: bool,
    ) -> impl Future<Output = Result<(), RegistryError>> + Send;

    /// Every live heartbeat, ready or not.
    fn live_instances(
        &self,
        ttl: Duration,
    ) -> impl Future<Output = Result<Vec<InstanceHeartbeat>, RegistryError>> + Send;

    /// Deletes every expired heartbeat in a transaction fenced by `lease`; returns the count.
    fn delete_expired(
        &self,
        lease: &LeaderLease,
        ttl: Duration,
    ) -> impl Future<Output = Result<u64, RegistryError>> + Send;
}
