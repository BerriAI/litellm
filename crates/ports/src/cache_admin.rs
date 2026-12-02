//! Operator access to the response cache backend (design §8.23.26 `cache/*`; plan P10 Task 23):
//! reachability, a fixed subset of the server's statistics, removal of one entry and retirement
//! of one namespace. Nothing here reads a cached value.

use std::future::Future;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;

use crate::cache::{CacheError, CacheKey};

/// One cache namespace: the entries of one team.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheNamespace(pub TeamId);

/// The statistics the console may show; every field is a plain count, never a key or a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheInfo {
    pub keyspace_keys: u64,
    pub used_memory_bytes: u64,
    pub keyspace_hits: u64,
    pub keyspace_misses: u64,
}

pub trait CacheAdmin: Send + Sync {
    /// Round trip of a liveness probe.
    fn ping(&self) -> impl Future<Output = Result<Duration, CacheError>> + Send;

    fn info(&self) -> impl Future<Output = Result<CacheInfo, CacheError>> + Send;

    /// Removes the entry at `k`; absent is not an error.
    fn delete_key(&self, k: &CacheKey) -> impl Future<Output = Result<(), CacheError>> + Send;

    /// Removes every entry of `ns` and returns how many went. Other namespaces are untouched and
    /// no whole-database command is used.
    fn retire_namespace(
        &self,
        ns: &CacheNamespace,
    ) -> impl Future<Output = Result<u64, CacheError>> + Send;
}

/// A cache layer behind the L2 response cache that holds entries of a team in a store the L2
/// admin does not reach (an object store, the semantic vectors). A flush of a team namespace
/// must clear every layer, or a flushed team keeps serving its old answers.
pub trait TeamFlush: Send + Sync {
    /// Removes every entry of `team` from this layer and returns how many went. Entries of other
    /// teams are untouched. A flush that could not finish is an error, so the caller can repeat it.
    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, CacheError>>;
}

/// The L2 that holds exact entries outside Redis (an object store): removal of one entry by key,
/// so that `delete_key` reaches the L2 the gateway is configured with and not only Redis.
pub trait KeyDelete: Send + Sync {
    /// Removes the entry at `k`; absent is not an error.
    fn delete_key<'a>(&'a self, k: &'a CacheKey) -> BoxFuture<'a, Result<(), CacheError>>;
}
