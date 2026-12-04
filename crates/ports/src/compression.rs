//! Where the originals of a compressed request wait to be retrieved (design §8.23.10).

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;

/// The store cannot be reached or refused the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OriginalsError {
    #[error("the originals store is unavailable")]
    Unavailable,
}

/// Sealed originals by `(team, call id)`. The team is part of the key, so a call id of another
/// team's request names nothing.
pub trait OriginalsStore: Send + Sync {
    /// Keeps `sealed` for `ttl`, replacing what the call stored before.
    fn put<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), OriginalsError>>;

    /// What the call stored, `None` once it expired or when there never was any.
    fn get<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, OriginalsError>>;
}
