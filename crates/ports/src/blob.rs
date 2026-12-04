//! Chunked, sealed storage of large bodies (design §8.23.4): a body is cut into chunks, every
//! chunk is sealed under the data key of the team that stores it and bound to its blob and its
//! position, so a chunk cannot be moved to another blob, reordered or dropped from the end.

use std::future::Future;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::ids::{BlobId, TeamId};
use litellm_domain::platform::limits::BLOB_CHUNK_BYTES;

/// The plaintext size of one chunk; the sealed chunk adds the nonce and tag and stays within
/// [`BLOB_CHUNK_BYTES`].
pub const PLAIN_CHUNK_BYTES: usize = BLOB_CHUNK_BYTES / 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobRef {
    pub id: BlobId,
    pub sha256: [u8; 32],
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BlobError {
    #[error("the body is larger than {max} bytes")]
    TooLarge { max: u64 },
    #[error("blob not found")]
    NotFound,
    #[error("the body could not be read")]
    Source,
    #[error("a chunk could not be sealed or opened")]
    Seal,
    #[error("database error: {0}")]
    Db(String),
}

/// Why bytes could not be sealed or opened. Carries nothing about the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SealFailure {
    /// The team's data key is not wrapped by the active KEK (a rotation is in progress, or the
    /// snapshot knows no active KEK yet); nothing was written and a retry after the snapshot
    /// reloads succeeds.
    #[error("the data key is not wrapped by the active kek")]
    StaleKek,
    #[error("the sealing failed")]
    Failed,
}

/// Seals and opens bytes under a team's data key; `aad` is authenticated, not stored.
pub trait ChunkSealer: Send + Sync {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>>;

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>>;
}

pub trait BlobStore: Send + Sync {
    /// Stores `body` for `team` in one transaction: either every chunk is stored or none is. A body
    /// that exceeds `max_bytes` stops the read at once and stores nothing.
    fn put<'a>(
        &'a self,
        team: TeamId,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        max_bytes: u64,
    ) -> impl Future<Output = Result<BlobRef, BlobError>> + Send + 'a;

    /// The plaintext chunks of a blob stored by `team`; another team's blob is `NotFound`.
    fn open<'a>(&'a self, team: TeamId, id: BlobId) -> BoxStream<'a, Result<Bytes, BlobError>>;

    fn delete(
        &self,
        team: TeamId,
        id: BlobId,
    ) -> impl Future<Output = Result<(), BlobError>> + Send;
}
