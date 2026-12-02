//! The semantic cache storage contract (design §8.5, plan Task 36, D16): a store keeps vectors
//! with an opaque payload and finds the entries of one namespace nearest to a query vector. The
//! payload is sealed by `app::cache::semantic` before it arrives, so a store never holds plaintext
//! it must protect; the vector itself is plaintext and carries no request text.

use std::num::NonZeroU32;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;

/// The set of entries a search is confined to: one team, and the digest of everything that can
/// change the answer apart from the final question (group, configuration versions, controls,
/// the rest of the request). Entries of different namespaces never meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Namespace {
    pub team: TeamId,
    pub digest: [u8; 32],
}

impl Namespace {
    /// Lowercase hex of [`Namespace::digest`].
    pub fn digest_hex(&self) -> String {
        hex::encode(self.digest)
    }
}

/// The identity of an entry inside its namespace; a put with the same id replaces the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntryId(pub [u8; 16]);

impl EntryId {
    /// The id in the hyphenated UUID spelling (`8-4-4-4-12` lowercase hex), the form a vector
    /// database accepts as a point id.
    pub fn uuid_string(&self) -> String {
        let mut rest: &[u8] = &self.0;
        [4usize, 2, 2, 2, 6]
            .map(|len| {
                let (head, tail) = rest.split_at_checked(len).unwrap_or((rest, &[]));
                rest = tail;
                hex::encode(head)
            })
            .join("-")
    }
}

/// One entry to store. `ttl` is the lifetime from the moment of `put`.
#[derive(Clone, PartialEq)]
pub struct SemanticEntry {
    pub id: EntryId,
    pub vector: Vec<f32>,
    pub payload: Bytes,
    pub ttl: NonZeroU32,
}

impl std::fmt::Debug for SemanticEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SemanticEntry")
            .field("id", &self.id)
            .field("dimensions", &self.vector.len())
            .field("payload_bytes", &self.payload.len())
            .field("ttl", &self.ttl)
            .finish()
    }
}

/// An entry that matched, with its cosine similarity to the query.
#[derive(Clone, PartialEq)]
pub struct Hit {
    pub id: EntryId,
    pub score: f32,
    pub payload: Bytes,
}

impl std::fmt::Debug for Hit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hit")
            .field("id", &self.id)
            .field("score", &self.score)
            .field("payload_bytes", &self.payload.len())
            .finish()
    }
}

/// Why a store operation failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SemanticError {
    /// The backend cannot be reached right now.
    #[error("semantic cache backend unavailable")]
    Unavailable,
    /// The backend rejected the request or answered something unreadable.
    #[error("semantic cache backend failed: {0}")]
    Backend(String),
}

pub trait SemanticStore: Send + Sync {
    /// The live entries of `ns` whose cosine similarity to `query` is at least `min_score`, best
    /// first, at most `k`. A vector of another dimension never matches.
    fn search<'a>(
        &'a self,
        ns: &'a Namespace,
        query: &'a [f32],
        k: usize,
        min_score: f32,
    ) -> BoxFuture<'a, Result<Vec<Hit>, SemanticError>>;

    /// Stores `entry` in `ns`, replacing the entry of the same id, for `entry.ttl` seconds.
    fn put<'a>(
        &'a self,
        ns: &'a Namespace,
        entry: SemanticEntry,
    ) -> BoxFuture<'a, Result<(), SemanticError>>;

    /// Removes the entry; absent is not an error.
    fn delete<'a>(
        &'a self,
        ns: &'a Namespace,
        id: EntryId,
    ) -> BoxFuture<'a, Result<(), SemanticError>>;

    /// Removes every entry of every namespace of `team` and returns how many went. Other teams
    /// are untouched. A flush that could not finish is an error, so it can be repeated.
    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, SemanticError>>;
}
