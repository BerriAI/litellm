//! The semantic stores (`RedisSemanticStore`, `QdrantSemanticStore`): ranking inside one
//! namespace, isolation between namespaces, lifetime, bounds and the error classes.

mod qdrant;
mod redis;

use std::num::NonZeroU32;

use bytes::Bytes;
use litellm_domain::ids::TeamId;
use litellm_ports::semantic_cache::{EntryId, Namespace, SemanticEntry};
use ulid::Ulid;

pub(super) fn namespace(team: TeamId, seed: u8) -> Namespace {
    Namespace {
        team,
        digest: [seed; 32],
    }
}

pub(super) fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

pub(super) fn entry(id: u8, vector: &[f32], payload: &[u8], ttl_s: u32) -> SemanticEntry {
    SemanticEntry {
        id: EntryId([id; 16]),
        vector: vector.to_vec(),
        payload: Bytes::copy_from_slice(payload),
        ttl: NonZeroU32::new(ttl_s).unwrap(),
    }
}
