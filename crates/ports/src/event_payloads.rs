//! Event payload contracts (§8.19.4, §8.19.8): the sealed body of an event travels from the
//! call pipeline to the settlement transaction as a [`SealedPayload`], and a destination that
//! needs content reads it back through [`PayloadRepo`].

use std::fmt;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::TeamId;
use ulid::Ulid;

/// The `event_outbox.payload_ref` and `event_payloads.payload_ref` of one payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PayloadRef(Ulid);

impl PayloadRef {
    pub fn new(ulid: Ulid) -> PayloadRef {
        PayloadRef(ulid)
    }

    pub fn ulid(&self) -> Ulid {
        self.0
    }
}

/// A payload already redacted and sealed under its team's data key, written by the settlement
/// transaction beside the usage event that references it.
#[derive(Clone, PartialEq, Eq)]
pub struct SealedPayload {
    pub payload_ref: PayloadRef,
    pub team: TeamId,
    pub sealed: Vec<u8>,
    pub redaction_version: u32,
    pub expires_at: Timestamp,
}

impl fmt::Debug for SealedPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedPayload")
            .field("payload_ref", &self.payload_ref)
            .field("team", &self.team)
            .field("sealed_bytes", &self.sealed.len())
            .field("redaction_version", &self.redaction_version)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// A stored payload row as read back.
#[derive(Clone, PartialEq, Eq)]
pub struct StoredPayload {
    pub sealed: Vec<u8>,
    pub redaction_version: u32,
    pub expires_at: Timestamp,
}

impl fmt::Debug for StoredPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredPayload")
            .field("sealed_bytes", &self.sealed.len())
            .field("redaction_version", &self.redaction_version)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("event payload storage failed: {0}")]
pub struct PayloadRepoError(pub &'static str);

pub trait PayloadRepo: Send + Sync {
    /// The payload of `payload_ref` that belongs to `team`; a reference that names another
    /// team's payload reads as absent.
    fn get<'a>(
        &'a self,
        team: TeamId,
        payload_ref: PayloadRef,
    ) -> BoxFuture<'a, Result<Option<StoredPayload>, PayloadRepoError>>;
}

/// Which payload an event of the log carries. The log read does not load content, so a consumer
/// that needs the body of an event asks for its reference here and opens it through the payload
/// store.
pub trait PayloadRefs: Send + Sync {
    /// The payload reference of the event at `seq`; `None` when the event kept no content.
    fn payload_ref<'a>(
        &'a self,
        seq: u64,
    ) -> BoxFuture<'a, Result<Option<PayloadRef>, PayloadRepoError>>;
}
