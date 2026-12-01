//! Idempotency records of management writes (design §8.11; plan D28, R3).
//!
//! A record is written only inside the business transaction it guards (the issuing
//! [`crate::keys::KeyRepo`] methods), so a rolled-back write leaves no record and the same key can
//! be retried. Records hold the request digest, the completion flag and the resource id; a
//! response carrying key plaintext is never stored.

use std::future::Future;

use jiff::SignedDuration;
use litellm_domain::authz::Caller;

use crate::jobs::LeaderLease;
use crate::keys::KeyError;
use crate::tenancy::Actor;

/// How long a record answers retries (D28); the cleanup job deletes it afterwards.
pub const RETENTION: SignedDuration = SignedDuration::from_hours(24);

/// One caller's idempotency key and the digest of the request it was first used with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyKey {
    /// `user:<ulid>` or `key:<ulid>`.
    pub principal_id: String,
    pub key: String,
    /// sha256 of the canonical request JSON with secret fields removed.
    pub request_sha256: [u8; 32],
}

/// What a live (unexpired) record says about a request.
#[derive(Debug, Clone, PartialEq)]
pub enum IdemState {
    /// No live record: the write may run.
    New,
    /// A record with the same request digest exists.
    InFlightOrCompleted {
        resource_id: Option<String>,
        response: Option<serde_json::Value>,
    },
    /// The key was used with a different request (422).
    Mismatch,
}

pub trait IdempotencyRepo: Send + Sync {
    /// The live record of `k`, compared against its request digest.
    fn lookup(
        &self,
        k: &IdempotencyKey,
    ) -> impl Future<Output = Result<IdemState, KeyError>> + Send;

    /// Deletes the expired records in one transaction that starts with the lease's fence
    /// (`KeyError::Fenced` for a deposed leader); returns how many went.
    fn delete_expired(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<u64, KeyError>> + Send;
}

/// The idempotency principal of `actor`: `user:<ulid>`, `key:<ulid>`, `external:<audit id>` or
/// `master_key`.
pub fn principal_id(actor: &Actor) -> String {
    match &actor.subject.caller {
        Caller::Session { user } => format!("user:{user}"),
        Caller::Key { key, .. } => format!("key:{key}"),
        Caller::External {
            user: Some(user), ..
        } => format!("user:{user}"),
        Caller::External { user: None, .. } => format!("external:{}", actor.audit_id),
        Caller::MasterKey => "master_key".to_owned(),
    }
}

/// What claiming the slot of a request found (plan P10 Task 5).
#[derive(Debug, Clone, PartialEq)]
pub enum IdemOutcome {
    /// The slot is now this transaction's: run the write, then finish the record.
    Fresh,
    /// The same request already completed: answer with what it answered. A response that carried
    /// a secret was stored without its body (`body = None`) and is never replayed.
    Replay {
        resource_id: Option<String>,
        status: u16,
        body: Option<serde_json::Value>,
    },
    /// The key was used with a different request (422).
    Mismatch,
}

/// Whether a route must carry `Idempotency-Key`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequiredPolicy {
    Required,
    Optional,
}

/// A failed idempotency claim or finish; the text is for the log, never the response.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("idempotency persistence failed: {0}")]
pub struct IdemError(pub String);

/// Record keeping for a request that does its work in several transactions of its own (a bulk
/// edit), where the claim cannot ride inside one business transaction. The record is claimed and
/// committed first and completed afterwards; a request that did nothing hands the key back with
/// `abandon`. A same-key request that finds the record unfinished (`status` 0) is still running.
pub trait IdempotencyLedger: Send + Sync {
    fn begin(
        &self,
        k: &IdempotencyKey,
    ) -> impl Future<Output = Result<IdemOutcome, IdemError>> + Send;

    fn complete(
        &self,
        k: &IdempotencyKey,
        status: u16,
        body: &serde_json::Value,
    ) -> impl Future<Output = Result<(), IdemError>> + Send;

    fn abandon(&self, k: &IdempotencyKey) -> impl Future<Output = Result<(), IdemError>> + Send;
}
