//! End users of an organization (design §6.1, §8.2 lock order ②; plan D15, D16, R1, R5).
//!
//! An unknown end-user identity is created by [`EndUserRepo::resolve_end_user`], a short
//! transaction of its own that runs before the Redis step and the PG admission, so admission
//! always sees a real [`EndUserId`] and never writes an end user itself (R1). Changes to an end
//! user are announced on [`NOTIFY_CHANNEL`] in the writing transaction (D16).

use std::future::Future;

use litellm_domain::ids::{EndUserId, EndUserRef, OrgId};
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;

use crate::config::NotificationError;
use crate::tenancy::AuditEntry;

/// PostgreSQL `LISTEN`/`NOTIFY` channel carrying [`EndUserNotification`] payloads; it shares the
/// configuration listener's connection and never triggers a configuration reload (R5).
pub const NOTIFY_CHANNEL: &str = "litellm_end_users";

/// A stored end user. `policy` is the user's own policy: auto-created users get a copy of the
/// organization's default end-user policy at creation (design §6.1 "绑定组织的默认策略").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndUserRow {
    pub id: EndUserId,
    pub org: OrgId,
    pub external_id: EndUserRef,
    pub policy: Option<LimitPolicy>,
    pub blocked: bool,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EndUserError {
    /// The organization holds `end_user_cap` end users and the identity is unknown (403
    /// `end_user_capacity_exceeded`).
    #[error("end-user capacity exceeded")]
    CapacityExceeded,
    /// The organization does not create end users automatically and the identity is unknown
    /// (403).
    #[error("end-user auto-creation is disabled")]
    AutoCreateDisabled,
    /// The end user (or its organization) does not exist.
    #[error("end user not found")]
    NotFound,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// A committed change of one end user: the cache entry `(org, external_id)` is stale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndUserNotification {
    pub org: OrgId,
    pub external_id: EndUserRef,
}

#[derive(Deserialize)]
struct WireIncoming {
    org_id: String,
    external_id: String,
}

impl EndUserNotification {
    /// JSON payload `{"org_id":"<ulid>","external_id":"<identity>"}`.
    pub fn from_payload(s: &str) -> Result<EndUserNotification, NotificationError> {
        let wire: WireIncoming =
            serde_json::from_str(s).map_err(|e| NotificationError::Json(e.to_string()))?;
        let org = wire
            .org_id
            .parse::<OrgId>()
            .map_err(|e| NotificationError::InvalidOrgId(format!("{}: {e}", wire.org_id)))?;
        let external_id = EndUserRef::new(wire.external_id)
            .map_err(|e| NotificationError::InvalidExternalId(e.to_string()))?;
        Ok(EndUserNotification { org, external_id })
    }
}

/// Persistence of end users.
pub trait EndUserRepo: Send + Sync {
    /// One unlocked lookup of `(org, ext)`.
    fn get(
        &self,
        org: OrgId,
        ext: &EndUserRef,
    ) -> impl Future<Output = Result<Option<EndUserRow>, EndUserError>> + Send;

    /// Inserts or gets `(org, ext)` in one short transaction (D15): the organization's
    /// `org_end_user_quota` row is the only row locked; a new identity is inserted with the
    /// organization's default end-user policy while `used < end_user_cap` and counted once; an
    /// identity created concurrently is returned without being counted. An unknown identity
    /// at the cap writes one `end_user_capacity` outbox row per organization and UTC hour in
    /// the same transaction and fails with `CapacityExceeded`.
    ///
    /// Precondition (the caller's, plan Task 21): the principal has passed every check that
    /// does not involve the end user, so a rejected request never creates an end user.
    fn resolve_end_user(
        &self,
        org: OrgId,
        ext: &EndUserRef,
    ) -> impl Future<Output = Result<EndUserRow, EndUserError>> + Send;

    /// Sets `blocked`, increments `version`, records `audit` (`audit_log` row and its
    /// `admin_audit` outbox event) and notifies [`NOTIFY_CHANNEL`] in one transaction; setting
    /// the current value writes, audits and notifies nothing. `NotFound` for an unknown end user.
    /// Authorization is the caller's (application layer).
    fn block(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        ext: &EndUserRef,
        blocked: bool,
    ) -> impl Future<Output = Result<(), EndUserError>> + Send;
}
