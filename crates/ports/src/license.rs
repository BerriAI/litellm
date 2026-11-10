//! Signature verification of license and revocation-list envelopes (§8.17.3, §8.17.8) and
//! license persistence (§8.17.6–§8.17.9).

use std::collections::BTreeMap;
use std::future::Future;

use jiff::Timestamp;
use litellm_domain::ids::{EventId, LicenseId, OrgId};
use litellm_domain::license::clock;
use litellm_domain::license::document::{DocError, ParsedLicense, ParsedSrl};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::WriteClass;
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_domain::state::license::LicenseState;
use uuid::Uuid;

use crate::idempotency::IdempotencyKey;
use crate::jobs::{LeaderEpoch, LeaderLease};
use crate::tenancy::AuditEntry;

/// What a write transaction needs to count and judge a usage change (§8.17.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitContext {
    pub point: LimitPoint,
    /// The effective license's limits; `None` is community, which has no limits.
    pub limits: Option<Limits>,
    pub auto_router_entitled: bool,
    /// Fresh ids for the `license.limit_exceeded` audit row and its outbox alert.
    pub audit_id: EventId,
    pub alert_id: EventId,
}

/// A write refused because it would push `counter` above its limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitRejected {
    pub counter: String,
    pub value: u64,
    pub limit: u64,
}

/// A license whose envelope verified against a trusted license key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLicense {
    pub key_id: String,
    /// sha256 over the exact envelope bytes that were verified.
    pub envelope_sha256: [u8; 32],
    pub parsed: ParsedLicense,
}

/// A revocation list whose envelope verified against a trusted SRL key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSrl {
    pub key_id: String,
    pub parsed: ParsedSrl,
}

/// Why an envelope was rejected, in verification order (plan D32).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LicenseRejection {
    #[error("malformed envelope: {0}")]
    Envelope(DocError),
    #[error("unknown signing key")]
    UnknownKey,
    #[error("signing key is revoked")]
    RevokedKey,
    #[error("document format or signing key purpose does not match the document kind")]
    WrongPurpose,
    #[error("signature does not verify")]
    BadSignature,
    #[error("issued_at is outside the signing key's window")]
    OutsideSigningWindow,
    #[error("invalid payload: {0}")]
    Payload(DocError),
}

/// Verifies signed envelopes. Pure CPU work, hence synchronous.
pub trait LicenseVerifier: Send + Sync {
    fn verify_license(&self, envelope: &[u8]) -> Result<VerifiedLicense, LicenseRejection>;
    fn verify_srl(&self, envelope: &[u8]) -> Result<VerifiedSrl, LicenseRejection>;
}

/// A verified license to store: the envelope and the columns parsed from its signed payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewLicenseRow {
    pub id: LicenseId,
    pub envelope: Vec<u8>,
    pub envelope_sha256: [u8; 32],
    pub key_id: String,
    pub licensee_name: String,
    pub issued_at: Timestamp,
    pub not_before: Timestamp,
    pub expires_at: Timestamp,
    pub features: Vec<String>,
}

/// A verified revocation list to store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSrlRow {
    pub envelope: Vec<u8>,
    pub srl_id: String,
    pub sequence: u64,
    pub issued_at: Timestamp,
}

/// What [`LicenseRepo::import_license`] did with a new envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseImport {
    Inserted,
    /// The same envelope had been removed; its row is live again.
    Restored,
}

impl LicenseImport {
    /// The outcome as stored in the idempotency record.
    pub fn name(self) -> &'static str {
        match self {
            LicenseImport::Inserted => "inserted",
            LicenseImport::Restored => "restored",
        }
    }

    pub fn from_name(name: &str) -> Option<LicenseImport> {
        [LicenseImport::Inserted, LicenseImport::Restored]
            .into_iter()
            .find(|o| o.name() == name)
    }
}

/// What [`LicenseRepo::import_srl`] did with a verified revocation list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrlImport {
    Imported,
    /// The stored list has the same sequence and the same envelope; nothing changed.
    AlreadyImported,
}

impl SrlImport {
    /// The outcome as stored in the idempotency record.
    pub fn name(self) -> &'static str {
        match self {
            SrlImport::Imported => "imported",
            SrlImport::AlreadyImported => "already_imported",
        }
    }

    pub fn from_name(name: &str) -> Option<SrlImport> {
        [SrlImport::Imported, SrlImport::AlreadyImported]
            .into_iter()
            .find(|o| o.name() == name)
    }
}

/// A license row that is not removed. Every instance verifies `envelope` itself (§8.17.6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredLicense {
    pub id: LicenseId,
    pub envelope: Vec<u8>,
}

/// PostgreSQL time and the `license_clock` row, read in one statement (§8.17.7, D7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockReading {
    pub pg_now: Timestamp,
    pub high_water_at: Timestamp,
    pub rollback_detected_at: Option<Timestamp>,
}

impl ClockReading {
    pub fn t_eval(&self) -> Timestamp {
        clock::t_eval(self.pg_now, self.high_water_at)
    }
}

/// Everything one evaluation reads, from one read-only snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseInputs {
    pub install_id: Uuid,
    /// Ordered by id.
    pub licenses: Vec<StoredLicense>,
    pub srl: Option<Vec<u8>>,
    pub clock: ClockReading,
    pub over_limit_since: Option<Timestamp>,
    pub usage: BTreeMap<String, u64>,
    pub recorded_state: LicenseState,
}

/// Daily or transition alerts of the state recorder (§8.17.12, A.3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseAlert {
    Expiring,
    Grace,
    OverLimit,
    Lapsed,
}

impl LicenseAlert {
    pub fn alert_type(&self) -> &'static str {
        match self {
            LicenseAlert::Expiring => "license_expiring",
            LicenseAlert::Grace => "license_grace",
            LicenseAlert::OverLimit => "license_over_limit",
            LicenseAlert::Lapsed => "license_lapsed",
        }
    }
}

/// One run of the state recorder: the evaluation to persist and the alert it owes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateRecord {
    /// The recorded state the evaluation was compared with.
    pub from: LicenseState,
    pub to: LicenseState,
    pub effective: Option<LicenseId>,
    pub t_eval: Timestamp,
    pub daily_alert: Option<LicenseAlert>,
}

/// What [`LicenseRepo::record_state`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordOutcome {
    /// The transition and/or the daily alert was written.
    Written,
    /// The record was current but there was nothing new to write.
    Unchanged,
    /// The recorded state is no longer `rec.from`; nothing was written.
    Stale,
}

/// A usage counter whose stored value differed from a recount.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageDrift {
    pub counter: String,
    pub stored: u64,
    pub actual: u64,
}

/// How the feature gate treated a write to a configuration that uses an unlicensed feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedWriteVerdict {
    /// A `Create` or `Expand` was refused (`license.gated_write_denied`).
    Denied,
    /// A `Narrow`, `Disable` or `Delete` was allowed (`license.gated_config_narrowed`).
    Narrowed,
}

impl GatedWriteVerdict {
    pub fn action(self) -> &'static str {
        match self {
            GatedWriteVerdict::Denied => "license.gated_write_denied",
            GatedWriteVerdict::Narrowed => "license.gated_config_narrowed",
        }
    }
}

/// A write the feature gate audits (§8.17.12).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedWrite {
    pub verdict: GatedWriteVerdict,
    pub feature: FeatureId,
    pub class: WriteClass,
    pub object_kind: &'static str,
    pub object_id: String,
    pub org: Option<OrgId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureAlertKind {
    Blocked,
    Skipped,
}

impl FeatureAlertKind {
    pub fn alert_type(self) -> &'static str {
        match self {
            FeatureAlertKind::Blocked => "license_feature_blocked",
            FeatureAlertKind::Skipped => "license_feature_skipped",
        }
    }
}

/// A runtime block or skip of an unlicensed feature, written as one `license` outbox event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureAlert {
    pub kind: FeatureAlertKind,
    pub feature: FeatureId,
    pub scope_key: String,
    /// The outbox deduplication key; an alert whose key exists is not written again.
    pub dedup_key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LicenseRepoError {
    /// The same envelope is already imported.
    #[error("license already imported")]
    Duplicate,
    /// The license id is already stored with a different envelope; nothing was imported.
    #[error("license id {id} belongs to a different envelope")]
    IdConflict { id: LicenseId },
    #[error("revocation list sequence {offered} is not above the stored sequence {stored}")]
    SrlRollback { stored: u64, offered: u64 },
    #[error("license not found")]
    NotFound,
    /// The idempotency key was used with a different request.
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    /// A newer leader was elected; nothing was written.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    #[error("database error: {0}")]
    Persistence(String),
}

/// License, revocation, clock, state and usage persistence (§8.17.6–§8.17.9). Imports, removals
/// and SRL imports bump the global configuration revision in their transaction; every write
/// taking a lease is fenced by it.
pub trait LicenseRepo: Send + Sync {
    /// One read-only snapshot: install id, live licenses, SRL, clock, state and usage.
    fn load_inputs(&self) -> impl Future<Output = Result<LicenseInputs, LicenseRepoError>> + Send;

    /// Stores a verified license and audits `license.imported`. The same envelope again is
    /// `Duplicate`, unless it was removed: then its row is restored. A known id with a
    /// different envelope is `IdConflict`, audited as rejected (`license_id_conflict`).
    /// With `idem`, the record is taken in the same transaction: the same request returns
    /// the stored outcome, another request is `IdempotencyMismatch`.
    fn import_license(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewLicenseRow,
    ) -> impl Future<Output = Result<LicenseImport, LicenseRepoError>> + Send;

    /// Soft-deletes a live license (the envelope stays) and audits `license.removed`.
    fn remove_license(
        &self,
        audit: &AuditEntry,
        id: LicenseId,
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    /// Replaces the stored SRL when `row.sequence` is above the stored one and audits
    /// `srl.imported`. The same sequence with the same envelope is `AlreadyImported`; the same
    /// or a lower sequence otherwise is `SrlRollback`. `idem` as for [`Self::import_license`].
    fn import_srl(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewSrlRow,
    ) -> impl Future<Output = Result<SrlImport, LicenseRepoError>> + Send;

    /// Audits `license.rejected` with `reason` and the envelope hash, never the envelope.
    fn record_rejection(
        &self,
        audit: &AuditEntry,
        reason: &str,
        envelope_sha256: [u8; 32],
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    /// Audits a gated write (`license.gated_write_denied` or `license.gated_config_narrowed`)
    /// against the object it touched.
    fn record_gated_write(
        &self,
        audit: &AuditEntry,
        write: &GatedWrite,
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    /// Writes one `license` outbox alert unless `alert.dedup_key` already exists.
    fn record_feature_alert(
        &self,
        alert: &FeatureAlert,
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    fn clock_reading(&self) -> impl Future<Output = Result<ClockReading, LicenseRepoError>> + Send;

    /// Fenced: raises the high-water mark to PostgreSQL time. When PostgreSQL time is more
    /// than 10 minutes behind it, records `rollback_detected_at` and, once per UTC day of t_eval,
    /// the `license.clock_rollback` audit and the `license_clock_rollback` alert.
    fn tick_clock(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<ClockReading, LicenseRepoError>> + Send;

    /// Raises the high-water mark to the newest `audit_log` and `spend_events` time and
    /// returns it.
    fn startup_high_water(
        &self,
    ) -> impl Future<Output = Result<Timestamp, LicenseRepoError>> + Send;

    /// Fenced. Only when the recorded state is still `rec.from`: a transition to `rec.to` writes
    /// the state row and audits `license.state_changed`, and `rec.daily_alert` is written once
    /// per UTC day of `rec.t_eval`. Otherwise nothing is written (`Stale`).
    fn record_state(
        &self,
        lease: &LeaderLease,
        rec: &StateRecord,
    ) -> impl Future<Output = Result<RecordOutcome, LicenseRepoError>> + Send;

    /// Fenced: clears `over_limit_since` when it is set and no core counter is above `limits`
    /// (§8.17.9), judged on the locked usage rows. `true` when it was cleared.
    fn clear_over_limit(
        &self,
        lease: &LeaderLease,
        limits: &Limits,
    ) -> impl Future<Output = Result<bool, LicenseRepoError>> + Send;

    /// Fenced: recounts the core usage counters (D41), corrects the drifted ones and alerts
    /// `license_usage_drift` for each.
    fn reconcile_usage(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<Vec<UsageDrift>, LicenseRepoError>> + Send;
}
