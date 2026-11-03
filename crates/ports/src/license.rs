//! Signature verification of license and revocation-list envelopes (§8.17.3, §8.17.8) and
//! license persistence (§8.17.6–§8.17.9).

use std::collections::BTreeMap;
use std::future::Future;

use jiff::Timestamp;
use litellm_domain::ids::LicenseId;
use litellm_domain::license::document::{DocError, ParsedLicense, ParsedSrl};
use litellm_domain::state::license::LicenseState;
use uuid::Uuid;

use crate::jobs::{LeaderEpoch, LeaderLease};
use crate::tenancy::AuditEntry;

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
    /// Evaluation time `max(pg_now, high_water_at)` (§8.17.7).
    pub fn t_eval(&self) -> Timestamp {
        self.pg_now.max(self.high_water_at)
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
    fn import_license(
        &self,
        audit: &AuditEntry,
        row: &NewLicenseRow,
    ) -> impl Future<Output = Result<LicenseImport, LicenseRepoError>> + Send;

    /// Soft-deletes a live license (the envelope stays) and audits `license.removed`.
    fn remove_license(
        &self,
        audit: &AuditEntry,
        id: LicenseId,
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    /// Replaces the stored SRL when `row.sequence` is above the stored one; audits
    /// `srl.imported`.
    fn import_srl(
        &self,
        audit: &AuditEntry,
        row: &NewSrlRow,
    ) -> impl Future<Output = Result<(), LicenseRepoError>> + Send;

    /// Audits `license.rejected` with `reason` and the envelope hash, never the envelope.
    fn record_rejection(
        &self,
        audit: &AuditEntry,
        reason: &str,
        envelope_sha256: [u8; 32],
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

    /// Fenced: recounts the core usage counters (D41), corrects the drifted ones and alerts
    /// `license_usage_drift` for each.
    fn reconcile_usage(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<Vec<UsageDrift>, LicenseRepoError>> + Send;
}
