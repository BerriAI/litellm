//! License administration use cases (§8.17.6, §8.17.8, §8.17.15): import, removal and the
//! read side of the license API. Every envelope is verified before anything is written.

use std::collections::BTreeMap;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, LicenseId};
use litellm_domain::license::document::{DocError, KeyPurpose, parse_envelope};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::Limits;
use litellm_domain::state::license::LicenseState;
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemState, IdempotencyKey, IdempotencyRepo};
use litellm_ports::license::{
    LicenseImport, LicenseRejection, LicenseRepo, LicenseRepoError, LicenseVerifier, NewLicenseRow,
    NewSrlRow, VerifiedLicense, VerifiedSrl,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{GateCounters, LicenseError, LicenseHandle, LicenseSummary};
use crate::admin::keys::principal_id;
use crate::admin::tenancy::audit_entry;

/// What an import did with one license envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportStatus {
    Inserted,
    /// The same envelope had been removed; it is live again.
    Restored,
    /// The same envelope was already imported; nothing changed.
    AlreadyImported,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub licenses: Vec<(LicenseId, ImportStatus)>,
    /// The sequence of the revocation list imported with the licenses.
    pub srl: Option<u64>,
}

/// The content of `GET /admin/v1/license`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseView {
    pub state: LicenseState,
    pub effective: Option<LicenseSummary>,
    pub features: Vec<FeatureId>,
    pub limits: Limits,
    pub usage: BTreeMap<String, u64>,
    pub t_eval: Timestamp,
    pub expires_at: Option<Timestamp>,
    pub grace_until: Option<Timestamp>,
    pub rollback_detected_at: Option<Timestamp>,
    pub blocked_by_feature: BTreeMap<&'static str, u64>,
    pub skipped_by_feature: BTreeMap<&'static str, u64>,
}

enum Verified {
    License(Box<VerifiedLicense>),
    Srl(VerifiedSrl),
}

pub struct LicenseService<R, V, I, G> {
    repo: R,
    verifier: V,
    idempotency: I,
    handle: LicenseHandle,
    counters: Arc<GateCounters>,
    ids: G,
}

impl<R, V, I, G> LicenseService<R, V, I, G>
where
    R: LicenseRepo,
    V: LicenseVerifier,
    I: IdempotencyRepo,
    G: IdGen,
{
    pub fn new(
        repo: R,
        verifier: V,
        idempotency: I,
        handle: LicenseHandle,
        counters: Arc<GateCounters>,
        ids: G,
    ) -> Self {
        Self {
            repo,
            verifier,
            idempotency,
            handle,
            counters,
            ids,
        }
    }

    /// Imports licenses and revocation lists (`license:write`). All envelopes are verified
    /// first, a failure is audited as `license.rejected` and nothing is written. The revocation
    /// lists then go in, the licenses after them. Importing an envelope again is not an error.
    pub async fn import(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
        idem_key: &str,
    ) -> Result<ImportReport, LicenseError> {
        permit(actor, Action::Write(AdminResource::License))?;
        self.check_replay(actor, envelopes, idem_key).await?;
        let verified = self.verify_all(actor, envelopes).await?;
        let mut report = ImportReport {
            licenses: Vec::new(),
            srl: None,
        };
        for (item, envelope) in verified.iter().zip(envelopes) {
            if let Verified::Srl(srl) = item {
                report.srl = Some(self.write_srl(actor, srl, envelope).await?);
            }
        }
        for (item, envelope) in verified.iter().zip(envelopes) {
            if let Verified::License(license) = item {
                let status = self.write_license(actor, license, envelope).await?;
                report.licenses.push((license.parsed.license_id, status));
            }
        }
        Ok(report)
    }

    /// Imports one revocation list (`license:write`); returns its sequence.
    pub async fn import_srl(&self, actor: &Actor, envelope: &[u8]) -> Result<u64, LicenseError> {
        permit(actor, Action::Write(AdminResource::License))?;
        let srl = self.verify_srl(actor, envelope).await?;
        self.write_srl(actor, &srl, envelope).await
    }

    /// Soft-deletes a license (`license:write`); an older one may become effective again.
    pub async fn remove(&self, actor: &Actor, id: LicenseId) -> Result<(), LicenseError> {
        permit(actor, Action::Write(AdminResource::License))?;
        self.repo.remove_license(&self.audit(actor), id).await?;
        Ok(())
    }

    pub fn view(&self, actor: &Actor) -> Result<LicenseView, LicenseError> {
        permit(actor, Action::Read(AdminResource::License))?;
        let published = self.handle.published();
        let evaluation = &published.evaluation;
        let effective = evaluation
            .effective_license
            .and_then(|id| published.licenses.iter().find(|l| l.id == id).cloned());
        Ok(LicenseView {
            state: evaluation.state,
            effective,
            features: evaluation.features.iter().collect(),
            limits: evaluation.limits,
            usage: published.usage.clone(),
            t_eval: evaluation.t_eval,
            expires_at: evaluation.expires_at,
            grace_until: evaluation.grace_until,
            rollback_detected_at: evaluation.rollback_detected_at,
            blocked_by_feature: self.counters.blocked_by_feature(),
            skipped_by_feature: self.counters.skipped_by_feature(),
        })
    }

    /// Whether each feature is entitled, for every principal with an admin scope.
    pub fn entitlements(
        &self,
        actor: &Actor,
    ) -> Result<BTreeMap<&'static str, bool>, LicenseError> {
        permit(actor, Action::ReadEntitlements)?;
        let evaluation = self.handle.load();
        Ok(FeatureId::ALL
            .into_iter()
            .map(|f| (f.id(), entitled(&evaluation, f) == Entitlement::Entitled))
            .collect())
    }

    pub fn list(&self, actor: &Actor) -> Result<Vec<LicenseSummary>, LicenseError> {
        permit(actor, Action::Read(AdminResource::License))?;
        Ok(self.handle.published().licenses.clone())
    }

    /// The installation id licenses are bound to (`deployment-identity:read`).
    pub async fn install_id(&self, actor: &Actor) -> Result<Uuid, LicenseError> {
        permit(actor, Action::Read(AdminResource::DeploymentIdentity))?;
        Ok(self.repo.load_inputs().await?.install_id)
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    async fn check_replay(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
        idem_key: &str,
    ) -> Result<(), LicenseError> {
        let request_sha256 = envelopes
            .iter()
            .fold(
                Sha256::new().chain_update(b"license.import"),
                |hasher, e| hasher.chain_update(Sha256::digest(e)),
            )
            .finalize()
            .into();
        let key = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256,
        };
        match self
            .idempotency
            .lookup(&key)
            .await
            .map_err(|e| LicenseError::Persistence(e.to_string()))?
        {
            IdemState::Mismatch => Err(LicenseError::IdempotencyMismatch),
            IdemState::New | IdemState::InFlightOrCompleted { .. } => Ok(()),
        }
    }

    async fn verify_all(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
    ) -> Result<Vec<Verified>, LicenseError> {
        let mut verified = Vec::with_capacity(envelopes.len());
        for envelope in envelopes {
            match self.check_envelope(envelope) {
                Ok(v) => verified.push(v),
                Err(rejection) => return Err(self.reject(actor, envelope, rejection).await),
            }
        }
        Ok(verified)
    }

    async fn verify_srl(
        &self,
        actor: &Actor,
        envelope: &[u8],
    ) -> Result<VerifiedSrl, LicenseError> {
        match self.verifier.verify_srl(envelope) {
            Ok(srl) => Ok(srl),
            Err(rejection) => Err(self.reject(actor, envelope, rejection).await),
        }
    }

    fn check_envelope(&self, envelope: &[u8]) -> Result<Verified, LicenseRejection> {
        let parsed = parse_envelope(envelope).map_err(LicenseRejection::Envelope)?;
        match KeyPurpose::from_format(&parsed.format) {
            Some(KeyPurpose::License) => self
                .verifier
                .verify_license(envelope)
                .map(|v| Verified::License(Box::new(v))),
            Some(KeyPurpose::Srl) => self.verifier.verify_srl(envelope).map(Verified::Srl),
            None => Err(LicenseRejection::Envelope(DocError::Format)),
        }
    }

    /// Audits the rejection by envelope hash (never the envelope) and returns it.
    async fn reject(
        &self,
        actor: &Actor,
        envelope: &[u8],
        rejection: LicenseRejection,
    ) -> LicenseError {
        let sha256: [u8; 32] = Sha256::digest(envelope).into();
        let audited = self
            .repo
            .record_rejection(&self.audit(actor), &rejection.to_string(), sha256)
            .await;
        if let Err(error) = audited {
            tracing::error!(%error, "failed to audit a rejected license import");
        }
        LicenseError::Rejected(rejection)
    }

    async fn write_srl(
        &self,
        actor: &Actor,
        srl: &VerifiedSrl,
        envelope: &[u8],
    ) -> Result<u64, LicenseError> {
        let row = NewSrlRow {
            envelope: envelope.to_vec(),
            srl_id: srl.parsed.srl_id.clone(),
            sequence: srl.parsed.sequence,
            issued_at: srl.parsed.issued_at,
        };
        self.repo.import_srl(&self.audit(actor), &row).await?;
        Ok(row.sequence)
    }

    async fn write_license(
        &self,
        actor: &Actor,
        license: &VerifiedLicense,
        envelope: &[u8],
    ) -> Result<ImportStatus, LicenseError> {
        let parsed = &license.parsed;
        let row = NewLicenseRow {
            id: parsed.license_id,
            envelope: envelope.to_vec(),
            envelope_sha256: license.envelope_sha256,
            key_id: license.key_id.clone(),
            licensee_name: parsed.licensee_name.clone(),
            issued_at: parsed.issued_at,
            not_before: parsed.not_before,
            expires_at: parsed.expires_at,
            features: parsed.features.iter().map(|f| f.id().to_owned()).collect(),
        };
        match self.repo.import_license(&self.audit(actor), &row).await {
            Ok(LicenseImport::Inserted) => Ok(ImportStatus::Inserted),
            Ok(LicenseImport::Restored) => Ok(ImportStatus::Restored),
            Err(LicenseRepoError::Duplicate) => Ok(ImportStatus::AlreadyImported),
            Err(e) => Err(e.into()),
        }
    }
}

fn permit(actor: &Actor, action: Action) -> Result<(), LicenseError> {
    match authorize(&actor.subject, &action, &Target::default()) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(LicenseError::Forbidden),
    }
}
