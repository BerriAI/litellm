//! License administration use cases (§8.17.6, §8.17.8, §8.17.15): import, removal and the
//! read side of the license API. Every envelope is verified before anything is written.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, Caller, Decision, KeyScope, Role, RoleGrant, RoleScope,
    Subject, Target, authorize,
};
use litellm_domain::ids::{EventId, LicenseId, OrgId};
use litellm_domain::license::document::{KeyPurpose, ParsedSrl, parse_envelope};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::Limits;
use litellm_domain::state::license::LicenseState;
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
use litellm_ports::license::{
    LicenseImport, LicenseRejection, LicenseRepo, LicenseRepoError, LicenseVerifier, NewLicenseRow,
    NewSrlRow, VerifiedLicense, VerifiedSrl,
};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::{Actor, AuditEntry};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{
    GateCounters, GatedConfigEntry, GatedConfigSource, LicenseError, LicenseHandle, LicenseSummary,
};
use crate::admin::tenancy::audit_entry;
use crate::platform::admin_reach;

const IDEMPOTENCY_KEY_MAX: usize = 255;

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

pub struct LicenseService<R, V, G> {
    repo: R,
    verifier: V,
    handle: LicenseHandle,
    counters: Arc<GateCounters>,
    ids: G,
}

impl<R, V, G> LicenseService<R, V, G>
where
    R: LicenseRepo,
    V: LicenseVerifier,
    G: IdGen,
{
    pub fn new(
        repo: R,
        verifier: V,
        handle: LicenseHandle,
        counters: Arc<GateCounters>,
        ids: G,
    ) -> Self {
        Self {
            repo,
            verifier,
            handle,
            counters,
            ids,
        }
    }

    /// Imports licenses and revocation lists (`license:write`). All envelopes are verified
    /// first, a failure is audited as `license.rejected` and nothing is written. The revocation
    /// lists then go in, the licenses after them, each in its own transaction that also takes its
    /// slot of `idem_key`: a retry of the same request returns the stored statuses, another
    /// request under the key is `IdempotencyMismatch`. Importing an envelope again is not an error.
    pub async fn import(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
        idem_key: &str,
    ) -> Result<ImportReport, LicenseError> {
        permit(actor, Action::Write(AdminResource::License))?;
        if idem_key.is_empty() || idem_key.len() > IDEMPOTENCY_KEY_MAX {
            return Err(LicenseError::Validation(format!(
                "`Idempotency-Key` must be 1 to {IDEMPOTENCY_KEY_MAX} bytes"
            )));
        }
        let verified = self.verify_all(actor, envelopes).await?;
        let slots = Slots::new(actor, idem_key, envelopes);
        let mut report = ImportReport {
            licenses: Vec::new(),
            srl: None,
        };
        for (index, (item, envelope)) in verified.iter().zip(envelopes).enumerate() {
            if let Verified::Srl(srl) = item {
                let idem = slots.key(index);
                report.srl = Some(self.write_srl(actor, Some(&idem), srl, envelope).await?);
            }
        }
        for (index, (item, envelope)) in verified.iter().zip(envelopes).enumerate() {
            if let Verified::License(license) = item {
                let idem = slots.key(index);
                let status = self.write_license(actor, &idem, license, envelope).await?;
                report.licenses.push((license.parsed.license_id, status));
            }
        }
        Ok(report)
    }

    /// The one-time import of the bootstrap `[license]` file (§8.17.6): the same verified import as
    /// `import`, by a system actor, under the content hash as its idempotency key, so instances that
    /// start together import the file once and a restart with the same file changes nothing. A file
    /// that does not verify is audited and refused like any other import.
    pub async fn import_bootstrap(&self, envelope: &[u8]) -> Result<ImportReport, LicenseError> {
        let idem_key = hex::encode(Sha256::digest(envelope));
        self.import(&bootstrap_actor(), &[envelope.to_vec()], &idem_key)
            .await
    }

    /// Imports one revocation list (`license:write`); returns its sequence.
    pub async fn import_srl(&self, actor: &Actor, envelope: &[u8]) -> Result<u64, LicenseError> {
        permit(actor, Action::Write(AdminResource::License))?;
        let srl = self.verify_srl(actor, envelope).await?;
        self.write_srl(actor, None, &srl, envelope).await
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
        match parsed.purpose {
            KeyPurpose::License => self
                .verifier
                .verify_license(envelope)
                .map(|v| Verified::License(Box::new(v))),
            KeyPurpose::Srl => self.verifier.verify_srl(envelope).map(Verified::Srl),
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
        idem: Option<&IdempotencyKey>,
        srl: &VerifiedSrl,
        envelope: &[u8],
    ) -> Result<u64, LicenseError> {
        let row = NewSrlRow {
            envelope: envelope.to_vec(),
            srl_id: srl.parsed.srl_id.clone(),
            sequence: srl.parsed.sequence,
            issued_at: srl.parsed.issued_at,
        };
        self.repo.import_srl(&self.audit(actor), idem, &row).await?;
        Ok(row.sequence)
    }

    async fn write_license(
        &self,
        actor: &Actor,
        idem: &IdempotencyKey,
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
        match self
            .repo
            .import_license(&self.audit(actor), Some(idem), &row)
            .await
        {
            Ok(LicenseImport::Inserted) => Ok(ImportStatus::Inserted),
            Ok(LicenseImport::Restored) => Ok(ImportStatus::Restored),
            Err(LicenseRepoError::Duplicate) => Ok(ImportStatus::AlreadyImported),
            Err(e) => Err(e.into()),
        }
    }
}

/// The actor of the startup import: no user, recorded in the audit log as the system, holding the
/// platform administrator's `license:write` for this one use case.
fn bootstrap_actor() -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::External {
                user: None,
                method: AuthMethod::VirtualKey,
                scopes: BTreeSet::from([KeyScope::AdminWrite]),
            },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "bootstrap:license_import".to_owned(),
    }
}

fn permit(actor: &Actor, action: Action) -> Result<(), LicenseError> {
    match authorize(&actor.subject, &action, &Target::default()) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(LicenseError::Forbidden),
    }
}

/// The idempotency slots of one import: every write takes its own record, all of them stating the
/// digest of the whole request, so any change to the request under one key is a mismatch.
struct Slots {
    principal_id: String,
    key: String,
    request_sha256: [u8; 32],
}

impl Slots {
    fn new(actor: &Actor, key: &str, envelopes: &[Vec<u8>]) -> Slots {
        let request_sha256 = envelopes
            .iter()
            .fold(
                Sha256::new().chain_update(b"license.import"),
                |hasher, e| hasher.chain_update(Sha256::digest(e)),
            )
            .finalize()
            .into();
        Slots {
            principal_id: principal_id(actor),
            key: key.to_owned(),
            request_sha256,
        }
    }

    fn key(&self, index: usize) -> IdempotencyKey {
        let slot = Sha256::new()
            .chain_update(b"license.import\0")
            .chain_update(self.key.as_bytes())
            .chain_update(b"\0")
            .chain_update(index.to_be_bytes())
            .finalize();
        IdempotencyKey {
            principal_id: self.principal_id.clone(),
            key: hex::encode(slot),
            request_sha256: self.request_sha256,
        }
    }
}

impl<R, V, G> LicenseService<R, V, G>
where
    R: LicenseRepo,
    V: LicenseVerifier,
    G: IdGen,
{
    /// The stored revocation list (`license:read`); `None` before the first import. A stored
    /// list is verified again, so a list signed by a key that has since been dropped is not shown.
    pub async fn revocations(&self, actor: &Actor) -> Result<Option<ParsedSrl>, LicenseError> {
        permit(actor, Action::Read(AdminResource::License))?;
        let Some(envelope) = self.repo.load_inputs().await?.srl else {
            return Ok(None);
        };
        let verified = self
            .verifier
            .verify_srl(&envelope)
            .map_err(LicenseError::Rejected)?;
        Ok(Some(verified.parsed))
    }
}

/// The license service together with the sources of gated configurations (`gated-configs`).
pub struct LicenseApi<R, V, G, S> {
    service: Arc<LicenseService<R, V, G>>,
    sources: S,
}

impl<R, V, G, S> LicenseApi<R, V, G, S> {
    pub fn new(service: Arc<LicenseService<R, V, G>>, sources: S) -> Self {
        Self { service, sources }
    }
}

/// What the HTTP layer needs from license administration.
pub trait LicenseAdminFlows: Send + Sync + 'static {
    fn view(&self, actor: &Actor) -> Result<LicenseView, LicenseError>;

    fn entitlements(&self, actor: &Actor) -> Result<BTreeMap<&'static str, bool>, LicenseError>;

    fn list(&self, actor: &Actor) -> Result<Vec<LicenseSummary>, LicenseError>;

    /// The configurations that use an unlicensed feature, as far as the actor may see them: all
    /// for a platform role, those of its own organizations for an organization admin.
    fn gated_configs(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<GatedConfigEntry>, LicenseError>> + Send;

    fn import(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
        idem_key: &str,
    ) -> impl Future<Output = Result<ImportReport, LicenseError>> + Send;

    fn import_srl(
        &self,
        actor: &Actor,
        envelope: &[u8],
    ) -> impl Future<Output = Result<u64, LicenseError>> + Send;

    fn remove(
        &self,
        actor: &Actor,
        id: LicenseId,
    ) -> impl Future<Output = Result<(), LicenseError>> + Send;

    fn revocations(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Option<ParsedSrl>, LicenseError>> + Send;

    fn install_id(&self, actor: &Actor) -> impl Future<Output = Result<Uuid, LicenseError>> + Send;
}

fn may_read_gated(actor: &Actor, org: Option<OrgId>) -> bool {
    authorize(
        &actor.subject,
        &Action::Read(AdminResource::GatedConfigs),
        &Target {
            org,
            ..Target::default()
        },
    ) == Decision::Allow
}

impl<R, V, G, S> LicenseAdminFlows for LicenseApi<R, V, G, S>
where
    R: LicenseRepo,
    V: LicenseVerifier,
    G: IdGen,
    S: GatedConfigSource,
    LicenseApi<R, V, G, S>: Send + Sync + 'static,
{
    fn view(&self, actor: &Actor) -> Result<LicenseView, LicenseError> {
        self.service.view(actor)
    }

    fn entitlements(&self, actor: &Actor) -> Result<BTreeMap<&'static str, bool>, LicenseError> {
        self.service.entitlements(actor)
    }

    fn list(&self, actor: &Actor) -> Result<Vec<LicenseSummary>, LicenseError> {
        self.service.list(actor)
    }

    async fn gated_configs(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<GatedConfigEntry>, LicenseError> {
        // The visible scope of gated configs (`admin_reach`): every entry for a platform reader,
        // the entries of each organization it reads otherwise (narrowed to `org` when named).
        let entries = match admin_reach(actor, AdminResource::GatedConfigs) {
            Some(AdminReach::All) => self.sources.gated_configs(org).await?,
            Some(AdminReach::Orgs(orgs)) if !orgs.is_empty() => {
                let mut entries = Vec::new();
                for own in orgs.into_iter().filter(|own| org.is_none_or(|o| o == *own)) {
                    entries.extend(self.sources.gated_configs(Some(own)).await?);
                }
                entries
            }
            Some(AdminReach::Orgs(_)) | None => return Err(LicenseError::Forbidden),
        };
        Ok(entries
            .into_iter()
            .filter(|entry| may_read_gated(actor, entry.owner_org))
            .collect())
    }

    fn import(
        &self,
        actor: &Actor,
        envelopes: &[Vec<u8>],
        idem_key: &str,
    ) -> impl Future<Output = Result<ImportReport, LicenseError>> + Send {
        self.service.import(actor, envelopes, idem_key)
    }

    fn import_srl(
        &self,
        actor: &Actor,
        envelope: &[u8],
    ) -> impl Future<Output = Result<u64, LicenseError>> + Send {
        self.service.import_srl(actor, envelope)
    }

    fn remove(
        &self,
        actor: &Actor,
        id: LicenseId,
    ) -> impl Future<Output = Result<(), LicenseError>> + Send {
        self.service.remove(actor, id)
    }

    fn revocations(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Option<ParsedSrl>, LicenseError>> + Send {
        self.service.revocations(actor)
    }

    fn install_id(&self, actor: &Actor) -> impl Future<Output = Result<Uuid, LicenseError>> + Send {
        self.service.install_id(actor)
    }
}
