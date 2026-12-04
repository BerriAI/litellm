//! Provider spec attestations (design §7.4.6, §8.11.4): a platform admin vouches for the exact
//! hash of one appended spec, with the evidence for its contract. The hash must be the one of the
//! spec in force now, so an attestation can never cover text nobody read.

use litellm_domain::authz::{Action, AdminResource, Caller, Decision, Target, authorize};
use litellm_domain::ids::UserId;
use litellm_ports::spec_attestation::{
    ActiveSpecs, AttestationError, AttestationStates, NewAttestation, SpecAttestationRepo,
    SpecInfo, SpecTrust,
};
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};

use super::failure::{AdminFailure, FieldError};

/// A spec as the API shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecView {
    pub id: String,
    pub hash: [u8; 32],
    pub trust: SpecTrust,
    /// An attestation of exactly this hash counts now.
    pub attested: bool,
    /// An attestation of exactly this hash was flagged for review by a contract overage.
    pub breach_pending: bool,
}

impl SpecView {
    pub fn json(&self) -> Value {
        json!({
            "id": self.id,
            "hash": hex::encode(self.hash),
            "trust": self.trust.name(),
            "attested": self.attested,
            "breach_pending": self.breach_pending,
        })
    }
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn unavailable(error: &AttestationError) -> AdminFailure {
    tracing::error!(%error, "the provider spec attestations are unreadable");
    AdminFailure::Persistence
}

fn permitted(actor: &Actor, action: Action) -> Result<(), AdminFailure> {
    match authorize(&actor.subject, &action, &Target::default()) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(AdminFailure::Forbidden),
    }
}

/// The user an attestation is recorded for: a console session, or a key or external caller with
/// an owner. The master key has none and cannot attest.
fn attesting_user(actor: &Actor) -> Result<UserId, AdminFailure> {
    match &actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Ok(*user),
        Caller::Key { .. } | Caller::External { .. } | Caller::MasterKey => {
            Err(AdminFailure::Forbidden)
        }
    }
}

/// The attestation use cases.
pub struct ProviderSpecsAdmin<S, A> {
    specs: S,
    attestations: A,
}

impl<S, A> ProviderSpecsAdmin<S, A>
where
    S: ActiveSpecs,
    A: SpecAttestationRepo + AttestationStates,
{
    pub fn new(specs: S, attestations: A) -> Self {
        Self {
            specs,
            attestations,
        }
    }

    async fn views(&self) -> Result<Vec<SpecView>, AdminFailure> {
        let active = self.specs.active().await.map_err(|e| unavailable(&e))?;
        let states = self
            .attestations
            .states()
            .await
            .map_err(|e| unavailable(&e))?;
        let mut views: Vec<SpecView> = active
            .into_iter()
            .map(|SpecInfo { id, hash, trust }| {
                let breached = states.get(&(id.clone(), hash)).copied();
                SpecView {
                    id,
                    hash,
                    trust,
                    attested: breached == Some(false),
                    breach_pending: breached == Some(true),
                }
            })
            .collect();
        views.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(views)
    }

    /// The specs in force with their trust and attestation state.
    pub async fn list(&self, actor: &Actor) -> Result<Vec<SpecView>, AdminFailure> {
        permitted(actor, Action::Read(AdminResource::ProviderSpecs))?;
        self.views().await
    }

    /// Vouches for `spec_hash_hex` of `spec_id`. The hash must be the hash of the spec in force
    /// (`VersionConflict` otherwise: the spec changed since the caller read it), and the spec must
    /// be an appended one.
    pub async fn attest(
        &self,
        actor: &Actor,
        spec_id: &str,
        spec_hash_hex: &str,
        contract_evidence: Value,
    ) -> Result<SpecView, AdminFailure> {
        permitted(actor, Action::Write(AdminResource::ProviderSpecs))?;
        let user = attesting_user(actor)?;
        let hash = hex::decode(spec_hash_hex)
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes.as_slice()).ok())
            .ok_or_else(|| invalid("spec_hash", "a sha256 as 64 hexadecimal digits"))?;
        let current = self
            .views()
            .await?
            .into_iter()
            .find(|view| view.id == spec_id)
            .ok_or(AdminFailure::NotFound)?;
        if current.trust == SpecTrust::Builtin {
            return Err(invalid("spec_id", "a built-in spec needs no attestation"));
        }
        if current.hash != hash {
            return Err(AdminFailure::VersionConflict);
        }
        self.attestations
            .attest(NewAttestation {
                spec_id: spec_id.to_owned(),
                spec_hash: hash,
                attested_by: user,
                contract_evidence,
            })
            .await
            .map_err(|error| match error {
                AttestationError::EvidenceMissing => invalid(
                    "contract_evidence",
                    "a non-empty list of objects: links, check dates and quoted text",
                ),
                AttestationError::UnknownUser => AdminFailure::Forbidden,
                AttestationError::Persistence(_) | AttestationError::Fenced { .. } => {
                    unavailable(&error)
                }
            })?;
        Ok(SpecView {
            attested: true,
            breach_pending: false,
            ..current
        })
    }
}

/// What the HTTP layer needs from the attestation use cases.
pub trait ProviderSpecFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<Vec<SpecView>, AdminFailure>> + Send;

    fn attest(
        &self,
        actor: &Actor,
        spec_id: &str,
        spec_hash_hex: &str,
        contract_evidence: Value,
    ) -> impl std::future::Future<Output = Result<SpecView, AdminFailure>> + Send;
}

impl<S, A> ProviderSpecFlows for ProviderSpecsAdmin<S, A>
where
    S: ActiveSpecs + 'static,
    A: SpecAttestationRepo + AttestationStates + 'static,
{
    async fn list(&self, actor: &Actor) -> Result<Vec<SpecView>, AdminFailure> {
        ProviderSpecsAdmin::list(self, actor).await
    }

    async fn attest(
        &self,
        actor: &Actor,
        spec_id: &str,
        spec_hash_hex: &str,
        contract_evidence: Value,
    ) -> Result<SpecView, AdminFailure> {
        ProviderSpecsAdmin::attest(self, actor, spec_id, spec_hash_hex, contract_evidence).await
    }
}
