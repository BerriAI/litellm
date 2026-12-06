//! Identity provider administration (design §8.21.2, §8.21.3, §8.21.6, §8.21.12, §8.21.14; plan
//! Task 16, D34, D45).
//!
//! Every write runs the same ladder: authorize against a [`Target`] built from database rows,
//! validate the input with the domain, pass the license [`Gate`], check the role ceiling chain,
//! check credential references, then hand one transaction to the repository. A provider's
//! secrets are only ever referenced by credential id.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, Target, authorize, owner_reach,
};
use litellm_domain::identity::login::OrgAuthPolicy;
use litellm_domain::identity::mapping::{
    MappingError, MappingMatch, MappingTarget, idp_gate, mapping_write_allowed, max_role_allowed,
};
use litellm_domain::identity::network::CidrLayers;
use litellm_domain::identity::provider::{
    ConfigError, ProviderConfig, ProviderKind, ProviderScope, check_team_refs, credential_slots,
    required_features, validate_config,
};
use litellm_domain::identity::{AuthSettings, validate_auth_settings};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EventId, IdentityProviderId, JwtKeyMappingId, OrgId, RoleMappingId,
    TeamId, UserId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, GatedConfig, entitled};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
use litellm_ports::identity::{
    IdentityRepo, IdentityRepoError, NewProvider, SamlVerifier, scope_of,
};
pub use litellm_ports::identity::{
    JwtKeyMappingPatch, JwtKeyMappingRow, MappingRow, ProviderDraft, ProviderPatch, ProviderRow,
};
use litellm_ports::license::LicenseRepo;
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::admin::lockout::{LockoutCheck, guard as guard_lockout};
use crate::admin::tenancy::audit_entry;
use crate::license::{
    Gate, GatedConfigEntry, GatedConfigSource, GatedObject, LicenseError, LicenseHandle,
};
use crate::platform::admin_reach;

/// `idempotency_keys.key` length bounds (DDL CHECK).
const IDEMPOTENCY_KEY_MAX: usize = 255;

/// Which credential reference of a provider failed its check (D34).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CredentialRefError {
    #[error("`{slot}` names no credential")]
    Missing { slot: &'static str },
    #[error("`{slot}` belongs to a different owner than the provider")]
    OwnerMismatch { slot: &'static str },
    #[error("`{slot}` is a credential of a kind this provider does not take")]
    KindMismatch { slot: &'static str },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdentityError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("version conflict")]
    VersionConflict,
    #[error("duplicate: {0}")]
    Duplicate(String),
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    /// The write would take the caller's own address out of an allowlist that holds it.
    #[error("the change would lock the caller out")]
    Lockout {
        client_ip: String,
        allowlist: Vec<String>,
    },
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Mapping(#[from] MappingError),
    #[error(transparent)]
    Credential(#[from] CredentialRefError),
    #[error("invalid input: {0}")]
    Validation(String),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

impl From<IdentityRepoError> for IdentityError {
    fn from(e: IdentityRepoError) -> IdentityError {
        match e {
            IdentityRepoError::NotFound => IdentityError::NotFound,
            IdentityRepoError::VersionConflict => IdentityError::VersionConflict,
            IdentityRepoError::Duplicate(constraint) => IdentityError::Duplicate(constraint),
            IdentityRepoError::Invalid(reason) => IdentityError::Validation(reason),
            IdentityRepoError::IdempotencyMismatch => IdentityError::IdempotencyMismatch,
            IdentityRepoError::Persistence(reason) => IdentityError::Persistence(reason),
        }
    }
}

impl From<LicenseError> for IdentityError {
    fn from(e: LicenseError) -> IdentityError {
        match e {
            LicenseError::LicenseRequired { feature } => IdentityError::LicenseRequired { feature },
            other => IdentityError::Persistence(other.to_string()),
        }
    }
}

/// Where a role mapping grants its role; a team's organization is loaded from the database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingTargetSpec {
    Platform(Role),
    Org(OrgId, Role),
    Team(TeamId, Role),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappingDraft {
    pub match_: MappingMatch,
    pub target: MappingTargetSpec,
    pub confirm_platform_role: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JwtKeyMappingDraft {
    pub claim_name: String,
    pub claim_value: String,
    pub key_id: ApiKeyId,
}

/// Provider, role-mapping, jwt-key-mapping, platform authentication settings and organization
/// authentication policy use cases.
pub struct ProviderAdmin<R, L, G> {
    repo: R,
    gate: Gate<L, G>,
    license: LicenseHandle,
    ids: G,
    saml: Arc<dyn SamlVerifier>,
}

impl<R, L, G> ProviderAdmin<R, L, G>
where
    R: IdentityRepo,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    /// `saml` judges the signing certificates of a SAML provider's metadata at every write that
    /// stores or enables its configuration.
    pub fn new(
        repo: R,
        gate: Gate<L, G>,
        license: LicenseHandle,
        ids: G,
        saml: Arc<dyn SamlVerifier>,
    ) -> Self {
        Self {
            repo,
            gate,
            license,
            ids,
            saml,
        }
    }

    /// Creates a provider. A retry with the same `idem_key` and request returns the provider the
    /// first attempt created.
    pub async fn create(
        &self,
        actor: &Actor,
        draft: ProviderDraft,
        idem_key: &str,
    ) -> Result<IdentityProviderId, IdentityError> {
        let scope = scope_of(draft.owner_org);
        permit(
            actor,
            Action::Write(AdminResource::IdentityProviders),
            &provider_target(draft.owner_org),
        )?;
        require_name(&draft.name)?;
        let config = validate_config(draft.kind, scope, &draft.config)?;
        self.check_teams(&config, scope).await?;
        let id = IdentityProviderId::new(self.ids.ulid());
        self.check_idp_metadata(id, &config)?;
        let after = idp_gate(draft.enabled, BTreeSet::new(), draft.max_role);
        self.gate_provider(actor, draft.kind, draft.owner_org, id, None, Some(&after))
            .await?;
        max_role_allowed(scope, draft.max_role, &actor.subject.grants)?;
        self.check_credentials(
            draft.kind,
            draft.owner_org,
            draft.credential_id,
            draft.aux_credential_id,
        )
        .await?;
        let idem = idempotency(
            actor,
            idem_key,
            &json!({
                "op": "identity_provider.create", "owner_org": draft.owner_org, "name": draft.name,
                "kind": draft.kind.name(), "enabled": draft.enabled, "mode": draft.mode.name(),
                "config": draft.config, "credential_id": draft.credential_id,
                "aux_credential_id": draft.aux_credential_id, "max_role": draft.max_role.name(),
                "role_sync": draft.role_sync.name(), "jit_enabled": draft.jit_enabled,
            }),
        )?;
        let new = NewProvider {
            id,
            created_by_user: actor_user(actor),
            created_by_role: actor.subject.grants.iter().map(|g| g.role).min(),
            draft,
        };
        Ok(self
            .repo
            .create_provider(&self.audit(actor), &new, Some(&idem))
            .await?)
    }

    /// Changes a provider at `expected_version` and returns the new version. A narrowing change
    /// (disabling, a lower `max_role`) needs no license (L-4), and the config is re-validated
    /// only when the patch carries one.
    pub async fn update(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
        expected_version: u64,
        patch: ProviderPatch,
    ) -> Result<u64, IdentityError> {
        let row = self.provider(actor, id).await?;
        let scope = row.scope();
        permit(
            actor,
            Action::Write(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        if let Some(name) = &patch.name {
            require_name(name)?;
        }
        let enabling = (patch.enabled == Some(true)).then_some(&row.config);
        if let Some(json) = patch.config.as_ref().or(enabling) {
            let config = validate_config(row.kind, scope, json)?;
            self.check_teams(&config, scope).await?;
            self.check_idp_metadata(id, &config)?;
        }
        let mappings = self.mapping_ids(id).await?;
        let before = idp_gate(row.enabled, mappings.clone(), row.max_role);
        let after = idp_gate(
            patch.enabled.unwrap_or(row.enabled),
            mappings,
            patch.max_role.unwrap_or(row.max_role),
        );
        self.gate_provider(
            actor,
            row.kind,
            row.owner_org,
            id,
            Some(&before),
            Some(&after),
        )
        .await?;
        if let Some(role) = patch.max_role {
            max_role_allowed(scope, role, &actor.subject.grants)?;
        }
        if patch.credential_id.is_some() || patch.aux_credential_id.is_some() {
            self.check_credentials(
                row.kind,
                row.owner_org,
                patch.credential_id.unwrap_or(row.credential_id),
                patch.aux_credential_id.unwrap_or(row.aux_credential_id),
            )
            .await?;
        }
        Ok(self
            .repo
            .update_provider(&self.audit(actor), id, expected_version, &patch)
            .await?)
    }

    /// Soft-deletes a provider with its SCIM tokens and jwt-key mappings; always allowed to a
    /// writer, licensed or not (L-4).
    pub async fn delete(&self, actor: &Actor, id: IdentityProviderId) -> Result<(), IdentityError> {
        let row = self.provider(actor, id).await?;
        permit(
            actor,
            Action::Write(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        let mappings = self.mapping_ids(id).await?;
        let before = idp_gate(row.enabled, mappings, row.max_role);
        self.gate_provider(actor, row.kind, row.owner_org, id, Some(&before), None)
            .await?;
        Ok(self.repo.delete_provider(&self.audit(actor), id).await?)
    }

    /// The providers of `owner` (every scope for `None`) the actor may read. The visible scope
    /// (`admin_reach`) decides what is read: every provider for a platform reader, the providers
    /// of each organization it reads otherwise, one owner-scoped query each; the per-row check
    /// stays as defence.
    pub async fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<ProviderRow>, IdentityError> {
        let rows = match admin_reach(actor, AdminResource::IdentityProviders) {
            Some(AdminReach::All) => self.repo.list_providers(owner).await?,
            Some(AdminReach::Orgs(orgs)) => {
                let mut rows = Vec::new();
                for org in orgs.into_iter().filter(|org| owner.is_none_or(|o| o == *org)) {
                    rows.extend(self.repo.list_providers(Some(org)).await?);
                }
                rows
            }
            None => Vec::new(),
        };
        Ok(rows
            .into_iter()
            .filter(|row| {
                permit(
                    actor,
                    Action::Read(AdminResource::IdentityProviders),
                    &provider_target(row.owner_org),
                )
                .is_ok()
            })
            .collect())
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<ProviderRow, IdentityError> {
        let row = self.provider(actor, id).await?;
        permit(
            actor,
            Action::Read(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        Ok(row)
    }

    /// Adds a role mapping. A platform role needs `confirm_platform_role` from a platform admin
    /// and is audited with it.
    pub async fn create_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: MappingDraft,
        idem_key: &str,
    ) -> Result<RoleMappingId, IdentityError> {
        let row = self.provider(actor, provider).await?;
        let scope = row.scope();
        permit(
            actor,
            Action::Write(AdminResource::RoleMappings),
            &provider_target(row.owner_org),
        )?;
        let platform_role = matches!(draft.target, MappingTargetSpec::Platform(_));
        if platform_role && draft.confirm_platform_role {
            permit(
                actor,
                Action::ConfirmPlatformRoleMapping,
                &Target::default(),
            )?;
        }
        validate_match(&draft.match_)?;
        let target = self.resolve_target(draft.target).await?;
        let id = RoleMappingId::new(self.ids.ulid());
        let mut ids = self.mapping_ids(provider).await?;
        let before = idp_gate(row.enabled, ids.clone(), row.max_role);
        ids.insert(id.to_string());
        let after = idp_gate(row.enabled, ids, row.max_role);
        self.gate_provider(
            actor,
            row.kind,
            row.owner_org,
            provider,
            Some(&before),
            Some(&after),
        )
        .await?;
        let confirm = platform_role && draft.confirm_platform_role;
        mapping_write_allowed(&target, scope, row.max_role, &actor.subject.grants, confirm)?;
        let idem = idempotency(
            actor,
            idem_key,
            &json!({
                "op": "idp_role_mapping.create", "provider": provider,
                "match": format!("{:?}", draft.match_), "target": format!("{:?}", draft.target),
                "confirm": confirm,
            }),
        )?;
        let mapping = MappingRow {
            id,
            provider_id: provider,
            match_: draft.match_,
            target,
            confirm_platform_role: confirm,
            created_by_user: actor_user(actor),
        };
        Ok(self
            .repo
            .create_mapping(&self.audit(actor), &mapping, Some(&idem))
            .await?)
    }

    pub async fn delete_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        id: RoleMappingId,
    ) -> Result<(), IdentityError> {
        let row = self.provider(actor, provider).await?;
        permit(
            actor,
            Action::Write(AdminResource::RoleMappings),
            &provider_target(row.owner_org),
        )?;
        let mut ids = self.mapping_ids(provider).await?;
        let before = idp_gate(row.enabled, ids.clone(), row.max_role);
        ids.remove(&id.to_string());
        let after = idp_gate(row.enabled, ids, row.max_role);
        self.gate_provider(
            actor,
            row.kind,
            row.owner_org,
            provider,
            Some(&before),
            Some(&after),
        )
        .await?;
        Ok(self
            .repo
            .delete_mapping(&self.audit(actor), provider, id)
            .await?)
    }

    pub async fn list_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<Vec<MappingRow>, IdentityError> {
        let row = self.provider(actor, provider).await?;
        permit(
            actor,
            Action::Read(AdminResource::RoleMappings),
            &provider_target(row.owner_org),
        )?;
        Ok(self.repo.list_mappings(provider).await?)
    }

    /// Maps a claim value of a JWT provider to a key. The key's organization must match an
    /// organization provider's, and an org admin may only map keys of users who hold roles
    /// nowhere else (E-T4-2).
    pub async fn create_jwt_key_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: JwtKeyMappingDraft,
        idem_key: &str,
    ) -> Result<JwtKeyMappingId, IdentityError> {
        let row = self.jwt_provider(actor, provider).await?;
        require_claim(&draft.claim_name, &draft.claim_value)?;
        let key_target = self.key_target(actor, row.scope(), draft.key_id).await?;
        permit(
            actor,
            Action::Write(AdminResource::JwtKeyMappings),
            &key_target,
        )?;
        let id = JwtKeyMappingId::new(self.ids.ulid());
        let existing = self.destinations(provider).await?;
        let mut grown = existing.clone();
        grown.insert(destination(
            &draft.claim_name,
            &draft.claim_value,
            draft.key_id,
        ));
        self.gate_mapping(
            actor,
            &row,
            id,
            &GatedConfig::Destinations(existing),
            &GatedConfig::Destinations(grown),
        )
        .await?;
        let idem = idempotency(
            actor,
            idem_key,
            &json!({
                "op": "jwt_key_mapping.create", "provider": provider, "claim_name": draft.claim_name,
                "claim_value": draft.claim_value, "key": draft.key_id,
            }),
        )?;
        let mapping = JwtKeyMappingRow {
            id,
            provider_id: provider,
            claim_name: draft.claim_name,
            claim_value: draft.claim_value,
            key_id: draft.key_id,
            created_by: actor.audit_id.clone(),
            version: 1,
        };
        Ok(self
            .repo
            .create_jwt_key_mapping(&self.audit(actor), &mapping, Some(&idem))
            .await?)
    }

    pub async fn update_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
        expected_version: u64,
        patch: JwtKeyMappingPatch,
    ) -> Result<u64, IdentityError> {
        let current = self
            .repo
            .get_jwt_key_mapping(id)
            .await
            .map_err(|e| hide_missing(actor, e.into()))?;
        let row = self.jwt_provider(actor, current.provider_id).await?;
        let scope = row.scope();
        let current_target = self.key_target(actor, scope, current.key_id).await?;
        permit(
            actor,
            Action::Write(AdminResource::JwtKeyMappings),
            &current_target,
        )?;
        if current.version != expected_version {
            return Err(IdentityError::VersionConflict);
        }
        require_claim(
            patch.claim_name.as_deref().unwrap_or(&current.claim_name),
            patch.claim_value.as_deref().unwrap_or(&current.claim_value),
        )?;
        if let Some(key) = patch.key_id {
            let target = self.key_target(actor, scope, key).await?;
            permit(actor, Action::Write(AdminResource::JwtKeyMappings), &target)?;
        }
        let before = self.destinations(current.provider_id).await?;
        let mut after = before.clone();
        after.remove(&destination(
            &current.claim_name,
            &current.claim_value,
            current.key_id,
        ));
        after.insert(destination(
            patch.claim_name.as_deref().unwrap_or(&current.claim_name),
            patch.claim_value.as_deref().unwrap_or(&current.claim_value),
            patch.key_id.unwrap_or(current.key_id),
        ));
        self.gate_mapping(
            actor,
            &row,
            id,
            &GatedConfig::Destinations(before),
            &GatedConfig::Destinations(after),
        )
        .await?;
        Ok(self
            .repo
            .update_jwt_key_mapping(&self.audit(actor), id, expected_version, &patch)
            .await?)
    }

    pub async fn delete_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
    ) -> Result<(), IdentityError> {
        let current = self
            .repo
            .get_jwt_key_mapping(id)
            .await
            .map_err(|e| hide_missing(actor, e.into()))?;
        let row = self.jwt_provider(actor, current.provider_id).await?;
        let key_target = self.key_target(actor, row.scope(), current.key_id).await?;
        permit(
            actor,
            Action::Write(AdminResource::JwtKeyMappings),
            &key_target,
        )?;
        let before = self.destinations(current.provider_id).await?;
        let mut after = before.clone();
        after.remove(&destination(
            &current.claim_name,
            &current.claim_value,
            current.key_id,
        ));
        self.gate_mapping(
            actor,
            &row,
            id,
            &GatedConfig::Destinations(before),
            &GatedConfig::Destinations(after),
        )
        .await?;
        Ok(self
            .repo
            .delete_jwt_key_mapping(&self.audit(actor), id, current.key_id)
            .await?)
    }

    /// The provider's mappings the actor may read; a mapping whose key the actor may not reach is
    /// left out.
    pub async fn list_jwt_key_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<Vec<JwtKeyMappingRow>, IdentityError> {
        let row = self.provider(actor, provider).await?;
        permit(
            actor,
            Action::Read(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        let mut readable = Vec::new();
        for mapping in self.repo.list_jwt_key_mappings(provider).await? {
            let target = self.key_target(actor, row.scope(), mapping.key_id).await?;
            if permit(actor, Action::Read(AdminResource::JwtKeyMappings), &target).is_ok() {
                readable.push(mapping);
            }
        }
        Ok(readable)
    }

    pub async fn auth_settings(&self, actor: &Actor) -> Result<(AuthSettings, u64), IdentityError> {
        permit(
            actor,
            Action::Read(AdminResource::AuthSettings),
            &Target::default(),
        )?;
        Ok(self.repo.get_auth_settings().await?)
    }

    /// Applies a JSON merge patch (RFC 7386) to the platform authentication settings and returns
    /// the new version; the merged result is validated as a whole. With `lockout` (the calling
    /// client), a change that would take its address out of the admin or login allowlist needs the
    /// caller's confirmation (`Lockout`).
    pub async fn patch_auth_settings(
        &self,
        actor: &Actor,
        expected_version: u64,
        patch: &Value,
        lockout: Option<LockoutCheck>,
    ) -> Result<u64, IdentityError> {
        permit(
            actor,
            Action::Write(AdminResource::AuthSettings),
            &Target::default(),
        )?;
        let (current, version) = self.repo.get_auth_settings().await?;
        if version != expected_version {
            return Err(IdentityError::VersionConflict);
        }
        let encoded = serde_json::to_value(&current)
            .map_err(|_| IdentityError::Persistence("auth settings do not encode".to_owned()))?;
        let merged = validate_auth_settings(&merge_patch(encoded, patch))?;
        // A change that locks the caller out and went through on its confirmation is audited as such.
        let mut confirmed_lockout = false;
        if let Some(check) = lockout {
            let unconfirmed = LockoutCheck {
                confirmed: false,
                ..check
            };
            match guard_allowlists(&current, &merged, unconfirmed) {
                Ok(()) => {}
                Err(_) if check.confirmed => confirmed_lockout = true,
                Err(refused) => return Err(refused),
            }
        }
        Ok(self
            .repo
            .update_auth_settings(
                &self.audit(actor),
                expected_version,
                &merged,
                confirmed_lockout,
            )
            .await?)
    }

    pub async fn auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> Result<OrgAuthPolicy, IdentityError> {
        let target = org_target(org);
        permit(actor, Action::Read(AdminResource::AuthPolicy), &target)?;
        self.repo
            .get_auth_policy(org)
            .await
            .map_err(|e| hide_missing(actor, e.into()))
    }

    /// Replaces the organization's authentication policy; every allowed provider must be a
    /// platform provider or one of the organization's own.
    pub async fn put_auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
        policy: OrgAuthPolicy,
    ) -> Result<(), IdentityError> {
        permit(
            actor,
            Action::Write(AdminResource::AuthPolicy),
            &org_target(org),
        )?;
        for provider in &policy.allowed_providers {
            let usable = match self.repo.get_provider(*provider).await {
                Ok(row) => row.owner_org.is_none_or(|owner| owner == org),
                Err(IdentityRepoError::NotFound) => false,
                Err(other) => return Err(other.into()),
            };
            if !usable {
                return Err(IdentityError::Validation(
                    "an allowed provider is not available to the organization".to_owned(),
                ));
            }
        }
        self.repo
            .put_auth_policy(&self.audit(actor), org, &policy)
            .await
            .map_err(|e| hide_missing(actor, e.into()))
    }

    async fn provider(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<ProviderRow, IdentityError> {
        self.repo
            .get_provider(id)
            .await
            .map_err(|e| hide_missing(actor, e.into()))
    }

    async fn jwt_provider(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> Result<ProviderRow, IdentityError> {
        let row = self.provider(actor, id).await?;
        permit(
            actor,
            Action::Read(AdminResource::IdentityProviders),
            &provider_target(row.owner_org),
        )?;
        if row.kind == ProviderKind::Jwt {
            Ok(row)
        } else {
            Err(IdentityError::Validation(
                "only a jwt provider maps claims to keys".to_owned(),
            ))
        }
    }

    async fn mapping_ids(
        &self,
        provider: IdentityProviderId,
    ) -> Result<BTreeSet<String>, IdentityError> {
        Ok(self
            .repo
            .list_mappings(provider)
            .await?
            .into_iter()
            .map(|m| m.id.to_string())
            .collect())
    }

    async fn destinations(
        &self,
        provider: IdentityProviderId,
    ) -> Result<BTreeSet<String>, IdentityError> {
        Ok(self
            .repo
            .list_jwt_key_mappings(provider)
            .await?
            .into_iter()
            .map(|m| destination(&m.claim_name, &m.claim_value, m.key_id))
            .collect())
    }

    async fn resolve_target(
        &self,
        spec: MappingTargetSpec,
    ) -> Result<MappingTarget, IdentityError> {
        Ok(match spec {
            MappingTargetSpec::Platform(role) => MappingTarget::Platform(role),
            MappingTargetSpec::Org(org, role) => MappingTarget::Org(org, role),
            MappingTargetSpec::Team(team, role) => {
                let orgs = self.repo.team_orgs(&[team]).await?;
                let org = orgs.get(&team).ok_or_else(|| {
                    IdentityError::Validation("the mapped team does not exist".to_owned())
                })?;
                MappingTarget::Team(*org, team, role)
            }
        })
    }

    async fn check_teams(
        &self,
        config: &ProviderConfig,
        scope: ProviderScope,
    ) -> Result<(), IdentityError> {
        let refs = config.team_refs();
        if refs.is_empty() {
            return Ok(());
        }
        let loaded = self.repo.team_orgs(&refs).await?;
        Ok(check_team_refs(config, scope, &loaded)?)
    }

    /// Both references must name credentials of the provider's owner and of a kind its slot takes
    /// (D34).
    async fn check_credentials(
        &self,
        kind: ProviderKind,
        owner: Option<OrgId>,
        primary: Option<CredentialId>,
        aux: Option<CredentialId>,
    ) -> Result<(), IdentityError> {
        let slots = credential_slots(kind);
        for (slot, id, accepted) in [
            ("credential_id", primary, slots.primary),
            ("aux_credential_id", aux, slots.aux),
        ] {
            let Some(id) = id else { continue };
            let credential = match self.repo.credential_ref(id).await {
                Ok(credential) => credential,
                Err(IdentityRepoError::NotFound) => {
                    return Err(CredentialRefError::Missing { slot }.into());
                }
                Err(other) => return Err(other.into()),
            };
            if credential.owner_org != owner {
                return Err(CredentialRefError::OwnerMismatch { slot }.into());
            }
            if !accepted.contains(&credential.kind) {
                return Err(CredentialRefError::KindMismatch { slot }.into());
            }
        }
        Ok(())
    }

    /// The Target of a jwt-key mapping's key: its organization, owner user and where that user
    /// holds roles, all loaded from the database (E-T4-3 §3).
    async fn key_target(
        &self,
        actor: &Actor,
        provider_scope: ProviderScope,
        key: ApiKeyId,
    ) -> Result<Target, IdentityError> {
        let mapped = self
            .repo
            .mapped_key(key)
            .await
            .map_err(|e| hide_missing(actor, e.into()))?;
        Ok(Target {
            org: Some(mapped.org),
            owner_user: mapped.owner_user,
            provider_scope: Some(provider_scope),
            owner_reach: Some(owner_reach(&mapped.held, mapped.org)),
            ..Target::default()
        })
    }

    /// Refuses a SAML provider whose metadata pins an expired signing certificate or cannot be read,
    /// and warns while one ends within 30 days. Verification never consults certificate dates, so
    /// this write-time check is where an ended certificate is caught (E-T21-5).
    fn check_idp_metadata(
        &self,
        id: IdentityProviderId,
        config: &ProviderConfig,
    ) -> Result<(), IdentityError> {
        let ProviderConfig::Saml(saml) = config else {
            return Ok(());
        };
        let status = self
            .saml
            .check_idp_metadata(saml, Timestamp::now())
            .map_err(|rejection| {
                IdentityError::Validation(format!("the SAML metadata is unusable: {rejection}"))
            })?;
        if status.expired {
            return Err(IdentityError::Validation(
                "the SAML metadata pins an expired signing certificate".to_owned(),
            ));
        }
        if status.expires_within_30_days {
            tracing::warn!(event = "saml_idp_certificate_ending", provider = %id, expired = false);
        }
        Ok(())
    }

    /// Runs the license gate for every feature the provider's kind and scope need.
    async fn gate_provider(
        &self,
        actor: &Actor,
        kind: ProviderKind,
        owner: Option<OrgId>,
        id: IdentityProviderId,
        before: Option<&litellm_domain::license::gate::IdpGate>,
        after: Option<&litellm_domain::license::gate::IdpGate>,
    ) -> Result<(), IdentityError> {
        let object = GatedObject {
            kind: "identity_provider",
            id: id.to_string(),
            org: owner,
        };
        let before = before.map(|g| GatedConfig::Idp(g.clone()));
        let after = after.map(|g| GatedConfig::Idp(g.clone()));
        for feature in required_features(kind, scope_of(owner)) {
            self.gate
                .check_write(actor, feature, before.as_ref(), after.as_ref(), &object)
                .await?;
        }
        Ok(())
    }

    async fn gate_mapping(
        &self,
        actor: &Actor,
        provider: &ProviderRow,
        id: JwtKeyMappingId,
        before: &GatedConfig,
        after: &GatedConfig,
    ) -> Result<(), IdentityError> {
        let object = GatedObject {
            kind: "jwt_key_mapping",
            id: id.to_string(),
            org: provider.owner_org,
        };
        self.gate
            .check_write(
                actor,
                FeatureId::JwtKeyMapping,
                Some(before),
                Some(after),
                &object,
            )
            .await?;
        Ok(())
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }
}

impl<R, L, G> GatedConfigSource for ProviderAdmin<R, L, G>
where
    R: IdentityRepo,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    /// Providers whose kind needs an unlicensed feature, jwt-key mappings without
    /// `jwt_key_mapping`, and organization IP allowlists without `scoped_ip_allowlist`.
    async fn gated_configs(
        &self,
        org: Option<OrgId>,
    ) -> Result<Vec<GatedConfigEntry>, LicenseError> {
        let evaluation = self.license.load();
        let unlicensed = |f: FeatureId| entitled(&evaluation, f) != Entitlement::Entitled;
        let persistence = |e: IdentityRepoError| LicenseError::Persistence(e.to_string());
        let providers = self.repo.list_providers(org).await.map_err(persistence)?;
        let mut entries = Vec::new();
        for p in &providers {
            for feature in required_features(p.kind, p.scope())
                .into_iter()
                .filter(|f| unlicensed(*f))
            {
                entries.push(GatedConfigEntry {
                    feature,
                    owner_org: p.owner_org,
                    object_kind: "identity_provider",
                    object_id: p.id.to_string(),
                    summary: format!("{} provider `{}`", p.kind.name(), p.name),
                });
            }
            if p.kind == ProviderKind::Jwt && unlicensed(FeatureId::JwtKeyMapping) {
                let mappings = self
                    .repo
                    .list_jwt_key_mappings(p.id)
                    .await
                    .map_err(persistence)?;
                entries.extend(mappings.into_iter().map(|m| GatedConfigEntry {
                    feature: FeatureId::JwtKeyMapping,
                    owner_org: p.owner_org,
                    object_kind: "jwt_key_mapping",
                    object_id: m.id.to_string(),
                    summary: format!("claim `{}` of provider `{}`", m.claim_name, p.name),
                }));
            }
        }
        if unlicensed(FeatureId::ScopedIpAllowlist) {
            let rows = self.repo.load_directory().await.map_err(persistence)?;
            entries.extend(
                rows.orgs
                    .into_iter()
                    .filter(|o| org.is_none_or(|only| only == o.org))
                    .filter(|o| o.allowed_cidrs.as_ref().is_some_and(|c| !c.is_empty()))
                    .map(|o| GatedConfigEntry {
                        feature: FeatureId::ScopedIpAllowlist,
                        owner_org: Some(o.org),
                        object_kind: "organization",
                        object_id: o.org.to_string(),
                        summary: "organization IP allowlist".to_owned(),
                    }),
            );
        }
        Ok(entries)
    }
}

fn permit(actor: &Actor, action: Action, target: &Target) -> Result<(), IdentityError> {
    match authorize(&actor.subject, &action, target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(IdentityError::Forbidden),
    }
}

/// A missing row is `NotFound` only for an actor allowed to write providers everywhere; to anyone
/// else it is `Forbidden`, so lookups never reveal whether another tenant's id exists.
fn hide_missing(actor: &Actor, e: IdentityError) -> IdentityError {
    match e {
        IdentityError::NotFound
            if permit(
                actor,
                Action::Write(AdminResource::IdentityProviders),
                &provider_target(None),
            )
            .is_err() =>
        {
            IdentityError::Forbidden
        }
        other => other,
    }
}

/// The Target of a provider-bound resource, from the provider row's `owner_org`.
pub(super) fn provider_target(owner: Option<OrgId>) -> Target {
    Target {
        org: owner,
        provider_scope: Some(scope_of(owner)),
        ..Target::default()
    }
}

fn org_target(org: OrgId) -> Target {
    Target {
        org: Some(org),
        ..Target::default()
    }
}

pub(super) fn actor_user(actor: &Actor) -> Option<UserId> {
    match actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Some(user),
        Caller::Key {
            owner_user: None, ..
        }
        | Caller::External { user: None, .. }
        | Caller::MasterKey => None,
    }
}

fn require_name(name: &str) -> Result<(), IdentityError> {
    if name.trim().is_empty() {
        Err(IdentityError::Validation("name is empty".to_owned()))
    } else {
        Ok(())
    }
}

fn require_claim(name: &str, value: &str) -> Result<(), IdentityError> {
    if name.trim().is_empty() || value.is_empty() {
        Err(IdentityError::Validation(
            "claim name and value must not be empty".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn validate_match(m: &MappingMatch) -> Result<(), IdentityError> {
    let complete = match m {
        MappingMatch::Group(value) | MappingMatch::ScimGroup(value) => !value.is_empty(),
        MappingMatch::ClaimValue { claim, value } => !claim.is_empty() && !value.is_empty(),
    };
    if complete {
        Ok(())
    } else {
        Err(IdentityError::Validation(
            "a mapping match needs a non-empty value".to_owned(),
        ))
    }
}

fn destination(claim_name: &str, claim_value: &str, key: ApiKeyId) -> String {
    json!([claim_name, claim_value, key.to_string()]).to_string()
}

/// The idempotency slot of `request`: the digest covers the canonical JSON of the request, which
/// holds ids and settings but never secret values.
fn idempotency(
    actor: &Actor,
    idem_key: &str,
    request: &Value,
) -> Result<IdempotencyKey, IdentityError> {
    if idem_key.is_empty() || idem_key.len() > IDEMPOTENCY_KEY_MAX {
        return Err(IdentityError::Validation(format!(
            "`Idempotency-Key` must be 1 to {IDEMPOTENCY_KEY_MAX} bytes"
        )));
    }
    let canonical = serde_json::to_vec(request)
        .map_err(|_| IdentityError::Persistence("request does not encode".to_owned()))?;
    Ok(IdempotencyKey {
        principal_id: principal_id(actor),
        key: idem_key.to_owned(),
        request_sha256: Sha256::digest(canonical).into(),
    })
}

/// RFC 7386: an object member of `patch` replaces or merges into `target`'s, `null` removes it,
/// and anything that is not an object replaces `target`.
fn merge_patch(target: Value, patch: &Value) -> Value {
    let Value::Object(changes) = patch else {
        return patch.clone();
    };
    let mut merged: Map<String, Value> = match target {
        Value::Object(members) => members,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            Map::new()
        }
    };
    for (key, change) in changes {
        let current = merged.remove(key).unwrap_or(Value::Null);
        if !change.is_null() {
            merged.insert(key.clone(), merge_patch(current, change));
        }
    }
    Value::Object(merged)
}

/// What the HTTP layer needs from provider administration.
pub trait ProviderFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        draft: ProviderDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<IdentityProviderId, IdentityError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
        expected_version: u64,
        patch: ProviderPatch,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send;

    fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ProviderRow>, IdentityError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<ProviderRow, IdentityError>> + Send;

    fn create_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: MappingDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<RoleMappingId, IdentityError>> + Send;

    fn delete_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        id: RoleMappingId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send;

    fn list_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<MappingRow>, IdentityError>> + Send;

    fn create_jwt_key_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: JwtKeyMappingDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<JwtKeyMappingId, IdentityError>> + Send;

    fn update_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
        expected_version: u64,
        patch: JwtKeyMappingPatch,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send;

    fn delete_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send;

    fn list_jwt_key_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<JwtKeyMappingRow>, IdentityError>> + Send;

    fn auth_settings(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<(AuthSettings, u64), IdentityError>> + Send;

    fn patch_auth_settings(
        &self,
        actor: &Actor,
        expected_version: u64,
        patch: &Value,
        lockout: Option<LockoutCheck>,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send;

    fn auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgAuthPolicy, IdentityError>> + Send;

    fn put_auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
        policy: OrgAuthPolicy,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send;
}

impl<R, L, G> ProviderFlows for ProviderAdmin<R, L, G>
where
    R: IdentityRepo,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
    ProviderAdmin<R, L, G>: Send + Sync + 'static,
{
    fn create(
        &self,
        actor: &Actor,
        draft: ProviderDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<IdentityProviderId, IdentityError>> + Send {
        ProviderAdmin::create(self, actor, draft, idem_key)
    }

    fn update(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
        expected_version: u64,
        patch: ProviderPatch,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send {
        ProviderAdmin::update(self, actor, id, expected_version, patch)
    }

    fn delete(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send {
        ProviderAdmin::delete(self, actor, id)
    }

    fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ProviderRow>, IdentityError>> + Send {
        ProviderAdmin::list(self, actor, owner)
    }

    fn get(
        &self,
        actor: &Actor,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<ProviderRow, IdentityError>> + Send {
        ProviderAdmin::get(self, actor, id)
    }

    fn create_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: MappingDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<RoleMappingId, IdentityError>> + Send {
        ProviderAdmin::create_mapping(self, actor, provider, draft, idem_key)
    }

    fn delete_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        id: RoleMappingId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send {
        ProviderAdmin::delete_mapping(self, actor, provider, id)
    }

    fn list_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<MappingRow>, IdentityError>> + Send {
        ProviderAdmin::list_mappings(self, actor, provider)
    }

    fn create_jwt_key_mapping(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        draft: JwtKeyMappingDraft,
        idem_key: &str,
    ) -> impl Future<Output = Result<JwtKeyMappingId, IdentityError>> + Send {
        ProviderAdmin::create_jwt_key_mapping(self, actor, provider, draft, idem_key)
    }

    fn update_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
        expected_version: u64,
        patch: JwtKeyMappingPatch,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send {
        ProviderAdmin::update_jwt_key_mapping(self, actor, id, expected_version, patch)
    }

    fn delete_jwt_key_mapping(
        &self,
        actor: &Actor,
        id: JwtKeyMappingId,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send {
        ProviderAdmin::delete_jwt_key_mapping(self, actor, id)
    }

    fn list_jwt_key_mappings(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<JwtKeyMappingRow>, IdentityError>> + Send {
        ProviderAdmin::list_jwt_key_mappings(self, actor, provider)
    }

    fn auth_settings(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<(AuthSettings, u64), IdentityError>> + Send {
        ProviderAdmin::auth_settings(self, actor)
    }

    fn patch_auth_settings(
        &self,
        actor: &Actor,
        expected_version: u64,
        patch: &Value,
        lockout: Option<LockoutCheck>,
    ) -> impl Future<Output = Result<u64, IdentityError>> + Send {
        ProviderAdmin::patch_auth_settings(self, actor, expected_version, patch, lockout)
    }

    fn auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgAuthPolicy, IdentityError>> + Send {
        ProviderAdmin::auth_policy(self, actor, org)
    }

    fn put_auth_policy(
        &self,
        actor: &Actor,
        org: OrgId,
        policy: OrgAuthPolicy,
    ) -> impl Future<Output = Result<(), IdentityError>> + Send {
        ProviderAdmin::put_auth_policy(self, actor, org, policy)
    }
}

/// Both allowlists of the platform settings, the admin plane's and the login's, must keep the
/// calling client unless it confirmed the change.
fn guard_allowlists(
    before: &AuthSettings,
    after: &AuthSettings,
    check: LockoutCheck,
) -> Result<(), IdentityError> {
    let layers = |list: &Option<Vec<ipnet::IpNet>>| CidrLayers {
        platform: list.clone(),
        ..CidrLayers::default()
    };
    for (was, will_be) in [
        (&before.ip_allowlist, &after.ip_allowlist),
        (&before.login_ip_allowlist, &after.login_ip_allowlist),
    ] {
        guard_lockout(
            check.client_ip,
            &layers(was),
            &layers(will_be),
            check.confirmed,
        )
        .map_err(|risk| IdentityError::Lockout {
            client_ip: risk.client_ip,
            allowlist: risk.allowlist,
        })?;
    }
    Ok(())
}
