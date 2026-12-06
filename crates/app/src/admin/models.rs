//! Model groups and deployments for the management API (design §8.11.4, §6.3; plan P10 Task 16).
//!
//! A global group or deployment is the platform's, a private one its organization's. Every write
//! authorizes against the owner read from the row (D7), validates the document through its domain
//! type, bumps the owner's configuration revision and records its audit row in the same
//! transaction (the repository does the last two).

use std::collections::BTreeSet;
use std::fmt::Display;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::admission::models::{
    ModelGroupKind, WildcardPolicy, conflicting_patterns, validate_group_name,
};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{
    CredentialId, DeploymentId, EventId, ModelGroupId, OrgId, SubscriptionAccountId,
};
use litellm_domain::integrations::binding::origin_matches;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::router::lar1::validate_type as validate_lar1_type;
use litellm_domain::router::policy::{
    Endpoint, check_extra_endpoints, check_failed_job_billing, check_transcription_models,
    validate_deployment_tags,
    validate_upstream_model,
};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::admin::{
    DeploymentProbe, ListScope, ModelAdminRepo, ModelInfoSource, ModelPrices, ModelRepoError,
    ProbeError, ProviderDirectory,
};
pub use litellm_ports::admin::{GroupRecord, ModelInfo, ProbeSummary, ProviderEntry};
use litellm_ports::clock::IdGen;
pub use litellm_ports::config::DeploymentRow;
use litellm_ports::license::LicenseRepo;
use litellm_ports::platform::{AgentOutbound, NetworkScope, OutboundCall, OutboundFailure};
use litellm_ports::provider::{DeploymentView, ProviderId, ProviderRegistry};
use litellm_ports::tenancy::{Actor, TenancyRepo};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use url::Url;

use super::failure::{AdminFailure, FieldError};
use super::scope::failure as tenancy_failure;
use super::tenancy::{Tenancy, audit_entry};
use crate::license::{Gate, GatedObject, LicenseError};

/// How a repository error reaches the API; the cause of a persistence failure is logged here and
/// never leaves the process.
pub(crate) fn repo_failure(error: ModelRepoError) -> AdminFailure {
    match error {
        ModelRepoError::NotFound => AdminFailure::NotFound,
        ModelRepoError::VersionConflict => AdminFailure::VersionConflict,
        ModelRepoError::NameTaken => field("name", "the name is already used"),
        ModelRepoError::Invalid => field("body", "a value violates a constraint"),
        other @ (ModelRepoError::Corrupt(_) | ModelRepoError::Persistence(_)) => {
            tracing::error!(error = %other, "a model, deployment or credential read or write failed");
            AdminFailure::Persistence
        }
    }
}

pub(crate) fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// The failures a document check collects before answering.
#[derive(Default)]
pub(crate) struct Fields(Vec<FieldError>);

impl Fields {
    pub(crate) fn check<E: Display>(&mut self, path: &str, result: Result<(), E>) {
        if let Err(error) = result {
            self.0.push(FieldError {
                path: path.to_owned(),
                reason: error.to_string(),
            });
        }
    }

    pub(crate) fn fail(&mut self, path: &str, reason: &str) {
        self.0.push(FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        });
    }

    pub(crate) fn finish(self) -> Result<(), AdminFailure> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(AdminFailure::Validation { fields: self.0 })
        }
    }
}

fn target_of(owner: Option<OrgId>) -> Target {
    Target {
        org: owner,
        ..Target::default()
    }
}

pub(crate) fn allowed(actor: &Actor, action: Action, owner: Option<OrgId>) -> bool {
    matches!(
        authorize(&actor.subject, &action, &target_of(owner)),
        Decision::Allow
    )
}

/// A missing row is `NotFound` only to a caller who may write `resource` everywhere; to anyone
/// else it looks like a row they may not write (D3).
pub(crate) fn missing_write(actor: &Actor, resource: AdminResource) -> AdminFailure {
    if allowed(actor, Action::Write(resource), None) {
        AdminFailure::NotFound
    } else {
        AdminFailure::Forbidden
    }
}

/// The rows a caller may list of `resource`, as a repository scope; `None` lists nothing.
pub(crate) fn list_scope(actor: &Actor, resource: AdminResource) -> Option<ListScope> {
    match visible_scope(&actor.subject, resource) {
        VisibleScope::Platform => Some(ListScope::All),
        VisibleScope::Orgs(orgs) => Some(ListScope::Orgs(orgs.into_iter().collect())),
        VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
            Some(ListScope::Orgs(orgs.into_iter().collect()))
        }
        VisibleScope::Scoped { .. }
        | VisibleScope::Teams(_)
        | VisibleScope::Projects(_)
        | VisibleScope::Own { .. }
        | VisibleScope::Nothing => None,
    }
}

/// A new model group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupDraft {
    /// `None`: a global group.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub aliases: Vec<String>,
    pub kind: ModelGroupKind,
    pub admission: GroupAdmission,
    pub wildcard: Option<WildcardPolicy>,
    pub public: bool,
}

/// The fields of a group a write may change; an absent field stays as it is.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GroupPatch {
    pub name: Option<String>,
    pub aliases: Option<Vec<String>>,
    /// Must equal the group's kind: a group never changes kind.
    pub kind: Option<ModelGroupKind>,
    pub public: Option<bool>,
    pub admission: Option<GroupAdmission>,
    pub wildcard: Option<WildcardPolicy>,
}

/// A new deployment; its owner is its group's.
#[derive(Debug, Clone, PartialEq)]
pub struct DeploymentDraft {
    pub group: ModelGroupId,
    pub provider: String,
    pub endpoint: Endpoint,
    pub upstream_model: String,
    pub protocol: Option<String>,
    pub weight: u32,
    pub region: Option<String>,
    pub tags: Vec<String>,
    pub params: litellm_domain::router::policy::DeploymentParams,
    pub credential: Option<CredentialId>,
    pub enabled: bool,
    pub rpm: Option<u64>,
    pub tpm: Option<u64>,
    pub ptu_count: Option<u32>,
    pub cost_per_ptu_per_hour: Option<Decimal>,
    pub lar1_type: Option<String>,
}

/// The fields of a deployment a write may change; an absent field stays as it is, and the nested
/// `Option` of a nullable field says whether to clear it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeploymentPatch {
    pub provider: Option<String>,
    pub endpoint: Option<Endpoint>,
    pub upstream_model: Option<String>,
    pub protocol: Option<Option<String>>,
    pub weight: Option<u32>,
    pub region: Option<Option<String>>,
    pub tags: Option<Vec<String>>,
    pub params: Option<litellm_domain::router::policy::DeploymentParams>,
    pub credential: Option<Option<CredentialId>>,
    pub rpm: Option<Option<u64>>,
    pub tpm: Option<Option<u64>>,
    pub ptu_count: Option<Option<u32>>,
    pub cost_per_ptu_per_hour: Option<Option<Decimal>>,
    /// The subscription account that covers the deployment's calls (§8.23.20); `Some(None)`
    /// ends the coverage.
    pub subscription_account: Option<Option<SubscriptionAccountId>>,
    pub lar1_type: Option<Option<String>>,
}

/// What a connection check is run against.
#[derive(Debug, Clone)]
pub enum ProbeTarget {
    Saved(DeploymentId),
    /// A definition that is not saved: its owner, provider and address, and the secret it would
    /// use.
    Draft {
        owner_org: Option<OrgId>,
        provider: String,
        endpoint: Endpoint,
        credential_secret: Option<SecretValue>,
    },
}

/// Group and deployment management.
pub struct ModelsAdmin<R, TR: TenancyRepo, G: IdGen, L> {
    repo: R,
    tenancy: Tenancy<TR, G>,
    gate: Gate<L, G>,
    ids: G,
    providers: Arc<dyn ProviderDirectory>,
    prices: Arc<dyn ModelPrices>,
    probe: Arc<dyn DeploymentProbe>,
    info: Option<Arc<dyn ModelInfoSource>>,
}

impl<R, TR, G, L> ModelsAdmin<R, TR, G, L>
where
    R: ModelAdminRepo,
    TR: TenancyRepo,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    pub fn new(
        repo: R,
        tenancy: Tenancy<TR, G>,
        gate: Gate<L, G>,
        ids: G,
        providers: Arc<dyn ProviderDirectory>,
        prices: Arc<dyn ModelPrices>,
        probe: Arc<dyn DeploymentProbe>,
    ) -> Self {
        Self {
            repo,
            tenancy,
            gate,
            ids,
            providers,
            prices,
            probe,
            info: None,
        }
    }

    /// Lets group reads carry the catalog's price and capability fields.
    pub fn with_info(mut self, info: Arc<dyn ModelInfoSource>) -> Self {
        self.info = Some(info);
        self
    }

    /// The catalog's price and capability fields of an exact group: those of its first deployment
    /// by id. The caller has read the group; wildcard groups name no single model.
    pub async fn group_info(&self, group: &GroupRecord) -> Result<Option<ModelInfo>, AdminFailure> {
        let Some(source) = &self.info else {
            return Ok(None);
        };
        if group.kind != ModelGroupKind::Exact {
            return Ok(None);
        }
        let first = self
            .repo
            .deployments(&ListScope::All, Some(group.id), None, 1)
            .await
            .map_err(repo_failure)?;
        Ok(first
            .first()
            .and_then(|d| source.info(group.owner_org, &d.provider, &d.upstream_model)))
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    /// The group, for a caller who may read the groups of its owner; anyone else sees no group.
    async fn readable_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<GroupRecord, AdminFailure> {
        let group = self
            .repo
            .group(id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)?;
        if allowed(
            actor,
            Action::Read(AdminResource::ModelGroups),
            group.owner_org,
        ) {
            Ok(group)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The group, for a caller who may write the groups of its owner; a missing or foreign group
    /// is refused the same way (D3).
    async fn writable_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<GroupRecord, AdminFailure> {
        let group = self
            .repo
            .group(id)
            .await
            .map_err(repo_failure)?
            .ok_or_else(|| missing_write(actor, AdminResource::ModelGroups))?;
        if allowed(
            actor,
            Action::Write(AdminResource::ModelGroups),
            group.owner_org,
        ) {
            Ok(group)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    pub async fn get_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<GroupRecord, AdminFailure> {
        self.readable_group(actor, id).await
    }

    pub async fn list_groups(
        &self,
        actor: &Actor,
        after: Option<ModelGroupId>,
        limit: u32,
    ) -> Result<Vec<GroupRecord>, AdminFailure> {
        let Some(scope) = list_scope(actor, AdminResource::ModelGroups) else {
            return Ok(Vec::new());
        };
        self.repo
            .groups(&scope, after, limit)
            .await
            .map_err(repo_failure)
    }

    pub async fn create_group(
        &self,
        actor: &Actor,
        draft: GroupDraft,
    ) -> Result<GroupRecord, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::ModelGroups),
            draft.owner_org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        let group = GroupRecord {
            id: ModelGroupId::new(self.ids.ulid()),
            owner_org: draft.owner_org,
            name: draft.name,
            aliases: draft.aliases,
            kind: draft.kind,
            router_profile_id: None,
            admission: draft.admission,
            routing: litellm_domain::router::policy::RoutingPolicy::default(),
            cache: litellm_domain::cache::CachePolicy::default(),
            wildcard: draft.wildcard,
            public: draft.public,
            version: 1,
        };
        self.check_group(&group, None).await?;
        self.gate_admission(actor, &group, None).await?;
        self.repo
            .insert_group(&self.audit(actor), &group)
            .await
            .map_err(repo_failure)?;
        Ok(group)
    }

    pub async fn update_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        patch: GroupPatch,
    ) -> Result<GroupRecord, AdminFailure> {
        let current = self.writable_group(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let mut next = current.clone();
        if let Some(kind) = patch.kind
            && kind != current.kind
        {
            return Err(field("kind", "a model group never changes kind"));
        }
        if let Some(name) = patch.name {
            next.name = name;
        }
        if let Some(aliases) = patch.aliases {
            next.aliases = aliases;
        }
        if let Some(public) = patch.public {
            next.public = public;
        }
        if let Some(admission) = patch.admission {
            next.admission = admission;
        }
        if let Some(wildcard) = patch.wildcard {
            next.wildcard = Some(wildcard);
        }
        self.check_group(&next, Some(current.id)).await?;
        self.gate_admission(actor, &next, Some(&current)).await?;
        next.version = self
            .repo
            .update_group(
                &self.audit(actor),
                &next,
                expected_version,
                "model_group.update",
            )
            .await
            .map_err(repo_failure)?;
        Ok(next)
    }

    /// Deletes a group with its deployments. A group another group falls back to is refused: the
    /// chain would name nothing.
    pub async fn delete_group(&self, actor: &Actor, id: ModelGroupId) -> Result<(), AdminFailure> {
        self.writable_group(actor, id).await?;
        let referrers = self
            .repo
            .fallback_referrers(id)
            .await
            .map_err(repo_failure)?;
        if !referrers.is_empty() {
            return Err(AdminFailure::CascadeConflict {
                kind: "fallback".to_owned(),
                count: referrers.len() as u64,
            });
        }
        self.tenancy
            .delete_model_group(actor, id)
            .await
            .map(|_| ())
            .map_err(tenancy_failure)
    }

    /// The document rules of a group: its name for its kind, its aliases, its wildcard policy, and
    /// that no other group of the owner answers to the same name.
    async fn check_group(
        &self,
        group: &GroupRecord,
        existing: Option<ModelGroupId>,
    ) -> Result<(), AdminFailure> {
        let mut fields = Fields::default();
        if group.kind == ModelGroupKind::SmartRouter {
            fields.fail(
                "kind",
                "smart router groups are managed through router profiles",
            );
        } else {
            fields.check("name", validate_group_name(group.kind, &group.name));
        }
        if group.name.trim().is_empty() {
            fields.fail("name", "the name is empty");
        }
        let mut seen = BTreeSet::from([group.name.as_str()]);
        for alias in &group.aliases {
            if alias.trim().is_empty() || alias.contains('*') {
                fields.fail("aliases", "an alias is empty or contains `*`");
            } else if !seen.insert(alias.as_str()) {
                fields.fail("aliases", "an alias repeats the name or another alias");
            }
        }
        match (&group.wildcard, group.kind) {
            (Some(policy), ModelGroupKind::Wildcard) => fields.check("wildcard", policy.validate()),
            (None, ModelGroupKind::Wildcard) => {
                fields.fail("wildcard", "a wildcard group needs its policy")
            }
            (Some(_), _) => fields.fail("wildcard", "only a wildcard group has a wildcard policy"),
            (None, _) => {}
        }
        if group.public && group.owner_org.is_some() {
            fields.fail(
                "public",
                "a private group cannot be listed in the public hub",
            );
        }
        fields.check("routing", group.routing.validate());
        let names: Vec<String> = std::iter::once(group.name.clone())
            .chain(group.aliases.iter().cloned())
            .collect();
        let taken = self
            .repo
            .name_taken(group.owner_org, &names, existing)
            .await
            .map_err(repo_failure)?;
        if taken {
            fields.fail(
                "name",
                "the name or an alias is already used by another group",
            );
        }
        if group.kind == ModelGroupKind::Wildcard {
            for (other, pattern) in self
                .repo
                .wildcard_names(group.owner_org)
                .await
                .map_err(repo_failure)?
            {
                if Some(other) != existing && conflicting_patterns(&pattern, &group.name) {
                    fields.fail("name", "another wildcard group has the same literal prefix");
                }
            }
        }
        fields.finish()
    }

    /// Priority reservation is a licensed feature: a first or wider reservation is refused
    /// without the license, narrowing and removing pass (design §8.17, P6 D25).
    async fn gate_admission(
        &self,
        actor: &Actor,
        group: &GroupRecord,
        before: Option<&GroupRecord>,
    ) -> Result<(), AdminFailure> {
        let before = before.and_then(|g| reservation(&g.admission));
        let after = reservation(&group.admission);
        let object = GatedObject {
            kind: "model_group",
            id: group.id.to_string(),
            org: group.owner_org,
        };
        self.gate
            .check_write(
                actor,
                FeatureId::PriorityReservation,
                before.as_ref(),
                after.as_ref(),
                &object,
            )
            .await
            .map(|_| ())
            .map_err(|error| match error {
                LicenseError::LicenseRequired { feature } => AdminFailure::LicenseRequired {
                    feature: feature.id().to_owned(),
                },
                other => {
                    tracing::error!(error = %other, "the license gate failed");
                    AdminFailure::Persistence
                }
            })
    }

    async fn readable_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<DeploymentRow, AdminFailure> {
        let row = self
            .repo
            .deployment(id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)?;
        if allowed(
            actor,
            Action::Read(AdminResource::Deployments),
            row.owner_org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    async fn writable_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<DeploymentRow, AdminFailure> {
        let row = self
            .repo
            .deployment(id)
            .await
            .map_err(repo_failure)?
            .ok_or_else(|| missing_write(actor, AdminResource::Deployments))?;
        if allowed(
            actor,
            Action::Write(AdminResource::Deployments),
            row.owner_org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    pub async fn get_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<DeploymentRow, AdminFailure> {
        self.readable_deployment(actor, id).await
    }

    pub async fn list_deployments(
        &self,
        actor: &Actor,
        group: Option<ModelGroupId>,
        after: Option<DeploymentId>,
        limit: u32,
    ) -> Result<Vec<DeploymentRow>, AdminFailure> {
        let Some(scope) = list_scope(actor, AdminResource::Deployments) else {
            return Ok(Vec::new());
        };
        self.repo
            .deployments(&scope, group, after, limit)
            .await
            .map_err(repo_failure)
    }

    pub async fn create_deployment(
        &self,
        actor: &Actor,
        draft: DeploymentDraft,
    ) -> Result<DeploymentRow, AdminFailure> {
        let group = self
            .writable_group_for_deployment(actor, draft.group)
            .await?;
        let row = self.row_of(
            &draft,
            group.owner_org,
            DeploymentId::new(self.ids.ulid()),
            1,
        );
        self.check_deployment(&row, &group).await?;
        self.repo
            .insert_deployment(&self.audit(actor), &row)
            .await
            .map_err(repo_failure)?;
        Ok(row)
    }

    /// The group a deployment is created in: the caller must be able to write deployments of the
    /// group's owner. A missing group looks like one the caller may not write.
    async fn writable_group_for_deployment(
        &self,
        actor: &Actor,
        group: ModelGroupId,
    ) -> Result<GroupRecord, AdminFailure> {
        let group = self
            .repo
            .group(group)
            .await
            .map_err(repo_failure)?
            .ok_or_else(|| missing_write(actor, AdminResource::Deployments))?;
        if allowed(
            actor,
            Action::Write(AdminResource::Deployments),
            group.owner_org,
        ) {
            Ok(group)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    fn row_of(
        &self,
        draft: &DeploymentDraft,
        owner_org: Option<OrgId>,
        id: DeploymentId,
        version: u64,
    ) -> DeploymentRow {
        DeploymentRow {
            id,
            model_group_id: draft.group,
            owner_org,
            provider: self
                .providers
                .canonical(&draft.provider)
                .unwrap_or_else(|| draft.provider.clone()),
            endpoint: draft.endpoint.clone(),
            upstream_model: draft.upstream_model.clone(),
            protocol: draft.protocol.clone(),
            weight: draft.weight,
            region: draft.region.clone(),
            tags: draft.tags.clone(),
            params: draft.params.clone(),
            credential_id: draft.credential,
            enabled: draft.enabled,
            version,
            rpm: draft.rpm,
            tpm: draft.tpm,
            ptu_count: draft.ptu_count,
            cost_per_ptu_per_hour: draft.cost_per_ptu_per_hour,
            subscription_account: None,
            lar1_type: draft.lar1_type.clone(),
        }
    }

    pub async fn update_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: u64,
        patch: DeploymentPatch,
    ) -> Result<DeploymentRow, AdminFailure> {
        let current = self.writable_deployment(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let group = self
            .repo
            .group(current.model_group_id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)?;
        let mut next = current.clone();
        if let Some(provider) = patch.provider {
            next.provider = self.providers.canonical(&provider).unwrap_or(provider);
        }
        if let Some(endpoint) = patch.endpoint {
            next.endpoint = endpoint;
        }
        if let Some(model) = patch.upstream_model {
            next.upstream_model = model;
        }
        if let Some(protocol) = patch.protocol {
            next.protocol = protocol;
        }
        if let Some(weight) = patch.weight {
            next.weight = weight;
        }
        if let Some(region) = patch.region {
            next.region = region;
        }
        if let Some(tags) = patch.tags {
            next.tags = tags;
        }
        if let Some(params) = patch.params {
            next.params = params;
        }
        if let Some(credential) = patch.credential {
            next.credential_id = credential;
        }
        if let Some(rpm) = patch.rpm {
            next.rpm = rpm;
        }
        if let Some(tpm) = patch.tpm {
            next.tpm = tpm;
        }
        if let Some(ptu) = patch.ptu_count {
            next.ptu_count = ptu;
        }
        if let Some(cost) = patch.cost_per_ptu_per_hour {
            next.cost_per_ptu_per_hour = cost;
        }
        if let Some(account) = patch.subscription_account {
            self.check_subscription_account(account, next.owner_org)
                .await?;
            next.subscription_account = account;
        }
        if let Some(lar1_type) = patch.lar1_type {
            next.lar1_type = lar1_type;
        }
        self.check_deployment(&next, &group).await?;
        next.version = self
            .repo
            .update_deployment(
                &self.audit(actor),
                &next,
                expected_version,
                "deployment.update",
            )
            .await
            .map_err(repo_failure)?;
        Ok(next)
    }

    /// Enables or disables a deployment; without `expected_version` the version just read is the
    /// one compared.
    pub async fn set_enabled(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
        enabled: bool,
    ) -> Result<DeploymentRow, AdminFailure> {
        let current = self.writable_deployment(actor, id).await?;
        let version = expected_version.unwrap_or(current.version);
        if current.version != version {
            return Err(AdminFailure::VersionConflict);
        }
        let mut next = current;
        next.enabled = enabled;
        let action = if enabled {
            "deployment.enable"
        } else {
            "deployment.disable"
        };
        next.version = self
            .repo
            .update_deployment(&self.audit(actor), &next, version, action)
            .await
            .map_err(repo_failure)?;
        Ok(next)
    }

    pub async fn delete_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.writable_deployment(actor, id).await?;
        let version = expected_version.unwrap_or(current.version);
        self.repo
            .delete_deployment(&self.audit(actor), id, version)
            .await
            .map_err(repo_failure)
    }

    /// Checks that a deployment can be reached. The draft of a deployment that is not saved is
    /// validated like a write first: an organization's private address is refused before any
    /// connection is made, and the probe itself goes through the same outbound policy as runtime.
    pub async fn test_connection(
        &self,
        actor: &Actor,
        target: ProbeTarget,
    ) -> Result<ProbeSummary, AdminFailure> {
        let (row, secret) = match target {
            ProbeTarget::Saved(id) => (self.writable_deployment(actor, id).await?, None),
            ProbeTarget::Draft {
                owner_org,
                provider,
                endpoint,
                credential_secret,
            } => {
                if !allowed(actor, Action::Write(AdminResource::Deployments), owner_org) {
                    return Err(AdminFailure::Forbidden);
                }
                let draft = DeploymentDraft {
                    group: ModelGroupId::new(self.ids.ulid()),
                    provider,
                    endpoint,
                    upstream_model: "probe".to_owned(),
                    protocol: None,
                    weight: 1,
                    region: None,
                    tags: Vec::new(),
                    params: litellm_domain::router::policy::DeploymentParams::default(),
                    credential: None,
                    enabled: true,
                    rpm: None,
                    tpm: None,
                    ptu_count: None,
                    cost_per_ptu_per_hour: None,
                    lar1_type: None,
                };
                let row = self.row_of(&draft, owner_org, DeploymentId::new(self.ids.ulid()), 1);
                let mut fields = Fields::default();
                fields.check("endpoint", row.endpoint.validate(owner_org.is_none()));
                fields.finish()?;
                (row, credential_secret)
            }
        };
        self.probe
            .probe(&row, secret.as_ref())
            .await
            .map_err(|error| match error {
                ProbeError::Refused => {
                    field("endpoint", "the address is refused by the outbound policy")
                }
                ProbeError::NoAddress => {
                    field("endpoint", "the deployment has no address to check")
                }
                ProbeError::Unreachable | ProbeError::Timeout => AdminFailure::Persistence,
            })
    }

    pub fn providers(&self) -> Vec<ProviderEntry> {
        self.providers.providers()
    }

    /// A subscription account may cover only the deployments of its own owner: an account of
    /// another organization, or a gateway-wide one for an organization's deployment, would mark
    /// calls as covered by a fee their owner does not pay (there is no usability rule for
    /// accounts, so the match is exact and fails closed).
    async fn check_subscription_account(
        &self,
        account: Option<SubscriptionAccountId>,
        deployment_owner: Option<OrgId>,
    ) -> Result<(), AdminFailure> {
        let Some(account) = account else {
            return Ok(());
        };
        let owner = self
            .repo
            .subscription_account_owner(account)
            .await
            .map_err(repo_failure)?;
        match owner {
            Some(owner) if owner == deployment_owner => Ok(()),
            _ => Err(field(
                "subscription_account_id",
                "the account does not exist or belongs to another owner",
            )),
        }
    }

    /// The document rules of a deployment against its group.
    async fn check_deployment(
        &self,
        d: &DeploymentRow,
        group: &GroupRecord,
    ) -> Result<(), AdminFailure> {
        let mut fields = Fields::default();
        if self.providers.canonical(&d.provider).is_none() {
            fields.fail("provider", "no adapter answers to this provider");
        }
        fields.check("endpoint", d.endpoint.validate(d.owner_org.is_none()));
        fields.check(
            "upstream_model",
            validate_upstream_model(group.kind, &d.upstream_model),
        );
        fields.check("tags", validate_deployment_tags(&d.tags));
        if let Some(lar1_type) = &d.lar1_type {
            fields.check("lar1_type", validate_lar1_type(lar1_type));
        }
        fields.check("params", d.params.validate());
        fields.check(
            "params.extra_endpoints",
            check_extra_endpoints(&d.params, &|family| {
                self.prices
                    .priced(d.owner_org, &d.provider, &d.upstream_model, family)
            }),
        );
        fields.check(
            "params.realtime_transcription_models",
            check_transcription_models(&d.params, &|model| {
                self.prices
                    .priced(d.owner_org, &d.provider, model, EndpointFamily::Audio)
            }),
        );
        let serves_video = if group.kind == ModelGroupKind::Wildcard {
            self.providers.serves_video(d)
        } else {
            self.prices.priced(
                d.owner_org,
                &d.provider,
                &d.upstream_model,
                EndpointFamily::Video,
            )
        };
        fields.check(
            "params.failed_job_billing",
            check_failed_job_billing(&d.params, serves_video),
        );
        if let (Some(batch), Some(adapter)) = (
            d.params.embeddings_max_batch,
            self.providers.adapter_max_batch(d),
        ) && batch.get() > adapter
        {
            fields.fail(
                "params.embeddings_max_batch",
                "the batch size exceeds what the adapter takes",
            );
        }
        for (path, value) in [
            ("rpm", d.rpm),
            ("tpm", d.tpm),
            ("ptu_count", d.ptu_count.map(u64::from)),
        ] {
            if value == Some(0) {
                fields.fail(path, "must be greater than zero");
            }
        }
        if d.cost_per_ptu_per_hour.is_some_and(|c| c < Decimal::ZERO) {
            fields.fail("cost_per_ptu_per_hour", "must not be negative");
        }
        if let Some(credential) = d.credential_id {
            self.check_credential(&mut fields, d, credential).await?;
        }
        fields.finish()
    }

    /// A deployment may use a credential of its own owner only (a private deployment never a
    /// global or another organization's credential), within the provider and origins the
    /// credential is bound to.
    async fn check_credential(
        &self,
        fields: &mut Fields,
        d: &DeploymentRow,
        credential: CredentialId,
    ) -> Result<(), AdminFailure> {
        let Some(binding) = self
            .repo
            .credential_binding(credential)
            .await
            .map_err(repo_failure)?
        else {
            fields.fail("credential_id", "the credential does not exist");
            return Ok(());
        };
        if binding.owner_org != d.owner_org {
            fields.fail(
                "credential_id",
                "the credential is not available to this deployment",
            );
            return Ok(());
        }
        if let Some(bound) = &binding.allowed_provider {
            let bound = self
                .providers
                .canonical(bound)
                .unwrap_or_else(|| bound.clone());
            if bound != d.provider {
                fields.fail(
                    "credential_id",
                    "the credential is bound to another provider",
                );
            }
        }
        if !binding.allowed_origins.is_empty() {
            let inside = match &d.endpoint {
                Endpoint::Url { base_url } => binding
                    .allowed_origins
                    .iter()
                    .any(|entry| origin_matches(entry, base_url)),
                Endpoint::K8sService(_) => false,
            };
            if !inside {
                fields.fail(
                    "credential_id",
                    "the endpoint is outside the origins the credential allows",
                );
            }
        }
        Ok(())
    }
}

/// The reservation a group's admission makes, as the gate compares it: one name per reserved
/// class and share; `None` for no reservation.
fn reservation(admission: &GroupAdmission) -> Option<GatedConfig> {
    if admission.priority_reservation.is_empty() {
        return None;
    }
    Some(GatedConfig::Names(
        admission
            .priority_reservation
            .iter()
            .map(|(class, share)| format!("{class}={share}"))
            .collect(),
    ))
}

/// What the HTTP layer needs from group and deployment management.
pub trait ModelsFlows: Send + Sync + 'static {
    fn get_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<GroupRecord, AdminFailure>> + Send;
    fn list_groups(
        &self,
        actor: &Actor,
        after: Option<ModelGroupId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<GroupRecord>, AdminFailure>> + Send;
    fn create_group(
        &self,
        actor: &Actor,
        draft: GroupDraft,
    ) -> impl Future<Output = Result<GroupRecord, AdminFailure>> + Send;
    fn update_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        patch: GroupPatch,
    ) -> impl Future<Output = Result<GroupRecord, AdminFailure>> + Send;
    fn delete_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
    fn get_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> impl Future<Output = Result<DeploymentRow, AdminFailure>> + Send;
    fn list_deployments(
        &self,
        actor: &Actor,
        group: Option<ModelGroupId>,
        after: Option<DeploymentId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<DeploymentRow>, AdminFailure>> + Send;
    fn create_deployment(
        &self,
        actor: &Actor,
        draft: DeploymentDraft,
    ) -> impl Future<Output = Result<DeploymentRow, AdminFailure>> + Send;
    fn update_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: u64,
        patch: DeploymentPatch,
    ) -> impl Future<Output = Result<DeploymentRow, AdminFailure>> + Send;
    fn set_enabled(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
        enabled: bool,
    ) -> impl Future<Output = Result<DeploymentRow, AdminFailure>> + Send;
    fn delete_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
    fn test_connection(
        &self,
        actor: &Actor,
        target: ProbeTarget,
    ) -> impl Future<Output = Result<ProbeSummary, AdminFailure>> + Send;
    fn providers(&self) -> Vec<ProviderEntry>;
    fn group_info(
        &self,
        group: &GroupRecord,
    ) -> impl Future<Output = Result<Option<ModelInfo>, AdminFailure>> + Send;
}

impl<R, TR, G, L> ModelsFlows for ModelsAdmin<R, TR, G, L>
where
    R: ModelAdminRepo + 'static,
    TR: TenancyRepo + 'static,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    async fn get_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<GroupRecord, AdminFailure> {
        ModelsAdmin::get_group(self, actor, id).await
    }

    async fn list_groups(
        &self,
        actor: &Actor,
        after: Option<ModelGroupId>,
        limit: u32,
    ) -> Result<Vec<GroupRecord>, AdminFailure> {
        ModelsAdmin::list_groups(self, actor, after, limit).await
    }

    async fn create_group(
        &self,
        actor: &Actor,
        draft: GroupDraft,
    ) -> Result<GroupRecord, AdminFailure> {
        ModelsAdmin::create_group(self, actor, draft).await
    }

    async fn update_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
        expected_version: u64,
        patch: GroupPatch,
    ) -> Result<GroupRecord, AdminFailure> {
        ModelsAdmin::update_group(self, actor, id, expected_version, patch).await
    }

    async fn delete_group(&self, actor: &Actor, id: ModelGroupId) -> Result<(), AdminFailure> {
        ModelsAdmin::delete_group(self, actor, id).await
    }

    async fn get_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<DeploymentRow, AdminFailure> {
        ModelsAdmin::get_deployment(self, actor, id).await
    }

    async fn list_deployments(
        &self,
        actor: &Actor,
        group: Option<ModelGroupId>,
        after: Option<DeploymentId>,
        limit: u32,
    ) -> Result<Vec<DeploymentRow>, AdminFailure> {
        ModelsAdmin::list_deployments(self, actor, group, after, limit).await
    }

    async fn create_deployment(
        &self,
        actor: &Actor,
        draft: DeploymentDraft,
    ) -> Result<DeploymentRow, AdminFailure> {
        ModelsAdmin::create_deployment(self, actor, draft).await
    }

    async fn update_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: u64,
        patch: DeploymentPatch,
    ) -> Result<DeploymentRow, AdminFailure> {
        ModelsAdmin::update_deployment(self, actor, id, expected_version, patch).await
    }

    async fn set_enabled(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
        enabled: bool,
    ) -> Result<DeploymentRow, AdminFailure> {
        ModelsAdmin::set_enabled(self, actor, id, expected_version, enabled).await
    }

    async fn delete_deployment(
        &self,
        actor: &Actor,
        id: DeploymentId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        ModelsAdmin::delete_deployment(self, actor, id, expected_version).await
    }

    async fn test_connection(
        &self,
        actor: &Actor,
        target: ProbeTarget,
    ) -> Result<ProbeSummary, AdminFailure> {
        ModelsAdmin::test_connection(self, actor, target).await
    }

    fn providers(&self) -> Vec<ProviderEntry> {
        ModelsAdmin::providers(self)
    }

    async fn group_info(&self, group: &GroupRecord) -> Result<Option<ModelInfo>, AdminFailure> {
        ModelsAdmin::group_info(self, group).await
    }
}

/// The adapters of the registry as the management API sees them.
pub struct RegistryDirectory {
    registry: Arc<ProviderRegistry>,
    /// Alias name to the provider it stands for.
    aliases: std::collections::BTreeMap<String, ProviderId>,
}

impl RegistryDirectory {
    pub fn new(
        registry: Arc<ProviderRegistry>,
        aliases: std::collections::BTreeMap<String, ProviderId>,
    ) -> RegistryDirectory {
        RegistryDirectory { registry, aliases }
    }
}

impl ProviderDirectory for RegistryDirectory {
    fn canonical(&self, name: &str) -> Option<String> {
        let id = ProviderId(name.to_owned());
        if self.registry.get(&id).is_some() {
            return Some(name.to_owned());
        }
        self.aliases
            .get(name)
            .filter(|target| self.registry.get(target).is_some())
            .map(|target| target.0.clone())
    }

    fn adapter_max_batch(&self, deployment: &DeploymentRow) -> Option<u32> {
        let ports = self
            .registry
            .get(&ProviderId(deployment.provider.clone()))?;
        ports.embeddings.as_ref()?;
        let base = match &deployment.endpoint {
            Endpoint::Url { base_url } => base_url.clone(),
            Endpoint::K8sService(_) => Url::parse("http://k8s-service.invalid/").ok()?,
        };
        let view = DeploymentView {
            row: deployment,
            captured_model: None,
            base_url: &base,
            provider_params: &deployment.params.provider,
            flags: None,
        };
        ports.provider().capabilities(&view).max_batch
    }

    fn serves_video(&self, deployment: &DeploymentRow) -> bool {
        self.registry
            .get(&ProviderId(deployment.provider.clone()))
            .is_some_and(|ports| ports.families.video.is_some())
    }

    fn providers(&self) -> Vec<ProviderEntry> {
        self.registry
            .ids()
            .map(|id| ProviderEntry {
                id: id.0.clone(),
                aliases: self
                    .aliases
                    .iter()
                    .filter(|(_, target)| *target == id)
                    .map(|(name, _)| name.clone())
                    .collect(),
            })
            .collect()
    }
}

/// How long a connection check waits for an answer.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// The head of the answer read; the check only needs the status.
const PROBE_BODY_BYTES: usize = 1024;

/// Checks that the base address of a deployment answers. It sends no credential and no model
/// call: the address is administrator-supplied, so nothing of the gateway's goes to it, and a
/// redirect is an answer, never followed. An organization's deployment is checked under the
/// public-only outbound policy, a global one may reach the networks the platform allows.
pub struct ReachabilityProbe<O> {
    outbound: Arc<O>,
}

impl<O: AgentOutbound> ReachabilityProbe<O> {
    pub fn new(outbound: Arc<O>) -> ReachabilityProbe<O> {
        ReachabilityProbe { outbound }
    }
}

impl<O: AgentOutbound + 'static> DeploymentProbe for ReachabilityProbe<O> {
    fn probe(
        &self,
        deployment: &DeploymentRow,
        _draft_credential: Option<&SecretValue>,
    ) -> BoxFuture<'_, Result<ProbeSummary, ProbeError>> {
        let url = match &deployment.endpoint {
            Endpoint::Url { base_url } => Some(base_url.clone()),
            Endpoint::K8sService(_) => None,
        };
        let network = if deployment.owner_org.is_some() {
            NetworkScope::PublicOnly
        } else {
            NetworkScope::PrivateAllowed
        };
        Box::pin(async move {
            let url = url.ok_or(ProbeError::NoAddress)?;
            let call = OutboundCall {
                method: http::Method::GET,
                url,
                headers: Vec::new(),
                body: None,
                timeout: PROBE_TIMEOUT,
                max_body_bytes: PROBE_BODY_BYTES,
                network,
            };
            let started = Instant::now();
            let reply = self
                .outbound
                .send(&call)
                .await
                .map_err(|failure| match failure {
                    OutboundFailure::Refused => ProbeError::Refused,
                    OutboundFailure::Unreachable => ProbeError::Unreachable,
                    OutboundFailure::Timeout => ProbeError::Timeout,
                })?;
            Ok(ProbeSummary {
                reachable: true,
                status: Some(reply.status),
                latency_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            })
        })
    }
}

/// Whether `prices` holds a rate for the metered units a call on `family` bills. A family that
/// bills no unit of its own (files, batches, threads, passthrough) needs no price.
pub fn family_priced(
    prices: &litellm_domain::cost::price::Prices,
    family: litellm_domain::usage::detail::EndpointFamily,
) -> bool {
    use litellm_domain::cost::meter::{Feature, InputUnit, Meter, OutputUnit, TokenKind};
    use litellm_domain::usage::detail::EndpointFamily as F;
    let any = |meter: fn(&Meter) -> bool| prices.prices_any(meter);
    match family {
        F::Chat
        | F::Messages
        | F::Responses
        | F::TextCompletion
        | F::Embeddings
        | F::Moderations
        | F::Rerank
        | F::Decisions
        | F::Extraction
        | F::GenerateContent
        | F::Interactions
        | F::Realtime
        | F::WsResponses
        | F::RagQuery
        | F::RagIngest => any(|m| {
            matches!(
                m,
                Meter::Input(InputUnit::Token(_)) | Meter::Output(OutputUnit::Token(_))
            )
        }),
        F::Images => any(|m| {
            matches!(
                m,
                Meter::Output(OutputUnit::Image(_) | OutputUnit::Pixel)
                    | Meter::Input(
                        InputUnit::Image | InputUnit::Pixel | InputUnit::Token(TokenKind::Image)
                    )
            )
        }),
        F::Audio => any(|m| {
            matches!(
                m,
                Meter::Input(
                    InputUnit::AudioSecond | InputUnit::Second | InputUnit::Token(TokenKind::Audio)
                ) | Meter::Output(OutputUnit::AudioSecond | OutputUnit::Token(TokenKind::Audio))
            )
        }),
        F::Video => any(|m| {
            matches!(
                m,
                Meter::Input(InputUnit::VideoSecond { .. })
                    | Meter::Output(OutputUnit::VideoSecond(_))
            )
        }),
        F::Ocr => any(|m| matches!(m, Meter::Feature(Feature::OcrPage | Feature::OcrCredit))),
        F::Search | F::VectorStoreSearch => any(|m| {
            matches!(
                m,
                Meter::WebSearch(_) | Meter::Input(InputUnit::Query { .. })
            )
        }),
        F::FineTuning => any(|m| matches!(m, Meter::Feature(Feature::TrainingToken))),
        F::Sandbox => any(|m| {
            matches!(
                m,
                Meter::Feature(Feature::SandboxSecond | Feature::SandboxSession)
            )
        }),
        F::Provisioned
        | F::Passthrough
        | F::A2a
        | F::Containers
        | F::Files
        | F::VectorStores
        | F::VectorStoreFiles
        | F::Assistants
        | F::Threads
        | F::Evals
        | F::Skills
        | F::Batches
        | F::EvalRuns
        | F::AssistantRuns => true,
    }
}
