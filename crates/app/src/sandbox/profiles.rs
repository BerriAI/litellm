//! Sandbox profile and tool management (design §8.23.6): who may register, derive, read, change
//! and grant what.
//!
//! Only a platform administrator registers a profile and so introduces an image. An organization
//! administrator derives a profile from one the organization owns or was granted, and a derived
//! profile can only tighten it. A row the caller cannot read is `NotFound`, exactly like one that
//! does not exist. A tool's settings are an allowlist, so backend credentials are never stored
//! and so never returned.

use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, GrantId, OrgId, SandboxProfileId, SandboxToolId};
use litellm_domain::sandbox::profile::{
    Backend, DeriveError, DeriveRequest, ProfileInvalid, SandboxProfile, ToolConfigInvalid, derive,
    valid_name, validate_tool_config,
};
use litellm_ports::clock::IdGen;
use litellm_ports::config::Grantee;
use litellm_ports::platform::{
    AdmittedSandboxPrice, AgentScope, NewSandboxProfile, NewSandboxTool, SandboxProfileGrant,
    SandboxProfileRepo, SandboxRepoError, StoredSandboxProfile, StoredSandboxTool,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Map, Value};

use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, actor_orgs, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the name is not valid")]
    InvalidName,
    #[error(transparent)]
    InvalidProfile(ProfileInvalid),
    #[error(transparent)]
    NotTightening(DeriveError),
    #[error(transparent)]
    InvalidToolConfig(ToolConfigInvalid),
    #[error("a sandbox resource of this owner already uses the name")]
    Duplicate,
    #[error("the resource changed since it was read")]
    VersionConflict,
    #[error("the profile is derived from, or used by, another resource")]
    InUse,
    #[error("a tool runs on the backend of its profile")]
    ToolBackendMismatch,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<SandboxRepoError> for SandboxError {
    fn from(error: SandboxRepoError) -> SandboxError {
        match error {
            SandboxRepoError::NotFound | SandboxRepoError::DanglingReference => {
                SandboxError::NotFound
            }
            SandboxRepoError::DuplicateName => SandboxError::Duplicate,
            SandboxRepoError::VersionConflict => SandboxError::VersionConflict,
            SandboxRepoError::InUse => SandboxError::InUse,
            SandboxRepoError::NotTightening(reason) => SandboxError::NotTightening(reason),
            SandboxRepoError::BackendMismatch => SandboxError::ToolBackendMismatch,
            SandboxRepoError::PriceOverride => {
                tracing::error!(event = "sandbox_price_override_unreadable");
                SandboxError::Unavailable
            }
            SandboxRepoError::Db(detail) => {
                tracing::error!(event = "sandbox_store_failed", %detail);
                SandboxError::Unavailable
            }
        }
    }
}

/// A profile registered by the platform administrator: a global one, or one owned by an
/// organization when `owner_org` is set.
#[derive(Debug, Clone, PartialEq)]
pub struct RegisterProfile {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub profile: SandboxProfile,
}

/// A profile an organization derives from one it owns or was granted.
#[derive(Debug, Clone, PartialEq)]
pub struct DeriveProfile {
    pub owner_org: OrgId,
    pub parent: SandboxProfileId,
    pub name: String,
    pub request: DeriveRequest,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateTool {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub backend: Backend,
    pub profile: SandboxProfileId,
    pub config: Map<String, Value>,
    pub enabled: bool,
}

pub struct SandboxProfileService<R, G> {
    repo: R,
    ids: G,
    /// The deployment's `harness.session_ttl`: no profile may promise a longer session.
    session_ttl: Duration,
}

fn org_scope(org: OrgId) -> AgentScope {
    AgentScope {
        org,
        team: None,
        project: None,
    }
}

impl<R: SandboxProfileRepo, G: IdGen> SandboxProfileService<R, G> {
    pub fn new(repo: R, ids: G, session_ttl: Duration) -> SandboxProfileService<R, G> {
        SandboxProfileService {
            repo,
            ids,
            session_ttl,
        }
    }

    /// The settings checks every profile write runs: the profile's own rules, then the session
    /// lifetime the deployment allows (ruling 125).
    fn checked(&self, profile: &SandboxProfile) -> Result<(), SandboxError> {
        profile
            .validate()
            .and_then(|()| profile.within_session_ttl(self.session_ttl))
            .map_err(SandboxError::InvalidProfile)
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    fn is_platform_admin(actor: &Actor) -> bool {
        allowed(actor, Action::Write(AdminResource::SandboxProfiles), None)
    }

    async fn visible_to_org(&self, org: OrgId) -> Result<Vec<StoredSandboxProfile>, SandboxError> {
        Ok(self.repo.list_visible(org_scope(org)).await?)
    }

    async fn can_read(
        &self,
        actor: &Actor,
        profile: &StoredSandboxProfile,
    ) -> Result<bool, SandboxError> {
        let read = Action::Read(AdminResource::SandboxProfiles);
        if allowed(actor, read, profile.owner_org) {
            return Ok(true);
        }
        if profile.owner_org.is_some() {
            return Ok(false);
        }
        for org in actor_orgs(actor) {
            if allowed(actor, read, Some(org))
                && self
                    .visible_to_org(org)
                    .await?
                    .iter()
                    .any(|visible| visible.id == profile.id)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn load(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> Result<StoredSandboxProfile, SandboxError> {
        let found = self.repo.get(id).await?.ok_or(SandboxError::NotFound)?;
        if self.can_read(actor, &found).await? {
            Ok(found)
        } else {
            Err(SandboxError::NotFound)
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> Result<StoredSandboxProfile, SandboxError> {
        let found = self.load(actor, id).await?;
        if allowed(
            actor,
            Action::Write(AdminResource::SandboxProfiles),
            found.owner_org,
        ) {
            Ok(found)
        } else {
            Err(SandboxError::Forbidden)
        }
    }

    pub async fn register(
        &self,
        actor: &Actor,
        request: RegisterProfile,
    ) -> Result<StoredSandboxProfile, SandboxError> {
        if !Self::is_platform_admin(actor) {
            return Err(SandboxError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(SandboxError::InvalidName);
        }
        self.checked(&request.profile)?;
        let new = NewSandboxProfile {
            id: SandboxProfileId::new(self.ids.ulid()),
            owner_org: request.owner_org,
            parent: None,
            name: request.name,
            profile: request.profile,
        };
        Ok(self.repo.create(&self.audit(actor), &new).await?)
    }

    pub async fn derive(
        &self,
        actor: &Actor,
        request: DeriveProfile,
    ) -> Result<StoredSandboxProfile, SandboxError> {
        let write = Action::Write(AdminResource::SandboxProfiles);
        if !allowed(actor, write, Some(request.owner_org)) {
            return Err(SandboxError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(SandboxError::InvalidName);
        }
        let parent = self
            .visible_to_org(request.owner_org)
            .await?
            .into_iter()
            .find(|visible| visible.id == request.parent)
            .ok_or(SandboxError::NotFound)?;
        let profile = derive(&parent.profile, &request.request).map_err(derive_error)?;
        self.checked(&profile)?;
        let new = NewSandboxProfile {
            id: SandboxProfileId::new(self.ids.ulid()),
            owner_org: Some(request.owner_org),
            parent: Some(parent.id),
            name: request.name,
            profile,
        };
        Ok(self.repo.create(&self.audit(actor), &new).await?)
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> Result<StoredSandboxProfile, SandboxError> {
        self.load(actor, id).await
    }

    pub async fn list(&self, actor: &Actor) -> Result<Vec<StoredSandboxProfile>, SandboxError> {
        let read = Action::Read(AdminResource::SandboxProfiles);
        if allowed(actor, read, None) {
            return Ok(self.repo.list_all().await?);
        }
        let mut visible = BTreeMap::new();
        for org in actor_orgs(actor) {
            if !allowed(actor, read, Some(org)) {
                continue;
            }
            for profile in self.visible_to_org(org).await? {
                visible.insert(profile.id, profile);
            }
        }
        Ok(visible.into_values().collect())
    }

    /// Replaces the settings of a profile. Moving to another image or backend introduces what only
    /// a platform administrator registers, so it needs that role even on an organization's own
    /// profile. The repository checks the new settings against the parent and every derived
    /// profile.
    pub async fn update(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
        expected_version: u64,
        profile: SandboxProfile,
    ) -> Result<u64, SandboxError> {
        let current = self.load_for_write(actor, id).await?;
        self.checked(&profile)?;
        let introduces =
            profile.image != current.profile.image || profile.backend != current.profile.backend;
        if introduces && !Self::is_platform_admin(actor) {
            return Err(SandboxError::Forbidden);
        }
        Ok(self
            .repo
            .update(&self.audit(actor), id, expected_version, &profile)
            .await?)
    }

    pub async fn delete(&self, actor: &Actor, id: SandboxProfileId) -> Result<(), SandboxError> {
        self.load_for_write(actor, id).await?;
        Ok(self.repo.delete(&self.audit(actor), id).await?)
    }

    pub async fn grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        grantee: Grantee,
    ) -> Result<GrantId, SandboxError> {
        self.load_for_write(actor, profile).await?;
        let created_by = acting_user(actor).ok_or(SandboxError::Forbidden)?;
        let id = GrantId::new(self.ids.ulid());
        self.repo
            .grant(&self.audit(actor), id, profile, grantee, created_by)
            .await?;
        Ok(id)
    }

    pub async fn revoke_grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        id: GrantId,
    ) -> Result<(), SandboxError> {
        self.load_for_write(actor, profile).await?;
        Ok(self
            .repo
            .revoke_grant(&self.audit(actor), profile, id)
            .await?)
    }

    /// The grants of a profile: all of them for whoever manages it, an organization's own for the
    /// rest.
    pub async fn grants(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
    ) -> Result<Vec<SandboxProfileGrant>, SandboxError> {
        let found = self.load(actor, profile).await?;
        let all = self.repo.grants(profile).await?;
        let read = Action::Read(AdminResource::SandboxProfiles);
        let sees_all = allowed(actor, read, None)
            || allowed(
                actor,
                Action::Write(AdminResource::SandboxProfiles),
                found.owner_org,
            );
        if sees_all {
            return Ok(all);
        }
        let own: Vec<OrgId> = actor_orgs(actor)
            .into_iter()
            .filter(|org| allowed(actor, read, Some(*org)))
            .collect();
        Ok(all
            .into_iter()
            .filter(|grant| own.contains(&grant.org))
            .collect())
    }

    /// The price a session is admitted with. The revision it carries keeps resolving to this
    /// price whatever the profile costs later.
    pub async fn admit_price(
        &self,
        profile: SandboxProfileId,
    ) -> Result<AdmittedSandboxPrice, SandboxError> {
        Ok(self.repo.admitted_price(profile).await?)
    }

    pub async fn price_at(
        &self,
        revision: u64,
        profile: SandboxProfileId,
    ) -> Result<AdmittedSandboxPrice, SandboxError> {
        Ok(self.repo.price_at(revision, profile).await?)
    }

    async fn tool_profile_usable(
        &self,
        owner: Option<OrgId>,
        profile: &StoredSandboxProfile,
    ) -> Result<bool, SandboxError> {
        match owner {
            None => Ok(profile.owner_org.is_none()),
            Some(org) => Ok(profile.owner_org == Some(org)
                || (profile.owner_org.is_none()
                    && self
                        .visible_to_org(org)
                        .await?
                        .iter()
                        .any(|visible| visible.id == profile.id))),
        }
    }

    pub async fn create_tool(
        &self,
        actor: &Actor,
        request: CreateTool,
    ) -> Result<StoredSandboxTool, SandboxError> {
        let write = Action::Write(AdminResource::SandboxTools);
        if !allowed(actor, write, request.owner_org) {
            return Err(SandboxError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(SandboxError::InvalidName);
        }
        validate_tool_config(&request.config).map_err(SandboxError::InvalidToolConfig)?;
        let profile = self
            .repo
            .get(request.profile)
            .await?
            .ok_or(SandboxError::NotFound)?;
        if !self
            .tool_profile_usable(request.owner_org, &profile)
            .await?
        {
            return Err(SandboxError::NotFound);
        }
        if profile.profile.backend != request.backend {
            return Err(SandboxError::ToolBackendMismatch);
        }
        let new = NewSandboxTool {
            id: SandboxToolId::new(self.ids.ulid()),
            owner_org: request.owner_org,
            name: request.name,
            backend: request.backend,
            profile: request.profile,
            config: request.config,
            enabled: request.enabled,
        };
        Ok(self.repo.create_tool(&self.audit(actor), &new).await?)
    }

    async fn can_read_tool(
        &self,
        actor: &Actor,
        tool: &StoredSandboxTool,
    ) -> Result<bool, SandboxError> {
        let read = Action::Read(AdminResource::SandboxTools);
        if allowed(actor, read, tool.owner_org) {
            return Ok(true);
        }
        if tool.owner_org.is_some() {
            return Ok(false);
        }
        for org in actor_orgs(actor) {
            if allowed(actor, read, Some(org))
                && self
                    .repo
                    .list_tools_visible(org_scope(org))
                    .await?
                    .iter()
                    .any(|visible| visible.id == tool.id)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn load_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> Result<StoredSandboxTool, SandboxError> {
        let found = self
            .repo
            .get_tool(id)
            .await?
            .ok_or(SandboxError::NotFound)?;
        if self.can_read_tool(actor, &found).await? {
            Ok(found)
        } else {
            Err(SandboxError::NotFound)
        }
    }

    async fn load_tool_for_write(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> Result<StoredSandboxTool, SandboxError> {
        let found = self.load_tool(actor, id).await?;
        if allowed(
            actor,
            Action::Write(AdminResource::SandboxTools),
            found.owner_org,
        ) {
            Ok(found)
        } else {
            Err(SandboxError::Forbidden)
        }
    }

    pub async fn get_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> Result<StoredSandboxTool, SandboxError> {
        self.load_tool(actor, id).await
    }

    pub async fn list_tools(&self, actor: &Actor) -> Result<Vec<StoredSandboxTool>, SandboxError> {
        let read = Action::Read(AdminResource::SandboxTools);
        if allowed(actor, read, None) {
            return Ok(self.repo.list_tools_all().await?);
        }
        let mut visible = BTreeMap::new();
        for org in actor_orgs(actor) {
            if !allowed(actor, read, Some(org)) {
                continue;
            }
            for tool in self.repo.list_tools_visible(org_scope(org)).await? {
                visible.insert(tool.id, tool);
            }
        }
        Ok(visible.into_values().collect())
    }

    pub async fn update_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
        expected_version: u64,
        config: Map<String, Value>,
        enabled: bool,
    ) -> Result<u64, SandboxError> {
        self.load_tool_for_write(actor, id).await?;
        validate_tool_config(&config).map_err(SandboxError::InvalidToolConfig)?;
        Ok(self
            .repo
            .update_tool(&self.audit(actor), id, expected_version, &config, enabled)
            .await?)
    }

    pub async fn delete_tool(&self, actor: &Actor, id: SandboxToolId) -> Result<(), SandboxError> {
        self.load_tool_for_write(actor, id).await?;
        Ok(self.repo.delete_tool(&self.audit(actor), id).await?)
    }
}

fn derive_error(error: DeriveError) -> SandboxError {
    match error {
        DeriveError::Invalid(reason) => SandboxError::InvalidProfile(reason),
        other => SandboxError::NotTightening(other),
    }
}

/// What the HTTP edge of the sandbox management API calls, behind one trait so that a route group
/// holds one service type.
pub trait SandboxProfileFlows: Send + Sync + 'static {
    fn register(
        &self,
        actor: &Actor,
        request: RegisterProfile,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send;

    fn derive(
        &self,
        actor: &Actor,
        request: DeriveProfile,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send;

    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSandboxProfile>, SandboxError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
        expected_version: u64,
        profile: SandboxProfile,
    ) -> impl Future<Output = Result<u64, SandboxError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send;

    fn grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, SandboxError>> + Send;

    fn revoke_grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send;

    fn grants(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
    ) -> impl Future<Output = Result<Vec<SandboxProfileGrant>, SandboxError>> + Send;

    fn create_tool(
        &self,
        actor: &Actor,
        request: CreateTool,
    ) -> impl Future<Output = Result<StoredSandboxTool, SandboxError>> + Send;

    fn get_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<StoredSandboxTool, SandboxError>> + Send;

    fn list_tools(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSandboxTool>, SandboxError>> + Send;

    fn update_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
        expected_version: u64,
        config: Map<String, Value>,
        enabled: bool,
    ) -> impl Future<Output = Result<u64, SandboxError>> + Send;

    fn delete_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send;
}

impl<R: SandboxProfileRepo + 'static, G: IdGen + 'static> SandboxProfileFlows
    for SandboxProfileService<R, G>
{
    fn register(
        &self,
        actor: &Actor,
        request: RegisterProfile,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send {
        SandboxProfileService::register(self, actor, request)
    }

    fn derive(
        &self,
        actor: &Actor,
        request: DeriveProfile,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send {
        SandboxProfileService::derive(self, actor, request)
    }

    fn get(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxError>> + Send {
        SandboxProfileService::get(self, actor, id)
    }

    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSandboxProfile>, SandboxError>> + Send {
        SandboxProfileService::list(self, actor)
    }

    fn update(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
        expected_version: u64,
        profile: SandboxProfile,
    ) -> impl Future<Output = Result<u64, SandboxError>> + Send {
        SandboxProfileService::update(self, actor, id, expected_version, profile)
    }

    fn delete(
        &self,
        actor: &Actor,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send {
        SandboxProfileService::delete(self, actor, id)
    }

    fn grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, SandboxError>> + Send {
        SandboxProfileService::grant(self, actor, profile, grantee)
    }

    fn revoke_grant(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send {
        SandboxProfileService::revoke_grant(self, actor, profile, id)
    }

    fn grants(
        &self,
        actor: &Actor,
        profile: SandboxProfileId,
    ) -> impl Future<Output = Result<Vec<SandboxProfileGrant>, SandboxError>> + Send {
        SandboxProfileService::grants(self, actor, profile)
    }

    fn create_tool(
        &self,
        actor: &Actor,
        request: CreateTool,
    ) -> impl Future<Output = Result<StoredSandboxTool, SandboxError>> + Send {
        SandboxProfileService::create_tool(self, actor, request)
    }

    fn get_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<StoredSandboxTool, SandboxError>> + Send {
        SandboxProfileService::get_tool(self, actor, id)
    }

    fn list_tools(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSandboxTool>, SandboxError>> + Send {
        SandboxProfileService::list_tools(self, actor)
    }

    fn update_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
        expected_version: u64,
        config: Map<String, Value>,
        enabled: bool,
    ) -> impl Future<Output = Result<u64, SandboxError>> + Send {
        SandboxProfileService::update_tool(self, actor, id, expected_version, config, enabled)
    }

    fn delete_tool(
        &self,
        actor: &Actor,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<(), SandboxError>> + Send {
        SandboxProfileService::delete_tool(self, actor, id)
    }
}
