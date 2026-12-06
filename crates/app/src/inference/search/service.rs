//! Search tool management (design §8.23.9): who may register, read, change and grant which tool.
//!
//! A global tool is registered by a platform administrator and an organization's own tool by its
//! organization administrator. A tool the caller cannot read is `NotFound`, exactly like one that
//! does not exist. A tool refers to its credential and never holds one, and its settings refuse
//! any key that names a secret.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{CredentialId, EventId, GrantId, OrgId, SearchToolId, TeamId};
use litellm_domain::platform::search::{
    DEFAULT_MAX_FALLBACKS, FallbacksInvalid, ParamsInvalid, SearchToolAllowance,
    check_fallback_list, valid_name, valid_provider, validate_params,
};
use litellm_ports::clock::IdGen;
use litellm_ports::config::Grantee;
use litellm_ports::platform::{
    AgentScope, NewSearchTool, SearchRepoError, SearchToolGrant, SearchToolRepo,
    SearchToolSettings, StoredSearchTool,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Map, Value};

use super::grants;
use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SearchToolError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the name is not valid")]
    InvalidName,
    #[error("the provider is not served for search")]
    UnknownProvider,
    #[error(transparent)]
    InvalidParams(ParamsInvalid),
    #[error(transparent)]
    InvalidFallbacks(FallbacksInvalid),
    #[error("the credential cannot be used by this tool")]
    CredentialNotUsable,
    #[error("a search tool of this owner already uses the name")]
    Duplicate,
    #[error("the search tool changed since it was read")]
    VersionConflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<SearchRepoError> for SearchToolError {
    fn from(error: SearchRepoError) -> SearchToolError {
        match error {
            SearchRepoError::NotFound | SearchRepoError::DanglingReference => {
                SearchToolError::NotFound
            }
            SearchRepoError::DuplicateName => SearchToolError::Duplicate,
            SearchRepoError::VersionConflict => SearchToolError::VersionConflict,
            SearchRepoError::CredentialNotUsable => SearchToolError::CredentialNotUsable,
            SearchRepoError::Fallbacks(reason) => SearchToolError::InvalidFallbacks(reason),
            SearchRepoError::Db(detail) => {
                tracing::error!(event = "search_tool_store_failed", %detail);
                SearchToolError::Unavailable
            }
        }
    }
}

/// What a caller needs to name a search tool in a request, and nothing more: no credential, no
/// settings, no fallbacks ([用户裁定 2026-12-06：ruling 86], design §8.23.26).
#[derive(Debug, Clone, PartialEq)]
pub struct CallableSearchTool {
    pub id: SearchToolId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub provider: String,
    /// The tool's public description (`search_tool_info`); it never names a secret.
    pub info: Map<String, Value>,
}

impl CallableSearchTool {
    fn of(tool: StoredSearchTool) -> CallableSearchTool {
        CallableSearchTool {
            id: tool.id,
            owner_org: tool.owner_org,
            name: tool.name,
            provider: tool.provider,
            info: tool.info,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateSearchTool {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub provider: String,
    pub credential: Option<CredentialId>,
    pub params: Map<String, Value>,
    pub info: Map<String, Value>,
    pub fallbacks: Vec<String>,
}

pub struct SearchToolService<R, G> {
    repo: R,
    ids: G,
    providers: BTreeSet<String>,
    max_fallbacks: usize,
}

fn org_scope(org: OrgId) -> AgentScope {
    AgentScope {
        org,
        team: None,
        project: None,
    }
}

/// The organizations and teams of `actor`'s visible scope of search tools (`visible_scope`, the
/// rules `authorize` applies); `None` is every tool (a platform reader). `list`, `list_callable`,
/// `can_read` and `grants` all read it, so they cannot disagree.
fn tool_reach(actor: &Actor) -> Option<(BTreeSet<OrgId>, BTreeSet<TeamId>)> {
    match visible_scope(&actor.subject, AdminResource::SearchTools) {
        VisibleScope::Platform => None,
        VisibleScope::Orgs(orgs) => Some((orgs, BTreeSet::new())),
        VisibleScope::Teams(teams) => Some((BTreeSet::new(), teams)),
        VisibleScope::Scoped { orgs, teams, .. } => Some((orgs, teams)),
        VisibleScope::Projects(_) | VisibleScope::Own { .. } | VisibleScope::Nothing => {
            Some((BTreeSet::new(), BTreeSet::new()))
        }
    }
}

impl<R: SearchToolRepo, G: IdGen> SearchToolService<R, G> {
    /// `providers` are the providers that serve the search protocol. A tool of any other provider
    /// is refused, so an empty set registers nothing.
    pub fn new(repo: R, ids: G, providers: BTreeSet<String>) -> SearchToolService<R, G> {
        SearchToolService {
            repo,
            ids,
            providers,
            max_fallbacks: DEFAULT_MAX_FALLBACKS,
        }
    }

    /// The most fallbacks a tool may list (`[search] max_fallbacks`).
    pub fn with_max_fallbacks(mut self, max_fallbacks: usize) -> SearchToolService<R, G> {
        self.max_fallbacks = max_fallbacks;
        self
    }

    pub fn max_fallbacks(&self) -> usize {
        self.max_fallbacks
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    pub fn providers(&self) -> Vec<String> {
        self.providers.iter().cloned().collect()
    }

    fn check_settings(
        &self,
        provider: &str,
        params: &Map<String, Value>,
        info: &Map<String, Value>,
    ) -> Result<(), SearchToolError> {
        if !valid_provider(provider) || !self.providers.contains(provider) {
            return Err(SearchToolError::UnknownProvider);
        }
        validate_params(params).map_err(SearchToolError::InvalidParams)?;
        validate_params(info).map_err(SearchToolError::InvalidParams)
    }

    async fn can_read(
        &self,
        actor: &Actor,
        tool: &StoredSearchTool,
    ) -> Result<bool, SearchToolError> {
        let read = Action::Read(AdminResource::SearchTools);
        if allowed(actor, read, tool.owner_org) {
            return Ok(true);
        }
        if tool.owner_org.is_some() {
            return Ok(false);
        }
        let orgs = tool_reach(actor).map(|(orgs, _)| orgs).unwrap_or_default();
        for org in orgs {
            if self
                .repo
                .list_visible(org_scope(org))
                .await?
                .iter()
                .any(|visible| visible.id == tool.id)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn load(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> Result<StoredSearchTool, SearchToolError> {
        let found = self.repo.get(id).await?.ok_or(SearchToolError::NotFound)?;
        if self.can_read(actor, &found).await? {
            Ok(found)
        } else {
            Err(SearchToolError::NotFound)
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> Result<StoredSearchTool, SearchToolError> {
        let found = self.load(actor, id).await?;
        if allowed(
            actor,
            Action::Write(AdminResource::SearchTools),
            found.owner_org,
        ) {
            Ok(found)
        } else {
            Err(SearchToolError::Forbidden)
        }
    }

    /// The tool, for an actor who may change it: `NotFound` when it cannot even read it.
    pub async fn manageable(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> Result<StoredSearchTool, SearchToolError> {
        self.load_for_write(actor, id).await
    }

    pub async fn create(
        &self,
        actor: &Actor,
        request: CreateSearchTool,
    ) -> Result<StoredSearchTool, SearchToolError> {
        if !allowed(
            actor,
            Action::Write(AdminResource::SearchTools),
            request.owner_org,
        ) {
            return Err(SearchToolError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(SearchToolError::InvalidName);
        }
        self.check_settings(&request.provider, &request.params, &request.info)?;
        check_fallback_list(&request.name, &request.fallbacks, self.max_fallbacks)
            .map_err(SearchToolError::InvalidFallbacks)?;
        let new = NewSearchTool {
            id: SearchToolId::new(self.ids.ulid()),
            owner_org: request.owner_org,
            name: request.name,
            provider: request.provider,
            credential: request.credential,
            params: request.params,
            info: request.info,
            fallbacks: request.fallbacks,
        };
        Ok(self.repo.create(&self.audit(actor), &new).await?)
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> Result<StoredSearchTool, SearchToolError> {
        self.load(actor, id).await
    }

    /// The tools of the organizations the caller reads, with every field. A team's reader lists
    /// its tools through [`SearchToolService::list_callable`].
    pub async fn list(&self, actor: &Actor) -> Result<Vec<StoredSearchTool>, SearchToolError> {
        let Some((orgs, _)) = tool_reach(actor) else {
            return Ok(self.repo.list_all().await?);
        };
        let mut visible = BTreeMap::new();
        for org in orgs {
            for tool in self.repo.list_visible(org_scope(org)).await? {
                visible.insert(tool.id, tool);
            }
        }
        Ok(visible.into_values().collect())
    }

    /// The tools the caller can see, each with the fields needed to call it only
    /// ([用户裁定 2026-12-06：ruling 86]): the rows of its visible scope (`visible_scope`, the same
    /// rules `authorize` applies), so a team member lists what its team's organization owns or has
    /// been granted, and nothing of another team or organization. A caller that reads no search
    /// tool is `Forbidden`.
    pub async fn list_callable(
        &self,
        actor: &Actor,
    ) -> Result<Vec<CallableSearchTool>, SearchToolError> {
        let Some((orgs, teams)) = tool_reach(actor) else {
            let all = self.repo.list_all().await?;
            return Ok(all.into_iter().map(CallableSearchTool::of).collect());
        };
        if orgs.is_empty() && teams.is_empty() {
            return Err(SearchToolError::Forbidden);
        }
        let mut visible = BTreeMap::new();
        for org in orgs {
            for tool in self.repo.list_visible(org_scope(org)).await? {
                visible.insert(tool.id, tool);
            }
        }
        if !teams.is_empty() {
            let teams: Vec<TeamId> = teams.into_iter().collect();
            for tool in self.repo.list_visible_to_teams(&teams).await? {
                visible.insert(tool.id, tool);
            }
        }
        Ok(visible.into_values().map(CallableSearchTool::of).collect())
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: SearchToolId,
        expected_version: u64,
        settings: SearchToolSettings,
    ) -> Result<u64, SearchToolError> {
        let found = self.load_for_write(actor, id).await?;
        self.check_settings(&settings.provider, &settings.params, &settings.info)?;
        check_fallback_list(&found.name, &settings.fallbacks, self.max_fallbacks)
            .map_err(SearchToolError::InvalidFallbacks)?;
        Ok(self
            .repo
            .update(&self.audit(actor), id, expected_version, &settings)
            .await?)
    }

    pub async fn delete(&self, actor: &Actor, id: SearchToolId) -> Result<(), SearchToolError> {
        self.load_for_write(actor, id).await?;
        Ok(self.repo.delete(&self.audit(actor), id).await?)
    }

    pub async fn grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        grantee: Grantee,
    ) -> Result<GrantId, SearchToolError> {
        self.load_for_write(actor, tool).await?;
        let created_by = acting_user(actor).ok_or(SearchToolError::Forbidden)?;
        let id = GrantId::new(self.ids.ulid());
        self.repo
            .grant(&self.audit(actor), id, tool, grantee, created_by)
            .await?;
        Ok(id)
    }

    pub async fn revoke_grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        id: GrantId,
    ) -> Result<(), SearchToolError> {
        self.load_for_write(actor, tool).await?;
        Ok(self.repo.revoke_grant(&self.audit(actor), tool, id).await?)
    }

    /// The grants of a tool: all of them for whoever manages it, an organization's own for the
    /// rest.
    pub async fn grants(
        &self,
        actor: &Actor,
        tool: SearchToolId,
    ) -> Result<Vec<SearchToolGrant>, SearchToolError> {
        let found = self.load(actor, tool).await?;
        let all = self.repo.grants(tool).await?;
        let read = Action::Read(AdminResource::SearchTools);
        let sees_all = allowed(actor, read, None)
            || allowed(
                actor,
                Action::Write(AdminResource::SearchTools),
                found.owner_org,
            );
        if sees_all {
            return Ok(all);
        }
        let own = tool_reach(actor).map(|(orgs, _)| orgs).unwrap_or_default();
        Ok(all
            .into_iter()
            .filter(|grant| own.contains(&grant.org))
            .collect())
    }

    /// The tool a caller's request names: the organization's own tool before a granted global tool
    /// of the same name. A name the caller's allowance does not permit is `NotFound`.
    pub async fn resolve_for_caller(
        &self,
        scope: AgentScope,
        allowance: &SearchToolAllowance,
        name: &str,
    ) -> Result<StoredSearchTool, SearchToolError> {
        let visible = self.repo.list_visible(scope).await?;
        grants::resolve(visible, scope.org, allowance, name).ok_or(SearchToolError::NotFound)
    }

    /// The tools a caller may use, each name once.
    pub async fn list_for_caller(
        &self,
        scope: AgentScope,
        allowance: &SearchToolAllowance,
    ) -> Result<Vec<StoredSearchTool>, SearchToolError> {
        let visible = self.repo.list_visible(scope).await?;
        Ok(grants::usable(visible, scope.org, allowance))
    }
}

/// What the HTTP edge of the search tool management API calls, behind one trait so that a route
/// group holds one service type.
pub trait SearchToolFlows: Send + Sync + 'static {
    fn providers(&self) -> Vec<String>;

    fn create(
        &self,
        actor: &Actor,
        request: CreateSearchTool,
    ) -> impl Future<Output = Result<StoredSearchTool, SearchToolError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> impl Future<Output = Result<StoredSearchTool, SearchToolError>> + Send;

    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSearchTool>, SearchToolError>> + Send;

    fn list_callable(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<CallableSearchTool>, SearchToolError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: SearchToolId,
        expected_version: u64,
        settings: SearchToolSettings,
    ) -> impl Future<Output = Result<u64, SearchToolError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> impl Future<Output = Result<(), SearchToolError>> + Send;

    fn grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, SearchToolError>> + Send;

    fn revoke_grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SearchToolError>> + Send;

    fn grants(
        &self,
        actor: &Actor,
        tool: SearchToolId,
    ) -> impl Future<Output = Result<Vec<SearchToolGrant>, SearchToolError>> + Send;
}

impl<R: SearchToolRepo + 'static, G: IdGen + 'static> SearchToolFlows for SearchToolService<R, G> {
    fn providers(&self) -> Vec<String> {
        SearchToolService::providers(self)
    }

    fn create(
        &self,
        actor: &Actor,
        request: CreateSearchTool,
    ) -> impl Future<Output = Result<StoredSearchTool, SearchToolError>> + Send {
        SearchToolService::create(self, actor, request)
    }

    fn get(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> impl Future<Output = Result<StoredSearchTool, SearchToolError>> + Send {
        SearchToolService::get(self, actor, id)
    }

    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<StoredSearchTool>, SearchToolError>> + Send {
        SearchToolService::list(self, actor)
    }

    fn list_callable(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<CallableSearchTool>, SearchToolError>> + Send {
        SearchToolService::list_callable(self, actor)
    }

    fn update(
        &self,
        actor: &Actor,
        id: SearchToolId,
        expected_version: u64,
        settings: SearchToolSettings,
    ) -> impl Future<Output = Result<u64, SearchToolError>> + Send {
        SearchToolService::update(self, actor, id, expected_version, settings)
    }

    fn delete(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> impl Future<Output = Result<(), SearchToolError>> + Send {
        SearchToolService::delete(self, actor, id)
    }

    fn grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantId, SearchToolError>> + Send {
        SearchToolService::grant(self, actor, tool, grantee)
    }

    fn revoke_grant(
        &self,
        actor: &Actor,
        tool: SearchToolId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SearchToolError>> + Send {
        SearchToolService::revoke_grant(self, actor, tool, id)
    }

    fn grants(
        &self,
        actor: &Actor,
        tool: SearchToolId,
    ) -> impl Future<Output = Result<Vec<SearchToolGrant>, SearchToolError>> + Send {
        SearchToolService::grants(self, actor, tool)
    }
}
