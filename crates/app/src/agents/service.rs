//! The agent registry's use cases (design §8.23.7): create, read, update and delete with the
//! authorization built from the stored rows, grants, the kill switch, `make-public`, discovery,
//! and the data-plane listing with health check and semantic search.
//!
//! A row the caller cannot read is `NotFound`, exactly like one that does not exist, so an id
//! never tells another tenant that it exists. A caller that can read a row but may not write it
//! gets `Forbidden`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Caller, Decision, Target, authorize};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{AgentId, CredentialId, EventId, GrantId, OrgId, UserId};
use litellm_domain::platform::agent::kill_switch::KillSwitchConfig;
use litellm_domain::platform::agent::record::{
    Agent, AgentSpec, CARD_MAX_BYTES, MODEL_GROUP_BACKEND, ModelGroupRef, Publicity, SpecInvalid,
    parse_http_url, search_text,
};
use litellm_domain::platform::similarity::top_k;
use litellm_ports::clock::IdGen;
use litellm_ports::config::Grantee;
use litellm_ports::idempotency::{IdempotencyKey, principal_id as idempotency_principal};
use litellm_ports::platform::{
    AgentGrant, AgentGrants, AgentOutbound, AgentRepo, AgentRepoError, AgentScope, Created,
    NetworkScope, OutboundCall, SearchModelSource,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::call::{granted_agents, reachable_by};
use super::kill_switch::{AgentCredentials, Fired, KILL_SWITCH_TIMEOUT, fire};
use crate::admin::tenancy::audit_entry;
use crate::admission::AdmissionFailure;
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::router::smart::Embedder;
use crate::subcall::{SubCallError, SubCallParent};

/// What a read of an agent shows in place of a header value that is a secret.
pub const MASK: &str = "********";
pub const SEARCH_TOP_K_DEFAULT: usize = 5;
pub const SEARCH_TOP_K_MAX: usize = 100;
const EMBED_BATCH: usize = 64;
const VECTOR_CACHE_CAPACITY: u64 = 10_000;
const CARD_PATHS: [&str; 3] = [
    "/.well-known/agent-card.json",
    "/.well-known/agent.json",
    "/agent.json",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("{0}")]
    Invalid(SpecInvalid),
    #[error("an address in a private network needs the platform administrator")]
    PrivateNetworkNeedsPlatformAdmin,
    #[error("a credential is not available to this agent")]
    CredentialUnavailable,
    #[error("a referenced row does not exist")]
    DanglingReference,
    #[error("an agent of this owner already uses the name")]
    Duplicate,
    #[error("the agent changed since it was read")]
    VersionConflict,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("only a global agent can be made public")]
    NotGlobal,
    #[error("semantic search needs an embedding model for the organization")]
    SearchNotConfigured,
    #[error("`top_k` must be a number from 1 to {SEARCH_TOP_K_MAX}")]
    TopKOutOfRange,
    #[error("semantic search is unavailable")]
    SearchUnavailable,
    #[error("the query could not be embedded within the caller's limits")]
    Budget(AdmissionFailure),
    #[error("no agent card could be fetched")]
    DiscoverFailed,
    #[error("a key rotation is in progress")]
    KekRotating,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<AgentRepoError> for AgentError {
    fn from(error: AgentRepoError) -> AgentError {
        match error {
            AgentRepoError::NotFound => AgentError::NotFound,
            AgentRepoError::DuplicateName => AgentError::Duplicate,
            AgentRepoError::VersionConflict => AgentError::VersionConflict,
            AgentRepoError::DanglingReference => AgentError::DanglingReference,
            AgentRepoError::IdempotencyMismatch => AgentError::IdempotencyMismatch,
            AgentRepoError::KekRotating => AgentError::KekRotating,
            AgentRepoError::Secrets => {
                tracing::error!(event = "agent_secrets_unavailable");
                AgentError::Unavailable
            }
            AgentRepoError::Db(detail) => {
                tracing::error!(event = "agent_store_failed", %detail);
                AgentError::Unavailable
            }
        }
    }
}

/// How long each outbound or embedding step may take.
#[derive(Debug, Clone, Copy)]
pub struct AgentTimeouts {
    pub kill_switch: Duration,
    pub health_check: Duration,
    pub health_gather: Duration,
    pub discover: Duration,
    pub embed: Duration,
}

impl Default for AgentTimeouts {
    fn default() -> AgentTimeouts {
        AgentTimeouts {
            kill_switch: KILL_SWITCH_TIMEOUT,
            health_check: Duration::from_secs(5),
            health_gather: Duration::from_secs(30),
            discover: Duration::from_secs(10),
            embed: Duration::from_secs(60),
        }
    }
}

/// What an update does with a credential reference that a read never shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialEdit {
    Keep,
    Clear,
    Set(CredentialId),
}

impl CredentialEdit {
    pub(crate) fn apply(self, stored: Option<CredentialId>) -> Option<CredentialId> {
        match self {
            CredentialEdit::Keep => stored,
            CredentialEdit::Clear => None,
            CredentialEdit::Set(id) => Some(id),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialEdits {
    pub backend: CredentialEdit,
    pub kill_switch: CredentialEdit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryMode {
    WellKnownFallback,
    LanggraphPlatform { assistant_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoverRequest {
    pub org: Option<OrgId>,
    pub url: String,
    pub mode: DiscoveryMode,
    pub allow_private_network: bool,
}

/// The data-plane listing: the agents the caller can see, optionally only the healthy ones and
/// optionally ranked by a natural-language query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListQuery {
    pub health_check: bool,
    pub search: Option<SearchQuery>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchQuery {
    pub text: String,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Listed {
    pub agent: Agent,
    pub score: Option<f32>,
}

struct Embedded {
    version: u64,
    model: String,
    vector: Arc<[f32]>,
}

/// The collaborators of the service.
pub struct AgentDeps<R, O, C, E, M, G> {
    pub repo: R,
    /// The agent allowlists of keys and teams; the data-plane listing shows only the agents they
    /// allow, as the A2A card and call do.
    pub grants: Arc<dyn AgentGrants>,
    pub outbound: O,
    pub credentials: C,
    pub embedder: E,
    pub models: M,
    pub ids: G,
}

pub struct AgentService<R, O, C, E, M, G> {
    repo: R,
    grants: Arc<dyn AgentGrants>,
    outbound: O,
    credentials: C,
    embedder: E,
    models: M,
    ids: G,
    snapshot: SnapshotHandle,
    timeouts: AgentTimeouts,
    vectors: moka::sync::Cache<AgentId, Arc<Embedded>>,
}

fn target_of(owner: Option<OrgId>) -> Target {
    Target {
        org: owner,
        ..Target::default()
    }
}

fn allowed(actor: &Actor, action: Action, owner: Option<OrgId>) -> bool {
    matches!(
        authorize(&actor.subject, &action, &target_of(owner)),
        Decision::Allow
    )
}

/// As [`allowed`] against the agent itself: its organization and, for a definition owned by a team or
/// a user, that team and user (§8.23.7.1).
fn allowed_spec(actor: &Actor, action: Action, spec: &AgentSpec) -> bool {
    matches!(
        authorize(&actor.subject, &action, &spec.target()),
        Decision::Allow
    )
}

fn is_platform_admin(actor: &Actor) -> bool {
    allowed(actor, Action::Write(AdminResource::Agents), None)
}

fn acting_user(actor: &Actor) -> Option<UserId> {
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

/// A registry scope of a whole organization: every row it lists is readable by that
/// organization's reader.
fn org_wide(scope: &AgentScope) -> bool {
    scope.team.is_none() && scope.project.is_none()
}

fn restore_masked(
    incoming: &BTreeMap<String, String>,
    stored: Option<&BTreeMap<String, String>>,
) -> Result<BTreeMap<String, String>, AgentError> {
    incoming
        .iter()
        .map(|(name, value)| {
            if value != MASK {
                return Ok((name.clone(), value.clone()));
            }
            stored
                .and_then(|headers| headers.get(name))
                .map(|kept| (name.clone(), kept.clone()))
                .ok_or(AgentError::Invalid(SpecInvalid::HeaderValue))
        })
        .collect()
}

fn restore_masked_body(
    incoming: Option<&serde_json::Map<String, Value>>,
    stored: Option<&serde_json::Map<String, Value>>,
) -> Result<Option<serde_json::Map<String, Value>>, AgentError> {
    incoming
        .map(|body| {
            body.iter()
                .map(|(name, value)| {
                    if value.as_str() != Some(MASK) {
                        return Ok((name.clone(), value.clone()));
                    }
                    stored
                        .and_then(|stored| stored.get(name))
                        .map(|kept| (name.clone(), kept.clone()))
                        .ok_or(AgentError::Invalid(SpecInvalid::KillSwitch))
                })
                .collect()
        })
        .transpose()
}

/// Whether two addresses have the same scheme, host and port. Two missing addresses do: there is
/// nowhere to send a stored secret to. A stored secret is only reused for the address it was
/// stored for.
fn same_origin(stored: Option<&str>, incoming: Option<&str>) -> bool {
    let origin = |text: &str| {
        let url = url::Url::parse(text).ok()?;
        Some((
            url.scheme().to_owned(),
            url.host_str()?.to_ascii_lowercase(),
            url.port_or_known_default(),
        ))
    };
    match (stored, incoming) {
        (None, None) => true,
        (Some(stored), Some(incoming)) => {
            matches!((origin(stored), origin(incoming)), (Some(a), Some(b)) if a == b)
        }
        _ => false,
    }
}

/// The credential after `edit`: a stored one is only kept for the address it was stored for.
fn credential_after(
    edit: CredentialEdit,
    stored: Option<CredentialId>,
    bound: bool,
    refusal: SpecInvalid,
) -> Result<Option<CredentialId>, AgentError> {
    if edit == CredentialEdit::Keep && stored.is_some() && !bound {
        return Err(AgentError::Invalid(refusal));
    }
    Ok(edit.apply(stored))
}

/// The kind of an agent and the owner scope of a definition never change (§8.23.7.1): an update that
/// moves either is refused, never applied to the stored owner.
fn owner_scope_kept(existing: &AgentSpec, incoming: &AgentSpec) -> Result<(), AgentError> {
    let definition_kind = |spec: &AgentSpec| spec.backend_kind == MODEL_GROUP_BACKEND;
    if definition_kind(existing) != definition_kind(incoming) {
        return Err(AgentError::Invalid(SpecInvalid::Definition));
    }
    let owners = |spec: &AgentSpec| {
        spec.definition
            .as_ref()
            .map(|definition| (definition.owner_team, definition.owner_user))
    };
    if definition_kind(existing) && owners(existing) != owners(incoming) {
        return Err(AgentError::Invalid(SpecInvalid::OwnerScope));
    }
    Ok(())
}

fn merged(
    existing: &AgentSpec,
    incoming: AgentSpec,
    edits: CredentialEdits,
) -> Result<AgentSpec, AgentError> {
    owner_scope_kept(existing, &incoming)?;
    let backend_bound = same_origin(
        existing.backend_url.as_deref(),
        incoming.backend_url.as_deref(),
    );
    let stored_headers = backend_bound.then_some(&existing.static_headers);
    let static_headers = restore_masked(&incoming.static_headers, stored_headers)?;
    let credential_id = credential_after(
        edits.backend,
        existing.credential_id,
        backend_bound,
        SpecInvalid::BackendUrl,
    )?;
    let kill_switch = match incoming.kill_switch {
        None => None,
        Some(config) => {
            let stored = existing
                .kill_switch
                .as_ref()
                .filter(|stored| same_origin(Some(&stored.url), Some(&config.url)));
            let headers = restore_masked(&config.headers, stored.map(|stored| &stored.headers))?;
            let query_params = restore_masked(
                &config.query_params,
                stored.map(|stored| &stored.query_params),
            )?;
            let body = restore_masked_body(
                config.body.as_ref(),
                stored.and_then(|stored| stored.body.as_ref()),
            )?;
            let credential_id = credential_after(
                edits.kill_switch,
                existing
                    .kill_switch
                    .as_ref()
                    .and_then(|stored| stored.credential_id),
                existing.kill_switch.is_none() || stored.is_some(),
                SpecInvalid::KillSwitch,
            )?;
            Some(KillSwitchConfig {
                body,
                headers,
                query_params,
                credential_id,
                ..config
            })
        }
    };
    Ok(AgentSpec {
        owner_org: existing.owner_org,
        credential_id,
        static_headers,
        kill_switch,
        ..incoming
    })
}

fn network_of(owner: Option<OrgId>) -> NetworkScope {
    match owner {
        Some(_) => NetworkScope::PublicOnly,
        None => NetworkScope::PrivateAllowed,
    }
}

fn card_url(card: &Value) -> Option<String> {
    let first_interface = card
        .get("supportedInterfaces")
        .and_then(Value::as_array)
        .and_then(|interfaces| interfaces.first())
        .and_then(|interface| interface.get("url"));
    card.get("url")
        .or(first_interface)
        .and_then(Value::as_str)
        .map(str::to_owned)
}

impl<R, O, C, E, M, G> AgentService<R, O, C, E, M, G>
where
    R: AgentRepo,
    O: AgentOutbound,
    C: AgentCredentials,
    E: Embedder,
    M: SearchModelSource,
    G: IdGen,
{
    pub fn new(
        deps: AgentDeps<R, O, C, E, M, G>,
        snapshot: SnapshotHandle,
        timeouts: AgentTimeouts,
    ) -> AgentService<R, O, C, E, M, G> {
        AgentService {
            repo: deps.repo,
            grants: deps.grants,
            outbound: deps.outbound,
            credentials: deps.credentials,
            embedder: deps.embedder,
            models: deps.models,
            ids: deps.ids,
            snapshot,
            timeouts,
            vectors: moka::sync::Cache::new(VECTOR_CACHE_CAPACITY),
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    /// What the visible scope of `Agents` (the grant-by-grant rule `authorize` uses) lets `actor`
    /// list: `None` is every agent (a platform reader), otherwise the registry scopes to list. All
    /// rows of an organization-wide scope are readable; a team's or project's row only when the
    /// grant reaches the definition itself (§8.23.7.1), which [`allowed_spec`] decides.
    fn agent_reach(&self, actor: &Actor) -> Option<Vec<AgentScope>> {
        let (orgs, teams, projects) = match visible_scope(&actor.subject, AdminResource::Agents) {
            VisibleScope::Platform => return None,
            VisibleScope::Nothing => return Some(Vec::new()),
            VisibleScope::Orgs(orgs) => (orgs, BTreeSet::new(), BTreeSet::new()),
            VisibleScope::Teams(teams) | VisibleScope::Own { teams, .. } => {
                (BTreeSet::new(), teams, BTreeSet::new())
            }
            VisibleScope::Projects(projects) => (BTreeSet::new(), BTreeSet::new(), projects),
            VisibleScope::Scoped {
                orgs,
                mut teams,
                projects,
                own,
            } => {
                teams.extend(own.into_iter().flat_map(|(_, own_teams)| own_teams));
                (orgs, teams, projects)
            }
        };
        let snapshot = self.snapshot.load();
        let mut scopes: Vec<AgentScope> = orgs
            .into_iter()
            .map(|org| AgentScope {
                org,
                team: None,
                project: None,
            })
            .collect();
        for team in teams {
            let org = snapshot
                .orgs
                .values()
                .find(|config| config.teams.iter().any(|row| row.id == team))
                .map(|config| config.org.id);
            scopes.extend(org.map(|org| AgentScope {
                org,
                team: Some(team),
                project: None,
            }));
        }
        for project in projects {
            let owner = snapshot.orgs.values().find_map(|config| {
                config
                    .projects
                    .iter()
                    .find(|row| row.id == project)
                    .map(|row| (config.org.id, row.team_id))
            });
            scopes.extend(owner.map(|(org, team)| AgentScope {
                org,
                team: Some(team),
                project: Some(project),
            }));
        }
        Some(scopes)
    }

    /// Whether `actor` can read `agent`: a platform reader any agent, an organization's reader its
    /// own private agents and the global ones granted to the organization, a team's reader the
    /// definitions its grant reaches. [`AgentService::list`] lists exactly these.
    async fn can_read(&self, actor: &Actor, agent: &Agent) -> Result<bool, AgentError> {
        let read = Action::Read(AdminResource::Agents);
        if allowed_spec(actor, read, &agent.spec) {
            return Ok(true);
        }
        if agent.spec.owner_org.is_some() {
            return Ok(false);
        }
        let Some(scopes) = self.agent_reach(actor) else {
            return Ok(true);
        };
        for scope in scopes.into_iter().filter(org_wide) {
            if self
                .repo
                .list_visible(scope)
                .await?
                .iter()
                .any(|visible| visible.id == agent.id)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn load(&self, actor: &Actor, id: AgentId) -> Result<Agent, AgentError> {
        let agent = self.repo.get(id).await?.ok_or(AgentError::NotFound)?;
        if self.can_read(actor, &agent).await? {
            Ok(agent)
        } else {
            Err(AgentError::NotFound)
        }
    }

    async fn load_for_write(&self, actor: &Actor, id: AgentId) -> Result<Agent, AgentError> {
        let agent = self.load(actor, id).await?;
        if allowed_spec(actor, Action::Write(AdminResource::Agents), &agent.spec) {
            Ok(agent)
        } else {
            Err(AgentError::Forbidden)
        }
    }

    async fn check_spec(&self, actor: &Actor, spec: &AgentSpec) -> Result<(), AgentError> {
        spec.validate().map_err(AgentError::Invalid)?;
        if spec.names_internal_host() && !is_platform_admin(actor) {
            return Err(AgentError::PrivateNetworkNeedsPlatformAdmin);
        }
        let credentials = spec
            .credential_id
            .into_iter()
            .chain(spec.kill_switch.iter().filter_map(|ks| ks.credential_id));
        for id in credentials {
            let owner = self
                .credentials
                .owner(id)
                .await
                .map_err(|_| AgentError::Unavailable)?;
            let usable =
                owner.is_some_and(|owner| owner.user.is_none() && owner.org == spec.owner_org);
            if !usable {
                return Err(AgentError::CredentialUnavailable);
            }
        }
        Ok(())
    }

    /// A definition owned by a team names its organization by that team (§8.23.7.1): a write that
    /// leaves `owner_org` out gets the team's organization from the snapshot, before it is
    /// authorized. A team the snapshot does not know leaves the spec as sent, which `validate`
    /// refuses.
    fn with_team_org(&self, mut spec: AgentSpec) -> AgentSpec {
        let team = spec.definition.as_ref().and_then(|d| d.owner_team);
        if let (None, Some(team)) = (spec.owner_org, team) {
            spec.owner_org = self
                .snapshot
                .load()
                .orgs
                .values()
                .find(|config| config.teams.iter().any(|row| row.id == team))
                .map(|config| config.org.id);
        }
        spec
    }

    /// A definition's model group and servers, checked against the owner's visible scope and its
    /// group pinned by id (§8.23.7.1). The scope is the one keys see: the organization's own
    /// groups and servers and the gateway-wide ones granted to the organization or the owner team.
    /// A group or server outside it, and a team of another organization, is a dangling reference.
    fn pin_definition(&self, mut spec: AgentSpec) -> Result<AgentSpec, AgentError> {
        spec.validate().map_err(AgentError::Invalid)?;
        if spec.definition.is_none() {
            return Ok(spec);
        }
        let owner_org = spec.owner_org;
        let Some(definition) = spec.definition.as_mut() else {
            return Err(AgentError::Invalid(SpecInvalid::Definition));
        };
        let snapshot = self.snapshot.load();
        let team = definition.owner_team;
        if let (Some(org), Some(team)) = (owner_org, team) {
            let in_org = snapshot
                .orgs
                .get(&org)
                .is_some_and(|config| config.teams.iter().any(|row| row.id == team));
            if !in_org {
                return Err(AgentError::DanglingReference);
            }
        }
        let group = match owner_org {
            Some(org) => {
                crate::auth::reachable_exact_group(&snapshot, org, team, &definition.model_group)
            }
            None => crate::auth::reachable_global_group(&snapshot, &definition.model_group),
        };
        let (group, _name) = group.ok_or(AgentError::DanglingReference)?;
        definition.model_group = ModelGroupRef::Pinned(group);
        for server in definition.server_ids() {
            let reachable = match owner_org {
                Some(org) => {
                    crate::mcp::authz::reachable_server(&snapshot, org, team, None, server)
                        .is_some()
                }
                None => crate::mcp::authz::reachable_global_server(&snapshot, server).is_some(),
            };
            if !reachable {
                return Err(AgentError::DanglingReference);
            }
        }
        Ok(spec)
    }

    pub async fn create(&self, actor: &Actor, spec: AgentSpec) -> Result<Agent, AgentError> {
        Ok(self.create_idempotent(actor, spec, None).await?.agent)
    }

    /// As [`AgentService::create`]; with a key, a retry of the same request answers with the agent
    /// the first one made (`replayed`) and the same key with another request is refused.
    pub async fn create_idempotent(
        &self,
        actor: &Actor,
        spec: AgentSpec,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<Created, AgentError> {
        let spec = self.with_team_org(spec);
        if !allowed_spec(actor, Action::Write(AdminResource::Agents), &spec) {
            return Err(AgentError::Forbidden);
        }
        if let Some(definition) = &spec.definition
            && definition.owner_user.is_some()
            && definition.owner_user != acting_user(actor)
        {
            return Err(AgentError::Forbidden);
        }
        let spec = self.pin_definition(spec)?;
        self.check_spec(actor, &spec).await?;
        let key = idempotency.map(|request| IdempotencyKey {
            principal_id: idempotency_principal(actor),
            key: request.key,
            request_sha256: request.request_sha256,
        });
        let id = AgentId::new(self.ids.ulid());
        Ok(self
            .repo
            .create(
                &self.audit(actor),
                id,
                &spec,
                acting_user(actor),
                key.as_ref(),
            )
            .await?)
    }

    pub async fn get(&self, actor: &Actor, id: AgentId) -> Result<Agent, AgentError> {
        self.load(actor, id).await
    }

    pub async fn list(&self, actor: &Actor) -> Result<Vec<Agent>, AgentError> {
        let Some(scopes) = self.agent_reach(actor) else {
            return Ok(self.repo.list_all().await?);
        };
        let read = Action::Read(AdminResource::Agents);
        let mut found: BTreeMap<AgentId, Agent> = BTreeMap::new();
        for scope in scopes {
            let whole = org_wide(&scope);
            for agent in self.repo.list_visible(scope).await? {
                if whole || allowed_spec(actor, read, &agent.spec) {
                    found.insert(agent.id, agent);
                }
            }
        }
        Ok(found.into_values().collect())
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
        spec: AgentSpec,
        edits: CredentialEdits,
    ) -> Result<u64, AgentError> {
        let existing = self.load_for_write(actor, id).await?;
        let spec = self.pin_definition(merged(&existing.spec, spec, edits)?)?;
        self.check_spec(actor, &spec).await?;
        Ok(self
            .repo
            .update(&self.audit(actor), id, expected_version, &spec)
            .await?)
    }

    pub async fn delete(&self, actor: &Actor, id: AgentId) -> Result<(), AgentError> {
        self.load_for_write(actor, id).await?;
        self.vectors.invalidate(&id);
        Ok(self.repo.delete(&self.audit(actor), id).await?)
    }

    pub async fn make_public(
        &self,
        actor: &Actor,
        id: AgentId,
        expected_version: u64,
    ) -> Result<u64, AgentError> {
        let agent = self.load(actor, id).await?;
        if agent.spec.owner_org.is_some() {
            return Err(AgentError::NotGlobal);
        }
        if !allowed(actor, Action::MakePublic(AdminResource::Agents), None) {
            return Err(AgentError::Forbidden);
        }
        Ok(self
            .repo
            .make_public(&self.audit(actor), id, expected_version)
            .await?)
    }

    /// The global agents that were made public.
    pub async fn public_listing(&self) -> Result<Vec<Agent>, AgentError> {
        Ok(self
            .repo
            .list_all()
            .await?
            .into_iter()
            .filter(|agent| agent.spec.owner_org.is_none() && agent.visibility == Publicity::Public)
            .collect())
    }

    /// Calls the agent's kill switch webhook once and records the result. With
    /// `disable_on_fire` the agent is disabled in the same transaction as the record, whatever
    /// the webhook answered: the administrator asked for it to stop. An agent without a kill
    /// switch is `None`: nothing was fired and nothing is recorded.
    pub async fn fire_kill_switch(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> Result<Option<Fired>, AgentError> {
        let agent = self.load_for_write(actor, id).await?;
        let Some(config) = &agent.spec.kill_switch else {
            return Ok(None);
        };
        let fired = fire(
            &self.outbound,
            &self.credentials,
            config,
            network_of(agent.spec.owner_org),
            self.timeouts.kill_switch,
        )
        .await;
        let details = json!({
            "url": fired.url,
            "method": fired.method,
            "status": fired.status,
            "response_body": fired.response_body,
            "error": fired.error,
            "outcome": fired.outcome.status(),
            "disable_on_fire": config.disable_on_fire,
        });
        self.repo
            .record_kill_switch(&self.audit(actor), id, &details, config.disable_on_fire)
            .await?;
        Ok(Some(fired))
    }

    pub async fn discover(
        &self,
        actor: &Actor,
        request: DiscoverRequest,
    ) -> Result<Value, AgentError> {
        if !allowed(actor, Action::Write(AdminResource::Agents), request.org) {
            return Err(AgentError::Forbidden);
        }
        let base =
            parse_http_url(&request.url).ok_or(AgentError::Invalid(SpecInvalid::BackendUrl))?;
        let platform = is_platform_admin(actor);
        let internal = litellm_domain::net::is_internal_host_literal(&base);
        if (internal || request.allow_private_network) && !platform {
            return Err(AgentError::PrivateNetworkNeedsPlatformAdmin);
        }
        let network = if request.allow_private_network {
            NetworkScope::PrivateAllowed
        } else {
            NetworkScope::PublicOnly
        };
        let query = match &request.mode {
            DiscoveryMode::WellKnownFallback => None,
            DiscoveryMode::LanggraphPlatform { assistant_id } if !assistant_id.is_empty() => {
                Some(assistant_id.as_str())
            }
            DiscoveryMode::LanggraphPlatform { .. } => {
                return Err(AgentError::Invalid(SpecInvalid::BackendUrl));
            }
        };
        for path in CARD_PATHS {
            if let Some(card) = self.fetch_card(&base, path, query, network).await {
                // One audit row per successful discovery (user ruling 2026-12-04); a refused or
                // failed discovery writes none. The card is not returned when the row cannot be
                // written.
                let details = json!({
                    "path": path,
                    "allow_private_network": request.allow_private_network,
                });
                self.repo
                    .record_discovery(
                        &self.audit(actor),
                        request.org,
                        &base.origin().ascii_serialization(),
                        &details,
                    )
                    .await?;
                return Ok(card);
            }
        }
        Err(AgentError::DiscoverFailed)
    }

    async fn fetch_card(
        &self,
        base: &url::Url,
        path: &str,
        assistant_id: Option<&str>,
        network: NetworkScope,
    ) -> Option<Value> {
        let mut url = base.clone();
        let joined = format!("{}{path}", url.path().trim_end_matches('/'));
        url.set_path(&joined);
        url.set_query(None);
        if let Some(assistant_id) = assistant_id {
            url.query_pairs_mut()
                .append_pair("assistant_id", assistant_id);
        }
        let call = OutboundCall {
            method: http::Method::GET,
            url,
            headers: Vec::new(),
            body: None,
            timeout: self.timeouts.discover,
            max_body_bytes: CARD_MAX_BYTES + 1,
            network,
        };
        let reply = self.outbound.send(&call).await.ok()?;
        if reply.status >= 400 || reply.body.len() > CARD_MAX_BYTES {
            return None;
        }
        serde_json::from_slice::<Value>(&reply.body)
            .ok()
            .filter(Value::is_object)
    }

    pub async fn grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grantee: Grantee,
    ) -> Result<GrantId, AgentError> {
        self.load_for_write(actor, agent).await?;
        let created_by = acting_user(actor).ok_or(AgentError::Forbidden)?;
        let id = GrantId::new(self.ids.ulid());
        self.repo
            .grant(&self.audit(actor), id, agent, grantee, created_by)
            .await?;
        Ok(id)
    }

    pub async fn revoke_grant(
        &self,
        actor: &Actor,
        agent: AgentId,
        grant: GrantId,
    ) -> Result<(), AgentError> {
        self.load_for_write(actor, agent).await?;
        Ok(self
            .repo
            .revoke_grant(&self.audit(actor), agent, grant)
            .await?)
    }

    pub async fn grants(
        &self,
        actor: &Actor,
        agent: AgentId,
    ) -> Result<Vec<AgentGrant>, AgentError> {
        let found = self.load(actor, agent).await?;
        let all = self.repo.grants(agent).await?;
        let sees_all = allowed(actor, Action::Read(AdminResource::Agents), None)
            || allowed(
                actor,
                Action::Write(AdminResource::Agents),
                found.spec.owner_org,
            );
        if sees_all {
            return Ok(all);
        }
        let own: Vec<OrgId> = self
            .agent_reach(actor)
            .unwrap_or_default()
            .iter()
            .filter(|scope| org_wide(scope))
            .map(|scope| scope.org)
            .collect();
        Ok(all
            .into_iter()
            .filter(|grant| own.contains(&grant.org))
            .collect())
    }

    /// The enabled agents `caller` can see. A health check keeps those whose card address
    /// answers below 500 and those that have none; a search ranks what is left.
    pub async fn listing(
        &self,
        caller: &Arc<Principal>,
        query: ListQuery,
    ) -> Result<Vec<Listed>, AgentError> {
        if query
            .search
            .as_ref()
            .is_some_and(|search| !(1..=SEARCH_TOP_K_MAX).contains(&search.top_k))
        {
            return Err(AgentError::TopKOutOfRange);
        }
        let scope = AgentScope {
            org: caller.org,
            team: Some(caller.team),
            project: caller.project,
        };
        let facts = self
            .grants
            .facts(caller.key, caller.team)
            .await
            .map_err(|error| {
                tracing::error!(event = "agent_listing_grants_unavailable", %error);
                AgentError::Unavailable
            })?;
        let granted = granted_agents(&facts);
        let visible: Vec<Agent> = self
            .repo
            .list_visible(scope)
            .await?
            .into_iter()
            .filter(|agent| reachable_by(agent, caller, &granted))
            .collect();
        let healthy = if query.health_check {
            self.healthy(visible).await
        } else {
            visible
        };
        match query.search {
            None => Ok(healthy
                .into_iter()
                .map(|agent| Listed { agent, score: None })
                .collect()),
            Some(search) => self.rank(caller, healthy, &search).await,
        }
    }

    async fn healthy(&self, agents: Vec<Agent>) -> Vec<Agent> {
        let checks = agents.iter().map(|agent| async move {
            let Some(url) = card_url(&agent.spec.card).and_then(|url| parse_http_url(&url)) else {
                return true;
            };
            let call = OutboundCall {
                method: http::Method::GET,
                url,
                headers: Vec::new(),
                body: None,
                timeout: self.timeouts.health_check,
                max_body_bytes: 0,
                network: network_of(agent.spec.owner_org),
            };
            self.outbound
                .send(&call)
                .await
                .is_ok_and(|reply| reply.status < 500)
        });
        let results = tokio::time::timeout(
            self.timeouts.health_gather,
            futures_util::future::join_all(checks),
        )
        .await;
        let Ok(results) = results else {
            tracing::warn!(event = "agent_health_check_timed_out");
            return agents
                .into_iter()
                .filter(|agent| card_url(&agent.spec.card).is_none())
                .collect();
        };
        agents
            .into_iter()
            .zip(results)
            .filter_map(|(agent, healthy)| healthy.then_some(agent))
            .collect()
    }

    async fn rank(
        &self,
        caller: &Arc<Principal>,
        agents: Vec<Agent>,
        search: &SearchQuery,
    ) -> Result<Vec<Listed>, AgentError> {
        let model = self
            .models
            .embedding_model(caller.org)
            .await
            .map_err(|error| {
                tracing::error!(event = "agent_search_model_unreadable", %error);
                AgentError::Unavailable
            })?
            .ok_or(AgentError::SearchNotConfigured)?;
        self.embed_missing(&agents, &model).await;
        let parent = SubCallParent {
            principal: Arc::clone(caller),
            request_id: None,
            origin: UsageOrigin::User,
            cancel: CancellationToken::new(),
            deadline: Instant::now() + self.timeouts.embed,
        };
        let reply = self
            .embedder
            .embed(
                &parent,
                &model,
                vec![search.text.clone()],
                self.timeouts.embed,
            )
            .await
            .map_err(|error| match error {
                SubCallError::BudgetDenied(failure) => AgentError::Budget(failure),
                _ => AgentError::SearchUnavailable,
            })?;
        let query = reply
            .vectors
            .into_iter()
            .next()
            .ok_or(AgentError::SearchUnavailable)?;
        let items: Vec<(AgentId, Arc<[f32]>)> = agents
            .iter()
            .filter_map(|agent| {
                let entry = self.vectors.get(&agent.id)?;
                (entry.version == agent.version && entry.model == model)
                    .then(|| (agent.id, Arc::clone(&entry.vector)))
            })
            .collect();
        let mut by_id: BTreeMap<AgentId, Agent> =
            agents.into_iter().map(|agent| (agent.id, agent)).collect();
        Ok(top_k(&query, &items, search.top_k)
            .into_iter()
            .filter_map(|(id, score)| {
                by_id.remove(&id).map(|agent| Listed {
                    agent,
                    score: Some(score),
                })
            })
            .collect())
    }

    /// Embeds the agents that have no current vector for `model`, as the system team of their
    /// owner (the platform's for a global agent). One that cannot be embedded stays out of the
    /// ranking and is tried again by the next search.
    async fn embed_missing(&self, agents: &[Agent], model: &str) {
        let missing: Vec<&Agent> = agents
            .iter()
            .filter(|agent| {
                self.vectors
                    .get(&agent.id)
                    .is_none_or(|entry| entry.version != agent.version || entry.model != model)
            })
            .collect();
        let owners: std::collections::BTreeSet<Option<OrgId>> =
            missing.iter().map(|agent| agent.spec.owner_org).collect();
        for owner in owners {
            let of_owner: Vec<&Agent> = missing
                .iter()
                .copied()
                .filter(|agent| agent.spec.owner_org == owner)
                .collect();
            let snapshot = self.snapshot.load();
            let parent = match SubCallParent::system(
                &snapshot,
                owner,
                UsageOrigin::System,
                CancellationToken::new(),
                Instant::now() + self.timeouts.embed * 4,
            ) {
                Ok(parent) => parent,
                Err(error) => {
                    tracing::warn!(event = "agent_embedding_unavailable", %error);
                    continue;
                }
            };
            for batch in of_owner.chunks(EMBED_BATCH) {
                let texts = batch
                    .iter()
                    .map(|agent| search_text(&agent.spec.name, &agent.spec.card))
                    .collect();
                let reply = self
                    .embedder
                    .embed(&parent, model, texts, self.timeouts.embed)
                    .await;
                match reply {
                    Ok(reply) if reply.vectors.len() == batch.len() => {
                        for (agent, vector) in batch.iter().zip(reply.vectors) {
                            self.vectors.insert(
                                agent.id,
                                Arc::new(Embedded {
                                    version: agent.version,
                                    model: model.to_owned(),
                                    vector: vector.into(),
                                }),
                            );
                        }
                    }
                    Ok(_) => tracing::warn!(event = "agent_embedding_mismatch"),
                    Err(error) => tracing::warn!(event = "agent_embedding_failed", %error),
                }
            }
        }
    }
}

/// The idempotency key of a create and the digest of the request it was first used with (the
/// canonical request without its secret fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyRequest {
    pub key: String,
    pub request_sha256: [u8; 32],
}
