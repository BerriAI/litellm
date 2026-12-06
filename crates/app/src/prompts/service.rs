//! The prompt registry's use cases (design §8.23.1): create, append and patch versions, delete,
//! read, and the test render, with the authorization built from the stored rows.
//!
//! A row the caller cannot read is `NotFound`, exactly like one that does not exist, so an id never
//! tells another tenant that it exists. A caller that can read a row but may not write it gets
//! `Forbidden`.

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, Subject, Target, authorize,
};
use litellm_domain::ids::{
    CredentialId, EventId, OrgId, ProjectId, PromptId, PromptVersionId, TeamId, UserId,
};
use litellm_domain::platform::prompt::dotprompt::{split_roles, variables_forge_roles};
use litellm_domain::platform::prompt::merge::Params;
use litellm_domain::platform::prompt::source::{SourceConfig, SourceInvalid, TRACKED_REFS_MAX};
use litellm_domain::platform::prompt::template::{
    PromptTemplate, SourceKind, TemplateInvalid, valid_environment, valid_name,
};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdempotencyKey, principal_id as idempotency_principal};
use litellm_ports::platform::{
    AgentScope, CreatedPrompt, NewPrompt, NewSourcedPrompt, NewVersion, PatchedVersion, Prompt,
    PromptRepo, PromptRepoError, PromptSourceRepo, PromptVersion, TemplateEngine, TemplateError,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Value, json};

use crate::admin::tenancy::audit_entry;
use crate::agents::AgentCredentials;

pub const DEFAULT_ENVIRONMENT: &str = "development";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PromptError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the prompt name is not valid")]
    InvalidName,
    #[error("the environment is not valid")]
    InvalidEnvironment,
    #[error("{0}")]
    InvalidTemplate(TemplateInvalid),
    #[error("the template does not compile")]
    TemplateRejected { line: Option<usize> },
    #[error("only an inline or dotprompt prompt takes its versions from the API")]
    SourceNotAuthored,
    #[error("this kind of source is not available")]
    SourceKindNotSupported,
    #[error("{0}")]
    InvalidSource(SourceInvalid),
    #[error("a credential is not available to this prompt")]
    CredentialUnavailable,
    #[error("an address in a private network needs the platform administrator")]
    PrivateNetworkNeedsPlatformAdmin,
    #[error("a prompt of this owner already uses the name")]
    Duplicate,
    #[error("the prompt changed since it was read")]
    VersionConflict,
    #[error("the prompt is managed by the seed import")]
    SeedManaged,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("the template could not be rendered")]
    Render(TemplateError),
    #[error("a variable has the wrong type or a value starts a line with a role marker")]
    InvalidVariables,
    #[error("the template names no model")]
    NoModel,
    #[error("the rendered text holds no message")]
    NoMessages,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<PromptRepoError> for PromptError {
    fn from(error: PromptRepoError) -> PromptError {
        match error {
            PromptRepoError::NotFound => PromptError::NotFound,
            PromptRepoError::DuplicateName => PromptError::Duplicate,
            PromptRepoError::VersionConflict => PromptError::VersionConflict,
            PromptRepoError::SeedManaged => PromptError::SeedManaged,
            PromptRepoError::IdempotencyMismatch => PromptError::IdempotencyMismatch,
            PromptRepoError::Db(detail) => {
                tracing::error!(event = "prompt_store_failed", %detail);
                PromptError::Unavailable
            }
        }
    }
}

/// The prompts a key or a team is bound to: none bound means no restriction.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AllowedPrompts {
    #[default]
    Unrestricted,
    Only(BTreeSet<String>),
}

impl AllowedPrompts {
    pub fn permits(&self, name: &str) -> bool {
        match self {
            AllowedPrompts::Unrestricted => true,
            AllowedPrompts::Only(names) => names.contains(name),
        }
    }
}

/// What a create writes. Without `environment` the first version is `development`.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatePrompt {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_kind: SourceKind,
    pub description: Option<String>,
    pub environment: Option<String>,
    pub template: PromptTemplate,
}

/// What a create of a prompt whose versions come from an external source writes.
#[derive(Debug, Clone, PartialEq)]
pub struct CreateSourcedPrompt {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_kind: SourceKind,
    pub description: Option<String>,
    pub config: Value,
    pub credential: Option<CredentialId>,
    pub tracked_refs: Vec<String>,
}

/// The idempotency key of a create and the digest of the request it was first used with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyRequest {
    pub key: String,
    pub request_sha256: [u8; 32],
}

/// A `.prompt` text to render with variables, optionally with a conversation that replaces the
/// rendered user and assistant messages.
#[derive(Debug, Clone, PartialEq)]
pub struct TestPrompt {
    pub org: Option<OrgId>,
    pub dotprompt: String,
    pub variables: Value,
    pub conversation: Vec<Value>,
}

/// The streamed chat request a test render produces.
#[derive(Debug, Clone, PartialEq)]
pub struct TestRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub params: Params,
}

pub struct PromptService<R, E, C, G> {
    repo: R,
    engine: E,
    credentials: C,
    ids: G,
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

/// Whether the actor may take `action` on a prompt of `scope.org` through its role in `scope.team`.
fn allowed_in(actor: &Actor, action: Action, scope: &ReadScope) -> bool {
    let target = Target {
        org: Some(scope.org),
        team: scope.team,
        project: scope.project,
        ..Target::default()
    };
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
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

/// An organization the actor holds a role in, and the team that role is held through (`None` for an
/// organization role).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadScope {
    org: OrgId,
    team: Option<TeamId>,
    /// Set when the role is held through a project (a project administrator).
    project: Option<ProjectId>,
}

impl ReadScope {
    fn agent_scope(&self) -> AgentScope {
        AgentScope {
            org: self.org,
            team: self.team,
            project: self.project,
        }
    }
}

/// What a read of a prompt's versions shows: the templates, or only their metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptVersions {
    pub rows: Vec<PromptVersion>,
    /// `false` for a viewer, who sees which versions exist but not their templates.
    pub content_visible: bool,
}

fn environment_of(given: Option<&str>) -> Result<&str, PromptError> {
    let environment = given.unwrap_or(DEFAULT_ENVIRONMENT);
    if valid_environment(environment) {
        Ok(environment)
    } else {
        Err(PromptError::InvalidEnvironment)
    }
}

impl<R, E, C, G> PromptService<R, E, C, G>
where
    R: PromptRepo + PromptSourceRepo,
    E: TemplateEngine,
    C: AgentCredentials,
    G: IdGen,
{
    pub fn new(repo: R, engine: E, credentials: C, ids: G) -> PromptService<R, E, C, G> {
        PromptService {
            repo,
            engine,
            credentials,
            ids,
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    fn compile(&self, template: &PromptTemplate) -> Result<E::Compiled, PromptError> {
        self.engine
            .compile(template.content())
            .map_err(|error| match error {
                TemplateError::Syntax { line } => PromptError::TemplateRejected { line },
                _ => PromptError::TemplateRejected { line: None },
            })
    }

    /// The scopes the actor reads prompts in, from the visible scope of prompts (`visible_scope`,
    /// the rules `authorize` applies): its organizations, and the teams and projects it reads
    /// through, each resolved to its organization from the team and project rows (a team of a
    /// deleted organization or no longer live reaches none). A platform reader needs no scope.
    async fn read_scopes(&self, actor: &Actor) -> Result<Vec<ReadScope>, PromptError> {
        let (orgs, teams, projects) = match visible_scope(&actor.subject, AdminResource::Prompts) {
            VisibleScope::Platform | VisibleScope::Nothing => {
                (BTreeSet::new(), BTreeSet::new(), BTreeSet::new())
            }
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
        let mut scopes: Vec<ReadScope> = orgs
            .into_iter()
            .map(|org| ReadScope {
                org,
                team: None,
                project: None,
            })
            .collect();
        let teams: Vec<TeamId> = teams.into_iter().collect();
        let projects: Vec<ProjectId> = projects.into_iter().collect();
        if !projects.is_empty() {
            let found = self.repo.project_scopes(&projects).await?;
            scopes.extend(projects.into_iter().filter_map(|project| {
                found.get(&project).map(|(org, team)| ReadScope {
                    org: *org,
                    team: Some(*team),
                    project: Some(project),
                })
            }));
        }
        if !teams.is_empty() {
            let orgs = self.repo.team_orgs(&teams).await?;
            scopes.extend(teams.into_iter().filter_map(|team| {
                orgs.get(&team).map(|org| ReadScope {
                    org: *org,
                    team: Some(team),
                    project: None,
                })
            }));
        }
        Ok(scopes)
    }

    async fn can_read(&self, actor: &Actor, prompt: &Prompt) -> Result<bool, PromptError> {
        let read = Action::Read(AdminResource::Prompts);
        if allowed(actor, read, prompt.owner_org) {
            return Ok(true);
        }
        for scope in self.read_scopes(actor).await? {
            if !allowed_in(actor, read, &scope) {
                continue;
            }
            if let Some(owner) = prompt.owner_org {
                if owner == scope.org {
                    return Ok(true);
                }
                continue;
            }
            if self
                .repo
                .list_visible(scope.agent_scope())
                .await?
                .iter()
                .any(|visible| visible.id == prompt.id)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the actor reads the templates of `prompt`: every reader but a viewer does.
    async fn sees_content(&self, actor: &Actor, prompt: &Prompt) -> Result<bool, PromptError> {
        let without_viewer = Actor {
            subject: Subject {
                caller: actor.subject.caller.clone(),
                grants: actor
                    .subject
                    .grants
                    .iter()
                    .filter(|grant| grant.role != Role::Viewer)
                    .copied()
                    .collect(),
            },
            audit_id: actor.audit_id.clone(),
        };
        self.can_read(&without_viewer, prompt).await
    }

    async fn load(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> Result<Prompt, PromptError> {
        let prompt = self.repo.get(id).await?.ok_or(PromptError::NotFound)?;
        if permitted.permits(&prompt.name) && self.can_read(actor, &prompt).await? {
            Ok(prompt)
        } else {
            Err(PromptError::NotFound)
        }
    }

    async fn load_for_write(&self, actor: &Actor, id: PromptId) -> Result<Prompt, PromptError> {
        let prompt = self.load(actor, id, &AllowedPrompts::Unrestricted).await?;
        if !allowed(
            actor,
            Action::Write(AdminResource::Prompts),
            prompt.owner_org,
        ) {
            return Err(PromptError::Forbidden);
        }
        if prompt.managed_by_seed {
            return Err(PromptError::SeedManaged);
        }
        if !prompt.source_kind.is_authored() {
            return Err(PromptError::SourceNotAuthored);
        }
        Ok(prompt)
    }

    pub async fn create(
        &self,
        actor: &Actor,
        request: CreatePrompt,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<CreatedPrompt, PromptError> {
        if !allowed(
            actor,
            Action::Write(AdminResource::Prompts),
            request.owner_org,
        ) {
            return Err(PromptError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(PromptError::InvalidName);
        }
        if !request.source_kind.is_authored() {
            return Err(PromptError::SourceNotAuthored);
        }
        let environment = environment_of(request.environment.as_deref())?.to_owned();
        self.compile(&request.template)?;
        let key = idempotency.map(|request| IdempotencyKey {
            principal_id: idempotency_principal(actor),
            key: request.key,
            request_sha256: request.request_sha256,
        });
        let new = NewPrompt {
            owner_org: request.owner_org,
            name: request.name,
            source_kind: request.source_kind,
            description: request.description,
            environment,
            template: request.template,
        };
        Ok(self
            .repo
            .create(
                &self.audit(actor),
                PromptId::new(self.ids.ulid()),
                PromptVersionId::new(self.ids.ulid()),
                &new,
                acting_user(actor),
                key.as_ref(),
            )
            .await?)
    }

    /// Stores a prompt whose versions come from an external source: the configuration must parse for
    /// its kind, an address in a private network is the platform administrator's to name, and a
    /// credential must belong to the prompt's own owner. Its first version arrives with the sync, or
    /// with the first request that names a ref.
    pub async fn create_sourced(
        &self,
        actor: &Actor,
        request: CreateSourcedPrompt,
    ) -> Result<Prompt, PromptError> {
        if !allowed(
            actor,
            Action::Write(AdminResource::Prompts),
            request.owner_org,
        ) {
            return Err(PromptError::Forbidden);
        }
        if !valid_name(&request.name) {
            return Err(PromptError::InvalidName);
        }
        let config =
            SourceConfig::from_value(request.source_kind, &request.config).map_err(|reason| {
                match reason {
                    SourceInvalid::NotExternal => PromptError::SourceKindNotSupported,
                    other => PromptError::InvalidSource(other),
                }
            })?;
        let refs_valid = request.tracked_refs.len() <= TRACKED_REFS_MAX
            && request
                .tracked_refs
                .iter()
                .all(|reference| config.accepts_ref(reference));
        if !refs_valid {
            return Err(PromptError::InvalidSource(SourceInvalid::Ref));
        }
        let internal = litellm_domain::net::is_internal_host_literal(&config.base);
        if internal && !allowed(actor, Action::Write(AdminResource::Prompts), None) {
            return Err(PromptError::PrivateNetworkNeedsPlatformAdmin);
        }
        if let Some(credential) = request.credential {
            let usable = self
                .credentials
                .owner(credential)
                .await
                .map_err(|_| PromptError::Unavailable)?
                .is_some_and(|owner| owner.user.is_none() && owner.org == request.owner_org);
            if !usable {
                return Err(PromptError::CredentialUnavailable);
            }
        }
        let new = NewSourcedPrompt {
            owner_org: request.owner_org,
            name: request.name,
            source_kind: request.source_kind,
            description: request.description,
            config: request.config,
            credential: request.credential,
            tracked_refs: request.tracked_refs,
        };
        Ok(self
            .repo
            .create_sourced(&self.audit(actor), PromptId::new(self.ids.ulid()), &new)
            .await?)
    }

    /// Appends a new version to `environment` (the old `PUT`).
    pub async fn put(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        template: PromptTemplate,
    ) -> Result<PromptVersion, PromptError> {
        self.load_for_write(actor, id).await?;
        let environment = environment_of(environment)?;
        self.compile(&template)?;
        let new = NewVersion {
            id: PromptVersionId::new(self.ids.ulid()),
            environment,
            template: &template,
            created_by: acting_user(actor),
        };
        Ok(self
            .repo
            .append_version(&self.audit(actor), id, expected_version, &new)
            .await?)
    }

    /// Rewrites one version in place: `version_no` of `environment`, its latest when not given.
    pub async fn patch(
        &self,
        actor: &Actor,
        id: PromptId,
        expected_version: u64,
        environment: Option<&str>,
        version_no: Option<u32>,
        template: PromptTemplate,
    ) -> Result<PatchedVersion, PromptError> {
        self.load_for_write(actor, id).await?;
        let environment = environment_of(environment)?;
        self.compile(&template)?;
        Ok(self
            .repo
            .patch_version(
                &self.audit(actor),
                id,
                expected_version,
                environment,
                version_no,
                &template,
            )
            .await?)
    }

    pub async fn delete(&self, actor: &Actor, id: PromptId) -> Result<(), PromptError> {
        self.load_for_write(actor, id).await?;
        Ok(self.repo.soft_delete(&self.audit(actor), id).await?)
    }

    pub async fn info(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> Result<Prompt, PromptError> {
        self.load(actor, id, permitted).await
    }

    pub async fn versions(
        &self,
        actor: &Actor,
        id: PromptId,
        permitted: &AllowedPrompts,
    ) -> Result<PromptVersions, PromptError> {
        let prompt = self.load(actor, id, permitted).await?;
        let content_visible = self.sees_content(actor, &prompt).await?;
        let rows = self.repo.versions(id).await?;
        Ok(PromptVersions {
            rows,
            content_visible,
        })
    }

    pub async fn list(
        &self,
        actor: &Actor,
        permitted: &AllowedPrompts,
    ) -> Result<Vec<Prompt>, PromptError> {
        let mut found: BTreeMap<PromptId, Prompt> = BTreeMap::new();
        if allowed(actor, Action::Read(AdminResource::Prompts), None) {
            found.extend(
                self.repo
                    .list_all()
                    .await?
                    .into_iter()
                    .map(|prompt| (prompt.id, prompt)),
            );
        } else {
            for scope in self.read_scopes(actor).await? {
                if !allowed_in(actor, Action::Read(AdminResource::Prompts), &scope) {
                    continue;
                }
                found.extend(
                    self.repo
                        .list_visible(scope.agent_scope())
                        .await?
                        .into_iter()
                        .map(|prompt| (prompt.id, prompt)),
                );
            }
        }
        Ok(found
            .into_values()
            .filter(|prompt| permitted.permits(&prompt.name))
            .collect())
    }

    /// Reads a `.prompt` text into the stored template shape (the old
    /// `/utils/dotprompt_json_converter`).
    pub fn convert_dotprompt(&self, source: &str) -> Result<PromptTemplate, PromptError> {
        PromptTemplate::from_dotprompt(source).map_err(PromptError::InvalidTemplate)
    }

    /// Renders `request.dotprompt` with its variables and returns the chat request that would be
    /// sent, always streamed. The caller must be able to write prompts of `request.org`.
    pub fn test(&self, actor: &Actor, request: TestPrompt) -> Result<TestRequest, PromptError> {
        if !allowed(actor, Action::Write(AdminResource::Prompts), request.org) {
            return Err(PromptError::Forbidden);
        }
        let template = self.convert_dotprompt(&request.dotprompt)?;
        let model = template.model().ok_or(PromptError::NoModel)?.to_owned();
        if variables_forge_roles(&request.variables) || !template.accepts(&request.variables) {
            return Err(PromptError::InvalidVariables);
        }
        let compiled = self.compile(&template)?;
        let rendered = self
            .engine
            .render(&compiled, &request.variables)
            .map_err(PromptError::Render)?;
        let rendered_messages: Vec<Value> = split_roles(&rendered)
            .into_iter()
            .map(|message| json!({"role": message.role.as_str(), "content": message.content}))
            .collect();
        if rendered_messages.is_empty() {
            return Err(PromptError::NoMessages);
        }
        let messages = if request.conversation.is_empty() {
            rendered_messages
        } else {
            rendered_messages
                .into_iter()
                .filter(|message| message["role"] == "system")
                .chain(request.conversation)
                .collect()
        };
        let mut params = template.params();
        params.insert("stream".to_owned(), Value::Bool(true));
        Ok(TestRequest {
            model,
            messages,
            params,
        })
    }
}
