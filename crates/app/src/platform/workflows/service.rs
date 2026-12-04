//! The workflow use cases. A run belongs to an organization, a team and the principal that made
//! it, and the principal's key rotating does not change that. Its owner sees it, team admins see
//! their team's runs, and organization admins and platform viewers see the organization's. For
//! anyone else a run is `NotFound`, exactly like one that does not exist. Writing needs a key with
//! the `workflows:write` scope held by an administrator or a service account.

use std::future::Future;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{AdminResource, Caller, KeyScope, Role, RoleScope};
use litellm_domain::ids::{EventId, TeamId, UserId, WorkflowRunId};
use litellm_domain::platform::limits::{
    MAX_WORKFLOW_JSON_BYTES, MAX_WORKFLOW_MESSAGE_BYTES, MAX_WORKFLOW_NAME_CHARS,
};
use litellm_domain::platform::workflow::{RunStatus, event_status};
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    NewWorkflowEvent, NewWorkflowMessage, NewWorkflowRun, WorkflowReach, WorkflowRepo,
    WorkflowRepoError, WorkflowRunChange, WorkflowRunQuery, WorkflowVisible,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::Value;

use super::{WorkflowEvent, WorkflowMessage, WorkflowRun};
use crate::admin::tenancy::audit_entry;
use crate::auth::Principal;
use crate::platform::{holds_role, principal_id};

pub const WORKFLOW_RUNS_DEFAULT: u64 = 50;
pub const WORKFLOW_RUNS_MAX: u64 = 250;
pub const WORKFLOW_EVENTS_DEFAULT: u64 = 100;
pub const WORKFLOW_EVENTS_MAX: u64 = 500;
pub const WORKFLOW_MESSAGES_DEFAULT: u64 = 100;
pub const WORKFLOW_MESSAGES_MAX: u64 = 500;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WorkflowError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("a name is empty or too long")]
    InvalidName,
    #[error("the limit is out of range")]
    InvalidLimit,
    #[error("an input, output, metadata, data or content field is larger than allowed")]
    TooLarge,
    #[error("an update needs a status, an output or metadata")]
    EmptyUpdate,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<WorkflowRepoError> for WorkflowError {
    fn from(error: WorkflowRepoError) -> WorkflowError {
        match error {
            WorkflowRepoError::NotFound => WorkflowError::NotFound,
            WorkflowRepoError::UnknownScope => WorkflowError::Forbidden,
            WorkflowRepoError::Db(detail) => {
                tracing::error!(event = "workflow_store_failed", %detail);
                WorkflowError::Unavailable
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewRunRequest {
    pub workflow_type: String,
    pub input: Option<Value>,
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunListQuery {
    pub workflow_type: Option<String>,
    pub statuses: Vec<String>,
    pub limit: u64,
}

/// What a patch changes: `None` keeps the field.
#[derive(Debug, Clone, PartialEq)]
pub struct RunPatch {
    pub status: Option<RunStatus>,
    pub output: Option<Value>,
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewEventRequest {
    pub event_type: String,
    pub step_name: String,
    pub data: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewMessageRequest {
    pub role: String,
    pub content: String,
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunDetail {
    pub run: WorkflowRun,
    pub latest_event: Option<WorkflowEvent>,
}

/// What the HTTP edge calls, behind one trait so that a route group holds one service type.
pub trait WorkflowFlows: Send + Sync + 'static {
    fn create_run(
        &self,
        caller: &Principal,
        request: NewRunRequest,
    ) -> impl Future<Output = Result<WorkflowRun, WorkflowError>> + Send;

    fn list_runs(
        &self,
        caller: &Principal,
        query: RunListQuery,
    ) -> impl Future<Output = Result<Vec<WorkflowRun>, WorkflowError>> + Send;

    fn get_run(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
    ) -> impl Future<Output = Result<RunDetail, WorkflowError>> + Send;

    fn update_run(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        patch: RunPatch,
    ) -> impl Future<Output = Result<WorkflowRun, WorkflowError>> + Send;

    fn append_event(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        request: NewEventRequest,
    ) -> impl Future<Output = Result<WorkflowEvent, WorkflowError>> + Send;

    fn list_events(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<WorkflowEvent>, WorkflowError>> + Send;

    fn append_message(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        request: NewMessageRequest,
    ) -> impl Future<Output = Result<WorkflowMessage, WorkflowError>> + Send;

    fn list_messages(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<WorkflowMessage>, WorkflowError>> + Send;
}

pub struct WorkflowService<R, G> {
    repo: R,
    ids: G,
}

fn is_org_admin(caller: &Principal) -> bool {
    holds_role(&caller.subject, Role::PlatformAdmin, RoleScope::Platform)
        || holds_role(&caller.subject, Role::OrgAdmin, RoleScope::Org(caller.org))
}

fn can_write(caller: &Principal) -> bool {
    caller.scopes.contains(&KeyScope::WorkflowsWrite)
        && (is_org_admin(caller) || caller.service_account.is_some())
}

fn reach(caller: &Principal) -> Result<WorkflowReach, WorkflowError> {
    if is_org_admin(caller)
        || holds_role(&caller.subject, Role::PlatformViewer, RoleScope::Platform)
    {
        return Ok(WorkflowReach::Org);
    }
    let owner = principal_id(caller).ok_or(WorkflowError::Forbidden)?;
    let teams: Vec<TeamId> = caller
        .subject
        .grants
        .iter()
        .filter_map(|grant| match (grant.role, grant.scope) {
            (Role::TeamAdmin, RoleScope::Team(team)) => Some(team),
            _ => None,
        })
        .collect();
    Ok(WorkflowReach::Own { owner, teams })
}

fn valid_name(name: &str) -> Result<(), WorkflowError> {
    if name.is_empty() || name.chars().count() > MAX_WORKFLOW_NAME_CHARS {
        return Err(WorkflowError::InvalidName);
    }
    Ok(())
}

fn within_json_limit(value: Option<&Value>) -> Result<(), WorkflowError> {
    let size = value.map_or(0, |value| {
        serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len())
    });
    if size > MAX_WORKFLOW_JSON_BYTES {
        return Err(WorkflowError::TooLarge);
    }
    Ok(())
}

fn page_limit(limit: u64, max: u64) -> Result<u64, WorkflowError> {
    if (1..=max).contains(&limit) {
        Ok(limit)
    } else {
        Err(WorkflowError::InvalidLimit)
    }
}

impl<R, G> WorkflowService<R, G>
where
    R: WorkflowRepo,
    G: IdGen,
{
    pub fn new(repo: R, ids: G) -> WorkflowService<R, G> {
        WorkflowService { repo, ids }
    }

    fn audit(&self, caller: &Principal) -> AuditEntry {
        let actor = Actor {
            subject: caller.subject.clone(),
            audit_id: principal_id(caller).unwrap_or_default(),
        };
        audit_entry(&actor, EventId::new(self.ids.ulid()))
    }

    async fn readable(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
    ) -> Result<WorkflowRun, WorkflowError> {
        self.repo
            .find_run(caller.org, id, &reach(caller)?)
            .await?
            .ok_or(WorkflowError::NotFound)
    }

    async fn writable(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
    ) -> Result<WorkflowRun, WorkflowError> {
        if !can_write(caller) {
            return Err(WorkflowError::Forbidden);
        }
        self.readable(caller, id).await
    }
}

impl<R, G> WorkflowFlows for WorkflowService<R, G>
where
    R: WorkflowRepo + 'static,
    G: IdGen + 'static,
{
    async fn create_run(
        &self,
        caller: &Principal,
        request: NewRunRequest,
    ) -> Result<WorkflowRun, WorkflowError> {
        if !can_write(caller) {
            return Err(WorkflowError::Forbidden);
        }
        let owner_principal = principal_id(caller).ok_or(WorkflowError::Forbidden)?;
        valid_name(&request.workflow_type)?;
        within_json_limit(request.input.as_ref())?;
        within_json_limit(request.metadata.as_ref())?;
        let new = NewWorkflowRun {
            id: WorkflowRunId::new(self.ids.ulid()),
            org: caller.org,
            team: caller.team,
            owner_principal,
            session_id: format!("wfs_{}", self.ids.ulid()),
            workflow_type: request.workflow_type,
            input: request.input,
            metadata: request.metadata,
        };
        Ok(self.repo.create_run(&self.audit(caller), &new).await?)
    }

    async fn list_runs(
        &self,
        caller: &Principal,
        query: RunListQuery,
    ) -> Result<Vec<WorkflowRun>, WorkflowError> {
        let query = WorkflowRunQuery {
            reach: reach(caller)?,
            workflow_type: query.workflow_type,
            statuses: query.statuses,
            limit: page_limit(query.limit, WORKFLOW_RUNS_MAX)?,
        };
        Ok(self.repo.list_runs(caller.org, &query).await?)
    }

    async fn get_run(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
    ) -> Result<RunDetail, WorkflowError> {
        let run = self.readable(caller, id).await?;
        let latest_event = self.repo.latest_event(id).await?;
        Ok(RunDetail { run, latest_event })
    }

    async fn update_run(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        patch: RunPatch,
    ) -> Result<WorkflowRun, WorkflowError> {
        if patch.status.is_none() && patch.output.is_none() && patch.metadata.is_none() {
            return Err(WorkflowError::EmptyUpdate);
        }
        within_json_limit(patch.output.as_ref())?;
        within_json_limit(patch.metadata.as_ref())?;
        self.writable(caller, id).await?;
        let change = WorkflowRunChange {
            status: patch.status,
            output: patch.output.as_ref(),
            metadata: patch.metadata.as_ref(),
        };
        Ok(self
            .repo
            .update_run(&self.audit(caller), caller.org, id, &change)
            .await?)
    }

    async fn append_event(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        request: NewEventRequest,
    ) -> Result<WorkflowEvent, WorkflowError> {
        valid_name(&request.event_type)?;
        valid_name(&request.step_name)?;
        within_json_limit(request.data.as_ref())?;
        self.writable(caller, id).await?;
        let new = NewWorkflowEvent {
            id: EventId::new(self.ids.ulid()),
            event_type: &request.event_type,
            step_name: &request.step_name,
            data: request.data.as_ref(),
            status: event_status(&request.event_type),
        };
        Ok(self.repo.append_event(caller.org, id, &new).await?)
    }

    async fn list_events(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<WorkflowEvent>, WorkflowError> {
        let limit = page_limit(limit, WORKFLOW_EVENTS_MAX)?;
        self.readable(caller, id).await?;
        Ok(self.repo.list_events(id, limit).await?)
    }

    async fn append_message(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        request: NewMessageRequest,
    ) -> Result<WorkflowMessage, WorkflowError> {
        valid_name(&request.role)?;
        if request.content.len() > MAX_WORKFLOW_MESSAGE_BYTES {
            return Err(WorkflowError::TooLarge);
        }
        self.writable(caller, id).await?;
        let new = NewWorkflowMessage {
            id: EventId::new(self.ids.ulid()),
            role: &request.role,
            content: &request.content,
            session_id: request.session_id.as_deref(),
        };
        Ok(self.repo.append_message(caller.org, id, &new).await?)
    }

    async fn list_messages(
        &self,
        caller: &Principal,
        id: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<WorkflowMessage>, WorkflowError> {
        let limit = page_limit(limit, WORKFLOW_MESSAGES_MAX)?;
        self.readable(caller, id).await?;
        Ok(self.repo.list_messages(id, limit).await?)
    }
}

/// The reads of the management API: the same runs, events and messages, for the actor of a
/// console session or an administration key. What an actor may read is its visible scope of the
/// `Workflows` resource, so a run it may not see is `NotFound` and an actor that holds no role
/// that reads workflows is `Forbidden`. Writes stay on the data-plane routes.
pub trait WorkflowAdminFlows: Send + Sync + 'static {
    fn read_runs(
        &self,
        actor: &Actor,
        query: RunListQuery,
    ) -> impl Future<Output = Result<Vec<WorkflowRun>, WorkflowError>> + Send;

    fn read_run(
        &self,
        actor: &Actor,
        id: WorkflowRunId,
    ) -> impl Future<Output = Result<RunDetail, WorkflowError>> + Send;

    fn read_events(
        &self,
        actor: &Actor,
        id: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<WorkflowEvent>, WorkflowError>> + Send;

    fn read_messages(
        &self,
        actor: &Actor,
        id: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<WorkflowMessage>, WorkflowError>> + Send;
}

/// The runs `actor` may read, from its visible scope and nothing else: the owner part exists only
/// where `visible_scope` returned an own part, and is limited to the teams of that part. A key that
/// reads no administrative scope sees the runs it recorded itself, and nothing of its owner's other
/// keys. A scope that reaches no run (nothing for any other caller, or only projects, which no role
/// reads workflows through) is refused.
fn visible_to(actor: &Actor) -> Result<WorkflowVisible, WorkflowError> {
    let owner = |user: UserId| format!("user:{user}");
    let none = WorkflowVisible::default;
    match visible_scope(&actor.subject, AdminResource::Workflows) {
        VisibleScope::Nothing => match actor.subject.caller {
            Caller::Key { key, .. } => Ok(WorkflowVisible {
                principal: Some(format!("key:{key}")),
                ..none()
            }),
            Caller::Session { .. } | Caller::External { .. } | Caller::MasterKey => {
                Err(WorkflowError::Forbidden)
            }
        },
        VisibleScope::Projects(_) => Err(WorkflowError::Forbidden),
        VisibleScope::Platform => Ok(WorkflowVisible {
            platform: true,
            ..none()
        }),
        VisibleScope::Orgs(orgs) => Ok(WorkflowVisible {
            orgs: orgs.into_iter().collect(),
            ..none()
        }),
        VisibleScope::Teams(teams) => Ok(WorkflowVisible {
            teams: teams.into_iter().collect(),
            ..none()
        }),
        VisibleScope::Own { user, teams } => Ok(WorkflowVisible {
            own: Some((owner(user), teams.into_iter().collect())),
            ..none()
        }),
        VisibleScope::Scoped {
            orgs, teams, own, ..
        } => Ok(WorkflowVisible {
            orgs: orgs.into_iter().collect(),
            teams: teams.into_iter().collect(),
            own: own.map(|(user, own_teams)| (owner(user), own_teams.into_iter().collect())),
            ..none()
        }),
    }
}

impl<R, G> WorkflowService<R, G>
where
    R: WorkflowRepo,
    G: IdGen,
{
    async fn visible_run(
        &self,
        visible: &WorkflowVisible,
        id: WorkflowRunId,
    ) -> Result<WorkflowRun, WorkflowError> {
        self.repo
            .find_visible_run(id, visible)
            .await?
            .ok_or(WorkflowError::NotFound)
    }
}

impl<R, G> WorkflowAdminFlows for WorkflowService<R, G>
where
    R: WorkflowRepo + 'static,
    G: IdGen + 'static,
{
    async fn read_runs(
        &self,
        actor: &Actor,
        query: RunListQuery,
    ) -> Result<Vec<WorkflowRun>, WorkflowError> {
        let visible = visible_to(actor)?;
        let limit = page_limit(query.limit, WORKFLOW_RUNS_MAX)?;
        Ok(self
            .repo
            .list_visible_runs(
                &visible,
                query.workflow_type.as_deref(),
                &query.statuses,
                limit,
            )
            .await?)
    }

    async fn read_run(&self, actor: &Actor, id: WorkflowRunId) -> Result<RunDetail, WorkflowError> {
        let run = self.visible_run(&visible_to(actor)?, id).await?;
        let latest_event = self.repo.latest_event(id).await?;
        Ok(RunDetail { run, latest_event })
    }

    async fn read_events(
        &self,
        actor: &Actor,
        id: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<WorkflowEvent>, WorkflowError> {
        let limit = page_limit(limit, WORKFLOW_EVENTS_MAX)?;
        self.visible_run(&visible_to(actor)?, id).await?;
        Ok(self.repo.list_events(id, limit).await?)
    }

    async fn read_messages(
        &self,
        actor: &Actor,
        id: WorkflowRunId,
        limit: u64,
    ) -> Result<Vec<WorkflowMessage>, WorkflowError> {
        let limit = page_limit(limit, WORKFLOW_MESSAGES_MAX)?;
        self.visible_run(&visible_to(actor)?, id).await?;
        Ok(self.repo.list_messages(id, limit).await?)
    }
}
