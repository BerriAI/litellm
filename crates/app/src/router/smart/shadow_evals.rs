//! Management of the shadow evaluation jobs (design §8.24.7): who may start one and for what, the
//! start rules of the domain, and the read of a job with its funnel and outcomes.
//!
//! A job on a gateway-wide router is the platform's; a job on an organization's own router is
//! its administrator's, and every target must belong to that organization. A target that does not
//! exist and one outside the caller's reach give the same answer.

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Caller};
use litellm_domain::ids::{ApiKeyId, EventId, OrgId, ShadowEvalJobId, TeamId, UserId};
use litellm_domain::smart_routing::shadow::{
    DEFAULT_JUDGE_MODEL, Direction, JobIssue, JobRequest, validate_job,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::shadow_evals::{
    JobVisibility, LegRow, NewJob, NewLeg, ShadowEvalAdminRepo, ShadowEvalStoreError, Target,
    TargetKind,
};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::admin::failure::{AdminFailure, FieldError};
use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

/// What a start asks for.
#[derive(Debug, Clone)]
pub struct StartSpec {
    /// The scope the router names resolve in; absent for gateway-wide routers.
    pub org: Option<OrgId>,
    pub key_ids: Vec<Ulid>,
    pub team_ids: Vec<Ulid>,
    pub user_ids: Vec<Ulid>,
    pub reverse: bool,
    pub router_names: Vec<String>,
    pub baseline_model: Option<String>,
    pub judge_model: Option<String>,
    pub shadow_percentage: Decimal,
    pub duration_days: Option<u32>,
    pub max_budget: Option<Decimal>,
    pub models: Vec<String>,
    pub max_turns_given: bool,
}

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn session_user(actor: &Actor) -> Option<UserId> {
    match &actor.subject.caller {
        Caller::Session { user } => Some(*user),
        _ => None,
    }
}

fn store(error: ShadowEvalStoreError) -> AdminFailure {
    match error {
        ShadowEvalStoreError::ActiveLeg => AdminFailure::Conflict,
        other => {
            tracing::error!(error = %other, "shadow evaluation storage failed");
            AdminFailure::Persistence
        }
    }
}

fn issue_field(issue: JobIssue) -> AdminFailure {
    let (path, reason) = match issue {
        JobIssue::TargetCount => (
            "targets",
            "key, team and user targets together must be 1 to 100",
        ),
        JobIssue::Percentage => ("shadow_percentage", "must be 0.1 to 100"),
        JobIssue::PercentagePrecision => ("shadow_percentage", "may have at most 2 decimals"),
        JobIssue::JudgeNotOrdinary => ("judge_model", "must be an ordinary model, not a router"),
        JobIssue::JudgeIsRouterTarget => {
            ("judge_model", "must not be a target of a candidate router")
        }
        JobIssue::Duration => ("duration_days", "must be 1 to 30"),
        JobIssue::Budget => ("max_budget", "must be 0.01 to 10000"),
        JobIssue::MaxTurnsRefused => ("max_turns", "is not accepted"),
        JobIssue::RouterCount => (
            "router_names",
            "a forward job names 1 to 4 routers, a reverse job exactly one",
        ),
        JobIssue::BaselineModel => (
            "baseline_model",
            "a reverse job needs a baseline model, a forward job none",
        ),
    };
    field(path, reason)
}

fn target_id(target: Target) -> String {
    match target.kind {
        TargetKind::Key => ApiKeyId::new(target.id).to_string(),
        TargetKind::Team => TeamId::new(target.id).to_string(),
        TargetKind::User => UserId::new(target.id).to_string(),
    }
}

/// A job as the API shows it: its legs, each with its budget, funnel and outcomes.
pub fn job_json(legs: &[LegRow]) -> Option<Value> {
    let first = legs.first()?;
    let stopped = legs.iter().all(|leg| leg.stopped_at.is_some());
    Some(json!({
        "id": ShadowEvalJobId::new(first.group_id),
        "org_id": first.owner,
        "direction": if first.reverse { "reverse" } else { "forward" },
        "router_group_ids": first.routers,
        "models": first.models,
        "baseline_model": first.baseline_model,
        "judge_model": first.judge_model,
        "shadow_percentage": first.shadow_percentage.to_string(),
        "created_at": first.created_at.to_string(),
        "active": !stopped,
        "legs": legs.iter().map(|leg| json!({
            "id": leg.id,
            "target_type": leg.target.kind.name(),
            "target_id": target_id(leg.target),
            "max_budget": leg.max_budget.map(|budget| budget.to_string()),
            "ends_at": leg.ends_at.to_string(),
            "stopped_at": leg.stopped_at.map(|at| at.to_string()),
            "funnel": {
                "not_sampled": leg.funnel.not_sampled,
                "unjudgeable": leg.funnel.unjudgeable,
                "shed": leg.funnel.shed,
                "withheld": leg.funnel.withheld,
            },
            "outcomes": {
                "real": leg.outcomes.real,
                "shadow": leg.outcomes.shadow,
                "tie": leg.outcomes.tie,
                "error": leg.outcomes.error,
                "judge_cost": leg.outcomes.judge_cost.to_string(),
                "shadow_cost": leg.outcomes.shadow_cost.to_string(),
            },
        })).collect::<Vec<_>>(),
    }))
}

/// The use cases behind `/admin/v1/shadow-evals`.
pub struct ShadowEvalAdmin<R, G, C> {
    repo: R,
    ids: G,
    clock: C,
}

impl<R, G, C> ShadowEvalAdmin<R, G, C>
where
    R: ShadowEvalAdminRepo,
    G: IdGen,
    C: Clock,
{
    pub fn new(repo: R, ids: G, clock: C) -> Self {
        Self { repo, ids, clock }
    }

    /// Starts a job: one leg per target, each with its own budget and stop state.
    pub async fn start(&self, actor: &Actor, spec: StartSpec) -> Result<Value, AdminFailure> {
        if !allowed(actor, Action::Write(AdminResource::ShadowEvals), spec.org) {
            return Err(AdminFailure::Forbidden);
        }
        let routers = self
            .repo
            .routers(spec.org, &spec.router_names)
            .await
            .map_err(store)?;
        if let Some(missing) = spec
            .router_names
            .iter()
            .position(|name| !routers.iter().any(|router| &router.name == name))
        {
            return Err(field(
                &format!("router_names[{missing}]"),
                "is not a router group",
            ));
        }
        let Some(first) = routers.first() else {
            return Err(field("router_names", "names no router group"));
        };
        let owner = first.owner;
        if routers.iter().any(|router| router.owner != owner) {
            return Err(field(
                "router_names",
                "routers of different owners cannot share a job",
            ));
        }
        if !allowed(actor, Action::Write(AdminResource::ShadowEvals), owner) {
            return Err(AdminFailure::Forbidden);
        }
        let judge = spec
            .judge_model
            .clone()
            .unwrap_or_else(|| DEFAULT_JUDGE_MODEL.to_owned());
        let judge_is_ordinary = self
            .repo
            .routers(spec.org, std::slice::from_ref(&judge))
            .await
            .map_err(store)?
            .is_empty();
        let targets: Vec<Target> = [
            (TargetKind::Key, &spec.key_ids),
            (TargetKind::Team, &spec.team_ids),
            (TargetKind::User, &spec.user_ids),
        ]
        .into_iter()
        .flat_map(|(kind, ids)| ids.iter().map(move |id| Target { kind, id: *id }))
        .collect();
        let valid = validate_job(&JobRequest {
            targets: targets.len(),
            direction: if spec.reverse {
                Direction::Reverse
            } else {
                Direction::Forward
            },
            router_groups: spec.router_names.clone(),
            baseline_model: spec.baseline_model.clone(),
            judge_model: spec.judge_model.clone(),
            judge_is_ordinary,
            judge_is_router_target: routers
                .iter()
                .any(|router| router.tier_targets.contains(&judge)),
            shadow_percentage: spec.shadow_percentage,
            duration_days: spec.duration_days,
            max_budget: spec.max_budget,
            max_turns_given: spec.max_turns_given,
        })
        .map_err(issue_field)?;
        if spec.reverse && !spec.models.is_empty() {
            return Err(field("models", "only a forward job may limit the models"));
        }
        for target in &targets {
            let orgs = self.repo.target_orgs(*target).await.map_err(store)?;
            let in_reach = match owner {
                Some(owner) => orgs.contains(&owner),
                None => !orgs.is_empty(),
            };
            if !in_reach {
                return Err(field(
                    &format!("{}_ids", target.kind.name()),
                    "names no target within the caller's reach",
                ));
            }
        }
        let now = self.clock.now();
        let ends_at = now
            .checked_add(jiff::SignedDuration::from_hours(
                i64::from(valid.duration_days) * 24,
            ))
            .map_err(|_| field("duration_days", "out of range"))?;
        let group_id = self.ids.ulid();
        let job = NewJob {
            group_id,
            owner,
            routers: routers.iter().map(|router| router.id).collect(),
            models: spec.models,
            reverse: spec.reverse,
            baseline_model: spec.baseline_model,
            judge_model: valid.judge_model,
            shadow_percentage: spec.shadow_percentage,
            max_budget: valid.max_budget,
            ends_at,
            created_by: session_user(actor),
            legs: targets
                .into_iter()
                .map(|target| NewLeg {
                    id: ShadowEvalJobId::new(self.ids.ulid()),
                    target,
                })
                .collect(),
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo.start(&audit, &job).await.map_err(store)?;
        self.get(actor, group_id).await
    }

    /// The jobs the caller may read, ordered by id after `after`.
    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<Value>, AdminFailure> {
        let visibility = match visible_scope(&actor.subject, AdminResource::ShadowEvals) {
            VisibleScope::Platform => JobVisibility::All,
            VisibleScope::Orgs(orgs) => JobVisibility::Orgs(orgs.into_iter().collect()),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                JobVisibility::Orgs(orgs.into_iter().collect())
            }
            _ => return Err(AdminFailure::Forbidden),
        };
        let legs = self
            .repo
            .list(&visibility, after, limit)
            .await
            .map_err(store)?;
        let mut jobs: Vec<Vec<LegRow>> = Vec::new();
        for leg in legs {
            match jobs.last_mut() {
                Some(current)
                    if current
                        .first()
                        .is_some_and(|first| first.group_id == leg.group_id) =>
                {
                    current.push(leg);
                }
                _ => jobs.push(vec![leg]),
            }
        }
        Ok(jobs.iter().filter_map(|legs| job_json(legs)).collect())
    }

    /// The legs of `group_id`, if the caller may read the job.
    async fn readable(&self, actor: &Actor, group_id: Ulid) -> Result<Vec<LegRow>, AdminFailure> {
        let legs = self.repo.get(group_id).await.map_err(store)?;
        let owner = legs.first().ok_or(AdminFailure::NotFound)?.owner;
        if allowed(actor, Action::Read(AdminResource::ShadowEvals), owner) {
            Ok(legs)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    pub async fn get(&self, actor: &Actor, group_id: Ulid) -> Result<Value, AdminFailure> {
        let legs = self.readable(actor, group_id).await?;
        job_json(&legs).ok_or(AdminFailure::NotFound)
    }

    /// Stops every active leg of the job.
    pub async fn stop(&self, actor: &Actor, group_id: Ulid) -> Result<Value, AdminFailure> {
        let legs = self.readable(actor, group_id).await?;
        let owner = legs.first().ok_or(AdminFailure::NotFound)?.owner;
        if !allowed(actor, Action::Write(AdminResource::ShadowEvals), owner) {
            return Err(AdminFailure::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .stop(&audit, group_id, session_user(actor))
            .await
            .map_err(store)?;
        self.get(actor, group_id).await
    }
}

/// What the HTTP layer needs from these use cases.
pub trait ShadowEvalFlows: Send + Sync + 'static {
    fn start(
        &self,
        actor: &Actor,
        spec: StartSpec,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;

    fn list(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<Value>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        group_id: Ulid,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;

    fn stop(
        &self,
        actor: &Actor,
        group_id: Ulid,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;
}

impl<R, G, C> ShadowEvalFlows for ShadowEvalAdmin<R, G, C>
where
    R: ShadowEvalAdminRepo + 'static,
    G: IdGen + 'static,
    C: Clock + 'static,
{
    async fn start(&self, actor: &Actor, spec: StartSpec) -> Result<Value, AdminFailure> {
        ShadowEvalAdmin::start(self, actor, spec).await
    }

    async fn list(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<Value>, AdminFailure> {
        ShadowEvalAdmin::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, group_id: Ulid) -> Result<Value, AdminFailure> {
        ShadowEvalAdmin::get(self, actor, group_id).await
    }

    async fn stop(&self, actor: &Actor, group_id: Ulid) -> Result<Value, AdminFailure> {
        ShadowEvalAdmin::stop(self, actor, group_id).await
    }
}
