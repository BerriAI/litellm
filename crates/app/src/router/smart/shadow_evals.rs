//! Management of the shadow evaluation jobs (design §8.24.7): who may start one and for what, the
//! start rules of the domain, and the read of a job with its funnel and outcomes.
//!
//! A job on a gateway-wide router is the platform's; a job on an organization's own router is
//! its administrator's, and every target must belong to that organization. A target that does not
//! exist and one outside the caller's reach give the same answer. The read of one job carries its
//! summaries, computed from its judged attempts, its last error and its target names, all fetched
//! only after the read was allowed.

use std::collections::BTreeMap;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Caller};
use litellm_domain::ids::{ApiKeyId, EventId, OrgId, ShadowEvalJobId, TeamId, UserId};
use litellm_domain::smart_routing::shadow::{
    DEFAULT_JUDGE_MODEL, Direction, JobIssue, JobRequest, validate_job,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::shadow_evals::{
    AttemptCell, JobVisibility, LegFunnel, LegRow, NewJob, NewLeg, ShadowEvalAdminRepo,
    ShadowEvalStoreError, Target, TargetKind,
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

/// The group of the attempts whose real turn was not classified.
const UNCLASSIFIED: &str = "UNCLASSIFIED";
/// The group of the attempts that recorded no real-arm model or no router arm.
const UNKNOWN: &str = "unknown";

/// The judged turns of one slice of a job, folded from its attempt cells.
#[derive(Debug, Clone, Default)]
struct Tally {
    turns: u64,
    real_wins: u64,
    shadow_wins: u64,
    ties: u64,
    confidence_sum: f64,
    confidences: u64,
    real_spend: Decimal,
    shadow_spend: Decimal,
    cache_hit_turns: u64,
    unpriced_turns: u64,
}

impl Tally {
    fn add(&mut self, cell: &AttemptCell) {
        self.turns += cell.turns;
        self.real_wins += cell.real_wins;
        self.shadow_wins += cell.shadow_wins;
        self.ties += cell.ties;
        self.confidence_sum += cell.confidence_sum;
        self.confidences += cell.confidences;
        self.real_spend += cell.real_spend;
        self.shadow_spend += cell.shadow_spend;
        self.cache_hit_turns += cell.cache_hit_turns;
        self.unpriced_turns += cell.unpriced_turns;
    }

    fn slice(&self, group: String) -> Value {
        let confidence = if self.confidences == 0 {
            0.0
        } else {
            (self.confidence_sum / self.confidences as f64 * 1000.0).round() / 1000.0
        };
        json!({
            "group": group,
            "turns": self.turns,
            "real_win_rate_pct": rate_pct(self.real_wins, self.turns),
            "shadow_win_rate_pct": rate_pct(self.shadow_wins, self.turns),
            "tie_rate_pct": rate_pct(self.ties, self.turns),
            "avg_judge_confidence": confidence,
            "real_spend": self.real_spend.to_string(),
            "shadow_spend": self.shadow_spend.to_string(),
            "cache_hit_turns": self.cache_hit_turns,
            "unpriced_turns": self.unpriced_turns,
        })
    }
}

/// `numerator` as a share of `denominator` in percent, one decimal; 0 without a denominator.
fn rate_pct(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        return 0.0;
    }
    (numerator as f64 * 1000.0 / denominator as f64).round() / 10.0
}

/// The cells summed per group, most judged turns first (equal counts by group).
fn slices(cells: &[AttemptCell], group: impl Fn(&AttemptCell) -> String) -> Vec<Value> {
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for cell in cells {
        tallies.entry(group(cell)).or_default().add(cell);
    }
    let mut ordered: Vec<(String, Tally)> = tallies.into_iter().collect();
    ordered.sort_by(|a, b| b.1.turns.cmp(&a.1.turns).then_with(|| a.0.cmp(&b.0)));
    ordered
        .into_iter()
        .map(|(group, tally)| tally.slice(group))
        .collect()
}

/// A job's verdicts computed from its judged attempts (design §8.24.7): by the tier of the real
/// turn, by the model that served the real arm, by router arm, and over the whole job with the
/// funnel of every leg. `None` while nothing was judged.
fn job_summaries(legs: &[LegRow], cells: &[AttemptCell]) -> Option<Value> {
    if cells.is_empty() {
        return None;
    }
    let mut overall = Tally::default();
    for cell in cells {
        overall.add(cell);
    }
    let mut funnel = LegFunnel::default();
    for leg in legs {
        funnel.not_sampled += leg.funnel.not_sampled;
        funnel.unjudgeable += leg.funnel.unjudgeable;
        funnel.shed += leg.funnel.shed;
        funnel.withheld += leg.funnel.withheld;
    }
    let tier = |cell: &AttemptCell| cell.tier.clone().unwrap_or_else(|| UNCLASSIFIED.to_owned());
    let model = |cell: &AttemptCell| {
        cell.real_model
            .clone()
            .unwrap_or_else(|| UNKNOWN.to_owned())
    };
    let router = |cell: &AttemptCell| {
        cell.router
            .map_or_else(|| UNKNOWN.to_owned(), |router| router.to_string())
    };
    Some(json!({
        "by_tier": slices(cells, tier),
        "by_model": slices(cells, model),
        "by_router": slices(cells, router),
        "judged": overall.turns,
        "unpriced_turns": overall.unpriced_turns,
        "errors": legs.iter().map(|leg| leg.outcomes.error).sum::<u64>(),
        "judge_cost": legs
            .iter()
            .map(|leg| leg.outcomes.judge_cost)
            .sum::<Decimal>()
            .to_string(),
        "overall_shadow_win_rate_pct": rate_pct(overall.shadow_wins, overall.turns),
        "overall_tie_rate_pct": rate_pct(overall.ties, overall.turns),
        "sampled_real_spend": overall.real_spend.to_string(),
        "sampled_shadow_spend": overall.shadow_spend.to_string(),
        "funnel": {
            "not_sampled": funnel.not_sampled,
            "unjudgeable": funnel.unjudgeable,
            "shed": funnel.shed,
            "withheld": funnel.withheld,
        },
    }))
}

/// The verdicts of one leg's own judged attempts; `None` while it has none.
fn leg_verdicts(leg: &LegRow, cells: &[AttemptCell]) -> Option<Value> {
    let mut tally = Tally::default();
    for cell in cells.iter().filter(|cell| cell.leg == leg.id) {
        tally.add(cell);
    }
    (tally.turns > 0).then(|| tally.slice(target_id(leg.target)))
}

/// What only the read of one job carries, fetched after the read was allowed: its judged attempt
/// cells, the text of its most recent error attempt and the display names of its targets.
#[derive(Debug, Clone, Default)]
pub struct JobRead {
    pub cells: Vec<AttemptCell>,
    /// A code or message the gateway wrote itself, never an upstream body.
    pub last_error: Option<String>,
    /// Per leg: a key's name, a team's name or a user's email; a leg without one is absent.
    pub target_names: Vec<(ShadowEvalJobId, String)>,
}

impl JobRead {
    fn target_name(&self, leg: ShadowEvalJobId) -> Option<&str> {
        self.target_names
            .iter()
            .find(|(id, _)| *id == leg)
            .map(|(_, name)| name.as_str())
    }
}

/// A job as the API shows it: its legs, each with its budget, funnel and outcomes. A read of one
/// job passes what it fetched and gets the summaries, the last error, and each leg's verdicts and
/// target name; a list passes nothing and shows all of them as `null`.
pub fn job_json(legs: &[LegRow], read: Option<&JobRead>) -> Option<Value> {
    let first = legs.first()?;
    let stopped = legs.iter().all(|leg| leg.stopped_at.is_some());
    let cells = read.map(|read| read.cells.as_slice());
    let summaries = cells.and_then(|cells| job_summaries(legs, cells));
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
            "target_name": read.and_then(|read| read.target_name(leg.id)),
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
            "verdicts": cells.and_then(|cells| leg_verdicts(leg, cells)),
        })).collect::<Vec<_>>(),
        "summaries": summaries,
        "last_error": read.and_then(|read| read.last_error.as_deref()),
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
        Ok(jobs
            .iter()
            .filter_map(|legs| job_json(legs, None))
            .collect())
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
        let read = JobRead {
            cells: self.repo.judged_cells(group_id).await.map_err(store)?,
            last_error: self.repo.last_error(group_id).await.map_err(store)?,
            target_names: self.repo.target_names(group_id).await.map_err(store)?,
        };
        job_json(&legs, Some(&read)).ok_or(AdminFailure::NotFound)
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
