//! The runtime of the shadow evaluation (design §8.24.7): which settled user turns are sampled for
//! which legs, what the runner replays and how the blind judge's answer is unmasked, what the
//! funnel counts when a request falls out, and the sealed staging of the replay body.
//!
//! The model call is the vendor boundary: `Calls` answers the arms and the judge with the replies a
//! case scripts and records what was asked (the origin, the model, the budget of the leg). The
//! pipeline's admission of a replay against the hard budget of its leg is covered with the real
//! ledger in `app::subcall`; the store's own behaviour with real PostgreSQL in
//! `infra_postgres::shadow_eval_runs` and with real Redis in `infra_redis::shadow_stage`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::admission::{AdmissionFailure, JobBudget};
use litellm_app::auth::Principal;
use litellm_app::guardrails::logging::{Billee, LoggedPrincipals};
use litellm_app::integrations::InternalConsumer;
use litellm_app::jobs::{Job, ShadowEvalCloseJob};
use litellm_app::router::smart::shadow_consumer::{
    ArmAccess, GroupNames, KeyArmAccess, ShadowEvalConsumer,
};
use litellm_app::router::smart::shadow_evals::{JobRead, job_json};
use litellm_app::router::smart::shadow_jobs::{ActiveLegs, FunnelCounters, FunnelFlusher, Stage};
use litellm_app::router::smart::shadow_runner::{ReplayCalls, ShadowRunner, SwapSource};
use litellm_app::router::smart::shadow_stage::{
    PendingShadow, STAGE_TTL, SealedStaging, ShadowStaging, ShadowTurn, StagedTurns, sampled,
};
use litellm_app::subcall::{SubCallError, SubCallOpts, SubCallParent};
use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cache::RetentionLimits;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EventId, InstanceId, ModelGroupId, OperationId,
    OrgId, RequestId, ShadowEvalJobId, TeamId,
};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::smart_routing::shadow::{Staged, StagedTurn, Surface};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{EventControls, UsageEvent, UsageEventStatus};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::cache::{RetentionError, RetentionSource};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::provider::UpstreamError;
use litellm_ports::shadow_evals::{
    ActiveLeg, AttemptCell, AttemptOutcome, LegFunnel, LegOutcomes, LegRow, NewAttempt,
    ShadowEvalRunRepo, ShadowEvalStoreError, Target, TargetKind,
};
use litellm_ports::smart_state::{ShadowStage, SmartStateError};
use litellm_protocol::chat;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use ulid::Ulid;

use crate::app::router::fixture::World;

fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

fn cents(n: i64) -> Decimal {
    Decimal::new(n, 2)
}

// ---------------------------------------------------------------- the store

/// What a key row holds: `None` = a key without a list of its own, `Some(Ok(None))` = the key is
/// gone, `Some(Err(()))` = the read fails.
type KeyModels = Option<Result<Option<Vec<String>>, ()>>;

#[derive(Clone, Default)]
struct Repo {
    legs: Arc<Mutex<Vec<ActiveLeg>>>,
    attempts: Arc<Mutex<Vec<NewAttempt>>>,
    funnel: Arc<Mutex<BTreeMap<String, LegFunnel>>>,
    unreadable: Arc<AtomicBool>,
    flush_fails: Arc<AtomicBool>,
    closed: Arc<Mutex<Vec<ShadowEvalJobId>>>,
    current_epoch: Arc<Mutex<u64>>,
    /// What the key row holds.
    key_models: Arc<Mutex<KeyModels>>,
}

impl Repo {
    fn with_legs(legs: Vec<ActiveLeg>) -> Repo {
        let repo = Repo::default();
        *repo.legs.lock().unwrap() = legs;
        repo
    }

    fn attempts(&self) -> Vec<NewAttempt> {
        self.attempts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn funnel_of(&self, leg: ShadowEvalJobId) -> LegFunnel {
        self.funnel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&leg.to_string())
            .cloned()
            .unwrap_or_default()
    }
}

impl ShadowEvalRunRepo for Repo {
    async fn key_allowed_models(
        &self,
        _: ApiKeyId,
    ) -> Result<Option<Vec<String>>, ShadowEvalStoreError> {
        match self.key_models.lock().unwrap().clone() {
            None => Ok(Some(Vec::new())),
            Some(Ok(listed)) => Ok(listed),
            Some(Err(())) => Err(ShadowEvalStoreError::Db("down".to_owned())),
        }
    }

    async fn active_legs(&self) -> Result<Vec<ActiveLeg>, ShadowEvalStoreError> {
        if self.unreadable.load(Ordering::SeqCst) {
            return Err(ShadowEvalStoreError::Db("down".to_owned()));
        }
        Ok(self.legs.lock().unwrap().clone())
    }

    async fn attempt_recorded(
        &self,
        leg: ShadowEvalJobId,
        request: Ulid,
        router: ModelGroupId,
    ) -> Result<bool, ShadowEvalStoreError> {
        Ok(self
            .attempts()
            .iter()
            .any(|a| a.leg == leg && a.request == request && a.router == router))
    }

    async fn record_attempt(&self, attempt: &NewAttempt) -> Result<bool, ShadowEvalStoreError> {
        self.attempts.lock().unwrap().push(attempt.clone());
        Ok(true)
    }

    async fn add_funnel(
        &self,
        deltas: &[(ShadowEvalJobId, LegFunnel)],
    ) -> Result<(), ShadowEvalStoreError> {
        if self.flush_fails.load(Ordering::SeqCst) {
            return Err(ShadowEvalStoreError::Db("down".to_owned()));
        }
        let mut funnel = self.funnel.lock().unwrap();
        for (leg, add) in deltas {
            let row = funnel.entry(leg.to_string()).or_default();
            row.not_sampled += add.not_sampled;
            row.unjudgeable += add.unjudgeable;
            row.shed += add.shed;
            row.withheld += add.withheld;
        }
        Ok(())
    }

    async fn close_due(
        &self,
        lease: &LeaderLease,
    ) -> Result<Vec<ShadowEvalJobId>, ShadowEvalStoreError> {
        let current = *self.current_epoch.lock().unwrap();
        if lease.epoch.0 < current {
            return Err(ShadowEvalStoreError::Fenced {
                mine: lease.epoch,
                current: LeaderEpoch(current),
            });
        }
        let closed = vec![ShadowEvalJobId::new(u(77))];
        self.closed.lock().unwrap().extend(closed.clone());
        Ok(closed)
    }
}

// ------------------------------------------------------------ the call side

/// What `Calls` answers a call of one origin with.
#[derive(Clone)]
enum Answer {
    Text(String),
    NoCost(String),
    Denied,
    TimedOut,
    /// The upstream failed and named its own error code.
    Upstream(String),
}

struct Seen {
    origin: UsageOrigin,
    request: Value,
    budget: (ShadowEvalJobId, Decimal),
}

#[derive(Default)]
struct Calls {
    script: Mutex<BTreeMap<String, VecDeque<Answer>>>,
    seen: Mutex<Vec<Seen>>,
    gate: Mutex<Option<Arc<Notify>>>,
}

impl Calls {
    fn answering(arm: &str, judge: &str) -> Arc<Calls> {
        let calls = Calls::default();
        calls.push(UsageOrigin::ShadowEval, Answer::Text(arm.to_owned()));
        calls.push(UsageOrigin::Judge, Answer::Text(judge.to_owned()));
        Arc::new(calls)
    }

    fn push(&self, origin: UsageOrigin, answer: Answer) {
        self.script
            .lock()
            .unwrap()
            .entry(format!("{origin:?}"))
            .or_default()
            .push_back(answer);
    }

    fn seen(&self) -> Vec<(UsageOrigin, Value, (ShadowEvalJobId, Decimal))> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|s| (s.origin, s.request.clone(), s.budget))
            .collect()
    }

    fn origins(&self) -> Vec<UsageOrigin> {
        self.seen().into_iter().map(|(origin, ..)| origin).collect()
    }
}

fn completion(text: &str) -> chat::Response {
    serde_json::from_value(json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "served-by-upstream",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }))
    .unwrap()
}

impl ReplayCalls for Calls {
    fn complete<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: chat::Request,
        _opts: SubCallOpts,
        budget: JobBudget,
    ) -> BoxFuture<'a, Result<(chat::Response, Option<Money>), SubCallError>> {
        Box::pin(async move {
            self.seen.lock().unwrap().push(Seen {
                origin: parent.origin,
                request: serde_json::to_value(&request).unwrap(),
                budget: (budget.leg, budget.hard_limit.amount()),
            });
            let gate = self.gate.lock().unwrap().clone();
            if let Some(gate) = gate {
                gate.notified().await;
            }
            let answer = self
                .script
                .lock()
                .unwrap()
                .get_mut(&format!("{:?}", parent.origin))
                .and_then(VecDeque::pop_front)
                .expect("a scripted answer for this origin");
            match answer {
                Answer::Text(text) => Ok((completion(&text), Some(Money::new(cents(2))))),
                Answer::NoCost(text) => Ok((completion(&text), None)),
                Answer::Denied => Err(SubCallError::BudgetDenied(AdmissionFailure::Forbidden)),
                Answer::TimedOut => Err(SubCallError::Timeout),
                Answer::Upstream(code) => Err(SubCallError::Upstream(UpstreamError {
                    class: UpstreamErrorClass::BadRequest,
                    status: Some(400),
                    provider_code: Some(code),
                    retry_after: None,
                    sent: true,
                })),
            }
        })
    }
}

struct Swap(bool);

impl SwapSource for Swap {
    fn swapped(&self) -> bool {
        self.0
    }
}

// ----------------------------------------------------------------- the data

/// The one caller of every case, so a leg built for it targets the principal a world uses.
fn principal() -> Arc<Principal> {
    static CALLER: OnceLock<Arc<Principal>> = OnceLock::new();
    Arc::clone(CALLER.get_or_init(|| {
        Arc::new(Principal {
            key: Some(ApiKeyId::new(u(9))),
            ..World::new().principal()
        })
    }))
}

fn leg_for(principal: &Principal, id: u64) -> ActiveLeg {
    ActiveLeg {
        id: ShadowEvalJobId::new(u(id)),
        target: Target {
            kind: TargetKind::Team,
            id: principal.team.ulid(),
        },
        routers: vec![ModelGroupId::new(u(101)), ModelGroupId::new(u(102))],
        models: Vec::new(),
        reverse: false,
        baseline_model: None,
        judge_model: "judge".to_owned(),
        shadow_percentage: Decimal::from(100),
        max_budget: Decimal::from(10),
    }
}

fn turn(router: Option<ModelGroupId>) -> StagedTurn {
    StagedTurn {
        chat: json!({"model": "gpt", "stream": true, "user": "u-1",
            "messages": [{"role": "user", "content": "hi"}]}),
        real_reply: "real answer".to_owned(),
        requested_model: "gpt".to_owned(),
        router,
        served_model: "gpt-served".to_owned(),
        tier: Some("simple".to_owned()),
        classifier_cost: None,
    }
}

fn usage_of(principal: &Principal, request: RequestId, origin: UsageOrigin) -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(1)),
        operation_id: OperationId::new(u(2)),
        request_id: request,
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin,
        parent_operation_id: None,
        parent_request_id: None,
        org: principal.org,
        team: principal.team,
        project: None,
        key: principal.key,
        user: principal.user,
        end_user: None,
        tags: Vec::new(),
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(cents(12)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(10)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: true,
        },
        session_id: None,
        credential_source: Some(CredentialSource::Deployment),
        event_at: "2026-11-01T00:00:00Z".parse().unwrap(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

fn wrapped(usage: UsageEvent) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq: 1,
        event_id: usage.event_id,
        kind: EventKind::Usage,
        org: Some(usage.org),
        team: Some(usage.team),
        key: usage.key,
        body: EventBody::Usage(Box::new(usage)),
        content: None,
    }
}

/// A request id the leg samples and one it does not, at half of the traffic.
fn sampled_and_not(leg: &ActiveLeg) -> (RequestId, RequestId) {
    let mut half = leg.clone();
    half.shadow_percentage = Decimal::from(50);
    let ids: Vec<RequestId> = (1..200).map(|n| RequestId::from_ulid(u(n))).collect();
    let hit = ids.iter().copied().find(|id| sampled(&half, *id)).unwrap();
    let miss = ids.iter().copied().find(|id| !sampled(&half, *id)).unwrap();
    (hit, miss)
}

// --------------------------------------------------------------- the world

struct Staged1(Mutex<Option<Result<Option<Staged>, ()>>>);

impl StagedTurns for Staged1 {
    fn read<'a>(
        &'a self,
        _: OrgId,
        _: TeamId,
        _: RequestId,
    ) -> BoxFuture<
        'a,
        Result<Option<Staged>, litellm_app::router::smart::shadow_stage::StageUnavailable>,
    > {
        let stored = self.0.lock().unwrap().clone();
        Box::pin(async move {
            match stored.unwrap_or(Ok(None)) {
                Ok(staged) => Ok(staged),
                Err(()) => Err(litellm_app::router::smart::shadow_stage::StageUnavailable),
            }
        })
    }
}

struct Principals(Option<Arc<Principal>>);

impl LoggedPrincipals for Principals {
    fn principal<'a>(&'a self, _: &'a UsageEvent) -> BoxFuture<'a, Option<Billee>> {
        Box::pin(async move {
            self.0.clone().map(|principal| Billee {
                principal,
                end_user: None,
            })
        })
    }
}

struct Names;

impl GroupNames for Names {
    fn name_of(&self, _: OrgId, group: ModelGroupId) -> Option<String> {
        match group.ulid() {
            id if id == u(101) => Some("router-a".to_owned()),
            id if id == u(102) => Some("router-b".to_owned()),
            _ => None,
        }
    }
}

/// Every arm allowed: the cases that are not about the key's allow-list.
struct OpenAccess;

impl ArmAccess for OpenAccess {
    fn allowed<'a>(&'a self, _: &'a Principal, models: &'a [String]) -> BoxFuture<'a, Vec<bool>> {
        Box::pin(async move { vec![true; models.len()] })
    }
}

struct World2 {
    principal: Arc<Principal>,
    repo: Repo,
    calls: Arc<Calls>,
    funnel: Arc<FunnelCounters>,
    tracker: TaskTracker,
    consumer: ShadowEvalConsumer<Calls, Repo>,
}

async fn world(
    legs: Vec<ActiveLeg>,
    staged: Option<Result<Option<Staged>, ()>>,
    ledger: bool,
    calls: Arc<Calls>,
    swap: bool,
    concurrency: usize,
) -> World2 {
    let repo = Repo::with_legs(legs);
    world_over(
        repo,
        principal(),
        Arc::new(OpenAccess),
        staged,
        ledger,
        (calls, swap, concurrency),
    )
    .await
}

async fn world_over(
    repo: Repo,
    principal: Arc<Principal>,
    access: Arc<dyn ArmAccess>,
    staged: Option<Result<Option<Staged>, ()>>,
    ledger: bool,
    (calls, swap, concurrency): (Arc<Calls>, bool, usize),
) -> World2 {
    let active = Arc::new(ActiveLegs::default());
    active.refresh(&repo, &mut 0).await;
    let funnel = Arc::new(FunnelCounters::default());
    let tracker = TaskTracker::new();
    let runner = Arc::new(ShadowRunner::new(
        (
            Arc::clone(&calls),
            Arc::new(repo.clone()),
            Arc::clone(&funnel),
        ),
        (
            Arc::new(Swap(swap)) as Arc<dyn SwapSource>,
            CancellationToken::new(),
            tracker.clone(),
        ),
        (concurrency, Duration::from_secs(5)),
    ));
    let consumer = ShadowEvalConsumer::new(
        (active, Arc::clone(&funnel)),
        (
            Arc::new(Staged1(Mutex::new(staged))) as Arc<dyn StagedTurns>,
            Arc::new(Principals(ledger.then(|| Arc::clone(&principal))))
                as Arc<dyn LoggedPrincipals>,
            Arc::new(Names) as Arc<dyn GroupNames>,
            access,
        ),
        runner,
    );
    World2 {
        principal,
        repo,
        calls,
        funnel,
        tracker,
        consumer,
    }
}

impl World2 {
    async fn handle(&self, usage: UsageEvent) {
        self.consumer.handle(&[wrapped(usage)]).await.unwrap();
        self.tracker.close();
        self.tracker.wait().await;
    }

    fn pending(&self, leg: ShadowEvalJobId) -> LegFunnel {
        self.funnel.pending_of(leg)
    }
}

fn judged(preference: &str) -> String {
    json!({"preference": preference, "confidence": 0.9}).to_string()
}

// ------------------------------------------------------------- the consumer

#[tokio::test]
async fn a_sampled_turn_is_replayed_through_every_candidate_router_and_judged_blind() {
    let probe = principal();
    let leg = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&leg);
    let calls = Calls::answering("shadow a", &judged("B"));
    calls.push(UsageOrigin::ShadowEval, Answer::Text("shadow b".to_owned()));
    calls.push(UsageOrigin::Judge, Answer::Text(judged("A")));
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        calls,
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    let attempts = w.repo.attempts();
    assert_eq!(attempts.len(), 2, "one attempt per router arm");
    assert_eq!(attempts[0].router, ModelGroupId::new(u(101)));
    assert_eq!(
        attempts[0].outcome,
        AttemptOutcome::Shadow,
        "B was the shadow, unswapped"
    );
    assert_eq!(attempts[1].router, ModelGroupId::new(u(102)));
    assert_eq!(
        attempts[1].outcome,
        AttemptOutcome::Real,
        "A was the real reply, unswapped"
    );
    assert_eq!(attempts[0].shadow_cost, cents(2));
    assert_eq!(attempts[0].judge_cost, cents(2));
    assert_eq!(attempts[0].real_cost, Some(cents(12)));
    assert!(attempts[0].real_cache_hit);
    assert_eq!(attempts[0].real_model.as_deref(), Some("gpt-served"));
    let seen = w.calls.seen();
    assert_eq!(
        w.calls.origins(),
        [
            UsageOrigin::ShadowEval,
            UsageOrigin::Judge,
            UsageOrigin::ShadowEval,
            UsageOrigin::Judge
        ]
    );
    assert_eq!(seen[0].1["model"], "router-a");
    assert_eq!(seen[2].1["model"], "router-b");
    assert_eq!(seen[1].1["model"], "judge");
    assert_eq!(seen[1].1["temperature"].as_f64(), Some(0.0));
    assert_eq!(seen[1].1["max_tokens"], 4096);
    for (_, _, budget) in &seen {
        assert_eq!(
            *budget,
            (leg.id, Decimal::from(10)),
            "every call is held to the leg budget"
        );
    }
    assert_eq!(seen[0].1["stream"], false, "an arm is not streamed");
    assert!(
        seen[0].1.get("user").is_none(),
        "no caller metadata goes along"
    );
}

#[tokio::test]
async fn an_event_of_another_origin_or_status_is_never_sampled() {
    let probe = principal();
    let leg = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&leg);
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;
    for origin in [
        UsageOrigin::ShadowEval,
        UsageOrigin::Judge,
        UsageOrigin::RouterClassifier,
    ] {
        w.handle(usage_of(&w.principal, hit, origin)).await;
    }
    let mut unsettled = usage_of(&w.principal, hit, UsageOrigin::User);
    unsettled.status = UsageEventStatus::Resolved;
    w.handle(unsettled).await;

    assert!(
        w.calls.seen().is_empty(),
        "no replay for a replay or an unsettled turn"
    );
    assert_eq!(
        w.pending(leg.id),
        LegFunnel::default(),
        "and nothing is counted either"
    );
}

#[tokio::test]
async fn a_turn_outside_the_slice_counts_not_sampled_and_nothing_runs() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.shadow_percentage = Decimal::from(50);
    let (_, miss) = sampled_and_not(&leg);
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, miss, UsageOrigin::User))
        .await;

    assert_eq!(w.pending(leg.id).not_sampled, 1);
    assert!(w.calls.seen().is_empty());
}

#[tokio::test]
async fn a_sampled_turn_without_a_body_or_a_billing_principal_counts_withheld() {
    let probe = principal();
    let leg = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&leg);
    for (staged, ledger, case) in [
        (Some(Ok(None)), true, "expired or never staged"),
        (Some(Err(())), true, "the stage cannot be read"),
        (
            Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
            false,
            "no billing scope in the ledger",
        ),
    ] {
        let w = world(
            vec![leg.clone()],
            staged,
            ledger,
            Arc::new(Calls::default()),
            false,
            16,
        )
        .await;
        w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
            .await;
        assert_eq!(w.pending(leg.id).withheld, 1, "{case}");
        assert!(w.calls.seen().is_empty(), "{case}");
    }
}

#[tokio::test]
async fn a_turn_that_cannot_be_judged_counts_unjudgeable() {
    let probe = principal();
    let leg = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&leg);
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Unjudgeable))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    assert_eq!(w.pending(leg.id).unjudgeable, 1);
    assert!(w.calls.seen().is_empty());
}

#[tokio::test]
async fn a_forward_leg_skips_turns_a_candidate_router_served_and_models_outside_its_filter() {
    let probe = principal();
    let mut forward = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&forward);
    let served_by_candidate = Staged::Turn(Box::new(turn(Some(ModelGroupId::new(u(101))))));
    let w = world(
        vec![forward.clone()],
        Some(Ok(Some(served_by_candidate))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;
    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;
    assert_eq!(
        w.pending(forward.id).not_sampled,
        1,
        "a candidate router already served it"
    );

    forward.models = vec!["another-model".to_owned()];
    let w = world(
        vec![forward.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;
    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;
    assert_eq!(
        w.pending(forward.id).not_sampled,
        1,
        "the request model is not in the filter"
    );
    assert!(w.calls.seen().is_empty());
}

#[tokio::test]
async fn a_reverse_leg_replays_only_turns_its_router_served_on_the_baseline_model() {
    let probe = principal();
    let mut reverse = leg_for(&probe, 1);
    reverse.reverse = true;
    reverse.routers = vec![ModelGroupId::new(u(101))];
    reverse.baseline_model = Some("baseline".to_owned());
    let (hit, _) = sampled_and_not(&reverse);

    let other = Staged::Turn(Box::new(turn(Some(ModelGroupId::new(u(102))))));
    let w = world(
        vec![reverse.clone()],
        Some(Ok(Some(other))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;
    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;
    assert_eq!(
        w.pending(reverse.id).not_sampled,
        1,
        "another router's turn is not this leg's"
    );

    let own = Staged::Turn(Box::new(turn(Some(ModelGroupId::new(u(101))))));
    let w = world(
        vec![reverse.clone()],
        Some(Ok(Some(own))),
        true,
        Calls::answering("baseline reply", &judged("tie")),
        false,
        16,
    )
    .await;
    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;
    let seen = w.calls.seen();
    assert_eq!(seen[0].1["model"], "baseline");
    let attempts = w.repo.attempts();
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].router, ModelGroupId::new(u(101)));
    assert_eq!(attempts[0].outcome, AttemptOutcome::Tie);
}

// --------------------------------------------------------------- the runner

#[tokio::test]
async fn the_swap_is_unmasked_so_a_vote_for_a_is_a_vote_for_the_shadow() {
    let probe = principal();
    let leg = leg_for(&probe, 1);
    let (hit, _) = sampled_and_not(&leg);
    let mut one = leg;
    one.routers.truncate(1);
    let w = world(
        vec![one],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Calls::answering("the shadow reply", &judged("A")),
        true,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    let attempts = w.repo.attempts();
    assert_eq!(attempts[0].outcome, AttemptOutcome::Shadow);
    assert_eq!(attempts[0].confidence, Some(0.9));
    let prompt = w.calls.seen()[1].1["messages"][1]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    let a = prompt
        .find("Response A:\nthe shadow reply")
        .expect("the shadow is shown as A");
    let b = prompt
        .find("Response B:\nreal answer")
        .expect("the real reply is shown as B");
    assert!(a < b);
}

#[tokio::test]
async fn an_answer_that_is_not_a_verdict_is_an_error_attempt_that_keeps_what_was_spent() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    let w = world(
        vec![leg],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Calls::answering("shadow", "I prefer the first one"),
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    let attempts = w.repo.attempts();
    assert_eq!(attempts[0].outcome, AttemptOutcome::Error);
    assert!(attempts[0].error.is_some());
    assert_eq!(attempts[0].shadow_cost, cents(2));
    assert_eq!(attempts[0].judge_cost, cents(2));
}

#[tokio::test]
async fn a_call_the_budget_refuses_counts_withheld_and_records_no_attempt() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    let calls = Arc::new(Calls::default());
    calls.push(UsageOrigin::ShadowEval, Answer::Denied);
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        calls,
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    assert!(w.repo.attempts().is_empty());
    assert_eq!(w.pending(leg.id).withheld, 1);
    assert_eq!(
        w.calls.origins(),
        [UsageOrigin::ShadowEval],
        "the judge is never asked"
    );
}

#[tokio::test]
async fn a_failed_arm_or_a_call_without_a_reported_cost_is_an_error_never_a_zero_cost() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    for (arm, expected) in [
        (Answer::TimedOut, "timeout"),
        (Answer::NoCost("reply".to_owned()), "cost_unreported"),
    ] {
        let calls = Arc::new(Calls::default());
        calls.push(UsageOrigin::ShadowEval, arm);
        let w = world(
            vec![leg.clone()],
            Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
            true,
            calls,
            false,
            16,
        )
        .await;
        w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
            .await;
        let attempts = w.repo.attempts();
        assert_eq!(attempts[0].outcome, AttemptOutcome::Error, "{expected}");
        assert_eq!(attempts[0].error.as_deref(), Some(expected));
        assert_eq!(attempts[0].shadow_cost, Decimal::ZERO);
    }
}

/// Ruling 112: the job read shows the last error text, so an upstream failure records only the
/// gateway's own code, never what the upstream said about it.
#[tokio::test]
async fn an_upstream_failure_records_the_gateway_code_and_never_the_upstream_text() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    let calls = Arc::new(Calls::default());
    calls.push(
        UsageOrigin::ShadowEval,
        Answer::Upstream("vendor said: invalid key sk-live-123".to_owned()),
    );
    let w = world(
        vec![leg],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        calls,
        false,
        16,
    )
    .await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    let attempts = w.repo.attempts();
    assert_eq!(attempts[0].outcome, AttemptOutcome::Error);
    assert_eq!(attempts[0].error.as_deref(), Some("upstream_error"));
}

#[tokio::test]
async fn an_arm_that_already_has_an_attempt_is_not_replayed_again() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        Arc::new(Calls::default()),
        false,
        16,
    )
    .await;
    w.repo.attempts.lock().unwrap().push(NewAttempt {
        leg: leg.id,
        request: hit.ulid(),
        router: leg.routers[0],
        outcome: AttemptOutcome::Tie,
        tier: None,
        real_model: None,
        shadow_model: None,
        confidence: None,
        judge_cost: Decimal::ZERO,
        shadow_cost: Decimal::ZERO,
        real_cost: None,
        real_classifier_cost: None,
        shadow_classifier_cost: None,
        real_cache_hit: false,
        error: None,
    });

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    assert!(w.calls.seen().is_empty());
    assert_eq!(w.repo.attempts().len(), 1);
}

#[tokio::test]
async fn a_replay_over_the_concurrency_cap_is_shed() {
    let probe = principal();
    let mut leg = leg_for(&probe, 1);
    leg.routers.truncate(1);
    let (hit, _) = sampled_and_not(&leg);
    let calls = Calls::answering("shadow", &judged("A"));
    let gate = Arc::new(Notify::new());
    *calls.gate.lock().unwrap() = Some(Arc::clone(&gate));
    let w = world(
        vec![leg.clone()],
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        calls,
        false,
        1,
    )
    .await;
    let usage = usage_of(&w.principal, hit, UsageOrigin::User);

    w.consumer.handle(&[wrapped(usage.clone())]).await.unwrap();
    w.consumer.handle(&[wrapped(usage)]).await.unwrap();
    assert_eq!(
        w.pending(leg.id).shed,
        1,
        "the second replay found every permit taken"
    );

    gate.notify_waiters();
    for _ in 0..50 {
        gate.notify_waiters();
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    w.tracker.close();
    w.tracker.wait().await;
    assert_eq!(w.repo.attempts().len(), 1, "only the first replay ran");
}

// -------------------------------------------------- legs, funnel and close

#[tokio::test]
async fn the_legs_of_a_request_are_those_that_target_its_key_its_team_or_its_user() {
    let p = principal();
    let team = leg_for(&p, 1);
    let mut key = leg_for(&p, 2);
    key.target = Target {
        kind: TargetKind::Key,
        id: p.key.unwrap().ulid(),
    };
    let mut other_key = leg_for(&p, 3);
    other_key.target = Target {
        kind: TargetKind::Key,
        id: u(555),
    };
    let mut user = leg_for(&p, 4);
    user.target = Target {
        kind: TargetKind::User,
        id: u(556),
    };
    let repo = Repo::with_legs(vec![team, key, other_key, user.clone()]);
    let legs = ActiveLegs::default();
    legs.refresh(&repo, &mut 0).await;

    let ids = |user_id| {
        let mut found: Vec<Ulid> = legs
            .of_request(p.key, p.team, user_id)
            .iter()
            .map(|leg| leg.id.ulid())
            .collect();
        found.sort();
        found
    };
    assert_eq!(ids(None), [u(1), u(2)]);
    assert_eq!(
        ids(Some(litellm_domain::ids::UserId::new(u(556)))),
        [u(1), u(2), u(4)]
    );
    assert!(legs.wants(p.key, p.team, None));
}

#[tokio::test]
async fn legs_that_cannot_be_confirmed_are_dropped_on_the_third_failed_read() {
    let p = principal();
    let repo = Repo::with_legs(vec![leg_for(&p, 1)]);
    let legs = ActiveLegs::default();
    let mut failures = 0;
    legs.refresh(&repo, &mut failures).await;
    assert!(legs.wants(p.key, p.team, None));

    repo.unreadable.store(true, Ordering::SeqCst);
    legs.refresh(&repo, &mut failures).await;
    legs.refresh(&repo, &mut failures).await;
    assert!(legs.wants(p.key, p.team, None), "kept for two failed reads");
    legs.refresh(&repo, &mut failures).await;
    assert!(
        !legs.wants(p.key, p.team, None),
        "a job that may have stopped no longer samples"
    );

    repo.unreadable.store(false, Ordering::SeqCst);
    legs.refresh(&repo, &mut failures).await;
    assert!(legs.wants(p.key, p.team, None), "a good read restores them");
    assert_eq!(failures, 0);
}

#[tokio::test]
async fn the_funnel_is_added_on_flush_and_a_failed_flush_keeps_its_counts() {
    let repo = Repo::default();
    let counters = Arc::new(FunnelCounters::default());
    let leg = ShadowEvalJobId::new(u(1));
    counters.add(leg, Stage::NotSampled);
    counters.add(leg, Stage::NotSampled);
    counters.add(leg, Stage::Shed);
    let flusher = FunnelFlusher::new(Arc::clone(&counters), repo.clone());

    repo.flush_fails.store(true, Ordering::SeqCst);
    flusher.flush_once().await;
    assert_eq!(
        counters.pending_of(leg).not_sampled,
        2,
        "a failed flush loses nothing"
    );
    counters.add(leg, Stage::Withheld);

    repo.flush_fails.store(false, Ordering::SeqCst);
    flusher.flush_once().await;
    let row = repo.funnel_of(leg);
    assert_eq!(
        (row.not_sampled, row.shed, row.withheld, row.unjudgeable),
        (2, 1, 1, 0)
    );
    assert_eq!(counters.pending_of(leg), LegFunnel::default());
}

fn lease(epoch: u64) -> LeaderLease {
    LeaderLease {
        job: JobName("shadow_eval_close"),
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

#[tokio::test]
async fn the_close_job_closes_for_the_current_leader_and_a_deposed_one_is_fenced() {
    let repo = Repo::default();
    *repo.current_epoch.lock().unwrap() = 5;
    let job = ShadowEvalCloseJob { repo: repo.clone() };

    let deposed = job.run_once(&lease(4)).await.unwrap_err();
    assert!(
        matches!(
            deposed,
            JobError::Fenced {
                mine: LeaderEpoch(4),
                current: LeaderEpoch(5)
            }
        ),
        "{deposed:?}"
    );
    assert!(repo.closed.lock().unwrap().is_empty());

    job.run_once(&lease(5)).await.unwrap();
    assert_eq!(repo.closed.lock().unwrap().len(), 1);
    assert!(job.admin_only());
}

// ---------------------------------------------------------------- staging

fn pending(chat: Option<Value>) -> PendingShadow {
    PendingShadow {
        principal: principal(),
        request_id: RequestId::from_ulid(u(3)),
        controls: EventControls::default(),
        surface: Surface::Chat,
        chat,
        requested_model: "gpt".to_owned(),
        router: None,
        tier: Some("complex".to_owned()),
        classifier_cost: Some(cents(1)),
    }
}

fn reply(text: &str) -> Value {
    serde_json::to_value(completion(text)).unwrap()
}

#[test]
fn a_complete_replayable_turn_is_staged_with_its_reply_and_facts() {
    let chat = json!({"model": "gpt", "messages": [{"role": "user", "content": "hi"}]});
    let staged = pending(Some(chat.clone()))
        .into_turn("gpt-served", Some(&reply("hello")))
        .staged;
    let Staged::Turn(turn) = staged else {
        panic!("a turn was expected: {staged:?}");
    };
    assert_eq!(turn.chat, chat);
    assert_eq!(turn.real_reply, "hello");
    assert_eq!(turn.served_model, "gpt-served");
    assert_eq!(turn.requested_model, "gpt");
    assert_eq!(turn.tier.as_deref(), Some("complex"));
    assert_eq!(turn.classifier_cost, Some(cents(1)));
}

#[test]
fn a_stream_an_empty_reply_and_a_hosted_web_search_are_staged_as_unjudgeable() {
    let chat = json!({"model": "gpt", "messages": [{"role": "user", "content": "hi"}]});
    let searching = json!({"model": "gpt", "messages": [], "web_search_options": {}});
    for (case, staged) in [
        (
            "a stream has no kept text",
            pending(None).into_turn("m", None).staged,
        ),
        (
            "no stream text without a response",
            pending(Some(chat.clone())).into_turn("m", None).staged,
        ),
        (
            "an empty reply cannot be judged",
            pending(Some(chat)).into_turn("m", Some(&reply(""))).staged,
        ),
        (
            "a hosted web search cannot be repeated",
            pending(Some(searching))
                .into_turn("m", Some(&reply("x")))
                .staged,
        ),
    ] {
        assert_eq!(staged, Staged::Unjudgeable, "{case}");
    }
}

#[derive(Default)]
struct MemStage {
    entries: Mutex<BTreeMap<String, (Vec<u8>, Duration)>>,
}

impl MemStage {
    fn key(org: OrgId, request: RequestId) -> String {
        format!("{org}|{request}")
    }
}

impl ShadowStage for MemStage {
    fn get<'a>(
        &'a self,
        org: OrgId,
        request: RequestId,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>> {
        Box::pin(async move {
            Ok(self
                .entries
                .lock()
                .unwrap()
                .get(&MemStage::key(org, request))
                .map(|(bytes, _)| bytes.clone()))
        })
    }

    fn set<'a>(
        &'a self,
        org: OrgId,
        request: RequestId,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            self.entries
                .lock()
                .unwrap()
                .insert(MemStage::key(org, request), (sealed.to_vec(), ttl));
            Ok(())
        })
    }
}

/// Seals the way the team data key does as far as these cases can see: the output is not the
/// plaintext, and it opens only for the team and the AAD it was sealed with.
struct BoundSealer;

impl BoundSealer {
    fn prefix(team: TeamId, aad: &[u8]) -> Vec<u8> {
        format!("sealed|{team}|{}|", hex::encode(aad)).into_bytes()
    }
}

impl ChunkSealer for BoundSealer {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let mut out = Self::prefix(team, aad);
            out.extend(plain.iter().rev());
            Ok(out)
        })
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let body = sealed
                .strip_prefix(Self::prefix(team, aad).as_slice())
                .ok_or(SealFailure::Failed)?;
            Ok(body.iter().rev().copied().collect())
        })
    }
}

struct Limits(RetentionLimits);

impl RetentionSource for Limits {
    fn limits<'a>(
        &'a self,
        _: OrgId,
        _: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(async move { Ok(self.0) })
    }
}

struct Staging {
    staging: SealedStaging,
    stage: Arc<MemStage>,
    principal: Arc<Principal>,
}

async fn staging(limits: RetentionLimits, percentage: i64) -> Staging {
    let principal = principal();
    let mut leg = leg_for(&principal, 1);
    leg.shadow_percentage = Decimal::from(percentage);
    let repo = Repo::with_legs(vec![leg]);
    let legs = Arc::new(ActiveLegs::default());
    legs.refresh(&repo, &mut 0).await;
    let stage = Arc::new(MemStage::default());
    Staging {
        staging: SealedStaging::new(
            legs,
            Arc::clone(&stage) as Arc<dyn ShadowStage>,
            Arc::new(BoundSealer),
            Arc::new(Limits(limits)),
        ),
        stage,
        principal,
    }
}

fn no_limits() -> RetentionLimits {
    RetentionLimits {
        org: None,
        team: None,
    }
}

fn staged_turn(s: &Staging, request: RequestId, controls: EventControls) -> ShadowTurn {
    let mut pending = pending(Some(
        json!({"model": "gpt", "messages": [{"role": "user", "content": "secret prompt"}]}),
    ));
    pending.principal = Arc::clone(&s.principal);
    pending.request_id = request;
    pending.controls = controls;
    pending.into_turn("gpt-served", Some(&reply("hello")))
}

#[tokio::test]
async fn a_staged_body_is_sealed_lives_ten_minutes_and_opens_only_for_its_team() {
    let s = staging(no_limits(), 100).await;
    let request = RequestId::from_ulid(u(3));
    assert!(s.staging.wants(&s.principal));

    s.staging
        .stage(staged_turn(&s, request, EventControls::default()))
        .await;

    let entries = s.stage.entries.lock().unwrap().clone();
    let (sealed, ttl) = entries.values().next().expect("the body is staged").clone();
    assert_eq!(ttl, STAGE_TTL);
    assert!(
        !String::from_utf8_lossy(&sealed).contains("secret"),
        "the prompt is not stored in the clear"
    );
    let read = s
        .staging
        .read(s.principal.org, s.principal.team, request)
        .await
        .unwrap();
    assert!(matches!(read, Some(Staged::Turn(_))));
    let other_team = TeamId::new(u(999));
    let foreign = s
        .staging
        .read(s.principal.org, other_team, request)
        .await
        .unwrap();
    assert_eq!(foreign, None, "another team cannot open it");
}

#[tokio::test]
async fn the_lifetime_is_the_shorter_of_ten_minutes_and_the_retention_and_zero_stages_nothing() {
    let request = RequestId::from_ulid(u(3));
    let short = staging(
        RetentionLimits {
            org: None,
            team: Some(Duration::from_secs(120)),
        },
        100,
    )
    .await;
    short
        .staging
        .stage(staged_turn(&short, request, EventControls::default()))
        .await;
    let ttl = short
        .stage
        .entries
        .lock()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .1;
    assert_eq!(ttl, Duration::from_secs(120));

    let zero = staging(
        RetentionLimits {
            org: Some(Duration::ZERO),
            team: None,
        },
        100,
    )
    .await;
    zero.staging
        .stage(staged_turn(&zero, request, EventControls::default()))
        .await;
    assert!(
        zero.stage.entries.lock().unwrap().is_empty(),
        "retention 0 keeps no body"
    );
}

#[tokio::test]
async fn a_masked_or_unlogged_request_and_a_request_outside_the_slice_are_not_staged() {
    let s = staging(no_limits(), 50).await;
    let leg = leg_for(&s.principal, 1);
    let (hit, miss) = sampled_and_not(&leg);
    for (case, request, controls) in [
        (
            "no_log",
            hit,
            EventControls {
                no_log: true,
                ..EventControls::default()
            },
        ),
        (
            "mask_input",
            hit,
            EventControls {
                mask_input: true,
                ..EventControls::default()
            },
        ),
        (
            "mask_output",
            hit,
            EventControls {
                mask_output: true,
                ..EventControls::default()
            },
        ),
        ("outside the slice", miss, EventControls::default()),
    ] {
        s.staging.stage(staged_turn(&s, request, controls)).await;
        assert!(s.stage.entries.lock().unwrap().is_empty(), "{case}");
    }
    s.staging
        .stage(staged_turn(&s, hit, EventControls::default()))
        .await;
    assert_eq!(
        s.stage.entries.lock().unwrap().len(),
        1,
        "the sampled, unmasked request is"
    );
}

#[tokio::test]
async fn a_principal_no_leg_targets_is_not_wanted() {
    let s = staging(no_limits(), 100).await;
    let stranger = Principal {
        team: TeamId::new(u(4242)),
        key: Some(ApiKeyId::new(u(4243))),
        ..(*s.principal).clone()
    };
    assert!(!s.staging.wants(&stranger));
}

// ------------------------------------------------ the key's own allow-list

/// A world whose snapshot holds the two routers the legs name, a caller with a key, and a store
/// that answers with `key_models` for that key.
async fn keyed(
    key_models: Option<Result<Option<Vec<String>>, ()>>,
) -> (World2, RequestId, ActiveLeg) {
    let mut fx = World::new();
    fx.smart_router_group("router-a", &[]);
    fx.smart_router_group("router-b", &[]);
    let snapshot = fx.publish().await;
    let caller = Arc::new(Principal {
        key: Some(ApiKeyId::new(u(9))),
        ..fx.principal()
    });
    let leg = leg_for(&caller, 1);
    let (hit, _) = sampled_and_not(&leg);
    let repo = Repo::with_legs(vec![leg.clone()]);
    *repo.key_models.lock().unwrap() = key_models;
    let access = Arc::new(KeyArmAccess {
        repo: repo.clone(),
        snapshot,
    });
    let calls = Calls::answering("shadow", &judged("B"));
    let w = world_over(
        repo,
        caller,
        access,
        Some(Ok(Some(Staged::Turn(Box::new(turn(None)))))),
        true,
        (calls, false, 16),
    )
    .await;
    (w, hit, leg)
}

#[tokio::test]
async fn an_arm_whose_model_the_key_may_not_use_is_withheld_and_never_replayed() {
    let (w, hit, leg) = keyed(Some(Ok(Some(vec!["router-a".to_owned()])))).await;

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    let attempts = w.repo.attempts();
    assert_eq!(attempts.len(), 1, "only the allowed arm runs");
    assert_eq!(attempts[0].router, ModelGroupId::new(u(101)));
    assert_eq!(w.pending(leg.id).withheld, 1, "the refused arm is counted");
    let models: Vec<Value> = w
        .calls
        .seen()
        .iter()
        .map(|s| s.1["model"].clone())
        .collect();
    assert!(!models.contains(&json!("router-b")), "{models:?}");
}

#[tokio::test]
async fn a_key_whose_allow_list_cannot_be_read_withholds_every_arm() {
    for (case, stored) in [
        ("the key row is gone", Some(Ok(None))),
        ("the read fails", Some(Err(()))),
    ] {
        let (w, hit, leg) = keyed(stored).await;

        w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
            .await;

        assert!(w.calls.seen().is_empty(), "{case}");
        assert!(w.repo.attempts().is_empty(), "{case}");
        assert_eq!(w.pending(leg.id).withheld, 2, "{case}: one per arm");
    }
}

#[tokio::test]
async fn an_arm_whose_model_the_key_allows_is_replayed() {
    let (w, hit, leg) = keyed(Some(Ok(Some(vec![
        "router-a".to_owned(),
        "router-b".to_owned(),
    ]))))
    .await;
    w.calls
        .push(UsageOrigin::ShadowEval, Answer::Text("shadow b".to_owned()));
    w.calls.push(UsageOrigin::Judge, Answer::Text(judged("A")));

    w.handle(usage_of(&w.principal, hit, UsageOrigin::User))
        .await;

    assert_eq!(w.repo.attempts().len(), 2);
    assert_eq!(w.pending(leg.id).withheld, 0);
}

// ---------------------------------------------------------------- the summaries of a job

fn summary_leg(id: u64, team: u64, funnel: LegFunnel, outcomes: LegOutcomes) -> LegRow {
    LegRow {
        id: ShadowEvalJobId::new(u(id)),
        group_id: u(1),
        owner: None,
        target: Target {
            kind: TargetKind::Team,
            id: u(team),
        },
        routers: vec![ModelGroupId::new(u(50)), ModelGroupId::new(u(51))],
        models: Vec::new(),
        reverse: false,
        baseline_model: None,
        judge_model: "judge".to_owned(),
        shadow_percentage: Decimal::from(5),
        max_budget: Some(Decimal::from(10)),
        created_at: jiff::Timestamp::UNIX_EPOCH,
        ends_at: jiff::Timestamp::UNIX_EPOCH,
        stopped_at: None,
        funnel,
        outcomes,
    }
}

/// A cell of `leg`: `(real, shadow, tie)` verdicts, `confidences` recorded with sum
/// `confidence_sum`, the spends in cents, the cache-served and the unpriced turns.
fn cell(
    leg: u64,
    (tier, model, router): (Option<&str>, &str, u64),
    (real, shadow, tie): (u64, u64, u64),
    (confidence_sum, confidences): (f64, u64),
    (real_spend, shadow_spend, cache_hit_turns, unpriced_turns): (i64, i64, u64, u64),
) -> AttemptCell {
    AttemptCell {
        leg: ShadowEvalJobId::new(u(leg)),
        tier: tier.map(str::to_owned),
        real_model: Some(model.to_owned()),
        router: Some(ModelGroupId::new(u(router))),
        turns: real + shadow + tie,
        real_wins: real,
        shadow_wins: shadow,
        ties: tie,
        confidence_sum,
        confidences,
        real_spend: cents(real_spend),
        shadow_spend: cents(shadow_spend),
        cache_hit_turns,
        unpriced_turns,
    }
}

fn group_of<'a>(slices: &'a Value, group: &str) -> &'a Value {
    slices
        .as_array()
        .unwrap()
        .iter()
        .find(|slice| slice["group"] == group)
        .unwrap_or_else(|| panic!("no slice {group} in {slices}"))
}

/// Design §8.24.7 "汇总（按 tier、模型、leg、路由器）在读取时从 attempts 计算": the read of a job folds
/// its judged attempt cells by tier (an unclassified turn under `UNCLASSIFIED`), by the model that
/// served the real arm, by router arm and per leg; rates are shares of judged turns, the mean
/// confidence counts only recorded confidences, the job totals sum every leg's errors, judge cost
/// and funnel, and slices come most judged turns first.
#[test]
fn the_read_of_a_job_summarizes_its_judged_attempts_by_tier_model_router_and_leg() {
    let legs = [
        summary_leg(
            10,
            20,
            LegFunnel {
                not_sampled: 7,
                shed: 1,
                ..LegFunnel::default()
            },
            LegOutcomes {
                error: 2,
                judge_cost: cents(30),
                ..LegOutcomes::default()
            },
        ),
        summary_leg(
            11,
            21,
            LegFunnel {
                withheld: 3,
                ..LegFunnel::default()
            },
            LegOutcomes {
                error: 1,
                judge_cost: cents(20),
                ..LegOutcomes::default()
            },
        ),
    ];
    let cells = [
        cell(
            10,
            (Some("SIMPLE"), "gpt-a", 50),
            (1, 2, 1),
            (3.0, 4),
            (40, 16, 0, 3),
        ),
        cell(
            10,
            (Some("COMPLEX"), "gpt-b", 51),
            (2, 0, 0),
            (1.0, 1),
            (30, 50, 1, 0),
        ),
        cell(11, (None, "gpt-a", 50), (0, 1, 0), (0.9, 1), (5, 1, 0, 1)),
    ];

    let read = JobRead {
        cells: cells.to_vec(),
        ..JobRead::default()
    };
    let job = job_json(&legs, Some(&read)).unwrap();
    let summaries = &job["summaries"];

    let tiers: Vec<&str> = summaries["by_tier"]
        .as_array()
        .unwrap()
        .iter()
        .map(|slice| slice["group"].as_str().unwrap())
        .collect();
    assert_eq!(
        tiers,
        ["SIMPLE", "COMPLEX", "UNCLASSIFIED"],
        "most judged turns first"
    );
    let simple = group_of(&summaries["by_tier"], "SIMPLE");
    assert_eq!(simple["turns"], 4);
    assert_eq!(simple["real_win_rate_pct"], 25.0);
    assert_eq!(simple["shadow_win_rate_pct"], 50.0);
    assert_eq!(simple["tie_rate_pct"], 25.0);
    assert_eq!(simple["avg_judge_confidence"], 0.75);
    assert_eq!(simple["real_spend"], "0.40");
    assert_eq!(simple["shadow_spend"], "0.16");
    let complex = group_of(&summaries["by_tier"], "COMPLEX");
    assert_eq!(
        complex["avg_judge_confidence"], 1.0,
        "only the recorded confidence counts"
    );
    assert_eq!(complex["cache_hit_turns"], 1);
    assert_eq!(complex["unpriced_turns"], 0);
    assert_eq!(
        group_of(&summaries["by_tier"], "SIMPLE")["unpriced_turns"],
        3
    );
    assert_eq!(
        group_of(&summaries["by_tier"], "UNCLASSIFIED")["unpriced_turns"],
        1
    );
    assert_eq!(
        group_of(&summaries["by_tier"], "UNCLASSIFIED")["shadow_win_rate_pct"],
        100.0
    );

    let gpt_a = group_of(&summaries["by_model"], "gpt-a");
    assert_eq!(gpt_a["turns"], 5, "both legs' turns on the model");
    assert_eq!(gpt_a["real_win_rate_pct"], 20.0);
    assert_eq!(gpt_a["shadow_win_rate_pct"], 60.0);
    assert_eq!(gpt_a["avg_judge_confidence"], 0.78);
    assert_eq!(gpt_a["real_spend"], "0.45");
    assert_eq!(
        gpt_a["unpriced_turns"], 4,
        "both legs' unpriced turns on the model"
    );
    assert_eq!(group_of(&summaries["by_model"], "gpt-b")["turns"], 2);

    let router_a = group_of(&summaries["by_router"], &u(50).to_string());
    assert_eq!(router_a["turns"], 5);
    assert_eq!(router_a["shadow_spend"], "0.17");
    assert_eq!(router_a["unpriced_turns"], 4);
    assert_eq!(
        group_of(&summaries["by_router"], &u(51).to_string())["turns"],
        2
    );

    assert_eq!(summaries["judged"], 7);
    assert_eq!(summaries["unpriced_turns"], 4);
    assert_eq!(
        summaries["errors"], 3,
        "error attempts are counted, not judged"
    );
    assert_eq!(summaries["judge_cost"], "0.50");
    assert_eq!(summaries["overall_shadow_win_rate_pct"], 42.9);
    assert_eq!(summaries["overall_tie_rate_pct"], 14.3);
    assert_eq!(summaries["sampled_real_spend"], "0.75");
    assert_eq!(summaries["sampled_shadow_spend"], "0.67");
    assert_eq!(
        summaries["funnel"],
        json!({"not_sampled": 7, "unjudgeable": 0, "shed": 1, "withheld": 3})
    );

    let first = &job["legs"][0]["verdicts"];
    assert_eq!(first["group"], TeamId::new(u(20)).to_string());
    assert_eq!(first["turns"], 6, "only the leg's own cells");
    assert_eq!(first["unpriced_turns"], 3);
    assert_eq!(job["legs"][1]["verdicts"]["turns"], 1);
    assert_eq!(job["legs"][1]["verdicts"]["unpriced_turns"], 1);
}

/// A list shows no summaries and no verdicts; a read before anything was judged shows `null`
/// summaries and `null` verdicts instead of empty zero rates.
#[test]
fn a_list_and_a_job_with_nothing_judged_show_no_summaries() {
    let legs = [summary_leg(
        10,
        20,
        LegFunnel::default(),
        LegOutcomes::default(),
    )];
    let cells = [cell(
        10,
        (Some("SIMPLE"), "gpt-a", 50),
        (1, 0, 0),
        (0.5, 1),
        (1, 1, 0, 0),
    )];

    let listed = job_json(&legs, None).unwrap();
    assert!(listed["summaries"].is_null());
    assert!(listed["legs"][0]["verdicts"].is_null());
    let unjudged = job_json(&legs, Some(&JobRead::default())).unwrap();
    assert!(unjudged["summaries"].is_null());
    assert!(unjudged["legs"][0]["verdicts"].is_null());
    let judged = JobRead {
        cells: cells.to_vec(),
        ..JobRead::default()
    };
    let judged = job_json(&legs, Some(&judged)).unwrap();
    assert_eq!(judged["summaries"]["judged"], 1);
}

/// Ruling 112 (design §8.24.7): the read of a job shows the text of its most recent error attempt
/// and each leg's target name, a leg whose target has no name shows `null`, and a list shows
/// neither.
#[test]
fn the_read_of_a_job_shows_its_last_error_and_target_names_and_a_list_shows_neither() {
    let legs = [
        summary_leg(10, 20, LegFunnel::default(), LegOutcomes::default()),
        summary_leg(11, 21, LegFunnel::default(), LegOutcomes::default()),
    ];
    let read = JobRead {
        last_error: Some("upstream_error".to_owned()),
        target_names: vec![(ShadowEvalJobId::new(u(11)), "support team".to_owned())],
        ..JobRead::default()
    };

    let job = job_json(&legs, Some(&read)).unwrap();
    assert_eq!(job["last_error"], "upstream_error");
    assert!(
        job["legs"][0]["target_name"].is_null(),
        "a target without a name: {job}"
    );
    assert_eq!(
        job["legs"][1]["target_name"], "support team",
        "the name of the leg's own target"
    );
    let quiet = job_json(&legs, Some(&JobRead::default())).unwrap();
    assert!(quiet["last_error"].is_null(), "no attempt failed");

    let listed = job_json(&legs, None).unwrap();
    assert!(listed["last_error"].is_null());
    assert!(listed["legs"][1]["target_name"].is_null());
}
