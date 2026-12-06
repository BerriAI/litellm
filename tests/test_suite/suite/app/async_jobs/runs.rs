//! Eval runs, assistants runs and background interactions over the real ledger, PostgreSQL, Redis
//! and the team data key (plan P4 Task 20; design §8.18.3 D).
//!
//! D2 exception (plan Global Constraints, OD-8): the provider side is the typed port stub
//! `StubRuns`. It answers what the case scripts and imitates no provider's bytes. Creation,
//! admission, the poller, settlement, ownership, id rewriting and the views run for real.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::config::Snapshot;
use litellm_app::error::AppError;
use litellm_app::inference::{AssistantsRunCreate, CallResponse, ResponseBody, RunShown};
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig, decode_body};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_app::jobs::runs::{
    AssistantsRunsEndpoint, AssistantsRunsService, EvalRunsEndpoint, EvalRunsService,
    InteractionsBackground, InteractionsService,
};
use litellm_app::pricing::versions::{PriceBook, PriceBookError, StoredPriceBook};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{InstanceId, OperationId, RequestId};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::policy::{DeploymentParams, Hedge, RoutingPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::Usage;
use litellm_infra_postgres::admin_pricing::PgPricingAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{AsyncJobRepo, AsyncJobRow, JobMetrics};
use litellm_ports::provider::{StreamItem, UpstreamError};
use litellm_ports::resources::{Finish, NewBinding, NewResource, ResourceRepo};
use litellm_protocol::{assistants, evals, interactions};
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::stub_runs::{
    EVAL_RUN_REF, INTERACTION_REF, STUB_RUNS, StubRuns, eval_run, interaction, locked, run,
};
use super::{LEAK, MODEL, Recorder, StubJobs, World, money};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::{Rig, closed_base, offset_from_now, price_content};
use crate::support::bounded;

const UPSTREAM: &str = "gpt-4o";

/// The output cap of every assistants run: a phase is bounded by it, and the usage the stub settles
/// over two phases (up to 1200 in, 700 out) stays within the operation's bound, so no settlement
/// is a contract overage that pauses the deployment for hard budgets.
const RUN_COMPLETION_CAP: u64 = 1_000;

/// The input size of a background interaction, which bounds the usage the stub settles.
const INTERACTION_INPUT_BYTES: usize = 100;

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn hard(limit: &str) -> Budget {
    Budget {
        hard_limit: Some(money(limit)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

fn soft(limit: &str) -> Budget {
    Budget {
        hard_limit: None,
        soft_limit: Some(money(limit)),
        period: BudgetPeriod::Month,
    }
}

fn rid() -> RequestId {
    RequestId::from_ulid(Ulid::new())
}

/// The stored price book with a switch that makes a recorded version unloadable.
struct SwitchBook {
    inner: StoredPriceBook<PgCatalogStore, PgPricingAdminRepo>,
    broken: AtomicBool,
}

impl PriceBook for SwitchBook {
    fn at<'a>(
        &'a self,
        current: &'a Snapshot,
        version: PriceVersion,
    ) -> BoxFuture<'a, Result<Snapshot, PriceBookError>> {
        if self.broken.load(Ordering::SeqCst) {
            return Box::pin(async move { Err(PriceBookError::Missing(version)) });
        }
        self.inner.at(current, version)
    }
}

struct Runs {
    w: World,
    /// The price versions the assistants service reads; `broken` makes every stored version
    /// unloadable.
    book: Arc<SwitchBook>,
    /// The deployments of the group besides `w.deployment`; every resource is bound to them too.
    extra: Vec<litellm_domain::ids::DeploymentId>,
    stub: Arc<StubRuns>,
    evals: EvalRunsService,
    assistants: Arc<AssistantsRunsService>,
    interactions: InteractionsService,
}

async fn runs_world(case: &str, budget: Budget, agent_max_cost: Option<Decimal>) -> Runs {
    runs_world_with(case, budget, agent_max_cost, GroupPolicy::default(), 0).await
}

async fn runs_world_with(
    case: &str,
    budget: Budget,
    agent_max_cost: Option<Decimal>,
    group_policy: GroupPolicy,
    extra_deployments: usize,
) -> Runs {
    let mut rig = Rig::open_full(
        case,
        Setup {
            key_policy: Some(policy(Some(budget), None)),
            ..Setup::default()
        },
        false,
        Vec::new(),
    )
    .await;
    let group = rig.group(MODEL, ModelGroupKind::Exact, group_policy).await;
    let params = DeploymentParams {
        agent_max_cost,
        ..DeploymentParams::default()
    };
    let deployment = rig
        .deployment_with(group, STUB_RUNS, closed_base(), UPSTREAM, &params)
        .await;
    let mut extra = Vec::new();
    for _ in 0..extra_deployments {
        extra.push(
            rig.deployment_with(group, STUB_RUNS, closed_base(), UPSTREAM, &params)
                .await,
        );
    }
    rig.publish().await;
    let stub = Arc::clone(&rig.stub_runs);
    let registry = Arc::clone(&rig.svc.providers);
    let budget = Duration::from_secs(60);
    let eval_endpoint = Arc::new(EvalRunsEndpoint::new(
        Arc::clone(&registry),
        Timeouts::default(),
        budget,
    ));
    let run_endpoint = Arc::new(AssistantsRunsEndpoint::new(
        Arc::clone(&registry),
        Timeouts::default(),
        budget,
    ));
    let interaction_endpoint = Arc::new(InteractionsBackground::new(
        registry,
        Timeouts::default(),
        budget,
    ));
    let evals = EvalRunsService::new(
        Arc::clone(&rig.svc.jobs),
        Arc::clone(&eval_endpoint),
        Arc::clone(&rig.svc.resources),
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.svc.clock),
    );
    let book = Arc::new(SwitchBook {
        inner: StoredPriceBook::new(
            PgCatalogStore::new(rig.pools(), Arc::new(UlidGen)),
            PgPricingAdminRepo::new(rig.pools()),
        ),
        broken: AtomicBool::new(false),
    });
    let assistants = Arc::new(AssistantsRunsService::new(
        Arc::clone(&rig.svc.jobs),
        Arc::clone(&run_endpoint),
        Arc::clone(&rig.svc.resources),
        rig.svc.snapshot.clone(),
        Arc::clone(&book) as Arc<dyn PriceBook>,
        Arc::clone(&rig.svc.clock),
    ));
    let interactions = InteractionsService::new(
        Arc::clone(&rig.svc.jobs),
        Arc::clone(&interaction_endpoint),
        Arc::clone(&rig.svc.resources),
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.svc.clock),
    );
    let metrics = Arc::new(Recorder::default());
    let poller = AsyncJobPoller::new(
        PollerParts {
            repo: Arc::clone(&rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(rig.stack.repo.clone()),
            drivers: JobDrivers::default()
                .with(eval_endpoint)
                .with(run_endpoint)
                .with(interaction_endpoint),
            snapshot: rig.svc.snapshot.clone(),
            prices: Arc::clone(&book) as Arc<dyn PriceBook>,
            credentials: Arc::clone(&rig.svc.credentials),
            sealer: Arc::clone(&rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&rig.svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::clone(&metrics) as Arc<dyn JobMetrics>,
            audit: super::audit_of(&rig),
            ops: super::ops_of(&rig),
        },
        JobsConfig::default(),
    );
    Runs {
        book,
        extra,
        w: World {
            rig,
            group,
            deployment,
            stub: Arc::new(StubJobs::new()),
            metrics,
            poller,
        },
        stub,
        evals,
        assistants,
        interactions,
    }
}

fn inline_source(rows: usize) -> Value {
    let items: Vec<Value> = (0..rows).map(|n| json!({ "item": { "q": n } })).collect();
    json!({ "type": "jsonl", "source": { "type": "file_content", "content": items } })
}

fn file_source(file: &ManagedId) -> Value {
    json!({ "type": "jsonl", "source": { "type": "file_id", "id": file.to_string() } })
}

fn run_body(assistant: &ManagedId, max_completion: Option<u64>) -> assistants::CreateRunRequest {
    serde_json::from_value(json!({
        "assistant_id": assistant.to_string(), "max_completion_tokens": max_completion,
    }))
    .unwrap()
}

fn outputs() -> assistants::SubmitToolOutputsRequest {
    serde_json::from_value(json!({
        "tool_outputs": [{ "tool_call_id": "call_1", "output": "42" }]
    }))
    .unwrap()
}

/// A background interaction whose admitted bound (one token per input byte) covers the stub's settled
/// usage: usage settled beyond the bound is a contract overage that pauses the deployment for hard
/// budgets, which would make every later admission of the world depend on the pause refresh.
fn background(extra: Value) -> interactions::CreateRequest {
    let mut body =
        json!({ "model": MODEL, "input": "x".repeat(INTERACTION_INPUT_BYTES), "background": true });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

impl Runs {
    async fn resource(&self, p: &Principal, kind: &str, prefix: &str, provider: &str) -> ManagedId {
        let repo = &self.w.rig.resources_repo;
        let id = ManagedId::generate(prefix, Ulid::new()).unwrap();
        repo.insert(NewResource {
            id: id.clone(),
            internal_id: Ulid::new(),
            kind: kind.to_owned(),
            parent: None,
            owner: litellm_domain::responses::Owner {
                org: p.org,
                team: p.team,
                user: p.user,
                service_account: p.service_account,
            },
            key: p.key.unwrap(),
            placement: vec![self.w.group],
            min: MinBindings::All,
            required: 1,
            purpose: None,
            metadata: json!({}),
            bytes: None,
            expires_at: None,
        })
        .await
        .unwrap();
        for deployment in std::iter::once(self.w.deployment).chain(self.extra.iter().copied()) {
            let sealed = self
                .w
                .rig
                .bindings_sealer
                .seal(
                    p.team,
                    format!("{id}:{deployment}").as_bytes(),
                    provider.as_bytes(),
                )
                .await
                .unwrap();
            repo.put_binding(NewBinding {
                resource: id.clone(),
                deployment,
                provider_ref: litellm_ports::responses::SealedBytes::new(sealed),
                state: BindingState::Active,
                last_error: None,
            })
            .await
            .unwrap();
        }
        let row = repo.get(&id).await.unwrap().unwrap();
        let moved = repo
            .transition_finished(
                &id,
                ResourceState::Creating,
                ResourceState::Active,
                row.version,
                &Finish {
                    bytes: 0,
                    bounds: Vec::new(),
                },
            )
            .await
            .unwrap();
        assert!(moved);
        id
    }

    async fn eval(&self, p: &Principal) -> ManagedId {
        self.resource(p, "eval", "eval", "prov-eval").await
    }

    async fn thread_and_assistant(&self, p: &Principal) -> (ManagedId, ManagedId) {
        let thread = self.resource(p, "thread", "thread", "prov-thread").await;
        let assistant = self
            .resource(p, "assistant", "asst", "prov-assistant")
            .await;
        (thread, assistant)
    }

    async fn eval_run(
        &self,
        p: &Principal,
        eval: &ManagedId,
        source: Value,
    ) -> Result<evals::EvalRun, AppError> {
        let body = serde_json::from_value(json!({ "data_source": source })).unwrap();
        self.evals.create(p, rid(), eval.as_str(), body).await
    }

    async fn row(&self, id: &str) -> AsyncJobRow {
        self.w.row(&ManagedId::parse(id).unwrap()).await
    }

    async fn drive(&self, id: &str) {
        let id = ManagedId::parse(id).unwrap();
        self.w.due(&id).await;
        self.w.pass().await;
    }

    async fn reserved(&self, id: &str) -> Decimal {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(SUM(amount), 0) AS "amount!" FROM budget_reservations WHERE operation_id = $1"#,
            to_uuid(self.row(id).await.operation.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn spend_events(&self, op: OperationId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn jobs_stored(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM async_jobs"#)
            .fetch_one(&self.w.rig.stack.fx.h.pool)
            .await
            .unwrap()
    }

    async fn operations_stored(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
            .fetch_one(&self.w.rig.stack.fx.h.pool)
            .await
            .unwrap()
    }

    async fn basis_of(&self, op: OperationId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT settlement_basis FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn billed_tokens(&self, op: OperationId) -> (u64, u64) {
        let detail = sqlx::query_scalar!(
            "SELECT detail FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let usage = usage_of(&detail).unwrap_or(&detail);
        let read = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
        (read("input_uncached"), read("output_text"))
    }

    async fn upper_bound(&self, op: OperationId) -> Decimal {
        sqlx::query_scalar!(
            "SELECT upper_bound FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn expire(&self, id: &str) {
        sqlx::query!(
            "UPDATE async_jobs SET deadline_at = now() - interval '1 minute',
                    next_poll_at = now() - interval '1 second', poll_lease_until = NULL
              WHERE job_id = $1",
            id
        )
        .execute(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
    }

    async fn audit_count(&self, action: &str, job: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1 AND target_id = $2"#,
            action,
            job
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn alert_count(&self, event: &str, job: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->'detail'->>'event' = $1
                  AND metadata->'detail'->>'job' = $2"#,
            event,
            job
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn settled(&self, id: &str) -> Option<Decimal> {
        self.w.settled_amount(self.row(id).await.operation).await
    }
}

fn no_provider_id(view: &impl serde::Serialize) {
    let text = serde_json::to_string(view).unwrap();
    for needle in ["PROV", "prov-", LEAK] {
        assert!(!text.contains(needle), "{needle} reached a client: {text}");
    }
}

fn not_found(error: &AppError) -> bool {
    matches!(error, AppError::NotFound)
}

#[tokio::test]
async fn eval_run_bound_unboundable_under_hard_budget_when_rows_unknown() {
    bounded(async {
        let r = runs_world("eval_rows_hard", hard("100"), None).await;
        let owner = r.w.owner().await;
        let eval = r.eval(&owner).await;
        let file = r.resource(&owner, "file", "file", "prov-file").await;
        let error = r
            .eval_run(&owner, &eval, file_source(&file))
            .await
            .unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert!(locked(&r.stub.eval_submits).is_empty(), "nothing was sent");
        assert_eq!(r.jobs_stored().await, 0);
        let known = r.eval_run(&owner, &eval, inline_source(2)).await.unwrap();
        assert!(
            r.reserved(&known.id).await > Decimal::ZERO,
            "rows the request proves are bounded and reserved"
        );
        r.w.close().await;

        let lenient = runs_world("eval_rows_soft", soft("100"), None).await;
        let owner = lenient.w.owner().await;
        let eval = lenient.eval(&owner).await;
        let file = lenient.resource(&owner, "file", "file", "prov-file").await;
        lenient
            .eval_run(&owner, &eval, file_source(&file))
            .await
            .expect("a soft budget admits a run whose rows are unknown");
        lenient.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_run_canceled_and_cancelled_literals_both_settle_authoritative() {
    bounded(async {
        let r = runs_world("eval_literals", hard("100"), None).await;
        let owner = r.w.owner().await;
        let eval = r.eval(&owner).await;
        let mut amounts = Vec::new();
        for literal in ["canceled", "cancelled"] {
            let made = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
            locked(&r.stub.eval_polls).push_back(eval_run(literal, Some((1000, 500))));
            r.drive(&made.id).await;
            let row = r.row(&made.id).await;
            assert_eq!(row.state, AsyncJobState::Finished, "{literal}");
            assert_eq!(row.provider_status.as_deref(), Some(literal));
            let amount = r.settled(&made.id).await.expect("settled");
            assert!(amount > Decimal::ZERO, "{literal}");
            amounts.push(amount);
        }
        assert_eq!(amounts[0], amounts[1], "both spellings settle the same");

        for literal in ["canceled", "cancelled"] {
            let silent = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
            locked(&r.stub.eval_polls).push_back(eval_run(literal, None));
            r.drive(&silent.id).await;
            assert_eq!(
                r.row(&silent.id).await.state,
                AsyncJobState::Finalizing,
                "{literal}"
            );
            assert_eq!(
                r.settled(&silent.id).await,
                None,
                "{literal} without usage is not proven zero"
            );
        }

        let unknown = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        locked(&r.stub.eval_polls).push_back(eval_run("mystery", Some((1000, 500))));
        r.drive(&unknown.id).await;
        assert_eq!(r.row(&unknown.id).await.state, AsyncJobState::Running);
        assert_eq!(
            r.settled(&unknown.id).await,
            None,
            "an unknown status settles nothing"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_run_failed_settles_zero_only_without_usage_and_completed_never_does() {
    bounded(async {
        let r = runs_world("eval_failed", hard("100"), None).await;
        let owner = r.w.owner().await;
        let eval = r.eval(&owner).await;

        let free = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        locked(&r.stub.eval_polls).push_back(eval_run("failed", None));
        r.drive(&free.id).await;
        assert_eq!(r.settled(&free.id).await, Some(Decimal::ZERO));

        let used = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        locked(&r.stub.eval_polls).push_back(eval_run("failed", Some((100, 50))));
        r.drive(&used.id).await;
        assert!(r.settled(&used.id).await.unwrap() > Decimal::ZERO);

        let silent = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        locked(&r.stub.eval_polls).push_back(eval_run("completed", None));
        r.drive(&silent.id).await;
        assert_eq!(r.row(&silent.id).await.state, AsyncJobState::Finalizing);
        assert_eq!(
            r.settled(&silent.id).await,
            None,
            "never billed zero by default"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_run_is_a_child_of_its_eval_and_no_provider_id_reaches_the_client() {
    bounded(async {
        let r = runs_world("eval_child", soft("100"), None).await;
        let owner = r.w.owner().await;
        let eval = r.eval(&owner).await;
        let file = r.resource(&owner, "file", "file", "prov-file").await;
        let made = r.eval_run(&owner, &eval, file_source(&file)).await.unwrap();
        no_provider_id(&made);
        assert_eq!(made.eval_id.as_deref(), Some(eval.as_str()));

        let (provider_eval, sent) = locked(&r.stub.eval_submits)[0].clone();
        assert_eq!(
            provider_eval, "prov-eval",
            "the provider is sent its own eval id"
        );
        let wire = serde_json::to_string(&sent).unwrap();
        assert!(
            wire.contains("prov-file") && !wire.contains(file.as_str()),
            "{wire}"
        );

        let id = ManagedId::parse(&made.id).unwrap();
        let stored = r.w.rig.resources_repo.get(&id).await.unwrap().unwrap();
        assert_eq!(
            stored.parent.as_ref(),
            Some(&eval),
            "the run is the eval's child"
        );
        let refs =
            r.w.rig
                .svc
                .resources
                .resolve_refs(std::slice::from_ref(&made.id), &owner)
                .await
                .unwrap();
        let held = refs.refs()[0].bindings[0].provider.clone().unwrap();
        assert_eq!(
            held.expose(),
            format!("prov-eval\u{1f}{EVAL_RUN_REF}"),
            "the binding holds the eval's and the run's provider ids, as a child resource reads"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn eval_run_entry_points_enforce_ownership_with_one_answer() {
    bounded(async {
        let mut r = runs_world("eval_owner", hard("100"), None).await;
        let owner = r.w.owner().await;
        let peer = r.w.peer().await;
        let other = r.w.other_team().await;
        let eval = r.eval(&owner).await;
        let made = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        let ghost = ManagedId::generate("eval", Ulid::new()).unwrap();
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            let create = r.eval_run(who, &eval, inline_source(1)).await.unwrap_err();
            let cancel = r
                .evals
                .cancel(who, eval.as_str(), &made.id)
                .await
                .unwrap_err();
            let missing = r
                .evals
                .cancel(who, ghost.as_str(), &made.id)
                .await
                .unwrap_err();
            assert!(not_found(&create), "{name} create {create:?}");
            assert!(not_found(&cancel), "{name} cancel {cancel:?}");
            assert!(not_found(&missing), "{name} missing {missing:?}");
        }
        let wrong_parent = r.eval(&owner).await;
        let swapped = r
            .evals
            .cancel(&owner, wrong_parent.as_str(), &made.id)
            .await
            .unwrap_err();
        assert!(
            not_found(&swapped),
            "a run belongs to the eval it was made under"
        );
        assert_eq!(r.stub.cancels.load(Ordering::SeqCst), 0);
        let stopped = r
            .evals
            .cancel(&owner, eval.as_str(), &made.id)
            .await
            .unwrap();
        assert_eq!(stopped.id, made.id);
        assert!(r.row(&made.id).await.cancel_requested_at.is_some());
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn assistants_run_without_max_completion_tokens_is_refused_under_hard_budget() {
    bounded(async {
        let r = runs_world("run_cap_hard", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let error = r
            .assistants
            .create(&owner, rid(), thread.as_str(), run_body(&assistant, None))
            .await
            .unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert!(locked(&r.stub.run_submits).is_empty(), "nothing was sent");
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        assert!(r.reserved(&made.id).await > Decimal::ZERO);
        let (provider_thread, sent) = locked(&r.stub.run_submits)[0].clone();
        assert_eq!(provider_thread, "prov-thread");
        assert_eq!(sent.assistant_id, "prov-assistant");
        assert_eq!(
            sent.max_completion_tokens,
            Some(RUN_COMPLETION_CAP),
            "the cap goes upstream"
        );
        no_provider_id(&made);
        assert_eq!(made.thread_id.as_deref(), Some(thread.as_str()));
        assert_eq!(made.assistant_id.as_deref(), Some(assistant.as_str()));
        r.w.close().await;

        let lenient = runs_world("run_cap_soft", soft("100"), None).await;
        let owner = lenient.w.owner().await;
        let (thread, assistant) = lenient.thread_and_assistant(&owner).await;
        lenient
            .assistants
            .create(&owner, rid(), thread.as_str(), run_body(&assistant, None))
            .await
            .expect("a soft budget admits an unbounded run");
        lenient.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn assistants_run_stream_true_is_refused_before_anything_is_reserved() {
    bounded(async {
        let r = runs_world("run_stream", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let mut streaming = run_body(&assistant, Some(RUN_COMPLETION_CAP));
        streaming.stream = Some(true);
        let mut inline = run_body(&assistant, Some(RUN_COMPLETION_CAP));
        inline.thread = Some(json!({ "messages": [] }));
        for (name, body) in [("stream", streaming), ("thread", inline)] {
            let error = r
                .assistants
                .create(&owner, rid(), thread.as_str(), body)
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{name}: {error:?}"
            );
        }
        assert_eq!(r.operations_stored().await, 0);
        assert!(locked(&r.stub.run_submits).is_empty());
        r.w.close().await;
    })
    .await;
}

async fn parked_run(
    r: &Runs,
    owner: &Principal,
    observed: Option<(u64, u64)>,
) -> (ManagedId, ManagedId) {
    let (thread, assistant) = r.thread_and_assistant(owner).await;
    let made = r
        .assistants
        .create(
            owner,
            rid(),
            thread.as_str(),
            run_body(&assistant, Some(RUN_COMPLETION_CAP)),
        )
        .await
        .unwrap();
    let id = ManagedId::parse(&made.id).unwrap();
    locked(&r.stub.run_polls).push_back(run("requires_action", observed));
    r.drive(&made.id).await;
    assert_eq!(r.row(&made.id).await.state, AsyncJobState::AwaitingInput);
    (thread, id)
}

fn expiring(at: i64) -> assistants::Run {
    let mut stopped = run("requires_action", None);
    stopped.extra.insert("expires_at".to_owned(), json!(at));
    stopped
}

fn stub_usage(r: &Runs, input: u64, output: u64) {
    *locked(&r.stub.usage) = Usage {
        input_uncached: input,
        output_text: output,
        requests: 1,
        ..Usage::default()
    };
}

#[tokio::test]
async fn requires_action_parks_the_run_and_keeps_its_operation_open() {
    bounded(async {
        let r = runs_world("run_parks", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        let first = r.row(&made.id).await;
        let held = r.reserved(&made.id).await;

        let early = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &made.id, outputs())
            .await
            .unwrap_err();
        assert!(matches!(early, AppError::ResourceNotReady), "{early:?}");

        locked(&r.stub.run_polls).push_back(run("requires_action", None));
        r.drive(&made.id).await;
        let parked = r.row(&made.id).await;
        assert_eq!(parked.state, AsyncJobState::AwaitingInput);
        assert_eq!(parked.provider_status.as_deref(), Some("requires_action"));
        assert_eq!(r.w.op_state(first.operation).await, "async_pending");
        assert_eq!(r.reserved(&made.id).await, held, "the reservation is kept");
        assert_eq!(r.spend_events(first.operation).await, 0);
        assert_eq!(r.w.settled_amount(first.operation).await, None);
        let window = parked.deadline_at.as_second() - r.w.now().as_second();
        assert!(
            (3500..=3600).contains(&window),
            "the default wait is an hour: {window}"
        );
        let stop_bound = dec(parked.metadata["stop_bound"].as_str().unwrap());
        assert_eq!(stop_bound, r.upper_bound(first.operation).await);

        locked(&r.stub.run_polls).push_back(run("completed", Some((1, 1))));
        r.w.pass().await;
        assert_eq!(
            locked(&r.stub.run_polls).len(),
            1,
            "a run that waits for input is not polled"
        );
        assert_eq!(r.row(&made.id).await.state, AsyncJobState::AwaitingInput);
        locked(&r.stub.run_polls).clear();

        locked(&r.stub.run_polls).push_back(run("requires_action", None));
        let shown = r
            .assistants
            .get(&owner, thread.as_str(), &made.id)
            .await
            .unwrap();
        assert_eq!(shown.status, "requires_action");
        assert!(
            shown.required_action.value().is_some(),
            "the calls to answer are shown"
        );
        no_provider_id(&shown);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_outputs_go_on_under_one_operation_that_settles_the_cumulative_usage_once() {
    bounded(async {
        let r = runs_world("run_continues", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let held = r.reserved(&id).await;

        let next = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap();
        assert_eq!(next.id, id, "the run keeps its id");
        let resumed = r.row(&id).await;
        assert_eq!(resumed.operation, parked.operation);
        assert_eq!(resumed.state, AsyncJobState::Running);
        assert!(resumed.poll_generation > parked.poll_generation);
        assert_eq!(r.w.op_state(resumed.operation).await, "async_pending");
        assert_eq!(
            r.reserved(&id).await,
            held * Decimal::from(2),
            "the bound of the next phase is added"
        );
        let (sent_thread, sent_run, sent) = locked(&r.stub.output_submits)[0].clone();
        assert_eq!(
            (sent_thread.as_str(), sent_run.as_str()),
            ("prov-thread", super::stub_runs::RUN_REF)
        );
        assert_eq!(sent.tool_outputs.len(), 1);

        stub_usage(&r, 1200, 600);
        locked(&r.stub.run_polls).push_back(run("completed", Some((1200, 600))));
        r.drive(&id).await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.spend_events(resumed.operation).await, 1);
        assert_eq!(r.billed_tokens(resumed.operation).await, (1200, 600));
        assert_eq!(
            r.basis_of(resumed.operation).await.as_deref(),
            Some("authoritative")
        );
        let done = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap_err();
        assert!(matches!(done, AppError::InvalidRequest { .. }), "{done:?}");
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_outputs_a_hard_budget_cannot_hold_send_nothing_and_leave_the_run_waiting() {
    bounded(async {
        let r = runs_world("run_continue_budget", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let held = r.reserved(&id).await;
        sqlx::query!(
            "UPDATE budget_accounts SET hard_limit = $1 WHERE hard_limit IS NOT NULL",
            held * Decimal::new(15, 1)
        )
        .execute(&r.w.rig.stack.fx.h.pool)
        .await
        .unwrap();

        let refused = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap_err();
        assert!(
            matches!(
                refused,
                AppError::Admission(
                    litellm_app::admission::AdmissionFailure::BudgetExceeded { .. }
                )
            ),
            "{refused:?}"
        );
        assert!(locked(&r.stub.output_submits).is_empty());
        let after = r.row(&id).await;
        assert_eq!(after.state, AsyncJobState::AwaitingInput);
        assert_eq!(after.poll_generation, parked.poll_generation);
        assert_eq!(r.reserved(&id).await, held);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_run_nobody_goes_on_with_is_cancelled_and_charged_its_stop_bound_once() {
    bounded(async {
        let r = runs_world("run_abandoned", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (_, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let bound = r.upper_bound(parked.operation).await;
        assert!(bound > Decimal::ZERO);

        r.expire(&id).await;
        r.w.pass().await;
        assert_eq!(
            r.stub.cancels.load(Ordering::SeqCst),
            1,
            "the run is stopped upstream"
        );
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.w.op_state(parked.operation).await, "settled");
        assert_eq!(
            r.basis_of(parked.operation).await.as_deref(),
            Some("partial_evidence")
        );
        assert_eq!(r.w.settled_amount(parked.operation).await, Some(bound));
        assert_eq!(r.spend_events(parked.operation).await, 1);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 1);
        assert_eq!(r.alert_count("async_job_abandoned_charged", &id).await, 1);

        r.drive(&id).await;
        assert_eq!(r.spend_events(parked.operation).await, 1);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 1);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_wait_ends_at_the_smaller_of_the_ttl_and_the_providers_expiry() {
    bounded(async {
        let r = runs_world("run_wait_min", hard("100"), None).await;
        let owner = r.w.owner().await;
        let now = r.w.now().as_second();
        for (case, shown, expect) in [
            (
                "expiry sooner than the ttl",
                Some(expiring(now + 600)),
                540..=600,
            ),
            (
                "expiry later than the ttl",
                Some(expiring(now + 7200)),
                3500..=3600,
            ),
            ("no expiry shown", None, 3500..=3600),
        ] {
            let (thread, assistant) = r.thread_and_assistant(&owner).await;
            let made = r
                .assistants
                .create(
                    &owner,
                    rid(),
                    thread.as_str(),
                    run_body(&assistant, Some(RUN_COMPLETION_CAP)),
                )
                .await
                .unwrap();
            locked(&r.stub.run_polls)
                .push_back(shown.unwrap_or_else(|| run("requires_action", None)));
            r.drive(&made.id).await;
            let parked = r.row(&made.id).await;
            let window = parked.deadline_at.as_second() - r.w.now().as_second();
            assert!(expect.contains(&window), "{case}: {window}");
        }
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_run_the_provider_ended_before_the_wait_does_is_settled_on_its_usage_not_charged() {
    bounded(async {
        let r = runs_world("run_ended_while_waiting", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (_, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        stub_usage(&r, 700, 300);
        locked(&r.stub.run_polls).push_back(run("expired", Some((700, 300))));
        r.expire(&id).await;
        r.w.pass().await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.billed_tokens(parked.operation).await, (700, 300));
        assert_eq!(
            r.basis_of(parked.operation).await.as_deref(),
            Some("authoritative")
        );
        assert_eq!(r.stub.cancels.load(Ordering::SeqCst), 0);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 0);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_refused_continuation_leaves_the_run_waiting_and_an_abandoned_one_is_charged_the_stop_bound()
 {
    bounded(async {
        let r = runs_world("run_continue_refused", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let stop_bound = dec(parked.metadata["stop_bound"].as_str().unwrap());
        *locked(&r.stub.output_refuse) = Some(super::leaky(Some(500), true));

        let refused = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap_err();
        assert!(matches!(refused, AppError::Upstream(_)), "{refused:?}");
        let back = r.row(&id).await;
        assert_eq!(back.state, AsyncJobState::AwaitingInput);
        assert_eq!(
            back.deadline_at, parked.deadline_at,
            "the wait keeps its end"
        );
        assert!(r.upper_bound(parked.operation).await > stop_bound);

        r.expire(&id).await;
        r.w.pass().await;
        assert_eq!(
            r.w.settled_amount(parked.operation).await,
            Some(stop_bound),
            "an increase that never ran is not charged"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_run_that_waits_for_input_can_be_cancelled_and_settles_on_its_usage() {
    bounded(async {
        let r = runs_world("run_cancel_waiting", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        r.assistants
            .cancel(&owner, thread.as_str(), &id)
            .await
            .unwrap();
        r.w.pass().await;
        assert_eq!(r.stub.cancels.load(Ordering::SeqCst), 1);
        assert_eq!(r.row(&id).await.state, AsyncJobState::Cancelling);

        stub_usage(&r, 300, 100);
        locked(&r.stub.run_polls).push_back(run("cancelled", Some((300, 100))));
        r.drive(&id).await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.billed_tokens(parked.operation).await, (300, 100));
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_end_that_contradicts_the_usage_shown_at_the_stop_still_settles_and_is_reported() {
    bounded(async {
        let r = runs_world("run_usage_anomaly", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, Some((1000, 500))).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        assert_eq!(parked.metadata["observed_usage"]["prompt_tokens"], 1000);
        r.assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap();
        stub_usage(&r, 900, 700);
        locked(&r.stub.run_polls).clear();
        locked(&r.stub.run_polls).push_back(run("completed", Some((900, 700))));
        r.drive(&id).await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.billed_tokens(parked.operation).await, (900, 700));
        assert_eq!(
            r.basis_of(parked.operation).await.as_deref(),
            Some("authoritative")
        );
        assert_eq!(r.audit_count("async_job_usage_anomaly", &id).await, 1);
        assert_eq!(r.alert_count("async_job_usage_anomaly", &id).await, 1);

        let (thread, calm) = parked_run(&r, &owner, Some((1000, 500))).await;
        let calm = calm.to_string();
        r.assistants
            .submit_tool_outputs(&owner, thread.as_str(), &calm, outputs())
            .await
            .unwrap();
        stub_usage(&r, 1200, 600);
        locked(&r.stub.run_polls).clear();
        locked(&r.stub.run_polls).push_back(run("completed", Some((1200, 600))));
        r.drive(&calm).await;
        assert_eq!(r.row(&calm).await.state, AsyncJobState::Finished);
        assert_eq!(r.audit_count("async_job_usage_anomaly", &calm).await, 0);
        assert_eq!(r.alert_count("async_job_usage_anomaly", &calm).await, 0);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_outputs_take_exactly_call_ids_and_text() {
    bounded(async {
        let r = runs_world("run_outputs_shape", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((10, 5))));
        r.drive(&made.id).await;
        for body in [
            json!({ "tool_outputs": [] }),
            json!({ "tool_outputs": [{ "tool_call_id": "c", "output": "x", "extra": "y" }] }),
            json!({ "tool_outputs": [{ "tool_call_id": "c", "output": 7 }] }),
            json!({ "tool_outputs": ["c"] }),
            json!({ "tool_outputs": [{ "tool_call_id": "c", "output": "x" }], "stream": true }),
            json!({ "tool_outputs": [{ "tool_call_id": "c", "output": "x" }], "surprise": 1 }),
        ] {
            let body: assistants::SubmitToolOutputsRequest = serde_json::from_value(body).unwrap();
            let error = r
                .assistants
                .submit_tool_outputs(&owner, thread.as_str(), &made.id, body)
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{error:?}"
            );
        }
        assert!(locked(&r.stub.output_submits).is_empty());
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn assistants_run_entry_points_enforce_ownership_with_one_answer() {
    bounded(async {
        let mut r = runs_world("run_owner", hard("100"), None).await;
        let owner = r.w.owner().await;
        let peer = r.w.peer().await;
        let other = r.w.other_team().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((10, 5))));
        r.drive(&made.id).await;
        let ghost = ManagedId::generate("run", Ulid::new()).unwrap();
        let (other_thread, _) = r.thread_and_assistant(&owner).await;
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            let errors = [
                r.assistants
                    .create(
                        who,
                        rid(),
                        thread.as_str(),
                        run_body(&assistant, Some(RUN_COMPLETION_CAP)),
                    )
                    .await
                    .unwrap_err(),
                r.assistants
                    .get(who, thread.as_str(), &made.id)
                    .await
                    .unwrap_err(),
                r.assistants
                    .cancel(who, thread.as_str(), &made.id)
                    .await
                    .unwrap_err(),
                r.assistants
                    .submit_tool_outputs(who, thread.as_str(), &made.id, outputs())
                    .await
                    .unwrap_err(),
                r.assistants
                    .get(who, thread.as_str(), ghost.as_str())
                    .await
                    .unwrap_err(),
            ];
            for error in errors {
                assert!(not_found(&error), "{name}: {error:?}");
            }
        }
        let crossed = [
            r.assistants
                .get(&owner, other_thread.as_str(), &made.id)
                .await
                .unwrap_err(),
            r.assistants
                .cancel(&owner, other_thread.as_str(), &made.id)
                .await
                .unwrap_err(),
            r.assistants
                .submit_tool_outputs(&owner, other_thread.as_str(), &made.id, outputs())
                .await
                .unwrap_err(),
        ];
        for error in crossed {
            assert!(
                not_found(&error),
                "a run belongs to its own thread: {error:?}"
            );
        }
        assert!(locked(&r.stub.output_submits).is_empty());
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_run_shows_no_provider_text_and_settles_on_its_usage() {
    bounded(async {
        let r = runs_world("run_failed_view", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("failed", Some((100, 50))));
        r.drive(&made.id).await;
        assert!(r.settled(&made.id).await.unwrap() > Decimal::ZERO);
        locked(&r.stub.run_polls).push_back(run("failed", Some((100, 50))));
        let shown = r
            .assistants
            .get(&owner, thread.as_str(), &made.id)
            .await
            .unwrap();
        assert_eq!(shown.status, "failed");
        no_provider_id(&shown);
        assert!(
            shown.extra.contains_key("last_error"),
            "the failure is still reported"
        );

        let silent = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("expired", None));
        r.drive(&silent.id).await;
        assert_eq!(
            r.settled(&silent.id).await,
            None,
            "an expired run without usage is not free"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn interactions_background_agent_uses_declared_max_cost_bound() {
    bounded(async {
        let r = runs_world("int_agent", hard("100"), Some(dec("3.5"))).await;
        let owner = r.w.owner().await;
        let body = background(json!({ "model": null, "agent": MODEL }));
        let made = r.interactions.create(&owner, rid(), body).await.unwrap();
        assert_eq!(r.reserved(&made.id).await, dec("3.5"));
        let sent = locked(&r.stub.submits)[0].clone();
        assert_eq!(
            sent.agent.as_deref(),
            Some(UPSTREAM),
            "the provider is sent its own name"
        );
        assert!(sent.model.is_none());
        assert_eq!(
            sent.store,
            Some(true),
            "a background interaction is read back later"
        );
        no_provider_id(&made);
        r.w.close().await;

        let undeclared = runs_world("int_agent_undeclared", hard("100"), None).await;
        let owner = undeclared.w.owner().await;
        let error = undeclared
            .interactions
            .create(
                &owner,
                rid(),
                background(json!({ "model": null, "agent": MODEL })),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert!(locked(&undeclared.stub.submits).is_empty());
        undeclared.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn interactions_background_requires_action_is_terminal_with_usage() {
    bounded(async {
        let r = runs_world("int_requires_action", hard("100"), None).await;
        let owner = r.w.owner().await;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 500,
            ..Usage::default()
        };
        let mut amounts = Vec::new();
        for status in ["requires_action", "completed"] {
            let made = r
                .interactions
                .create(
                    &owner,
                    rid(),
                    background(json!({ "input": "x".repeat(1000) })),
                )
                .await
                .unwrap();
            locked(&r.stub.interaction_polls).push_back(interaction(status, Some(&usage)));
            r.drive(&made.id).await;
            let row = r.row(&made.id).await;
            assert_eq!(row.state, AsyncJobState::Finished, "{status}");
            assert_eq!(row.provider_status.as_deref(), Some(status));
            amounts.push(r.settled(&made.id).await.expect("settled"));
        }
        assert!(amounts[0] > Decimal::ZERO);
        assert_eq!(
            amounts[0], amounts[1],
            "requires_action reads the usage like completed"
        );

        let silent = r
            .interactions
            .create(
                &owner,
                rid(),
                background(json!({ "input": "x".repeat(1000) })),
            )
            .await
            .unwrap();
        locked(&r.stub.interaction_polls).push_back(interaction("completed", None));
        r.drive(&silent.id).await;
        assert_eq!(
            r.settled(&silent.id).await,
            None,
            "no usage is never settled at zero"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn interactions_get_and_delete_are_not_billed() {
    bounded(async {
        let r = runs_world("int_reads", hard("100"), None).await;
        let owner = r.w.owner().await;
        let usage = locked(&r.stub.usage).clone();
        let made = r
            .interactions
            .create(&owner, rid(), background(json!({})))
            .await
            .unwrap();
        locked(&r.stub.interaction_polls).push_back(interaction("completed", Some(&usage)));
        r.drive(&made.id).await;
        let op = r.row(&made.id).await.operation;
        let settled = r.w.settled_amount(op).await;
        let (events, operations, finalizes) = (
            r.spend_events(op).await,
            r.operations_stored().await,
            r.stub.finalizes.load(Ordering::SeqCst),
        );
        assert_eq!(events, 1);

        for _ in 0..2 {
            locked(&r.stub.interaction_polls).push_back(interaction("completed", Some(&usage)));
            let shown = r.interactions.get(&owner, &made.id).await.unwrap();
            assert_eq!(shown.status, "completed");
            assert!(shown.outputs.is_some());
            no_provider_id(&shown);
        }
        r.interactions.delete(&owner, &made.id).await.unwrap();
        assert_eq!(*locked(&r.stub.deletes), [INTERACTION_REF.to_owned()]);
        let gone = r.interactions.get(&owner, &made.id).await.unwrap_err();
        assert!(not_found(&gone), "{gone:?}");

        assert_eq!(
            r.spend_events(op).await,
            events,
            "reads and deletes bill nothing"
        );
        assert_eq!(
            r.operations_stored().await,
            operations,
            "and open no operation"
        );
        assert_eq!(r.w.settled_amount(op).await, settled);
        assert_eq!(r.stub.finalizes.load(Ordering::SeqCst), finalizes);

        let running = r
            .interactions
            .create(&owner, rid(), background(json!({})))
            .await
            .unwrap();
        let busy = r
            .interactions
            .delete(&owner, &running.id)
            .await
            .unwrap_err();
        assert!(matches!(busy, AppError::ResourceNotReady), "{busy:?}");
        assert_eq!(
            locked(&r.stub.deletes).len(),
            1,
            "a running interaction is cancelled first"
        );
        r.w.close().await;
    })
    .await;
}

/// Ruling 130: an interaction waiting for input is in flight like a running one (one list,
/// `AsyncJobState::in_flight`), so its delete is refused before the provider is asked, and the
/// provider copy is never deleted while the gateway keeps the job.
#[tokio::test]
async fn deleting_an_interaction_awaiting_input_is_refused_before_the_provider_is_asked() {
    bounded(async {
        let r = runs_world("int_awaiting_delete", hard("100"), None).await;
        let owner = r.w.owner().await;
        let made = r
            .interactions
            .create(&owner, rid(), background(json!({})))
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE async_jobs SET state = 'awaiting_input' WHERE job_id = $1",
            made.id.as_str()
        )
        .execute(&r.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(r.row(&made.id).await.state, AsyncJobState::AwaitingInput);

        let busy = r.interactions.delete(&owner, &made.id).await.unwrap_err();

        assert!(matches!(busy, AppError::ResourceNotReady), "{busy:?}");
        assert!(
            locked(&r.stub.deletes).is_empty(),
            "nothing is deleted at the provider"
        );
        assert_eq!(r.row(&made.id).await.state, AsyncJobState::AwaitingInput);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn interactions_entry_points_enforce_ownership_with_one_answer() {
    bounded(async {
        let mut r = runs_world("int_owner", hard("100"), None).await;
        let owner = r.w.owner().await;
        let peer = r.w.peer().await;
        let other = r.w.other_team().await;
        let made = r
            .interactions
            .create(&owner, rid(), background(json!({})))
            .await
            .unwrap();
        locked(&r.stub.interaction_polls).push_back(interaction(
            "completed",
            Some(&locked(&r.stub.usage).clone()),
        ));
        r.drive(&made.id).await;
        let ghost = ManagedId::generate("interaction", Ulid::new()).unwrap();
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            let errors = [
                r.interactions.get(who, &made.id).await.unwrap_err(),
                r.interactions.cancel(who, &made.id).await.unwrap_err(),
                r.interactions.delete(who, &made.id).await.unwrap_err(),
                r.interactions.get(who, ghost.as_str()).await.unwrap_err(),
                r.interactions
                    .create(
                        who,
                        rid(),
                        background(json!({ "previous_interaction_id": made.id })),
                    )
                    .await
                    .unwrap_err(),
            ];
            for error in errors {
                assert!(not_found(&error), "{name}: {error:?}");
            }
        }
        assert!(
            locked(&r.stub.deletes).is_empty(),
            "nothing reached the provider"
        );
        let chained = r
            .interactions
            .create(
                &owner,
                rid(),
                background(json!({ "previous_interaction_id": made.id })),
            )
            .await
            .unwrap();
        let sent = locked(&r.stub.submits).last().cloned().unwrap();
        assert_eq!(
            sent.previous_interaction_id.as_deref(),
            Some(INTERACTION_REF),
            "the provider is sent its own id of the interaction it continues"
        );
        assert_eq!(
            chained.previous_interaction_id.as_deref(),
            Some(made.id.as_str())
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn background_interactions_refuse_what_would_reach_the_upstream_with_the_gateways_account() {
    bounded(async {
        let r = runs_world("int_bg_gate", hard("100"), None).await;
        let owner = r.w.owner().await;
        let cases = [
            ("stream", json!({ "stream": true })),
            ("both", json!({ "agent": MODEL })),
            (
                "file uri",
                json!({ "input": [{ "type": "image", "uri": "gs://b/a.png" }] }),
            ),
            (
                "mcp tool",
                json!({ "tools": [{ "type": "mcp_server", "name": "m" }] }),
            ),
            ("unknown field", json!({ "surprise": 1 })),
            (
                "foreign previous",
                json!({ "previous_interaction_id": "interactions/abc" }),
            ),
        ];
        for (name, patch) in cases {
            let error = r
                .interactions
                .create(&owner, rid(), background(patch))
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. } | AppError::NotFound),
                "{name}: {error:?}"
            );
        }
        assert!(locked(&r.stub.submits).is_empty());
        assert_eq!(r.operations_stored().await, 0);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn derived_jobs_are_judged_against_the_deployment_as_it_is_now() {
    bounded(async {
        let mut r = runs_world("runs_reauthorize", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((10, 5))));
        r.drive(&made.id).await;
        let finished = r
            .interactions
            .create(&owner, rid(), background(json!({})))
            .await
            .unwrap();
        locked(&r.stub.interaction_polls).push_back(interaction(
            "completed",
            Some(&locked(&r.stub.usage).clone()),
        ));
        r.drive(&finished.id).await;

        sqlx::query!("UPDATE deployments SET admin_state = 'disabled'")
            .execute(&r.w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        r.w.rig.publish().await;
        let continued = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &made.id, outputs())
            .await
            .unwrap_err();
        let chained = r
            .interactions
            .create(
                &owner,
                rid(),
                background(json!({ "previous_interaction_id": finished.id })),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(continued, AppError::ModelNotFound),
            "{continued:?}"
        );
        assert!(
            matches!(chained, AppError::NotFound | AppError::ModelNotFound),
            "{chained:?}"
        );
        assert!(locked(&r.stub.output_submits).is_empty());
        assert_eq!(
            locked(&r.stub.submits).len(),
            1,
            "only the first interaction was sent"
        );
        r.w.close().await;
    })
    .await;
}

#[test]
fn a_repeated_key_is_refused_by_every_run_body() {
    fn refused<T: serde::de::DeserializeOwned>(body: &str) -> bool {
        matches!(
            decode_body::<T>(body.as_bytes()),
            Err(AppError::InvalidRequest { .. })
        )
    }
    assert!(refused::<interactions::CreateRequest>(
        r#"{"model":"a","model":"b","input":"x"}"#
    ));
    assert!(refused::<assistants::CreateRunRequest>(
        r#"{"assistant_id":"a","assistant_id":"b"}"#
    ));
    assert!(refused::<evals::CreateRunRequest>(
        r#"{"data_source":{"type":"jsonl"},"data_source":{"type":"jsonl"}}"#
    ));
    assert!(refused::<assistants::SubmitToolOutputsRequest>(
        r#"{"tool_outputs":[],"tool_outputs":[]}"#
    ));
    assert!(refused::<interactions::CreateRequest>(
        r#"{"model":"a","input":{"x":1,"x":2}}"#
    ));
    assert!(!refused::<interactions::CreateRequest>(
        r#"{"model":"a","input":"x"}"#
    ));
}

fn usage_of(detail: &Value) -> Option<&Value> {
    match detail {
        Value::Object(map) => map.get("usage").or_else(|| map.values().find_map(usage_of)),
        _ => None,
    }
}

#[tokio::test]
async fn a_run_cancelled_while_waiting_that_reports_no_usage_is_charged_its_stop_bound() {
    bounded(async {
        let r = runs_world("run_cancel_no_usage", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let bound = r.upper_bound(parked.operation).await;
        r.assistants
            .cancel(&owner, thread.as_str(), &id)
            .await
            .unwrap();
        r.w.pass().await;
        locked(&r.stub.run_polls).push_back(run("cancelled", None));
        r.drive(&id).await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.w.op_state(parked.operation).await, "settled");
        assert_eq!(r.w.settled_amount(parked.operation).await, Some(bound));
        assert_eq!(
            r.basis_of(parked.operation).await.as_deref(),
            Some("partial_evidence")
        );
        assert_eq!(r.spend_events(parked.operation).await, 1);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 1);
        assert_eq!(r.alert_count("async_job_abandoned_charged", &id).await, 1);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_run_the_provider_expired_while_waiting_without_usage_is_charged_its_stop_bound() {
    bounded(async {
        let r = runs_world("run_expired_no_usage", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (_, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        let bound = r.upper_bound(parked.operation).await;
        locked(&r.stub.run_polls).push_back(run("expired", None));
        r.expire(&id).await;
        r.w.pass().await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.w.settled_amount(parked.operation).await, Some(bound));
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 1);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_run_cancelled_before_it_waited_and_ended_without_usage_stays_unsettled() {
    bounded(async {
        let r = runs_world("run_cancel_unparked", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(RUN_COMPLETION_CAP)),
            )
            .await
            .unwrap();
        let first = r.row(&made.id).await;
        r.assistants
            .cancel(&owner, thread.as_str(), &made.id)
            .await
            .unwrap();
        r.w.pass().await;
        locked(&r.stub.run_polls).push_back(run("cancelled", None));
        r.drive(&made.id).await;
        assert_ne!(r.row(&made.id).await.state, AsyncJobState::Finished);
        assert_eq!(r.w.settled_amount(first.operation).await, None);
        assert_eq!(
            r.audit_count("async_job_abandoned_charged", &made.id).await,
            0
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn charging_an_abandoned_run_again_after_a_crash_charges_and_reports_nothing_twice() {
    bounded(async {
        let r = runs_world("run_abandon_replay", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (_, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        r.expire(&id).await;
        r.w.pass().await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        sqlx::query!(
            "UPDATE async_jobs SET state = 'timed_out', finalized_at = NULL,
                    next_poll_at = now() - interval '1 second', poll_lease_until = NULL
              WHERE job_id = $1",
            id
        )
        .execute(&r.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        locked(&r.stub.run_polls).push_back(run("requires_action", None));
        r.w.pass().await;
        assert_eq!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.spend_events(parked.operation).await, 1);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 1);
        assert_eq!(r.alert_count("async_job_abandoned_charged", &id).await, 1);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_continued_run_that_ends_without_usage_is_not_charged_the_stale_stop_bound() {
    bounded(async {
        let r = runs_world("run_stale_stop_bound", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, Some((1000, 500))).await;
        let id = id.to_string();
        let parked = r.row(&id).await;
        assert!(parked.metadata.get("stop_bound").is_some());
        r.assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap();
        let resumed = r.row(&id).await;
        assert_eq!(resumed.state, AsyncJobState::Running);
        assert!(resumed.metadata.get("stop_bound").is_none());
        assert_eq!(
            resumed.metadata["observed_usage"]["prompt_tokens"], 1000,
            "the usage shown at the stop stays, the end is judged by it"
        );

        r.assistants
            .cancel(&owner, thread.as_str(), &id)
            .await
            .unwrap();
        locked(&r.stub.run_polls).clear();
        r.w.pass().await;
        locked(&r.stub.run_polls).push_back(run("cancelled", None));
        r.drive(&id).await;
        assert_ne!(r.row(&id).await.state, AsyncJobState::Finished);
        assert_eq!(r.w.settled_amount(parked.operation).await, None);
        assert_eq!(r.audit_count("async_job_abandoned_charged", &id).await, 0);
        r.w.close().await;
    })
    .await;
}

// ---- streamed runs: a call of the pipeline, billed as one operation (design §8.18.6.8 item 6) ----

fn stream_body(assistant: &ManagedId, cap: u64) -> assistants::CreateRunRequest {
    let mut body = run_body(assistant, Some(cap));
    body.stream = Some(true);
    body
}

fn provider_run(status: &str, usage: Option<(u64, u64)>) -> Value {
    let usage = usage.map_or(Value::Null, |(prompt, completion)| {
        json!({ "prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion })
    });
    let action = if status == "requires_action" {
        json!({ "type": "submit_tool_outputs", "submit_tool_outputs": { "tool_calls": [
            { "id": "call_1", "type": "function", "function": { "name": "f", "arguments": "{}" } }
        ] } })
    } else {
        Value::Null
    };
    json!({
        "id": "run_PROV", "object": "thread.run", "thread_id": "thread_PROV",
        "assistant_id": "asst_PROV", "status": status, "created_at": 1, "usage": usage,
        "required_action": action,
    })
}

fn event(name: &str, data: Value) -> Result<StreamItem<assistants::RunEvent>, UpstreamError> {
    Ok(StreamItem::Event(assistants::RunEvent {
        event: name.to_owned(),
        data,
    }))
}

fn delta(text: &str) -> Result<StreamItem<assistants::RunEvent>, UpstreamError> {
    event(
        "thread.message.delta",
        json!({ "id": "msg_PROV", "object": "thread.message.delta", "delta": { "content": [
            { "index": 0, "type": "text", "text": { "value": text, "annotations": [
                { "type": "file_citation", "file_citation": { "file_id": "file_PROV" } }
            ] } }
        ] } }),
    )
}

/// The events of a run that goes `status` at its end, and the usage that ends its stream.
fn script(status: &str, usage: Option<(u64, u64)>) -> super::stub_runs::RunScript {
    let ended = Usage {
        input_uncached: usage.map_or(0, |(prompt, _)| prompt),
        output_text: usage.map_or(0, |(_, completion)| completion),
        requests: 1,
        ..Usage::default()
    };
    vec![
        event("thread.run.created", provider_run("queued", None)),
        delta("hello"),
        event(&format!("thread.run.{status}"), provider_run(status, usage)),
        Ok(StreamItem::Usage(ended)),
    ]
}

async fn streamed(
    r: &Runs,
    owner: &Principal,
    (thread, assistant): (&ManagedId, &ManagedId),
) -> Result<CallResponse<AssistantsRunCreate>, AppError> {
    let start = r
        .assistants
        .stream_start(
            owner,
            thread.as_str(),
            stream_body(assistant, RUN_COMPLETION_CAP),
        )
        .await?;
    r.w.rig
        .pipeline::<AssistantsRunCreate>()
        .run_staged(r.w.rig.inbound(json!({}), &[]), start)
        .await
}

async fn text_of(body: litellm_app::inference::ClientStream) -> String {
    let frames: Vec<bytes::Bytes> = body.collect().await;
    frames
        .iter()
        .map(|frame| String::from_utf8_lossy(frame).into_owned())
        .collect()
}

/// The id a stream shows its run under.
fn run_id_in(text: &str) -> String {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|data| data["object"] == "thread.run")
        .and_then(|data| data["id"].as_str().map(str::to_owned))
        .expect("the stream shows its run")
}

fn stream_of(response: CallResponse<AssistantsRunCreate>) -> litellm_app::inference::ClientStream {
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

#[tokio::test]
async fn streamed_run_settles_once_on_the_terminal_usage_and_is_recorded_as_a_finished_job() {
    bounded(async {
        let r = runs_world("run_stream_done", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        locked(&r.stub.run_streams).push_back(script("completed", Some((10, 5))));
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        let text = text_of(stream_of(response)).await;
        assert!(
            !text.contains("PROV"),
            "no provider id reaches the client: {text}"
        );
        assert!(text.contains("event: thread.run.completed"), "{text}");
        assert!(text.ends_with("event: done\ndata: [DONE]\n\n"), "{text}");
        assert!(
            text.contains("hello") && !text.contains("file_citation"),
            "{text}"
        );
        let id = run_id_in(&text);
        let row = r.row(&id).await;
        assert_eq!(row.state, AsyncJobState::Finished);
        assert_eq!(row.provider_status.as_deref(), Some("completed"));
        assert_eq!(r.spend_events(row.operation).await, 1);
        assert!(r.w.settled_amount(row.operation).await.is_some());
        assert_eq!(
            r.basis_of(row.operation).await.as_deref(),
            Some("authoritative"),
            "the terminal usage is the cumulative figure"
        );
        assert_eq!(locked(&r.stub.stream_runs).len(), 1);
        assert_eq!(
            locked(&r.stub.stream_runs)[0].0,
            "prov-thread",
            "the provider hears its own thread id, never the client's"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_run_that_stops_for_tool_outputs_is_handed_over_not_settled_at_zero() {
    bounded(async {
        let r = runs_world("run_stream_stop", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        locked(&r.stub.run_streams).push_back(script("requires_action", None));
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        let text = text_of(stream_of(response)).await;
        assert!(!text.contains("PROV"), "{text}");
        assert!(text.contains("event: thread.run.requires_action"), "{text}");
        let id = run_id_in(&text);
        let row = r.row(&id).await;
        assert_eq!(row.state, AsyncJobState::AwaitingInput);
        assert_eq!(
            r.spend_events(row.operation).await,
            0,
            "nothing is settled at a stop"
        );
        assert_eq!(r.w.op_state(row.operation).await, "async_pending");
        assert!(
            r.reserved(&id).await > Decimal::ZERO,
            "the reservation is kept"
        );
        assert!(row.metadata.get("stop_bound").is_some());
        assert_eq!(r.w.settled_amount(row.operation).await, None);

        let outputs = outputs();
        let body = assistants::SubmitToolOutputsRequest {
            stream: Some(true),
            ..outputs
        };
        let before = r.reserved(&id).await;
        locked(&r.stub.tool_streams).push_back(script("completed", Some((30, 9))));
        let continued = r
            .assistants
            .submit_tool_outputs_stream(&owner, thread.as_str(), &id, body)
            .await
            .unwrap();
        let frames = r.assistants.serve_continued(
            &r.w.rig.svc.tasks,
            Arc::clone(&owner),
            (thread.to_string(), id.clone()),
            continued,
        );
        let text = text_of(frames).await;
        assert!(!text.contains("PROV"), "{text}");
        assert!(
            text.contains(&id) && text.ends_with("event: done\ndata: [DONE]\n\n"),
            "{text}"
        );
        assert!(
            r.reserved(&id).await > before,
            "the next phase is reserved on the same operation before the provider is asked"
        );
        assert_eq!(r.row(&id).await.state, AsyncJobState::Running);
        assert_eq!(locked(&r.stub.stream_outputs).len(), 1);
        assert_eq!(locked(&r.stub.stream_outputs)[0].2.stream, Some(true));
        assert_eq!(
            r.spend_events(row.operation).await,
            0,
            "the poller settles the run"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_run_is_never_tried_twice() {
    bounded(async {
        let r = runs_world("run_stream_once", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let failing = UpstreamError {
            class: UpstreamErrorClass::Server,
            status: Some(500),
            provider_code: None,
            retry_after: None,
            sent: true,
        };
        locked(&r.stub.run_streams).push_back(vec![Err(failing)]);
        locked(&r.stub.run_streams).push_back(script("completed", Some((10, 5))));
        let error = streamed(&r, &owner, (&thread, &assistant))
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert_eq!(
            locked(&r.stub.stream_runs).len(),
            1,
            "a second try would start a second paid run"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_run_is_never_hedged() {
    bounded(async {
        let mut routing = RoutingPolicy::default();
        routing.retry.base_ms = 1;
        routing.retry.max_ms = 1;
        routing.fastest_response = Some(Hedge {
            max_parallel: 2,
            hedge_delay_ms: 20,
        });
        let policy = GroupPolicy {
            routing,
            ..GroupPolicy::default()
        };
        let r = runs_world_with("run_stream_hedge", hard("100"), None, policy, 1).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        *locked(&r.stub.stream_delay) = Duration::from_millis(400);
        locked(&r.stub.run_streams).push_back(script("completed", Some((10, 5))));
        locked(&r.stub.run_streams).push_back(script("completed", Some((10, 5))));
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        text_of(stream_of(response)).await;
        assert_eq!(
            locked(&r.stub.stream_runs).len(),
            1,
            "a hedge would start a second paid run"
        );
        r.w.close().await;
    })
    .await;
}

/// The row of a run whose stream was cut, once the hand-over has committed and the client's
/// request to stop it has been recorded.
async fn cut_run_row(r: &Runs, id: &str) -> AsyncJobRow {
    let job = ManagedId::parse(id).unwrap();
    for _ in 0..200 {
        let row = r.w.rig.jobs_repo.get(&job).await.unwrap();
        if let Some(row) = row.filter(|row| row.cancel_requested_at.is_some()) {
            return row;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the cut run was not handed over with its stop requested");
}

#[tokio::test]
async fn streamed_run_whose_client_leaves_stays_open_and_settles_from_the_providers_final_usage() {
    bounded(async {
        let r = runs_world("run_stream_cut", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        r.stub.stream_hangs.store(true, Ordering::SeqCst);
        let mut script = script("completed", Some((10, 5)));
        script.truncate(2);
        locked(&r.stub.run_streams).push_back(script);
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        let mut body = stream_of(response);
        let mut seen = String::new();
        while !seen.contains("hello") {
            let frame = body.next().await.expect("the stream goes on");
            seen.push_str(&String::from_utf8_lossy(&frame));
        }
        let id = run_id_in(&seen);
        drop(body);
        let row = cut_run_row(&r, &id).await;
        assert_eq!(
            row.state,
            AsyncJobState::AwaitingInput,
            "a cut run stays open until the provider says how it ended"
        );
        assert_eq!(
            r.spend_events(row.operation).await,
            0,
            "nothing is settled from the gateway's own guess"
        );
        assert!(
            r.reserved(&id).await > Decimal::ZERO,
            "the reservation is kept"
        );
        locked(&r.stub.run_polls).push_back(run("cancelled", Some((12, 6))));
        r.drive(&id).await;
        assert!(
            r.stub.cancels.load(Ordering::SeqCst) >= 1,
            "the run is cancelled upstream"
        );
        let done = r.row(&id).await;
        assert_eq!(done.state, AsyncJobState::Finished);
        assert_eq!(r.spend_events(done.operation).await, 1);
        assert_eq!(
            r.basis_of(done.operation).await.as_deref(),
            Some("authoritative"),
            "the provider's final usage settles the cut run"
        );
        assert!(r.w.settled_amount(done.operation).await.unwrap_or_default() > Decimal::ZERO);
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_run_whose_cancel_fails_stays_open_and_the_next_poll_retries_it() {
    bounded(async {
        let r = runs_world("run_stream_cancel_fails", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        r.stub.stream_hangs.store(true, Ordering::SeqCst);
        let mut script = script("completed", Some((10, 5)));
        script.truncate(2);
        locked(&r.stub.run_streams).push_back(script);
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        let mut body = stream_of(response);
        let mut seen = String::new();
        while !seen.contains("hello") {
            let frame = body.next().await.expect("the stream goes on");
            seen.push_str(&String::from_utf8_lossy(&frame));
        }
        let id = run_id_in(&seen);
        drop(body);
        let row = cut_run_row(&r, &id).await;
        let failing = UpstreamError {
            class: UpstreamErrorClass::Server,
            status: Some(500),
            provider_code: None,
            retry_after: None,
            sent: true,
        };
        *locked(&r.stub.cancel_refuse) = Some(failing);
        locked(&r.stub.run_polls).push_back(run("in_progress", None));
        r.drive(&id).await;
        let open = r.row(&id).await;
        assert_ne!(
            open.state,
            AsyncJobState::Finished,
            "a failed cancel closes nothing"
        );
        assert_eq!(r.spend_events(row.operation).await, 0, "nothing is settled");
        assert!(
            r.reserved(&id).await > Decimal::ZERO,
            "the reservation is kept"
        );
        assert_eq!(
            r.stub.cancels.load(Ordering::SeqCst),
            0,
            "the cancel did not go through"
        );
        locked(&r.stub.run_polls).push_back(run("cancelled", Some((12, 6))));
        r.drive(&id).await;
        assert_eq!(
            r.stub.cancels.load(Ordering::SeqCst),
            1,
            "the next poll retries the cancel"
        );
        let done = r.row(&id).await;
        assert_eq!(done.state, AsyncJobState::Finished);
        assert_eq!(r.spend_events(done.operation).await, 1);
        assert_eq!(
            r.basis_of(done.operation).await.as_deref(),
            Some("authoritative"),
            "the provider's final usage settles the run"
        );
        r.w.close().await;
    })
    .await;
}

#[test]
fn streamed_run_events_show_only_gateway_ids_and_allowlisted_fields() {
    let job = ManagedId::generate("run", Ulid::new()).unwrap();
    let shown = RunShown::new(&job, "thread-lgw_X", "asst-lgw_Y");
    let mut created = assistants::RunEvent {
        event: "thread.run.created".to_owned(),
        data: provider_run("queued", None),
    };
    shown.restamp(&mut created);
    assert_eq!(created.data["id"], job.to_string());
    assert_eq!(created.data["thread_id"], "thread-lgw_X");
    assert_eq!(created.data["assistant_id"], "asst-lgw_Y");
    assert_eq!(
        shown.provider_ids(),
        Some(("thread_PROV".to_owned(), "run_PROV".to_owned()))
    );
    let mut step = assistants::RunEvent {
        event: "thread.run.step.created".to_owned(),
        data: json!({
            "id": "step_PROV", "object": "thread.run.step", "run_id": "run_PROV",
            "thread_id": "thread_PROV", "assistant_id": "asst_PROV", "type": "message_creation",
            "status": "in_progress", "secret": "x",
            "step_details": { "type": "message_creation",
                              "message_creation": { "message_id": "msg_PROV" } },
        }),
    };
    shown.restamp(&mut step);
    let text = step.data.to_string();
    assert!(!text.contains("PROV") && !text.contains("secret"), "{text}");
    assert_eq!(step.data["run_id"], job.to_string());
    let mut message = assistants::RunEvent {
        event: "thread.message.completed".to_owned(),
        data: json!({
            "id": "msg_PROV", "object": "thread.message", "run_id": "run_PROV",
            "thread_id": "thread_PROV", "assistant_id": "asst_PROV", "role": "assistant",
            "content": [
                { "type": "text", "text": { "value": "hi", "annotations": [{ "file_id": "file_PROV" }] } },
                { "type": "image_file", "image_file": { "file_id": "file_PROV" } }
            ],
            "attachments": [{ "file_id": "file_PROV" }],
        }),
    };
    shown.restamp(&mut message);
    let text = message.data.to_string();
    assert!(
        !text.contains("PROV") && !text.contains("attachments"),
        "{text}"
    );
    assert_eq!(message.data["content"].as_array().map(Vec::len), Some(1));
    let mut tools = assistants::RunEvent {
        event: "thread.run.step.completed".to_owned(),
        data: json!({
            "id": "step_PROV", "object": "thread.run.step", "run_id": "run_PROV",
            "thread_id": "thread_PROV", "assistant_id": "asst_PROV", "type": "tool_calls",
            "step_details": { "type": "tool_calls", "tool_calls": [
                { "id": "call_1", "type": "function",
                  "function": { "name": "f", "arguments": "{}", "output": "42", "extra": "x" } },
                { "id": "call_2", "type": "code_interpreter", "code_interpreter": {
                    "input": "print(1)", "outputs": [
                        { "type": "logs", "logs": "1" },
                        { "type": "image", "image": { "file_id": "file_PROV" } } ] } },
                { "id": "call_3", "type": "file_search",
                  "file_search": { "results": [{ "file_id": "file_PROV", "content": "secret" }] } },
                { "id": "call_4", "type": "surprise", "surprise": { "file_id": "file_PROV" } }
            ] },
        }),
    };
    shown.restamp(&mut tools);
    let text = tools.data.to_string();
    assert!(
        !text.contains("PROV") && !text.contains("secret") && !text.contains("\"extra\""),
        "provider file ids and file search results never reach the client: {text}"
    );
    let calls = tools.data["step_details"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls[0]["function"]["output"], "42");
    assert_eq!(
        calls[1]["code_interpreter"]["outputs"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );
    assert_eq!(calls[2], json!({ "id": "call_3", "type": "file_search" }));
    assert_eq!(calls[3], json!({ "id": "call_4", "type": "surprise" }));
    let mut unknown_step = assistants::RunEvent {
        event: "thread.run.step.created".to_owned(),
        data: json!({ "id": "step_PROV", "step_details": { "type": "hologram", "file_id": "file_PROV" } }),
    };
    shown.restamp(&mut unknown_step);
    assert_eq!(
        unknown_step.data["step_details"],
        json!({ "type": "hologram" })
    );
    let mut unknown = assistants::RunEvent {
        event: "thread.surprise".to_owned(),
        data: json!({ "id": "x_PROV" }),
    };
    shown.restamp(&mut unknown);
    assert_eq!(unknown.data, json!({ "object": "thread.surprise" }));
}

/// Publishes a margin of 100% that ended an hour ago and records it as the run's price version with
/// a pricing instant inside its window (the run was admitted under that version), then publishes a
/// later revision without any margin: the current prices are not the run's recorded ones.
async fn priced_under_an_ended_margin(r: &Runs, id: &str) {
    r.w.rig
        .publish_price_content(price_content(
            Some((
                STUB_RUNS,
                "1",
                (offset_from_now(3 * 3600), Some(offset_from_now(3600))),
            )),
            None,
        ))
        .await;
    let operation = r.row(id).await.operation;
    let revision =
        sqlx::query_scalar!(r#"SELECT max(revision) AS "revision!" FROM price_override_versions"#)
            .fetch_one(&r.w.rig.stack.fx.h.pool)
            .await
            .unwrap();
    sqlx::query!(
        "UPDATE billing_operations
            SET priced_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond',
                overrides_revision = $3,
                bound_units = jsonb_set(bound_units, '{price_version,overrides}', to_jsonb($3::bigint))
          WHERE id = $1",
        to_uuid(operation.ulid()),
        offset_from_now(2 * 3600).as_microsecond(),
        revision
    )
    .execute(&r.w.rig.stack.fx.h.pool)
    .await
    .unwrap();
    r.w.rig
        .publish_price_content(price_content(None, None))
        .await;
}

#[tokio::test]
async fn a_later_run_phase_is_bounded_and_settled_under_the_recorded_pricing_instant() {
    bounded(async {
        let r = runs_world("run_phase_anchor", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let held = r.reserved(&id).await;
        priced_under_an_ended_margin(&r, &id).await;

        r.assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await
            .unwrap();
        let reserved = r.reserved(&id).await;
        assert_eq!(
            reserved,
            held * Decimal::from(3),
            "the second phase is bounded with the margin of the recorded instant (twice the first), \
             not with the plain price of the time of the call"
        );
        stub_usage(&r, 1200, 600);
        locked(&r.stub.run_polls).push_back(run("completed", Some((1200, 600))));
        r.drive(&id).await;
        let operation = r.row(&id).await.operation;
        let settled = r.w.settled_amount(operation).await.unwrap();
        assert!(settled > Decimal::ZERO);
        assert!(settled <= reserved, "the settlement never exceeds the bound");
        assert_eq!(
            settled,
            plain_price_of(&r, 1200, 600) * Decimal::TWO,
            "the run settles under the margin of the recorded instant"
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_later_run_phase_is_bounded_under_the_recorded_pricing_instant() {
    bounded(async {
        let r = runs_world("run_stream_phase_anchor", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        locked(&r.stub.run_streams).push_back(script("requires_action", None));
        let response = streamed(&r, &owner, (&thread, &assistant)).await.unwrap();
        let id = run_id_in(&text_of(stream_of(response)).await);
        let held = r.reserved(&id).await;
        priced_under_an_ended_margin(&r, &id).await;

        let body = assistants::SubmitToolOutputsRequest {
            stream: Some(true),
            ..outputs()
        };
        locked(&r.stub.tool_streams).push_back(script("completed", Some((30, 9))));
        let continued = r
            .assistants
            .submit_tool_outputs_stream(&owner, thread.as_str(), &id, body)
            .await
            .unwrap();
        text_of(r.assistants.serve_continued(
            &r.w.rig.svc.tasks,
            Arc::clone(&owner),
            (thread.to_string(), id.clone()),
            continued,
        ))
        .await;
        assert_eq!(
            r.reserved(&id).await,
            held * Decimal::from(3),
            "the streamed phase is bounded with the margin of the recorded instant"
        );
        r.w.close().await;
    })
    .await;
}

/// What `input` and `output` tokens cost on the run's model under the catalog, without any margin.
fn plain_price_of(r: &Runs, input: u64, output: u64) -> Decimal {
    let snapshot = r.w.rig.svc.snapshot.load();
    let entry = litellm_app::catalog::lookup(
        snapshot.catalog.as_deref().expect("a catalog"),
        STUB_RUNS,
        UPSTREAM,
    )
    .expect("the model is priced");
    let ctx = litellm_domain::cost::apply::PricingContext {
        at: r.w.now(),
        explicit_cache: false,
        price_version: r.w.price(),
    };
    let usage = Usage {
        input_uncached: input,
        output_text: output,
        requests: 1,
        ..Usage::default()
    };
    litellm_domain::cost::apply::apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage,
        &ctx,
    )
    .unwrap()
    .total
    .amount()
}

#[tokio::test]
async fn a_run_whose_recorded_price_version_cannot_be_loaded_refuses_the_next_phase_and_stays_open()
{
    bounded(async {
        let r = runs_world("run_phase_version_lost", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, id) = parked_run(&r, &owner, None).await;
        let id = id.to_string();
        let held = r.reserved(&id).await;
        // The current version is no longer the recorded one, and the recorded one is gone: the
        // current prices are never a way out.
        priced_under_an_ended_margin(&r, &id).await;
        r.book.broken.store(true, Ordering::SeqCst);
        let refused = r
            .assistants
            .submit_tool_outputs(&owner, thread.as_str(), &id, outputs())
            .await;
        assert!(
            matches!(
                &refused,
                Err(AppError::Admission(AdmissionFailure::Unboundable(failure)))
                    if failure.reason == "price_version_unavailable"
            ),
            "{refused:?}"
        );
        assert_eq!(
            r.reserved(&id).await,
            held,
            "the refused phase reserved nothing"
        );
        assert_eq!(
            r.row(&id).await.state,
            AsyncJobState::AwaitingInput,
            "the run stays open for its poller"
        );
    })
    .await;
}

#[tokio::test]
async fn a_finished_run_whose_recorded_price_version_cannot_be_loaded_settles_nothing_and_stays_open()
 {
    bounded(async {
        let r = runs_world("settle_version_lost", hard("100"), None).await;
        let owner = r.w.owner().await;
        let eval = r.eval(&owner).await;
        let made = r.eval_run(&owner, &eval, inline_source(1)).await.unwrap();
        // The recorded version is gone: the current prices are never a way out of settling.
        r.book.broken.store(true, Ordering::SeqCst);
        locked(&r.stub.eval_polls).push_back(eval_run("completed", Some((1000, 500))));
        r.drive(&made.id).await;
        assert_eq!(
            r.settled(&made.id).await,
            None,
            "nothing is settled under a version other than the recorded one"
        );
        assert_ne!(
            r.row(&made.id).await.state,
            AsyncJobState::Finished,
            "the job stays open for a retry"
        );
        r.w.close().await;
    })
    .await;
}
