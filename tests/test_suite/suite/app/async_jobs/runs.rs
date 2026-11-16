//! Eval runs, assistants runs and background interactions over the real ledger, PostgreSQL, Redis
//! and the team data key (plan P4 Task 20; design §8.18.3 D).
//!
//! D2 exception (plan Global Constraints, OD-8): the provider side is the typed port stub
//! `StubRuns`. It answers what the case scripts and imitates no provider's bytes. Creation,
//! admission, the poller, settlement, ownership, id rewriting and the views run for real.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig, decode_body};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_app::jobs::runs::{
    AssistantsRunsEndpoint, AssistantsRunsService, EvalRunsEndpoint, EvalRunsService,
    InteractionsBackground, InteractionsService,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{InstanceId, OperationId, RequestId};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{AsyncJobRepo, AsyncJobRow, JobMetrics};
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
use crate::app::inference::rig::{Rig, closed_base};
use crate::support::bounded;

const UPSTREAM: &str = "gpt-4o";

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

struct Runs {
    w: World,
    stub: Arc<StubRuns>,
    evals: EvalRunsService,
    assistants: AssistantsRunsService,
    interactions: InteractionsService,
}

async fn runs_world(case: &str, budget: Budget, agent_max_cost: Option<Decimal>) -> Runs {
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
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let params = DeploymentParams {
        agent_max_cost,
        ..DeploymentParams::default()
    };
    let deployment = rig
        .deployment_with(group, STUB_RUNS, closed_base(), UPSTREAM, &params)
        .await;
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
    let assistants = AssistantsRunsService::new(
        Arc::clone(&rig.svc.jobs),
        Arc::clone(&run_endpoint),
        Arc::clone(&rig.svc.resources),
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.svc.clock),
    );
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
            credentials: Arc::clone(&rig.svc.credentials),
            sealer: Arc::clone(&rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&rig.svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::clone(&metrics) as Arc<dyn JobMetrics>,
        },
        JobsConfig::default(),
    );
    Runs {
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

fn background(extra: Value) -> interactions::CreateRequest {
    let mut body = json!({ "model": MODEL, "input": "hello", "background": true });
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
        let sealed = self
            .w
            .rig
            .bindings_sealer
            .seal(
                p.team,
                format!("{id}:{}", self.w.deployment).as_bytes(),
                provider.as_bytes(),
            )
            .await
            .unwrap();
        repo.put_binding(NewBinding {
            resource: id.clone(),
            deployment: self.w.deployment,
            provider_ref: litellm_ports::responses::SealedBytes::new(sealed),
            state: BindingState::Active,
            last_error: None,
        })
        .await
        .unwrap();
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

    async fn part_of(&self, op: OperationId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT part_index::bigint AS "part!" FROM billing_operations WHERE id = $1"#,
            to_uuid(op.ulid())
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
                run_body(&assistant, Some(100)),
            )
            .await
            .unwrap();
        assert!(r.reserved(&made.id).await > Decimal::ZERO);
        let (provider_thread, sent) = locked(&r.stub.run_submits)[0].clone();
        assert_eq!(provider_thread, "prov-thread");
        assert_eq!(sent.assistant_id, "prov-assistant");
        assert_eq!(
            sent.max_completion_tokens,
            Some(100),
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
#[serial_test::serial(pg_heavy)]
async fn assistants_run_stream_true_is_refused_before_anything_is_reserved() {
    bounded(async {
        let r = runs_world("run_stream", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let mut streaming = run_body(&assistant, Some(100));
        streaming.stream = Some(true);
        let mut inline = run_body(&assistant, Some(100));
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

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn requires_action_settles_phase_then_submit_tool_outputs_opens_next_operation() {
    bounded(async {
        let r = runs_world("run_requires_action", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(100)),
            )
            .await
            .unwrap();
        let first = r.row(&made.id).await;

        let early = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
            .await
            .unwrap_err();
        assert!(matches!(early, AppError::ResourceNotReady), "{early:?}");

        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
        r.drive(&made.id).await;
        let stopped = r.row(&made.id).await;
        assert_eq!(stopped.state, AsyncJobState::Finished);
        assert_eq!(stopped.provider_status.as_deref(), Some("requires_action"));
        let phase =
            r.w.settled_amount(first.operation)
                .await
                .expect("the phase settled");
        assert!(
            phase > Decimal::ZERO,
            "the phase is billed on the usage it had"
        );
        assert_eq!(r.part_of(first.operation).await, 0);

        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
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

        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));

        let next = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
            .await
            .unwrap();
        assert_ne!(next.id, made.id, "the continued run is a job of its own");
        let second = r.row(&next.id).await;
        assert_ne!(second.operation, first.operation);
        assert_eq!(
            r.part_of(second.operation).await,
            1,
            "the next operation is part 1"
        );
        assert_eq!(
            r.w.settled_amount(first.operation).await,
            Some(phase),
            "the first phase is not touched"
        );
        let (sent_thread, sent_run, sent) = locked(&r.stub.output_submits)[0].clone();
        assert_eq!(
            (sent_thread.as_str(), sent_run.as_str()),
            ("prov-thread", super::stub_runs::RUN_REF)
        );
        assert_eq!(sent.tool_outputs.len(), 1);
        assert!(r.reserved(&next.id).await > Decimal::ZERO);

        locked(&r.stub.run_polls).push_back(run("completed", Some((1200, 600))));
        r.drive(&next.id).await;
        assert!(r.settled(&next.id).await.unwrap() > Decimal::ZERO);
        let done = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &next.id, outputs())
            .await
            .unwrap_err();
        assert!(matches!(done, AppError::InvalidRequest { .. }), "{done:?}");
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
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
                run_body(&assistant, Some(100)),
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
                .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, body)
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
#[serial_test::serial(pg_heavy)]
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
                run_body(&assistant, Some(100)),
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
                    .create(who, rid(), thread.as_str(), run_body(&assistant, Some(100)))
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
                    .submit_tool_outputs(who, rid(), thread.as_str(), &made.id, outputs())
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
                .submit_tool_outputs(&owner, rid(), other_thread.as_str(), &made.id, outputs())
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
#[serial_test::serial(pg_heavy)]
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
                run_body(&assistant, Some(100)),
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
                run_body(&assistant, Some(100)),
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
                .create(&owner, rid(), background(json!({})))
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
            .create(&owner, rid(), background(json!({})))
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
#[serial_test::serial(pg_heavy)]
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

#[tokio::test]
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
                run_body(&assistant, Some(100)),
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
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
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
#[serial_test::serial(pg_heavy)]
async fn a_continued_run_settles_only_what_earlier_phases_did_not() {
    bounded(async {
        let r = runs_world("run_cumulative_difference", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(100)),
            )
            .await
            .unwrap();
        let first = r.row(&made.id).await;
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
        r.drive(&made.id).await;
        assert_eq!(r.billed_tokens(first.operation).await, (1000, 500));
        assert_eq!(
            r.basis_of(first.operation).await.as_deref(),
            Some("authoritative")
        );

        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
        let next = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
            .await
            .unwrap();
        let second = r.row(&next.id).await;
        locked(&r.stub.run_polls).push_back(run("completed", Some((1200, 600))));
        r.drive(&next.id).await;
        assert_eq!(
            r.billed_tokens(second.operation).await,
            (200, 100),
            "the second phase pays the difference, not the run's whole usage again"
        );
        assert_eq!(
            r.basis_of(second.operation).await.as_deref(),
            Some("authoritative")
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_total_below_what_earlier_phases_settled_settles_the_rest_as_partial_evidence() {
    bounded(async {
        let r = runs_world("run_negative_difference", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(100)),
            )
            .await
            .unwrap();
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
        r.drive(&made.id).await;
        locked(&r.stub.run_polls).push_back(run("requires_action", Some((1000, 500))));
        let next = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
            .await
            .unwrap();
        let second = r.row(&next.id).await;
        locked(&r.stub.run_polls).push_back(run("completed", Some((900, 700))));
        r.drive(&next.id).await;
        assert_eq!(r.billed_tokens(second.operation).await, (0, 200));
        assert_eq!(
            r.basis_of(second.operation).await.as_deref(),
            Some("partial_evidence")
        );
        r.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn requires_action_without_usage_is_partial_evidence_and_the_next_phase_pays_the_total() {
    bounded(async {
        let r = runs_world("run_no_usage_at_stop", hard("100"), None).await;
        let owner = r.w.owner().await;
        let (thread, assistant) = r.thread_and_assistant(&owner).await;
        let made = r
            .assistants
            .create(
                &owner,
                rid(),
                thread.as_str(),
                run_body(&assistant, Some(100)),
            )
            .await
            .unwrap();
        let first = r.row(&made.id).await;
        locked(&r.stub.run_polls).push_back(run("requires_action", None));
        r.drive(&made.id).await;
        let stopped = r.row(&made.id).await;
        assert_eq!(stopped.state, AsyncJobState::Finished);
        assert_eq!(stopped.provider_status.as_deref(), Some("requires_action"));
        assert_eq!(
            r.basis_of(first.operation).await.as_deref(),
            Some("partial_evidence")
        );
        assert_eq!(r.billed_tokens(first.operation).await, (0, 0));

        locked(&r.stub.run_polls).push_back(run("requires_action", None));
        let next = r
            .assistants
            .submit_tool_outputs(&owner, rid(), thread.as_str(), &made.id, outputs())
            .await
            .unwrap();
        let second = r.row(&next.id).await;
        locked(&r.stub.run_polls).push_back(run("completed", Some((300, 100))));
        r.drive(&next.id).await;
        assert_eq!(r.billed_tokens(second.operation).await, (300, 100));
        assert_eq!(
            r.basis_of(second.operation).await.as_deref(),
            Some("authoritative")
        );
        r.w.close().await;
    })
    .await;
}
