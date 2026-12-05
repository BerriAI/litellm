//! Fine-tuning jobs over the real ledger, PostgreSQL, Redis and the team data key (plan P4
//! Task 19; design §8.18.3 D).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `FineTuningProvider`
//! stub `StubTuning`. It answers what the case scripts and imitates no provider's bytes.
//! Creation, the files, admission, the poller, settlement and ownership run for real.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig, decode_body};
use litellm_app::jobs::fine_tuning::{FineTuningConfig, FineTuningEndpoint, FineTuningService};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_domain::ids::{InstanceId, RequestId};
use litellm_domain::jobs::JobTerminal;
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::Timeouts;
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_ports::async_jobs::{AsyncJobRepo, JobMetrics};
use litellm_ports::provider::{
    Call, CancelAck, Capabilities, DeploymentView, FamilyPorts, FineTuningProvider, JobPoll,
    ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderJobRef, ProviderPorts,
    ProviderRegistry, ResolvedCredentials, TrainingReport,
};
use litellm_ports::resources::{Finish, NewBinding, NewResource, ResourceRepo};
use litellm_ports::responses::SealedBytes;
use litellm_protocol::{batches, fine_tuning};
use litellm_test_suite::stubs::StubBound;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Recorder, World, money, world_limited};
use crate::app::inference::rig::STUB_RESPONSES;
use crate::support::bounded;

const PROVIDER_JOB: &str = "ftjob_PROVIDER_REF";
const FINE_TUNED: &str = "ft:gpt-4o:acme::abc123";
const PRICE_FIELD: &str = "training_cost_per_token";
const UPSTREAM_MODEL: &str = "gpt-4o";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct StubTuning {
    submitted: Mutex<Vec<fine_tuning::CreateRequest>>,
    polls: Mutex<VecDeque<JobTerminal>>,
    report: Mutex<TrainingReport>,
    finalizes: AtomicUsize,
}

impl StubTuning {
    fn new() -> Arc<StubTuning> {
        Arc::new(StubTuning {
            submitted: Mutex::new(Vec::new()),
            polls: Mutex::new(VecDeque::new()),
            report: Mutex::new(TrainingReport::Tokens(20_000)),
            finalizes: AtomicUsize::new(0),
        })
    }

    fn ports(self: &Arc<StubTuning>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                fine_tuning: Some(Arc::clone(self) as Arc<dyn FineTuningProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::new(StubBound { id: STUB_RESPONSES }),
        }
    }
}

impl Provider for StubTuning {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_RESPONSES.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

fn job(status: &str, terminal: bool) -> fine_tuning::FineTuningJob {
    fine_tuning::FineTuningJob {
        id: PROVIDER_JOB.to_owned(),
        status: status.to_owned(),
        object: None,
        model: None,
        training_file: None,
        validation_file: litellm_protocol::Nullable::Absent,
        fine_tuned_model: if status == "succeeded" && terminal {
            litellm_protocol::Nullable::Value(FINE_TUNED.to_owned())
        } else {
            litellm_protocol::Nullable::Null
        },
        trained_tokens: litellm_protocol::Nullable::Null,
        extra: Default::default(),
    }
}

impl FineTuningProvider for StubTuning {
    fn submit<'a>(
        &'a self,
        call: Call<'a, fine_tuning::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            locked(&self.submitted).push(call.request);
            Ok(ProviderJobRef::new(PROVIDER_JOB))
        })
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<fine_tuning::FineTuningJob>> {
        Box::pin(async move {
            Ok(match locked(&self.polls).pop_front() {
                Some(terminal) => {
                    let label = match terminal {
                        JobTerminal::Completed => "succeeded",
                        JobTerminal::Failed => "failed",
                        JobTerminal::Cancelled | JobTerminal::Expired => "cancelled",
                    };
                    JobPoll::Terminal(job(label, true), terminal)
                }
                None => JobPoll::Running(job("running", false)),
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Ok(CancelAck::Accepted)))
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a fine_tuning::FineTuningJob,
    ) -> ProviderFuture<'a, TrainingReport> {
        Box::pin(async move {
            self.finalizes.fetch_add(1, Ordering::SeqCst);
            Ok(*locked(&self.report))
        })
    }
}

struct Tune {
    w: World,
    stub: Arc<StubTuning>,
    service: FineTuningService,
    poller: AsyncJobPoller,
}

fn hard(limit: &str) -> Budget {
    Budget {
        hard_limit: Some(money(limit)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

async fn tune_world(case: &str, priced: bool) -> Tune {
    let w = world_limited(case, hard("100"), None).await;
    if priced {
        w.rig
            .publish_price_override(UPSTREAM_MODEL, PRICE_FIELD, json!(0.00001))
            .await;
    }
    let stub = StubTuning::new();
    let registry = Arc::new(ProviderRegistry::new([stub.ports()]).unwrap());
    let endpoint = Arc::new(FineTuningEndpoint::new(
        registry,
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let service = FineTuningService::new(
        Arc::clone(&w.rig.svc.jobs),
        Arc::clone(&endpoint),
        Arc::clone(&w.rig.svc.resources),
        w.rig.svc.snapshot.clone(),
        Arc::clone(&w.rig.svc.clock),
        FineTuningConfig {
            max_epochs: 10,
            ..FineTuningConfig::default()
        },
    );
    let poller = AsyncJobPoller::new(
        PollerParts {
            repo: Arc::clone(&w.rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(w.rig.stack.repo.clone()),
            drivers: JobDrivers::default().with(endpoint),
            snapshot: w.rig.svc.snapshot.clone(),
            prices: super::prices_of(&w.rig),
            credentials: Arc::clone(&w.rig.svc.credentials),
            sealer: Arc::clone(&w.rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&w.rig.svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::new(Recorder::default()) as Arc<dyn JobMetrics>,
            audit: super::audit_of(&w.rig),
            ops: super::ops_of(&w.rig),
        },
        JobsConfig::default(),
    );
    Tune {
        w,
        stub,
        service,
        poller,
    }
}

impl Tune {
    async fn file(&self, owner: &Principal, purpose: &str, bytes: u64) -> ManagedId {
        let repo = &self.w.rig.resources_repo;
        let id = ManagedId::generate("file", Ulid::new()).unwrap();
        repo.insert(NewResource {
            id: id.clone(),
            internal_id: Ulid::new(),
            kind: "file".to_owned(),
            parent: None,
            owner: litellm_domain::responses::Owner {
                org: owner.org,
                team: owner.team,
                user: owner.user,
                service_account: owner.service_account,
            },
            key: owner.key.unwrap(),
            placement: vec![self.w.group],
            min: MinBindings::All,
            required: 1,
            purpose: Some(purpose.to_owned()),
            metadata: json!({}),
            bytes: Some(bytes),
            expires_at: None,
        })
        .await
        .unwrap();
        let sealed = self
            .w
            .rig
            .bindings_sealer
            .seal(
                owner.team,
                format!("{id}:{}", self.w.deployment).as_bytes(),
                format!("prov-{id}").as_bytes(),
            )
            .await
            .unwrap();
        repo.put_binding(NewBinding {
            resource: id.clone(),
            deployment: self.w.deployment,
            provider_ref: SealedBytes::new(sealed),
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
                    bytes,
                    bounds: Vec::new(),
                },
            )
            .await
            .unwrap();
        assert!(moved);
        id
    }

    fn request(&self, training: &ManagedId, epochs: Option<Value>) -> fine_tuning::CreateRequest {
        let mut body = json!({
            "model": super::MODEL,
            "training_file": training.to_string(),
        });
        if let Some(epochs) = epochs {
            body["hyperparameters"] = json!({ "n_epochs": epochs });
        }
        serde_json::from_value(body).unwrap()
    }

    async fn create(
        &self,
        p: &Principal,
        req: fine_tuning::CreateRequest,
    ) -> Result<fine_tuning::FineTuningJob, AppError> {
        self.service
            .create(p, RequestId::from_ulid(Ulid::new()), req)
            .await
    }

    async fn row(&self, id: &str) -> litellm_ports::async_jobs::AsyncJobRow {
        self.w.row(&ManagedId::parse(id).unwrap()).await
    }

    async fn reserved(&self, id: &str) -> Decimal {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(SUM(amount), 0) AS "amount!" FROM budget_reservations WHERE operation_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(self.row(id).await.operation.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn end(&self, id: &str, terminal: JobTerminal, report: TrainingReport) {
        locked(&self.stub.polls).push_back(terminal);
        *locked(&self.stub.report) = report;
        self.w.due(&ManagedId::parse(id).unwrap()).await;
        self.poller.pass().await;
    }

    fn submits(&self) -> usize {
        locked(&self.stub.submitted).len()
    }
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

#[tokio::test]
async fn fine_tune_bound_is_tokens_times_epochs_and_auto_uses_the_configured_maximum() {
    bounded(async {
        let t = tune_world("ft_bound", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let two = t
            .create(&owner, t.request(&file, Some(json!(2))))
            .await
            .unwrap();
        let ten = t
            .create(&owner, t.request(&file, Some(json!(10))))
            .await
            .unwrap();
        let auto = t
            .create(&owner, t.request(&file, Some(json!("auto"))))
            .await
            .unwrap();
        let absent = t.create(&owner, t.request(&file, None)).await.unwrap();
        assert_eq!(t.reserved(&two.id).await, dec("0.2"));
        assert_eq!(t.reserved(&ten.id).await, dec("1"));
        assert_eq!(t.reserved(&auto.id).await, t.reserved(&ten.id).await);
        assert_eq!(t.reserved(&absent.id).await, t.reserved(&ten.id).await);
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_without_a_training_price_is_unboundable_and_refused_under_a_hard_budget() {
    bounded(async {
        let t = tune_world("ft_unpriced", false).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let error = t.create(&owner, t.request(&file, None)).await.unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert_eq!(t.submits(), 0, "nothing reached the provider");
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_provider_is_sent_its_own_ids_and_never_a_field_the_gateway_did_not_check() {
    bounded(async {
        let t = tune_world("ft_provider_ids", true).await;
        let owner = t.w.owner().await;
        let training = t.file(&owner, "fine-tune", 1_000).await;
        let validation = t.file(&owner, "fine-tune", 500).await;
        let mut req = t.request(&training, Some(json!(3)));
        req.validation_file = Some(validation.to_string());
        req.suffix = Some("run_1".to_owned());
        t.create(&owner, req).await.unwrap();
        let sent = locked(&t.stub.submitted).clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].training_file, format!("prov-{training}"));
        assert_eq!(
            sent[0].validation_file.as_deref(),
            Some(format!("prov-{validation}").as_str())
        );
        assert_eq!(sent[0].model, UPSTREAM_MODEL);
        assert!(sent[0].integrations.is_none() && sent[0].extra.is_empty());
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_request_allow_list_refuses_everything_else() {
    bounded(async {
        let t = tune_world("ft_allow_list", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 1_000).await;
        let base = json!({"model": super::MODEL, "training_file": file.to_string()});
        let with = |key: &str, value: Value| {
            let mut body = base.clone();
            body[key] = value;
            body
        };
        let cases = [
            ("unknown field", with("surprise", json!(true))),
            ("integrations", with("integrations", json!([{"type": "wandb"}]))),
            (
                "reinforcement method",
                with("method", json!({"type": "reinforcement"})),
            ),
            (
                "unknown method",
                with("method", json!({"type": "future", "future": {}})),
            ),
            ("zero epochs", with("hyperparameters", json!({"n_epochs": 0}))),
            (
                "too many epochs",
                with("hyperparameters", json!({"n_epochs": 11})),
            ),
            (
                "epochs of a wrong type",
                with("hyperparameters", json!({"n_epochs": true})),
            ),
            (
                "epochs given twice and different",
                with(
                    "method",
                    json!({"type": "supervised", "supervised": {"hyperparameters": {"n_epochs": 2}}}),
                ),
            ),
            ("suffix with a slash", with("suffix", json!("a/b"))),
            ("empty suffix", with("suffix", json!(""))),
            ("metadata that is not an object", with("metadata", json!([1]))),
        ];
        for (name, mut body) in cases {
            if name == "epochs given twice and different" {
                body["hyperparameters"] = json!({"n_epochs": 3});
            }
            let req: fine_tuning::CreateRequest = serde_json::from_value(body).unwrap();
            let error = t.create(&owner, req).await.unwrap_err();
            assert!(matches!(error, AppError::InvalidRequest { .. }), "{name}: {error:?}");
        }
        assert_eq!(t.submits(), 0);
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_fine_tune_entry_point_enforces_ownership_and_purpose() {
    bounded(async {
        let mut t = tune_world("ft_ownership", true).await;
        let owner = t.w.owner().await;
        let peer = t.w.peer().await;
        let other = t.w.other_team().await;
        let own_file = t.file(&owner, "fine-tune", 1_000).await;
        let made = t.create(&owner, t.request(&own_file, None)).await.unwrap();
        let before = t.submits();
        let ghost = ManagedId::generate("ftjob", Ulid::new())
            .unwrap()
            .to_string();
        let batch_like = ManagedId::generate("batch", Ulid::new())
            .unwrap()
            .to_string();
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            for (what, id) in [
                ("own job", &made.id),
                ("ghost", &ghost),
                ("batch id", &batch_like),
            ] {
                let got = t.service.get(who, id).await.unwrap_err();
                let cancelled = t.service.cancel(who, id).await.unwrap_err();
                assert!(
                    matches!(got, AppError::NotFound),
                    "{name} get {what}: {got:?}"
                );
                assert!(
                    matches!(cancelled, AppError::NotFound),
                    "{name} cancel {what}: {cancelled:?}"
                );
            }
            let foreign = t.create(who, t.request(&own_file, None)).await.unwrap_err();
            assert!(
                matches!(foreign, AppError::NotFound),
                "{name} file: {foreign:?}"
            );
        }
        let mut with_foreign_validation = t.request(&own_file, None);
        let other_file = t.file(&other, "fine-tune", 100).await;
        with_foreign_validation.validation_file = Some(other_file.to_string());
        let error = t.create(&owner, with_foreign_validation).await.unwrap_err();
        assert!(matches!(error, AppError::NotFound), "{error:?}");
        let wrong = t.file(&owner, "assistants", 100).await;
        let error = t.create(&owner, t.request(&wrong, None)).await.unwrap_err();
        assert!(
            matches!(error, AppError::InvalidRequest { .. }),
            "{error:?}"
        );
        assert_eq!(t.submits(), before, "no refusal reached the provider");
        let page = t.service.list(&peer, None, None).await.unwrap();
        assert!(
            page.data.is_empty(),
            "a list shows only what the caller may see"
        );
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_succeeded_settles_the_trained_tokens_and_registers_the_model() {
    bounded(async {
        let t = tune_world("ft_succeeded", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let made = t
            .create(&owner, t.request(&file, Some(json!(4))))
            .await
            .unwrap();
        let op = t.row(&made.id).await.operation;
        t.end(
            &made.id,
            JobTerminal::Completed,
            TrainingReport::Tokens(20_000),
        )
        .await;
        assert_eq!(t.w.settled_amount(op).await, Some(dec("0.2")));
        let view = t.service.get(&owner, &made.id).await.unwrap();
        assert_eq!(view.status, "succeeded");
        assert_eq!(
            view.fine_tuned_model.value().map(String::as_str),
            Some(FINE_TUNED)
        );
        let job = t.row(&made.id).await;
        let children =
            t.w.rig
                .svc
                .resources
                .list_children(&owner, &job.job, None, 10)
                .await
                .unwrap();
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].kind, "fine_tuned_model");
        assert_eq!(children[0].owner, job.owner);
        assert_eq!(children[0].key, job.key);
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_cancelled_without_trained_tokens_settles_partial_by_epochs() {
    bounded(async {
        let t = tune_world("ft_partial", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let made = t
            .create(&owner, t.request(&file, Some(json!(4))))
            .await
            .unwrap();
        let op = t.row(&made.id).await.operation;
        assert_eq!(t.reserved(&made.id).await, dec("0.4"));
        t.end(
            &made.id,
            JobTerminal::Cancelled,
            TrainingReport::Epochs { completed: 1 },
        )
        .await;
        assert_eq!(
            t.w.settled_amount(op).await,
            Some(dec("0.1")),
            "one of four epochs of the bound"
        );
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_cancelled_with_trained_tokens_settles_those_tokens() {
    bounded(async {
        let t = tune_world("ft_cancel_tokens", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let made = t
            .create(&owner, t.request(&file, Some(json!(4))))
            .await
            .unwrap();
        let op = t.row(&made.id).await.operation;
        t.end(
            &made.id,
            JobTerminal::Cancelled,
            TrainingReport::Tokens(5_000),
        )
        .await;
        assert_eq!(t.w.settled_amount(op).await, Some(dec("0.05")));
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_failed_before_training_is_proven_zero() {
    bounded(async {
        let t = tune_world("ft_failed", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let made = t
            .create(&owner, t.request(&file, Some(json!(4))))
            .await
            .unwrap();
        let op = t.row(&made.id).await.operation;
        t.end(&made.id, JobTerminal::Failed, TrainingReport::NotStarted)
            .await;
        assert_eq!(t.w.settled_amount(op).await, Some(Decimal::ZERO));
        assert_eq!(t.w.op_state(op).await, "settled");
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_outcome_the_provider_cannot_prove_is_never_settled_at_a_guess() {
    bounded(async {
        let t = tune_world("ft_unprovable", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        for (terminal, report) in [
            (JobTerminal::Completed, TrainingReport::Unreported),
            (JobTerminal::Completed, TrainingReport::NotStarted),
            (
                JobTerminal::Completed,
                TrainingReport::Epochs { completed: 2 },
            ),
            (JobTerminal::Failed, TrainingReport::Unreported),
            (JobTerminal::Cancelled, TrainingReport::Unreported),
            (JobTerminal::Expired, TrainingReport::Unreported),
        ] {
            let made = t
                .create(&owner, t.request(&file, Some(json!(4))))
                .await
                .unwrap();
            let row = t.row(&made.id).await;
            t.end(&made.id, terminal, report).await;
            let after = t.row(&made.id).await;
            assert_eq!(
                after.state,
                AsyncJobState::Finalizing,
                "{terminal:?} {report:?} keeps waiting for the figures"
            );
            assert_eq!(
                t.w.settled_amount(row.operation).await,
                None,
                "{terminal:?} {report:?}"
            );
            assert_eq!(t.w.op_state(row.operation).await, "async_pending");
            assert!(
                t.reserved(&made.id).await > Decimal::ZERO,
                "the reservation stays"
            );
        }
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn fine_tune_is_not_license_gated() {
    bounded(async {
        let t = tune_world("ft_not_gated", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 100).await;
        let made = t.create(&owner, t.request(&file, None)).await.unwrap();
        t.end(&made.id, JobTerminal::Completed, TrainingReport::Tokens(1))
            .await;
        assert_eq!(t.row(&made.id).await.state, AsyncJobState::Finished);
        t.w.close().await;
    })
    .await;
}

#[test]
fn a_job_body_that_repeats_a_key_is_refused_before_anything_reads_it() {
    let bodies: [(&str, &[u8]); 4] = [
        (
            "top level",
            br#"{"model":"a","model":"b","training_file":"f"}"#,
        ),
        (
            "nested",
            br#"{"model":"a","training_file":"f","hyperparameters":{"n_epochs":1,"n_epochs":9}}"#,
        ),
        (
            "extra key",
            br#"{"model":"a","training_file":"f","x":1,"x":2}"#,
        ),
        (
            "batch body",
            br#"{"input_file_id":"f","endpoint":"/v1/chat/completions","completion_window":"24h","endpoint":"/v1/embeddings"}"#,
        ),
    ];
    for (name, body) in bodies {
        let error = decode_body::<Value>(body).unwrap_err();
        assert!(
            matches!(error, AppError::InvalidRequest { .. }),
            "{name}: {error:?}"
        );
    }
    let fine: Result<fine_tuning::CreateRequest, _> =
        decode_body(br#"{"model":"a","training_file":"f"}"#);
    assert!(fine.is_ok());
    let batch: Result<batches::CreateRequest, _> = decode_body(
        br#"{"input_file_id":"f","endpoint":"/v1/chat/completions","completion_window":"24h"}"#,
    );
    assert!(batch.is_ok());
}

#[tokio::test]
async fn fine_tune_epochs_are_priced_at_the_most_the_provider_may_run_for_every_spelling() {
    bounded(async {
        let t = tune_world("ft_epochs_table", true).await;
        let owner = t.w.owner().await;
        let file = t.file(&owner, "fine-tune", 10_000).await;
        let method = |n: Option<Value>| {
            let mut supervised = json!({});
            if let Some(n) = n {
                supervised["hyperparameters"] = json!({"n_epochs": n});
            }
            json!({"type": "supervised", "supervised": supervised})
        };
        let accepted = [
            ("legacy 3", Some(json!({"n_epochs": 3})), None, 3u64),
            ("legacy auto", Some(json!({"n_epochs": "auto"})), None, 10),
            ("legacy without n_epochs", Some(json!({"batch_size": 4})), None, 10),
            ("neither", None, None, 10),
            ("method 3", None, Some(method(Some(json!(3)))), 3),
            ("method auto", None, Some(method(Some(json!("auto")))), 10),
            ("method without n_epochs", None, Some(method(None)), 10),
            ("method without settings", None, Some(json!({"type": "dpo"})), 10),
        ];
        for (name, hyper, method, epochs) in accepted {
            let mut body = json!({"model": super::MODEL, "training_file": file.to_string()});
            if let Some(hyper) = hyper {
                body["hyperparameters"] = hyper;
            }
            if let Some(method) = method {
                body["method"] = method;
            }
            let req: fine_tuning::CreateRequest = serde_json::from_value(body).unwrap();
            let made = t.create(&owner, req).await.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(
                t.reserved(&made.id).await,
                dec("0.1") * Decimal::from(epochs),
                "{name}"
            );
        }
        let refused = [
            (
                "both spellings, same number",
                json!({"hyperparameters": {"n_epochs": 3}, "method": method(Some(json!(3)))}),
            ),
            (
                "both spellings, auto and a number",
                json!({"hyperparameters": {"n_epochs": "auto"}, "method": method(Some(json!(2)))}),
            ),
            (
                "both spellings, number and auto",
                json!({"hyperparameters": {"n_epochs": 2}, "method": method(Some(json!("auto")))}),
            ),
            (
                "an unknown hyperparameter",
                json!({"hyperparameters": {"epochs": 1}}),
            ),
            (
                "an unknown method field",
                json!({"method": {"type": "supervised", "epochs": 1}}),
            ),
            (
                "an unknown method setting",
                json!({"method": {"type": "supervised", "supervised": {"epochs": 1}}}),
            ),
            (
                "method hyperparameters of the other kind",
                json!({"method": {"type": "dpo", "supervised": {"hyperparameters": {"n_epochs": 1}}}}),
            ),
            ("method that is not an object", json!({"method": "supervised"})),
            ("hyperparameters that are not an object", json!({"hyperparameters": 3})),
        ];
        let before = t.submits();
        for (name, extra) in refused {
            let mut body = json!({"model": super::MODEL, "training_file": file.to_string()});
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            let req: fine_tuning::CreateRequest = serde_json::from_value(body).unwrap();
            let error = t.create(&owner, req).await.unwrap_err();
            assert!(matches!(error, AppError::InvalidRequest { .. }), "{name}: {error:?}");
        }
        assert_eq!(t.submits(), before, "no refused request reached the provider");
        t.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_fine_tuning_list_limit_of_zero_or_above_one_hundred_is_a_bad_request_not_clamped() {
    bounded(async {
        let t = tune_world("ft_list_limit", true).await;
        let owner = t.w.owner().await;
        for limit in [0, 101] {
            let refused = t.service.list(&owner, None, Some(limit)).await.unwrap_err();
            assert!(
                matches!(refused, AppError::InvalidRequest { .. }),
                "limit {limit}: {refused:?}"
            );
        }
        assert!(
            t.service.list(&owner, None, Some(100)).await.is_ok(),
            "the cap is served"
        );
        t.w.close().await;
    })
    .await;
}
