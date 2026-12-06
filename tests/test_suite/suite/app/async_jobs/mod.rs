//! Asynchronous provider jobs over the real ledger-side stack, PostgreSQL, Redis and the team data
//! key (plan P4 Task 16; design §8.18.6).
//!
//! D2 exception (plan Global Constraints, OD-8): the provider side is the typed `JobEndpoint` stub
//! `StubJobs`. It answers what the case scripts and imitates no provider's bytes. Admission, the
//! hand-off, the poller, fencing, settlement, sealing and ownership run for real.

mod batches;
mod executed_batch;
mod fine_tuning;
mod poller;
mod runs;
mod service;
pub(in crate::app) mod stub_runs;
mod video;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::jobs::async_jobs::JobsConfig;
use litellm_app::jobs::async_jobs::{
    Finalized, JobAdmission, JobCreate, JobDrivers, JobEndpoint, JobTarget,
};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, InstanceId, ModelGroupId, OperationId, RequestId};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{AsyncJobRepo, AsyncJobRow, JobMetrics, PollOutcome};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    CancelAck, JobPoll, ProviderJobRef, UpstreamError, request_in_scope,
};
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

use super::admission::e2e::{Setup, policy};
use super::inference::rig::{Rig, STUB_RESPONSES, closed_base};

pub(super) const MODEL: &str = "job-model";
const PRICED_MODEL: &str = "gpt-4o";
/// The usage the stub settles a job at unless a case scripts another: the bound of `World::admission`
/// covers it, because usage settled beyond the admitted bound is a contract overage that pauses the
/// deployment for hard budgets, which would make every later admission of the world depend on the
/// pause refresh.
const SETTLED_INPUT_TOKENS: u64 = 1000;
const SETTLED_OUTPUT_TOKENS: u64 = 500;

pub(super) const LEAK: &str = "internal-db-host-10.0.0.7";
pub(super) const PROVIDER_REF: &str = "batch_PROVIDER_SECRET_REF";

pub(super) fn leaky(status: Option<u16>, sent: bool) -> UpstreamError {
    UpstreamError {
        class: if status.is_some() {
            UpstreamErrorClass::Auth
        } else {
            UpstreamErrorClass::Timeout
        },
        status,
        provider_code: Some(LEAK.to_owned()),
        retry_after: None,
        sent,
    }
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the stub answers to one poll.
#[derive(Clone)]
pub(super) enum Poll {
    Running,
    Terminal(JobTerminal),
    NotFound,
    Fail(UpstreamError),
}

/// The status the stub reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StubStatus(pub(super) String);

/// The typed stub of one kind of job.
pub(super) struct StubJobs {
    pub(super) submit: Mutex<Result<String, UpstreamError>>,
    pub(super) polls: Mutex<VecDeque<Poll>>,
    pub(super) cancel: Mutex<Result<CancelAck, UpstreamError>>,
    pub(super) finalize: Mutex<Result<Finalized, UpstreamError>>,
    pub(super) no_charge: Mutex<std::collections::BTreeSet<u16>>,
    pub(super) submits: AtomicUsize,
    pub(super) cancels: AtomicUsize,
    pub(super) finalizes: AtomicUsize,
    pub(super) seen_refs: Mutex<Vec<String>>,
    pub(super) hold_poll: Mutex<Option<Arc<tokio::sync::Notify>>>,
    /// The gateway request each provider call ran within (`request_in_scope`), in call order.
    pub(super) scopes: Mutex<Vec<(&'static str, Option<RequestId>)>>,
}

impl StubJobs {
    pub(super) fn new() -> StubJobs {
        StubJobs {
            submit: Mutex::new(Ok(PROVIDER_REF.to_owned())),
            polls: Mutex::new(VecDeque::new()),
            cancel: Mutex::new(Ok(CancelAck::Accepted)),
            finalize: Mutex::new(Ok(completed_usage(
                SETTLED_INPUT_TOKENS,
                SETTLED_OUTPUT_TOKENS,
            ))),
            no_charge: Mutex::new(std::collections::BTreeSet::new()),
            submits: AtomicUsize::new(0),
            cancels: AtomicUsize::new(0),
            finalizes: AtomicUsize::new(0),
            seen_refs: Mutex::new(Vec::new()),
            hold_poll: Mutex::new(None),
            scopes: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn script(&self, polls: impl IntoIterator<Item = Poll>) {
        locked(&self.polls).extend(polls);
    }
}

pub(super) fn completed_usage(input: u64, output: u64) -> Finalized {
    Finalized {
        usage: Usage {
            input_uncached: input,
            output_text: output,
            requests: 1,
            ..Usage::default()
        },
        basis: SettlementBasis::Authoritative,
        evidence: None,
        derived: Vec::new(),
        charge: None,
    }
}

impl JobEndpoint for StubJobs {
    type Create = ();
    type Status = StubStatus;
    const KIND: JobKind = JobKind::Batch;
    const PREFIX: &'static str = "batch";

    fn submit<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a (),
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            locked(&self.scopes).push(("submit", request_in_scope()));
            self.submits.fetch_add(1, Ordering::SeqCst);
            locked(&self.submit).clone().map(ProviderJobRef::new)
        })
    }

    fn poll<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<StubStatus>, UpstreamError>> {
        Box::pin(async move {
            locked(&self.scopes).push(("poll", request_in_scope()));
            locked(&self.seen_refs).push(job.expose().to_owned());
            let hold = locked(&self.hold_poll).take();
            if let Some(hold) = hold {
                hold.notified().await;
            }
            let next = locked(&self.polls).pop_front().unwrap_or(Poll::Running);
            match next {
                Poll::Running => Ok(JobPoll::Running(StubStatus("in_progress".to_owned()))),
                Poll::Terminal(t) => Ok(JobPoll::Terminal(StubStatus("done".to_owned()), t)),
                Poll::NotFound => Ok(JobPoll::NotFound),
                Poll::Fail(error) => Err(error),
            }
        })
    }

    fn cancel<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            locked(&self.scopes).push(("cancel", request_in_scope()));
            self.cancels.fetch_add(1, Ordering::SeqCst);
            locked(&self.cancel).clone()
        })
    }

    fn finalize<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a ProviderJobRef,
        _: &'a StubStatus,
        _: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            locked(&self.scopes).push(("finalize", request_in_scope()));
            self.finalizes.fetch_add(1, Ordering::SeqCst);
            locked(&self.finalize).clone()
        })
    }

    fn label(status: &StubStatus) -> String {
        status.0.clone()
    }

    fn no_charge(&self, _: &DeploymentRow) -> std::collections::BTreeSet<u16> {
        locked(&self.no_charge).clone()
    }
}

/// Counts the polls the poller reports.
#[derive(Default)]
pub(super) struct Recorder(Mutex<BTreeMap<(&'static str, &'static str), u64>>);

impl JobMetrics for Recorder {
    fn poll(&self, kind: JobKind, outcome: PollOutcome) {
        *locked(&self.0)
            .entry((kind.name(), outcome.label()))
            .or_default() += 1;
    }
}

impl Recorder {
    pub(super) fn counts(&self) -> BTreeMap<(&'static str, &'static str), u64> {
        locked(&self.0).clone()
    }
}

pub(super) struct World {
    pub(super) rig: Rig,
    pub(super) group: ModelGroupId,
    pub(super) deployment: DeploymentId,
    pub(super) stub: Arc<StubJobs>,
    pub(super) metrics: Arc<Recorder>,
    pub(super) poller: AsyncJobPoller,
}

pub(super) fn money(text: &str) -> Money {
    Money::new(text.parse::<Decimal>().unwrap())
}

pub(super) async fn world(case: &str) -> World {
    let budget = Budget {
        hard_limit: Some(money("100")),
        soft_limit: None,
        period: BudgetPeriod::Month,
    };
    world_limited(case, budget, None).await
}

pub(super) async fn world_limited(
    case: &str,
    budget: Budget,
    rate: Option<litellm_domain::limits::RateLimits>,
) -> World {
    world_with_policy(case, Some(policy(Some(budget), rate))).await
}

/// [`world_limited`] for a key whose limit policy is `key_policy` (`None`: no budget at all).
pub(super) async fn world_with_policy(
    case: &str,
    key_policy: Option<litellm_domain::limits::LimitPolicy>,
) -> World {
    let mut rig = Rig::open_full(
        case,
        Setup {
            key_policy,
            ..Setup::default()
        },
        false,
        Vec::new(),
    )
    .await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    let stub = Arc::new(StubJobs::new());
    let metrics = Arc::new(Recorder::default());
    let poller = AsyncJobPoller::new(
        PollerParts {
            repo: Arc::clone(&rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(rig.stack.repo.clone()),
            drivers: JobDrivers::default().with(Arc::clone(&stub)),
            snapshot: rig.svc.snapshot.clone(),
            prices: prices_of(&rig),
            credentials: Arc::clone(&rig.svc.credentials),
            sealer: Arc::clone(&rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&rig.svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::clone(&metrics) as Arc<dyn JobMetrics>,
            audit: audit_of(&rig),
            ops: ops_of(&rig),
        },
        JobsConfig::default(),
    );
    World {
        rig,
        group,
        deployment,
        stub,
        metrics,
        poller,
    }
}

impl World {
    pub(super) async fn owner(&self) -> Arc<Principal> {
        crate::app::responses::principal(&self.rig, &self.rig.stack.key.secret).await
    }

    pub(super) async fn peer(&self) -> Arc<Principal> {
        let secret = crate::app::responses::member_key(&self.rig, "peer@example.test").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    pub(super) async fn other_team(&mut self) -> Arc<Principal> {
        let secret = crate::app::responses::other_team_key(&mut self.rig, "other-team").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    fn deployment_row(&self, p: &Principal) -> DeploymentRow {
        let snapshot = self.rig.svc.snapshot.load();
        litellm_app::router::group_deployments(&snapshot, p, self.group)
            .into_iter()
            .next()
            .expect("the group has a deployment")
    }

    fn price(&self) -> PriceVersion {
        let snapshot = self.rig.svc.snapshot.load();
        PriceVersion {
            catalog: snapshot.global.active_catalog.as_ref().unwrap().id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        }
    }

    pub(super) fn admission(&self, bound: &str) -> JobAdmission {
        JobAdmission {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            bound: UpperBound {
                amount: money(bound),
                units: BTreeMap::from([
                    (Meter::TEXT_INPUT, Quantity::from_u64(SETTLED_INPUT_TOKENS)),
                    (
                        Meter::Output(OutputUnit::Token(TokenKind::Text)),
                        Quantity::from_u64(SETTLED_OUTPUT_TOKENS),
                    ),
                ]),
                price_version: self.price(),
            },
            unboundable: None,
            input: InputTokens {
                uncached: 100,
                cache_read: 0,
            },
            max_output: 100,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            completion_window: Duration::from_secs(24 * 3600),
            metadata: json!({}),
            effects: Vec::new(),
            child_of: None,
        }
    }

    /// Creates a job as `p` through the service.
    pub(super) async fn create(
        &self,
        p: &Principal,
    ) -> Result<AsyncJobRow, litellm_app::error::AppError> {
        self.create_with(p, self.admission("5")).await
    }

    /// Creates a job as `p` admitted under `admission`.
    pub(super) async fn create_with(
        &self,
        p: &Principal,
        admission: JobAdmission,
    ) -> Result<AsyncJobRow, litellm_app::error::AppError> {
        let deployment = self.deployment_row(p);
        self.rig
            .svc
            .jobs
            .create(
                &*self.stub,
                JobCreate {
                    principal: p,
                    request_id: RequestId::from_ulid(Ulid::new()),
                    group: self.group,
                    deployment: &deployment,
                    req: &(),
                    admission,
                },
            )
            .await
    }

    /// A file of `owner` uploaded for `purpose`, placed on the world's group with its one active
    /// binding on the world's deployment and the bounds the upload would have stored.
    pub(super) async fn batch_file(
        &self,
        owner: &Principal,
        purpose: &str,
        bounds: Vec<litellm_domain::jobs::bounds::GroupBound>,
    ) -> ManagedId {
        use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
        use litellm_ports::resources::{Finish, NewBinding, NewResource, ResourceRepo};
        let repo = &self.rig.resources_repo;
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
            placement: vec![self.group],
            min: MinBindings::All,
            required: 1,
            purpose: Some(purpose.to_owned()),
            metadata: json!({}),
            bytes: Some(10_000),
            expires_at: None,
        })
        .await
        .unwrap();
        let provider_id = format!("prov-{id}");
        let sealed = self
            .rig
            .bindings_sealer
            .seal(
                owner.team,
                format!("{id}:{}", self.deployment).as_bytes(),
                provider_id.as_bytes(),
            )
            .await
            .unwrap();
        repo.put_binding(NewBinding {
            resource: id.clone(),
            deployment: self.deployment,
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
                    bytes: 10_000,
                    bounds,
                },
            )
            .await
            .unwrap();
        assert!(moved);
        id
    }

    pub(super) async fn row(&self, id: &ManagedId) -> AsyncJobRow {
        self.rig.jobs_repo.get(id).await.unwrap().unwrap()
    }

    pub(super) async fn op_state(&self, op: OperationId) -> String {
        sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    pub(super) async fn settled_amount(&self, op: OperationId) -> Option<Decimal> {
        sqlx::query_scalar!(
            "SELECT settled_amount FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    /// The amount held for `op` on the budget accounts, and what it settled at.
    pub(super) async fn reservation(&self, op: OperationId) -> (Option<String>, Option<Decimal>) {
        let row = sqlx::query!(
            "SELECT state, settled_amount FROM budget_reservations WHERE operation_id = $1 LIMIT 1",
            to_uuid(op.ulid())
        )
        .fetch_optional(&self.rig.stack.fx.h.pool)
        .await
        .unwrap();
        row.map_or((None, None), |r| (Some(r.state), r.settled_amount))
    }

    /// Makes the job due and its lease free, as time would.
    pub(super) async fn due(&self, id: &ManagedId) {
        sqlx::query!(
            "UPDATE async_jobs SET next_poll_at = now() - interval '1 second',
                    poll_lease_until = NULL WHERE job_id = $1",
            id.as_str()
        )
        .execute(&self.rig.stack.fx.h.pool)
        .await
        .unwrap();
    }

    pub(super) async fn pass(&self) {
        self.poller.pass().await;
    }

    pub(super) fn now(&self) -> jiff::Timestamp {
        self.rig.svc.clock.now()
    }

    pub(super) async fn close(self) {
        self.rig.close().await;
    }
}

pub(super) fn audit_of(rig: &Rig) -> Arc<dyn litellm_ports::audit::AuditSink> {
    Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(rig.pools()))
}

pub(super) fn ops_of(rig: &Rig) -> Arc<dyn litellm_ports::alerting::OpsAlertWriter> {
    Arc::new(litellm_infra_postgres::integrations::PgOpsAlertWriter::new(
        rig.pools(),
        Arc::clone(&rig.svc.clock),
    ))
}

pub(super) fn prices_of(rig: &Rig) -> Arc<dyn litellm_app::pricing::versions::PriceBook> {
    Arc::new(litellm_app::pricing::versions::StoredPriceBook::new(
        litellm_infra_postgres::catalog::PgCatalogStore::new(
            rig.pools(),
            Arc::new(litellm_app::UlidGen),
        ),
        litellm_infra_postgres::admin_pricing::PgPricingAdminRepo::new(rig.pools()),
    ))
}
