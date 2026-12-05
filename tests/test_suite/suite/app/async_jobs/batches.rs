//! Provider-executed batches over the real ledger, PostgreSQL, Redis and the team data key (plan P4
//! Task 17; design §8.18.3 D, §8.18.6.4, appendix A.3.3.1 D-BT1 and D-BT2).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `BatchesProvider` stub
//! `StubBatches`. It answers what the case scripts and imitates no provider's bytes. Creation,
//! the stored bounds, admission, the queued-token quota, the poller and settlement run for real.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::{AuthError, Principal};
use litellm_app::error::AppError;
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig};
use litellm_app::jobs::batches::{BatchesConfig, BatchesEndpoint, BatchesService};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{InstanceId, ModelGroupId, RequestId};
use litellm_domain::jobs::JobTerminal;
use litellm_domain::jobs::bounds::{BatchEndpoint, GroupBound};
use litellm_domain::limits::{Budget, BudgetPeriod, RateLimits, ScopeKind};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::Timeouts;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{AsyncJobRepo, JobMetrics};
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, Capabilities, DeploymentView, FamilyPorts, JobPoll,
    ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderJobRef, ProviderPorts,
    ProviderRegistry, ResolvedCredentials, UpstreamError,
};
use litellm_ports::resources::ResourceRepo;
use litellm_protocol::{Nullable, batches};
use litellm_test_suite::stubs::StubBound;
use litellm_test_suite::tenant::GroupPolicy;
use ulid::Ulid;

use super::{Recorder, World, completed_usage, money, world_limited};
use crate::app::inference::rig::{STUB_RESPONSES, offset_from_now, price_content};
use crate::support::bounded;

const PROVIDER_FILE_OUT: &str = "prov-file-OUT";
const PROVIDER_JOB: &str = "batch_PROVIDER_REF";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

enum Poll {
    Terminal(JobTerminal, bool),
}

struct StubBatches {
    polls: Mutex<VecDeque<Poll>>,
    usage: Mutex<Usage>,
    submitted_files: Mutex<Vec<String>>,
    finalizes: AtomicUsize,
}

impl StubBatches {
    fn new() -> Arc<StubBatches> {
        Arc::new(StubBatches {
            polls: Mutex::new(VecDeque::new()),
            usage: Mutex::new(completed_usage(1000, 500).usage),
            submitted_files: Mutex::new(Vec::new()),
            finalizes: AtomicUsize::new(0),
        })
    }

    fn ports(self: &Arc<StubBatches>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                batches: Some(Arc::clone(self) as Arc<dyn BatchesProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::new(StubBound { id: STUB_RESPONSES }),
        }
    }

    fn script(&self, terminal: JobTerminal, with_output: bool) {
        locked(&self.polls).push_back(Poll::Terminal(terminal, with_output));
    }
}

impl Provider for StubBatches {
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

fn batch(status: &str, output: bool) -> batches::Batch {
    batches::Batch {
        id: PROVIDER_JOB.to_owned(),
        status: status.to_owned(),
        object: None,
        endpoint: None,
        input_file_id: None,
        completion_window: None,
        output_file_id: if output {
            Nullable::Value(PROVIDER_FILE_OUT.to_owned())
        } else {
            Nullable::Absent
        },
        error_file_id: Nullable::Absent,
        request_counts: None,
        extra: Default::default(),
    }
}

impl BatchesProvider for StubBatches {
    fn submit<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            locked(&self.submitted_files).push(call.request.input_file_id.clone());
            Ok(ProviderJobRef::new(PROVIDER_JOB))
        })
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(async move {
            Ok(match locked(&self.polls).pop_front() {
                Some(Poll::Terminal(terminal, output)) => {
                    let status = match terminal {
                        JobTerminal::Completed => "completed",
                        JobTerminal::Failed => "failed",
                        JobTerminal::Cancelled => "cancelled",
                        JobTerminal::Expired => "expired",
                    };
                    JobPoll::Terminal(batch(status, output), terminal)
                }
                None => JobPoll::Running(batch("in_progress", false)),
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
        _: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            self.finalizes.fetch_add(1, Ordering::SeqCst);
            Ok::<Usage, UpstreamError>(locked(&self.usage).clone())
        })
    }
}

struct Batches {
    w: World,
    stub: Arc<StubBatches>,
    service: BatchesService,
    poller: AsyncJobPoller,
}

fn hard(limit: &str) -> Budget {
    Budget {
        hard_limit: Some(money(limit)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

async fn batches_world(case: &str, budget: Budget, rate: Option<RateLimits>) -> Batches {
    let w = world_limited(case, budget, rate).await;
    let stub = StubBatches::new();
    let registry = Arc::new(ProviderRegistry::new([stub.ports()]).unwrap());
    let endpoint = Arc::new(BatchesEndpoint::new(
        registry,
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let service = BatchesService::new(
        Arc::clone(&w.rig.svc.jobs),
        Arc::clone(&endpoint),
        Arc::clone(&w.rig.svc.resources),
        Arc::clone(&w.rig.resources_repo) as Arc<dyn ResourceRepo>,
        w.rig.svc.snapshot.clone(),
        Arc::clone(&w.rig.svc.clock),
        BatchesConfig::default(),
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
    Batches {
        w,
        stub,
        service,
        poller,
    }
}

fn bound(group: ModelGroupId, input: u64, output: u64) -> GroupBound {
    GroupBound {
        endpoint: BatchEndpoint::ChatCompletions,
        model_group: group,
        line_count: 100,
        input_tokens: input,
        output_tokens: output,
        image_units: 0,
        computed_with: "test".to_owned(),
    }
}

impl Batches {
    async fn file(&self, owner: &Principal, purpose: &str, bounds: Vec<GroupBound>) -> ManagedId {
        self.w.batch_file(owner, purpose, bounds).await
    }

    fn request(&self, file: &ManagedId) -> batches::CreateRequest {
        batches::CreateRequest {
            input_file_id: file.to_string(),
            endpoint: "/v1/chat/completions".to_owned(),
            completion_window: "24h".to_owned(),
            metadata: None,
            output_expires_after: None,
            extra: Default::default(),
        }
    }

    async fn create(&self, p: &Principal, file: &ManagedId) -> Result<batches::Batch, AppError> {
        self.service
            .create(
                p,
                RequestId::from_ulid(Ulid::new()),
                self.request(file),
                None,
            )
            .await
    }

    async fn job(&self, id: &str) -> litellm_ports::async_jobs::AsyncJobRow {
        let id = ManagedId::parse(id).unwrap();
        self.w.row(&id).await
    }

    async fn reserved(&self, op: litellm_domain::ids::OperationId) -> rust_decimal::Decimal {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(SUM(amount), 0) AS "amount!" FROM budget_reservations WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn open_enqueued(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT COUNT(*) AS "n!" FROM enqueued_token_reservations WHERE released_at IS NULL"#
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn finish(&self, id: &str, terminal: JobTerminal, output: bool) {
        self.stub.script(terminal, output);
        let row = self.job(id).await;
        self.w.due(&row.job).await;
        self.poller.pass().await;
    }
}

fn rate(tpd: Option<u64>, enqueued: Option<u64>) -> RateLimits {
    RateLimits {
        tpd,
        enqueued_tokens: enqueued,
        ..RateLimits::default()
    }
}

#[tokio::test]
async fn create_reserves_batch_price_tier_bound_from_stored_bounds() {
    bounded(async {
        let b = batches_world("batch_bound", hard("100"), None).await;
        let owner = b.w.owner().await;
        let small = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let large = b
            .file(&owner, "batch", vec![bound(b.w.group, 20_000, 10_000)])
            .await;
        let first = b.create(&owner, &small).await.unwrap();
        let second = b.create(&owner, &large).await.unwrap();
        let (one, two) = (
            b.reserved(b.job(&first.id).await.operation).await,
            b.reserved(b.job(&second.id).await.operation).await,
        );
        assert!(one > rust_decimal::Decimal::ZERO);
        assert_eq!(
            two,
            one * rust_decimal::Decimal::TWO,
            "the bound follows the stored quantities"
        );
        assert_eq!(
            locked(&b.stub.submitted_files).clone(),
            vec![format!("prov-{small}"), format!("prov-{large}")],
            "the provider is sent its own id of the input file, never the client's"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_without_bounds_is_refused_under_hard_budget_and_conservative_under_soft() {
    bounded(async {
        let hard_world = batches_world("batch_nobounds_hard", hard("100"), None).await;
        let owner = hard_world.w.owner().await;
        let file = hard_world.file(&owner, "batch", Vec::new()).await;
        let error = hard_world.create(&owner, &file).await.unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert!(locked(&hard_world.stub.submitted_files).is_empty());
        hard_world.w.close().await;

        let soft = Budget {
            hard_limit: None,
            soft_limit: Some(money("100")),
            period: BudgetPeriod::Month,
        };
        let soft_world = batches_world("batch_nobounds_soft", soft, None).await;
        let owner = soft_world.w.owner().await;
        let file = soft_world.file(&owner, "batch", Vec::new()).await;
        let made = soft_world.create(&owner, &file).await.unwrap();
        let op = soft_world.job(&made.id).await.operation;
        assert!(soft_world.reserved(op).await > rust_decimal::Decimal::ZERO);
        soft_world.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_without_stored_bounds_for_foreign_uploaded_file() {
    bounded(async {
        let mut b = batches_world("batch_foreign_file", hard("100"), None).await;
        let owner = b.w.owner().await;
        let other = b.w.other_team().await;
        let own_file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10, 10)])
            .await;
        let not_batch = b
            .file(&owner, "assistants", vec![bound(b.w.group, 10, 10)])
            .await;
        let foreign = b.create(&other, &own_file).await.unwrap_err();
        assert!(matches!(foreign, AppError::NotFound), "{foreign:?}");
        let ghost = ManagedId::generate("file", Ulid::new()).unwrap();
        let missing = b.create(&owner, &ghost).await.unwrap_err();
        assert!(matches!(missing, AppError::NotFound), "{missing:?}");
        let wrong = b.create(&owner, &not_batch).await.unwrap_err();
        assert!(
            matches!(wrong, AppError::InvalidRequest { .. }),
            "{wrong:?}"
        );
        assert!(
            locked(&b.stub.submitted_files).is_empty(),
            "nothing reached the provider"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn price_tier_fallback_is_recorded_when_batch_price_missing() {
    bounded(async {
        let b = batches_world("batch_fallback", hard("100"), None).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let snapshot = b.w.rig.svc.snapshot.load();
        let entry =
            litellm_app::catalog::lookup(snapshot.catalog.as_deref().unwrap(), "openai", "gpt-4o")
                .unwrap();
        let usage = Usage {
            service_tier: litellm_domain::usage::ServiceTier::Batch,
            input_uncached: 10_000,
            output_text: 5_000,
            ..Usage::estimated()
        };
        let ctx = litellm_domain::cost::apply::PricingContext {
            at: b.w.now(),
            explicit_cache: false,
            price_version: b.w.price(),
        };
        let (_, fallback) = litellm_domain::cost::bound::priced_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
        .unwrap();
        let resource =
            b.w.rig
                .resources_repo
                .get(&ManagedId::parse(&made.id).unwrap())
                .await
                .unwrap()
                .unwrap();
        assert_eq!(
            resource.metadata["price_tier_fallback"].as_u64(),
            Some(u64::try_from(fallback.len()).unwrap()),
            "the fallback is recorded exactly when the catalog lacks the batch channel price"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn d_bt1_batch_over_tpd_is_429_tokens_tpd() {
    bounded(async {
        let b = batches_world("batch_tpd", hard("100"), Some(rate(Some(40_000), None))).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 30_000, 20_000)])
            .await;
        let error = b.create(&owner, &file).await.unwrap_err();
        let AppError::Admission(AdmissionFailure::RateLimited(rejection)) = error else {
            panic!("expected a rate limit, got {error:?}");
        };
        assert_eq!(rejection.limit_type(), "tokens");
        assert_eq!(rejection.scope.kind, ScopeKind::Key);
        assert!(matches!(
            rejection.kind,
            litellm_ports::limits::LimitKind::DailyTokens
        ));
        assert!(locked(&b.stub.submitted_files).is_empty());
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn enqueued_tokens_cap_is_429_and_a_finished_batch_frees_the_room() {
    bounded(async {
        let b = batches_world(
            "batch_enqueued_cap",
            hard("100"),
            Some(rate(None, Some(40_000))),
        )
        .await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 20_000, 10_000)])
            .await;
        let first = b.create(&owner, &file).await.unwrap();
        let refused = b.create(&owner, &file).await.unwrap_err();
        let AppError::Admission(AdmissionFailure::RateLimited(rejection)) = refused else {
            panic!("expected a rate limit, got {refused:?}");
        };
        assert_eq!(rejection.scope.kind, ScopeKind::EnqueuedTokens);
        assert_eq!(rejection.limit_type(), "tokens");
        assert_eq!(
            b.open_enqueued().await,
            1,
            "the refused batch holds nothing"
        );
        b.finish(&first.id, JobTerminal::Completed, true).await;
        assert!(
            b.create(&owner, &file).await.is_ok(),
            "the finished batch no longer counts"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn d_bt2_expired_batch_releases_enqueued_tokens_in_settlement_transaction() {
    bounded(async {
        let b = batches_world("batch_expired", hard("100"), Some(rate(None, Some(40_000)))).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 20_000, 10_000)])
            .await;
        let first = b.create(&owner, &file).await.unwrap();
        let op = b.job(&first.id).await.operation;
        assert_eq!(b.open_enqueued().await, 1);
        b.finish(&first.id, JobTerminal::Expired, false).await;
        assert_eq!(b.w.op_state(op).await, "settled");
        assert_eq!(b.open_enqueued().await, 0, "released with the settlement");
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_terminal_end_releases_the_reservation() {
    bounded(async {
        let b = batches_world(
            "batch_terminals",
            hard("100"),
            Some(rate(None, Some(1_000_000))),
        )
        .await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 20_000, 10_000)])
            .await;
        for terminal in [
            JobTerminal::Completed,
            JobTerminal::Failed,
            JobTerminal::Cancelled,
            JobTerminal::Expired,
        ] {
            let made = b.create(&owner, &file).await.unwrap();
            assert_eq!(b.open_enqueued().await, 1, "{terminal:?}");
            b.finish(&made.id, terminal, false).await;
            assert_eq!(b.open_enqueued().await, 0, "{terminal:?} releases");
        }
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn terminal_difference_is_released_after_finalize() {
    bounded(async {
        let b = batches_world("batch_difference", hard("100"), None).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let op = b.job(&made.id).await.operation;
        let held = b.reserved(op).await;
        b.finish(&made.id, JobTerminal::Completed, true).await;
        let settled = b.w.settled_amount(op).await.unwrap();
        assert!(settled > rust_decimal::Decimal::ZERO && settled < held);
        let (state, _) = b.w.reservation(op).await;
        assert_eq!(state.as_deref(), Some("settled"));
        b.w.close().await;
    })
    .await;
}

/// User ruling 25 (2026-12-04): an answered row whose usage the adapter could not read settles
/// the batch at the bound it was admitted with, not at the partial sum of the readable rows; the
/// ledger settles it there through its one settlement at the reservation (user ruling 2026-12-05).
#[tokio::test]
async fn a_batch_with_unreadable_row_usage_settles_at_its_admitted_bound() {
    bounded(async {
        let b = batches_world("batch_unreadable_usage", hard("100"), None).await;
        *locked(&b.stub.usage) = Usage {
            usage_source: litellm_domain::usage::UsageSource::Estimated,
            ..completed_usage(1000, 500).usage
        };
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let op = b.job(&made.id).await.operation;
        let admitted = sqlx::query_scalar!(
            "SELECT upper_bound FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&b.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert!(admitted > rust_decimal::Decimal::ZERO);
        b.finish(&made.id, JobTerminal::Completed, true).await;
        assert_eq!(
            b.w.settled_amount(op).await,
            Some(admitted),
            "the readable rows alone would settle below the bound"
        );
        let (state, _) = b.w.reservation(op).await;
        assert_eq!(state.as_deref(), Some("settled"));
        let bill_line = sqlx::query!(
            r#"SELECT price_missing, evidence ->> 'settled_by' AS settled_by,
                      evidence -> 'reported' ->> 'source' AS source
                 FROM spend_events WHERE operation_id = $1 AND kind = 'usage'"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&b.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (
                bill_line.price_missing,
                bill_line.settled_by.as_deref(),
                bill_line.source.as_deref()
            ),
            (
                false,
                Some("unreadable_usage_reserved"),
                Some("batch_usage_unreadable")
            ),
            "the ledger settles it at the reservation and the bill line says why (user ruling 2026-12-05)"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn failed_validation_batch_is_proven_zero() {
    bounded(async {
        let b = batches_world("batch_failed", hard("100"), None).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let op = b.job(&made.id).await.operation;
        b.finish(&made.id, JobTerminal::Failed, false).await;
        assert_eq!(
            b.w.settled_amount(op).await,
            Some(rust_decimal::Decimal::ZERO)
        );
        assert_eq!(
            b.stub.finalizes.load(Ordering::SeqCst),
            0,
            "no output rows to read"
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn cancelled_partial_lines_settle_authoritative() {
    bounded(async {
        let b = batches_world("batch_cancelled", hard("100"), None).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let op = b.job(&made.id).await.operation;
        b.finish(&made.id, JobTerminal::Cancelled, true).await;
        assert!(b.w.settled_amount(op).await.unwrap() > rust_decimal::Decimal::ZERO);
        assert_eq!(b.stub.finalizes.load(Ordering::SeqCst), 1);
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn line_model_without_grant_is_403() {
    bounded(async {
        let b = batches_world("batch_no_grant", hard("100"), None).await;
        let owner = b.w.owner().await;
        let stranger =
            b.w.rig
                .group(
                    "stranger-model",
                    ModelGroupKind::Exact,
                    GroupPolicy::default(),
                )
                .await;
        let file = b.file(&owner, "batch", vec![bound(stranger, 10, 10)]).await;
        let error = b.create(&owner, &file).await.unwrap_err();
        assert!(
            matches!(error, AppError::Auth(AuthError::Forbidden)),
            "{error:?}"
        );
        assert!(locked(&b.stub.submitted_files).is_empty());
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn output_file_is_registered_as_derived_resource_with_inherited_owner() {
    bounded(async {
        let b = batches_world("batch_output", hard("100"), None).await;
        let owner = b.w.owner().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        b.finish(&made.id, JobTerminal::Completed, true).await;
        let view = b.service.get(&owner, &made.id, None).await.unwrap();
        let out = view
            .output_file_id
            .value()
            .cloned()
            .expect("the output file is reported");
        assert_ne!(out, PROVIDER_FILE_OUT, "the client gets the gateway id");
        let child =
            b.w.rig
                .resources_repo
                .get(&ManagedId::parse(&out).unwrap())
                .await
                .unwrap()
                .unwrap();
        let job = b.job(&made.id).await;
        assert_eq!(child.parent.as_ref(), Some(&job.job));
        assert_eq!(child.owner, job.owner);
        assert_eq!(child.key, job.key);
        assert_eq!(view.input_file_id.as_deref(), Some(file.as_str()));
        assert!(
            !serde_json::to_string(&view)
                .unwrap()
                .contains(PROVIDER_FILE_OUT)
        );
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_batch_entry_point_enforces_ownership() {
    bounded(async {
        let mut b = batches_world("batch_ownership", hard("100"), None).await;
        let owner = b.w.owner().await;
        let other = b.w.other_team().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10, 10)])
            .await;
        let made = b.create(&owner, &file).await.unwrap();
        let ghost = ManagedId::generate("batch", Ulid::new())
            .unwrap()
            .to_string();
        for id in [made.id.clone(), ghost] {
            let read = b.service.get(&other, &id, None).await.unwrap_err();
            let cancel = b.service.cancel(&other, &id, None).await.unwrap_err();
            assert!(matches!(read, AppError::NotFound), "get {read:?}");
            assert!(matches!(cancel, AppError::NotFound), "cancel {cancel:?}");
        }
        let listed = b.service.list(&other, None, None, None).await.unwrap();
        assert!(listed.data.is_empty());
        let own = b.service.list(&owner, None, None, None).await.unwrap();
        assert_eq!(own.data.len(), 1);
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_provider_prefix_reaches_only_batches_on_that_providers_deployments() {
    bounded(async {
        let mut b = batches_world("batch_provider_prefix", hard("100"), None).await;
        let owner = b.w.owner().await;
        let other = b.w.other_team().await;
        let file = b
            .file(&owner, "batch", vec![bound(b.w.group, 10, 10)])
            .await;
        let elsewhere = Some("another-provider");
        let refused = b
            .service
            .create(
                &owner,
                RequestId::from_ulid(Ulid::new()),
                b.request(&file),
                elsewhere,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AppError::InvalidRequest { .. }),
            "{refused:?}"
        );
        assert!(
            locked(&b.stub.submitted_files).is_empty(),
            "a create for another provider submits nothing"
        );
        assert_eq!(b.open_enqueued().await, 0, "and reserves nothing");
        let here = Some(STUB_RESPONSES);
        let made = b
            .service
            .create(
                &owner,
                RequestId::from_ulid(Ulid::new()),
                b.request(&file),
                here,
            )
            .await
            .unwrap();
        assert_eq!(
            b.service.get(&owner, &made.id, here).await.unwrap().id,
            made.id
        );
        let unseen = b
            .service
            .get(&owner, &made.id, elsewhere)
            .await
            .unwrap_err();
        assert!(matches!(unseen, AppError::NotFound), "{unseen:?}");
        let foreign = b.service.get(&other, &made.id, here).await.unwrap_err();
        assert!(matches!(foreign, AppError::NotFound), "{foreign:?}");
        let listed = b.service.list(&owner, None, None, here).await.unwrap();
        assert_eq!(listed.data.len(), 1);
        assert_eq!(listed.data[0].id, made.id);
        let none = b.service.list(&owner, None, None, elsewhere).await.unwrap();
        assert!(none.data.is_empty());
        assert_eq!(none.has_more, Some(false));
        let not_cancelled = b
            .service
            .cancel(&owner, &made.id, elsewhere)
            .await
            .unwrap_err();
        assert!(
            matches!(not_cancelled, AppError::NotFound),
            "{not_cancelled:?}"
        );
        let row = b.job(&made.id).await;
        assert!(
            row.cancel_requested_at.is_none(),
            "a cancel under another provider records nothing"
        );
        let cancelled = b.service.cancel(&owner, &made.id, here).await.unwrap();
        assert_eq!(cancelled.status, "cancelling");
        b.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_provider_prefixed_list_pages_with_the_cursor_like_the_unprefixed_list() {
    bounded(async {
        let b = batches_world("batch_provider_page", hard("100"), None).await;
        let owner = b.w.owner().await;
        let mut made = Vec::new();
        for _ in 0..3 {
            let file = b
                .file(&owner, "batch", vec![bound(b.w.group, 10, 10)])
                .await;
            made.push(b.create(&owner, &file).await.unwrap().id);
        }
        let here = Some(STUB_RESPONSES);
        let first = b.service.list(&owner, None, Some(2), here).await.unwrap();
        assert_eq!(first.data.len(), 2);
        assert_eq!(first.has_more, Some(true));
        let Nullable::Value(last) = first.last_id.clone() else {
            panic!("a full page names its last id");
        };
        let rest = b
            .service
            .list(&owner, Some(&last), Some(2), here)
            .await
            .unwrap();
        assert_eq!(rest.data.len(), 1);
        assert_eq!(rest.has_more, Some(false));
        let mut seen: Vec<String> = first
            .data
            .iter()
            .chain(&rest.data)
            .map(|batch| batch.id.clone())
            .collect();
        seen.sort();
        made.sort();
        assert_eq!(seen, made);
        b.w.close().await;
    })
    .await;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Admitted,
    QuotaRefused,
    AccessRefused,
    Unbounded,
}

fn verdict<T>(result: Result<T, AppError>) -> Verdict {
    match result {
        Ok(_) => Verdict::Admitted,
        Err(AppError::Admission(AdmissionFailure::RateLimited(rejection)))
            if rejection.scope.kind == ScopeKind::EnqueuedTokens =>
        {
            Verdict::QuotaRefused
        }
        Err(AppError::Admission(AdmissionFailure::Unboundable(_))) => Verdict::Unbounded,
        Err(
            AppError::Auth(AuthError::Forbidden) | AppError::ModelNotFound | AppError::NotFound,
        ) => Verdict::AccessRefused,
        Err(other) => panic!("{other:?}"),
    }
}

#[derive(Debug, Clone, Copy)]
enum Case {
    WithinQuota,
    OverQuota,
    NoGroupAccess,
    Unestimable,
}

/// The batches endpoint and a passthrough that announces a batch, admitted in the same world
/// with the same caller: what each says of `case`.
async fn both_entries(name: &str, case: Case) -> (Verdict, Verdict) {
    use crate::app::passthrough::{Capture, Reply, draft, request, wire};
    use litellm_app::passthrough::{Audience, Caller, Hit, UsageSpec};
    use litellm_domain::passthrough::route::HttpMethod::{Get, Post};
    use litellm_domain::passthrough::usage::Handler;
    use litellm_ports::passthrough::PassthroughRepo;

    let cap = match case {
        Case::OverQuota => 1_000,
        _ => 40_000,
    };
    let b = batches_world(name, hard("100"), Some(rate(None, Some(cap)))).await;
    let owner = b.w.owner().await;
    let ungranted = b.w.rig.ungranted_group("parity-ungranted").await;
    let foreign =
        b.w.rig
            .deployment(
                ungranted,
                STUB_RESPONSES,
                crate::app::inference::rig::closed_base(),
                "gpt-4o",
            )
            .await;
    let bounds = match case {
        Case::WithinQuota | Case::OverQuota => vec![bound(b.w.group, 20_000, 10_000)],
        Case::NoGroupAccess => vec![bound(ungranted, 100, 100)],
        Case::Unestimable => Vec::new(),
    };
    let file = b.file(&owner, "batch", bounds).await;
    let created = verdict(b.create(&owner, &file).await);

    let wiring = wire(&b.w.rig, 1000);
    let capture = Capture::start().await;
    capture.reply_with(Reply {
        body: br#"{"id":"msgbatch_parity1","type":"message_batch"}"#.to_vec(),
        ..Reply::default()
    });
    let mut d = draft("/pt/anth", &capture.url());
    d.max_cost_per_request = (!matches!(case, Case::Unestimable)).then(|| "3".parse().unwrap());
    wiring
        .repo
        .write(
            litellm_domain::ids::PassthroughEndpointId::new(Ulid::new()),
            None,
            &d,
        )
        .await
        .unwrap();
    wiring.config.reload().await.unwrap();
    let Hit::Endpoint(found) = wiring
        .table
        .lookup(Get, "/pt/anth/x", Audience::Org(owner.org))
    else {
        panic!("no endpoint");
    };
    let mut target = (*found).clone();
    target.usage = UsageSpec::Provider(Handler::Anthropic);
    target.deployment = Some(match case {
        Case::NoGroupAccess => foreign,
        _ => b.w.deployment,
    });
    let body = match case {
        Case::OverQuota => "x".repeat(2_000),
        _ => "x".repeat(100),
    };
    let announced = verdict(
        wiring
            .service
            .call(
                Caller::Keyed(&owner),
                &target,
                request(Post, "/pt/anth/v1/messages/batches", body.as_bytes()),
            )
            .await,
    );
    let sent = capture.seen().len();
    assert_eq!(
        sent == 1,
        announced == Verdict::Admitted,
        "{name}: only an admitted batch is sent"
    );
    b.w.close().await;
    (created, announced)
}

#[tokio::test]
async fn create_and_passthrough_batch_registration_admit_alike() {
    bounded(async {
        let table = [
            ("batch_parity_within", Case::WithinQuota, Verdict::Admitted),
            ("batch_parity_over", Case::OverQuota, Verdict::QuotaRefused),
            (
                "batch_parity_access",
                Case::NoGroupAccess,
                Verdict::AccessRefused,
            ),
            (
                "batch_parity_unbounded",
                Case::Unestimable,
                Verdict::Unbounded,
            ),
        ];
        for (name, case, expected) in table {
            let (created, announced) = both_entries(name, case).await;
            assert_eq!(created, expected, "{case:?}: the batches endpoint");
            assert_eq!(announced, expected, "{case:?}: the passthrough");
        }
    })
    .await;
}

#[tokio::test]
async fn a_margin_prices_a_batch_bound_and_a_batch_priced_before_it_settles_without_it() {
    bounded(async {
        let b = batches_world("batch_margin", hard("100"), None).await;
        let owner = b.w.owner().await;
        let early = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let late = b
            .file(&owner, "batch", vec![bound(b.w.group, 10_000, 5_000)])
            .await;
        let first = b.create(&owner, &early).await.unwrap();
        // The margin starts after the first batch was priced and before the second is.
        b.w.rig
            .publish_price_content(price_content(
                Some((STUB_RESPONSES, "1", (offset_from_now(0), None))),
                None,
            ))
            .await;
        let second = b.create(&owner, &late).await.unwrap();
        let first_op = b.job(&first.id).await.operation;
        let second_op = b.job(&second.id).await.operation;
        let (plain, marked) = (b.reserved(first_op).await, b.reserved(second_op).await);
        assert!(plain > rust_decimal::Decimal::ZERO);
        assert_eq!(
            marked,
            plain * rust_decimal::Decimal::TWO,
            "the bound of a batch created under the margin carries it"
        );
        b.finish(&first.id, JobTerminal::Completed, true).await;
        b.finish(&second.id, JobTerminal::Completed, true).await;
        let settled_first = b.w.settled_amount(first_op).await.unwrap();
        let settled_second = b.w.settled_amount(second_op).await.unwrap();
        assert!(settled_first > rust_decimal::Decimal::ZERO);
        assert_eq!(
            settled_second,
            settled_first * rust_decimal::Decimal::TWO,
            "each batch settles under the adjustment of the instant it was priced at, whenever it is polled"
        );
        assert!(settled_first <= plain && settled_second <= marked);
        b.w.close().await;
    })
    .await;
}
