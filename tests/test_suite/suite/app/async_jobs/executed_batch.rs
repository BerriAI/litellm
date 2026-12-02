//! Batches the gateway executes over the real ledger, PostgreSQL, Redis and the team data key (plan
//! P4 Task 18; design §8.18.3 D second row, OD-12).
//!
//! D2 exception (plan Global Constraints): the model side is the typed chat stub of the rig (usage
//! chosen by the case) and the files side is `StubInput` and `StubOutput`, which hold the bytes
//! the case supplies and imitate no provider's wire. Line freezing, sharded admission, the
//! dispatch, routing, settlement, the poller and ownership run for real.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::{AuthError, Principal};
use litellm_app::error::AppError;
use litellm_app::inference::{
    BatchLinePort, ChatEndpoint, CompletionsEndpoint, EmbeddingsEndpoint, ResponsesEndpoint,
};
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig};
use litellm_app::jobs::batches::{BatchesConfig, BatchesEndpoint, BatchesService};
use litellm_app::jobs::executed_batch::{
    BatchInput, BatchOutput, ExecutedBatchConfig, ExecutedBatchEndpoint, ExecutedBatchParts,
    ExecutedBatchRunner, LinePorts,
};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{InstanceId, OperationId, RequestId};
use litellm_domain::limits::{Budget, BudgetPeriod, RateLimits};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_ports::async_jobs::{AsyncJobRepo, JobMetrics};
use litellm_ports::billing::BillingRepo;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    ProviderPorts, ProviderRegistry, ProviderResourceRef, UpstreamError,
};
use litellm_ports::resources::ResourceRepo;
use litellm_protocol::batches;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{PRICED_MODEL, Recorder, World, money, world_limited};
use crate::app::inference::rig::{STUB, closed_base};

const LINE_MODEL: &str = "line-model";
const BAD_MODEL: &str = "bad-model";
const WIDE: &str = "100000";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct StubInput {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl BatchInput for StubInput {
    fn content<'a>(
        &'a self,
        file: &'a str,
        _: &'a Principal,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<Bytes, AppError>>, AppError>> {
        Box::pin(async move {
            let bytes = locked(&self.files)
                .get(file)
                .cloned()
                .ok_or(AppError::NotFound)?;
            let chunks: Vec<Result<Bytes, AppError>> = bytes
                .chunks(97)
                .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
                .collect();
            Ok(stream::iter(chunks).boxed())
        })
    }
}

#[derive(Default)]
struct StubOutput {
    puts: Mutex<Vec<(String, Vec<u8>)>>,
    fail: AtomicBool,
}

impl BatchOutput for StubOutput {
    fn serves(&self, _: &DeploymentRow) -> bool {
        true
    }

    fn put<'a>(
        &'a self,
        _: &'a DeploymentRow,
        name: &'a str,
        body: Bytes,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, UpstreamError>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(UpstreamError {
                    class: UpstreamErrorClass::Server,
                    status: Some(500),
                    provider_code: Some("internal-db-host-10.0.0.7".to_owned()),
                    retry_after: None,
                    sent: true,
                });
            }
            locked(&self.puts).push((name.to_owned(), body.to_vec()));
            Ok(ProviderResourceRef::new(format!("prov-out-{name}")))
        })
    }
}

impl StubOutput {
    fn file(&self, name: &str) -> Option<Vec<Value>> {
        locked(&self.puts)
            .iter()
            .find(|(stored, _)| stored == name)
            .map(|(_, body)| {
                String::from_utf8(body.clone())
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect()
            })
    }
}

struct Exec {
    w: World,
    service: BatchesService,
    runner: Arc<ExecutedBatchRunner>,
    poller: AsyncJobPoller,
    input: Arc<StubInput>,
    output: Arc<StubOutput>,
}

fn hard(limit: &str) -> Budget {
    Budget {
        hard_limit: Some(money(limit)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

fn config(shard: usize, concurrency: usize) -> ExecutedBatchConfig {
    ExecutedBatchConfig {
        shard: shard.try_into().unwrap(),
        concurrency: concurrency.try_into().unwrap(),
        cancel_poll: Duration::from_millis(10),
        ..ExecutedBatchConfig::default()
    }
}

async fn exec(
    case: &str,
    budget: Budget,
    rate: Option<RateLimits>,
    cfg: ExecutedBatchConfig,
) -> Exec {
    let mut w = world_limited(case, budget, rate).await;
    let line = w
        .rig
        .group(LINE_MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    w.rig
        .deployment(line, STUB, closed_base(), PRICED_MODEL)
        .await;
    let bad = w
        .rig
        .group(BAD_MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    w.rig
        .deployment(bad, "mistral", closed_base(), "mistral-tiny")
        .await;
    w.rig.publish().await;
    let input = Arc::new(StubInput::default());
    let output = Arc::new(StubOutput::default());
    let svc = Arc::clone(&w.rig.svc);
    let runner = Arc::new(ExecutedBatchRunner::new(
        ExecutedBatchParts {
            ports: LinePorts {
                chat: Arc::new(w.rig.pipeline::<ChatEndpoint>()) as Arc<dyn BatchLinePort>,
                completions: Arc::new(w.rig.pipeline::<CompletionsEndpoint>()),
                embeddings: Arc::new(w.rig.pipeline::<EmbeddingsEndpoint>()),
                responses: Arc::new(w.rig.pipeline::<ResponsesEndpoint>()),
            },
            admission: Arc::clone(&svc.admission),
            jobs: Arc::clone(&svc.jobs),
            endpoint: Arc::new(ExecutedBatchEndpoint),
            input: Arc::clone(&input) as Arc<dyn BatchInput>,
            output: Arc::clone(&output) as Arc<dyn BatchOutput>,
            repo: Arc::clone(&w.rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            resources: Arc::clone(&w.rig.resources_repo) as Arc<dyn ResourceRepo>,
            snapshot: svc.snapshot.clone(),
            clock: Arc::clone(&svc.clock),
        },
        cfg,
    ));
    let provider_side = Arc::new(BatchesEndpoint::new(
        Arc::new(ProviderRegistry::new(Vec::<ProviderPorts>::new()).unwrap()),
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let service = BatchesService::new(
        Arc::clone(&svc.jobs),
        provider_side,
        Arc::clone(&svc.resources),
        Arc::clone(&w.rig.resources_repo) as Arc<dyn ResourceRepo>,
        svc.snapshot.clone(),
        Arc::clone(&svc.clock),
        BatchesConfig::default(),
    )
    .with_executed(Arc::clone(&runner));
    let poller = AsyncJobPoller::new(
        PollerParts {
            repo: Arc::clone(&w.rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(w.rig.stack.repo.clone()),
            drivers: JobDrivers::default().with(runner.endpoint()),
            snapshot: svc.snapshot.clone(),
            prices: super::prices_of(&w.rig),
            credentials: Arc::clone(&svc.credentials),
            sealer: Arc::clone(&w.rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::new(Recorder::default()) as Arc<dyn JobMetrics>,
            audit: super::audit_of(&w.rig),
            ops: super::ops_of(&w.rig),
        },
        JobsConfig::default(),
    );
    Exec {
        w,
        service,
        runner,
        poller,
        input,
        output,
    }
}

async fn plain(case: &str, cfg: ExecutedBatchConfig) -> Exec {
    exec(case, hard(WIDE), None, cfg).await
}

fn chat_line(custom_id: &str, model: &str) -> String {
    json!({
        "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions",
        "body": { "model": model, "max_tokens": 16,
                  "messages": [{ "role": "user", "content": "hi" }] },
    })
    .to_string()
}

fn file_of(lines: &[String]) -> Vec<u8> {
    let mut text = lines.join("\n");
    text.push('\n');
    text.into_bytes()
}

fn numbered(model: &str, count: usize) -> Vec<String> {
    (1..=count)
        .map(|n| chat_line(&format!("c-{n}"), model))
        .collect()
}

#[derive(Debug, Clone)]
struct OpRow {
    id: OperationId,
    part: i64,
    state: String,
    basis: Option<String>,
    amount: Option<Decimal>,
    terminal_us: Option<i64>,
}

impl Exec {
    fn request(&self, file: &ManagedId, url: &str) -> batches::CreateRequest {
        batches::CreateRequest {
            input_file_id: file.to_string(),
            endpoint: url.to_owned(),
            completion_window: "24h".to_owned(),
            metadata: None,
            output_expires_after: None,
            extra: Default::default(),
        }
    }

    async fn file(&self, owner: &Principal, bytes: Vec<u8>) -> ManagedId {
        let id = self.w.batch_file(owner, "batch", Vec::new()).await;
        locked(&self.input.files).insert(id.to_string(), bytes);
        id
    }

    async fn submit(
        &self,
        owner: &Principal,
        lines: &[String],
    ) -> (Result<batches::Batch, AppError>, RequestId) {
        let file = self.file(owner, file_of(lines)).await;
        self.submit_file(owner, &file, "/v1/chat/completions").await
    }

    async fn submit_file(
        &self,
        owner: &Principal,
        file: &ManagedId,
        url: &str,
    ) -> (Result<batches::Batch, AppError>, RequestId) {
        let request_id = RequestId::from_ulid(Ulid::new());
        let made = self
            .service
            .create(owner, request_id, self.request(file, url))
            .await;
        (made, request_id)
    }

    /// Waits until every run has ended and the next one can be tracked.
    async fn drain(&self) {
        self.runner.tasks().close();
        self.runner.tasks().wait().await;
        self.runner.tasks().reopen();
    }

    /// Lets the poller settle the job of `batch`, as it does once the run woke it.
    async fn settle_job(&self, batch: &str) {
        let id = ManagedId::parse(batch).unwrap();
        self.w.due(&id).await;
        self.poller.pass().await;
    }

    async fn ops(&self, request: RequestId) -> Vec<OpRow> {
        sqlx::query!(
            r#"SELECT id, part_index, state, settlement_basis, settled_amount,
                      (extract(epoch from terminal_at) * 1000000)::bigint AS terminal_us
                 FROM billing_operations WHERE request_id = $1 ORDER BY part_index"#,
            to_uuid(request.ulid())
        )
        .fetch_all(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| OpRow {
            id: OperationId::new(from_uuid(row.id)),
            part: row.part_index,
            state: row.state,
            basis: row.settlement_basis,
            amount: row.settled_amount,
            terminal_us: row.terminal_us,
        })
        .collect()
    }

    fn shard_plans(&self) -> Vec<litellm_app::admission::CallPlan> {
        locked(&self.w.rig.plans)
            .iter()
            .filter(|plan| plan.ops.iter().all(|op| op.key.part_index > 0))
            .cloned()
            .collect()
    }

    async fn open_enqueued(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT COUNT(*) AS "n!" FROM enqueued_token_reservations WHERE released_at IS NULL"#
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn jobs_of_kind(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT COUNT(*) AS "n!" FROM async_jobs WHERE kind = 'gateway_batch'"#
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn status(&self, owner: &Principal, id: &str) -> batches::Batch {
        self.service.get(owner, id).await.unwrap()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn small_batch_admits_every_line_in_one_transaction() {
    crate::support::bounded(async {
        let e = plain("exec_small", config(1000, 4)).await;
        let owner = e.w.owner().await;
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 5)).await;
        let made = made.unwrap();
        let plans = e.shard_plans();
        assert_eq!(
            plans.len(),
            1,
            "one admission transaction for the five lines"
        );
        let parts: Vec<u32> = plans[0].ops.iter().map(|op| op.key.part_index).collect();
        assert_eq!(
            parts,
            vec![1, 2, 3, 4, 5],
            "the part index is the line number"
        );
        e.drain().await;
        e.settle_job(&made.id).await;
        let ops = e.ops(request).await;
        assert_eq!(ops.len(), 6, "five lines and the job");
        assert!(ops.iter().all(|op| op.state == "settled"), "{ops:?}");
        let done = e.status(&owner, &made.id).await;
        assert_eq!(done.status, "completed");
        let counts = done.request_counts.unwrap();
        assert_eq!((counts.total, counts.completed, counts.failed), (5, 5, 0));
        assert!(done.output_file_id.value().is_some());
        assert!(done.error_file_id.value().is_none(), "no line failed");
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fifty_thousand_lines_admit_in_bounded_shards() {
    let limit = Duration::from_secs(600);
    tokio::time::timeout(limit, async {
        let e = plain("exec_fifty_thousand", config(1000, 8)).await;
        let owner = e.w.owner().await;
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 50_000)).await;
        let made = made.unwrap();
        e.service.cancel(&owner, &made.id).await.unwrap();
        let plans = e.shard_plans();
        assert_eq!(plans.len(), 50_000usize.div_ceil(1000));
        assert!(plans.iter().all(|plan| plan.ops.len() <= 1000));
        let mut parts: Vec<u32> = plans
            .iter()
            .flat_map(|plan| plan.ops.iter().map(|op| op.key.part_index))
            .collect();
        parts.sort_unstable();
        assert_eq!(parts, (1..=50_000).collect::<Vec<u32>>());
        e.drain().await;
        e.w.close().await;
    })
    .await
    .expect("the fifty thousand line batch is admitted in time");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn shard_budget_failure_releases_earlier_shards() {
    crate::support::bounded(async {
        let probe = plain("exec_budget_probe", config(2, 1)).await;
        let owner = probe.w.owner().await;
        let (made, _) = probe.submit(&owner, &numbered(LINE_MODEL, 1)).await;
        made.unwrap();
        let one_line = probe.shard_plans()[0].ops[0].bound.amount.amount();
        probe.drain().await;
        probe.w.close().await;

        let limit = one_line * Decimal::from(3);
        let e = exec(
            "exec_budget_shards",
            hard(&limit.to_string()),
            None,
            config(2, 1),
        )
        .await;
        let owner = e.w.owner().await;
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 4)).await;
        let error = made.unwrap_err();
        assert!(
            matches!(
                error,
                AppError::Admission(AdmissionFailure::BudgetExceeded { .. })
            ),
            "{error:?}"
        );
        assert_eq!(e.shard_plans().len(), 2, "the second shard was asked for");
        let ops = e.ops(request).await;
        assert_eq!(ops.len(), 2, "only the first shard's operations exist");
        assert!(
            ops.iter().all(|op| op.state == "cancelled"),
            "the earlier shard is given back: {ops:?}"
        );
        for op in &ops {
            assert_eq!(e.w.reservation(op.id).await.0.as_deref(), Some("released"));
        }
        assert_eq!(e.jobs_of_kind().await, 0, "no job was created");
        assert!(locked(&e.output.puts).is_empty());
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn each_line_settles_independently_and_failed_line_does_not_stop_others() {
    crate::support::bounded(async {
        let e = plain("exec_independent", config(1000, 1)).await;
        let owner = e.w.owner().await;
        let lines = vec![
            chat_line("first", LINE_MODEL),
            chat_line("broken", BAD_MODEL),
            chat_line("last", LINE_MODEL),
        ];
        let (made, request) = e.submit(&owner, &lines).await;
        let made = made.unwrap();
        e.drain().await;
        e.settle_job(&made.id).await;
        let ops = e.ops(request).await;
        let line = |part: i64| ops.iter().find(|op| op.part == part).unwrap();
        for part in [1, 3] {
            assert_eq!(
                line(part).basis.as_deref(),
                Some("authoritative"),
                "{ops:?}"
            );
            assert!(line(part).amount.unwrap() > Decimal::ZERO);
        }
        assert_eq!(line(2).state, "settled");
        assert_eq!(
            line(2).amount,
            Some(Decimal::ZERO),
            "a call that never left costs nothing"
        );
        assert_eq!(
            e.w.rig.stub.calls.load(Ordering::SeqCst),
            2,
            "the last line still ran"
        );
        let output = e.output.file("batch_output.jsonl").unwrap();
        let ids: Vec<&str> = output
            .iter()
            .map(|l| l["custom_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["first", "broken", "last"]);
        assert_eq!(output[0]["response"]["status_code"], 200);
        assert_ne!(output[1]["response"]["status_code"], 200);
        let errors = e.output.file("batch_errors.jsonl").unwrap();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0]["custom_id"], "broken");
        assert!(errors[0]["response"].is_null());
        let done = e.status(&owner, &made.id).await;
        let counts = done.request_counts.unwrap();
        assert_eq!((counts.total, counts.completed, counts.failed), (3, 2, 1));
        assert!(done.error_file_id.value().is_some());
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn finished_parts_of_a_shard_settle_in_one_transaction() {
    crate::support::bounded(async {
        let e = plain("exec_one_settlement", config(3, 2)).await;
        let owner = e.w.owner().await;
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 6)).await;
        made.unwrap();
        e.drain().await;
        let calls = locked(&e.w.rig.dropped_at_settle).len();
        assert_eq!(calls, 2, "two shards of three lines, one settlement each");
        assert_eq!(
            locked(&e.w.rig.settled).len(),
            6,
            "every line has its own item"
        );
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parent_operation_is_zero_cost_and_settles_last() {
    crate::support::bounded(async {
        let e = plain("exec_parent", config(2, 2)).await;
        let owner = e.w.owner().await;
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 4)).await;
        let made = made.unwrap();
        e.drain().await;
        let before = e.ops(request).await;
        let parent = before.iter().find(|op| op.part == 0).unwrap();
        assert_eq!(
            parent.state, "async_pending",
            "the job waits for the poller"
        );
        assert!(
            before
                .iter()
                .filter(|op| op.part > 0)
                .all(|op| op.state == "settled"),
            "{before:?}"
        );
        e.settle_job(&made.id).await;
        let after = e.ops(request).await;
        let parent = after.iter().find(|op| op.part == 0).unwrap();
        assert_eq!(parent.state, "settled");
        assert_eq!(parent.amount, Some(Decimal::ZERO));
        assert_eq!(parent.basis.as_deref(), Some("proven_zero"));
        let last_line = after
            .iter()
            .filter(|op| op.part > 0)
            .filter_map(|op| op.terminal_us)
            .max()
            .unwrap();
        assert!(
            parent.terminal_us.unwrap() >= last_line,
            "the job settles after its lines"
        );
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn runner_loss_leaves_unfinished_parts_uncertain() {
    crate::support::bounded(async {
        let e = plain("exec_runner_loss", config(1000, 1)).await;
        let owner = e.w.owner().await;
        e.w.rig.pause_next_call();
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 3)).await;
        made.unwrap();
        e.w.rig.call_entered().await;
        sqlx::query!(
            "UPDATE billing_operations SET lease_until = now() - interval '1 second'
              WHERE request_id = $1 AND part_index > 0",
            to_uuid(request.ulid())
        )
        .execute(&e.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let expired =
            e.w.rig
                .stack
                .repo
                .claim_expired(10, false, Duration::from_secs(1))
                .await
                .unwrap();
        assert_eq!(
            expired.len(),
            3,
            "every line was dispatched under the run's lease"
        );
        for op in expired {
            e.w.rig
                .stack
                .repo
                .expire(op.id, op.generation, InstanceId::new(Ulid::new()))
                .await
                .unwrap();
        }
        let lost = e.ops(request).await;
        assert!(
            lost.iter()
                .filter(|op| op.part > 0)
                .all(|op| op.state == "uncertain"),
            "{lost:?}"
        );
        e.w.rig.release_call();
        e.drain().await;
        let end = e.ops(request).await;
        assert!(
            end.iter()
                .filter(|op| op.part > 0)
                .all(|op| matches!(op.state.as_str(), "uncertain" | "settled")),
            "no line is left open or charged twice: {end:?}"
        );
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn line_authorisation_is_per_line() {
    crate::support::bounded(async {
        let e = plain("exec_authorisation", config(1000, 4)).await;
        let owner = e.w.owner().await;
        e.w.rig.ungranted_group("ungranted-model").await;
        let bodies = [
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/completions", json!({"prompt": "hi"})),
            ("/v1/embeddings", json!({"input": "hi"})),
            ("/v1/responses", json!({"input": "hi", "store": false})),
        ];
        for (url, extra) in bodies {
            for model in ["ungranted-model", "no-such-model"] {
                let mut body = extra.clone();
                body["model"] = json!(model);
                let mut allowed = extra.clone();
                allowed["model"] = json!(LINE_MODEL);
                let ok = json!({"custom_id": "ok", "method": "POST", "url": url, "body": allowed});
                let denied =
                    json!({"custom_id": "denied", "method": "POST", "url": url, "body": body});
                let file = e
                    .file(&owner, file_of(&[ok.to_string(), denied.to_string()]))
                    .await;
                let (made, request) = e.submit_file(&owner, &file, url).await;
                assert!(
                    matches!(made, Err(AppError::Auth(AuthError::Forbidden))),
                    "{url} {model}: {made:?}"
                );
                assert!(
                    e.ops(request).await.is_empty(),
                    "{url} {model}: nothing was reserved"
                );
            }
        }
        assert!(e.shard_plans().is_empty(), "no shard was asked for");
        assert_eq!(e.jobs_of_kind().await, 0);
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lines_the_gateway_cannot_run_are_refused_before_anything_is_reserved() {
    crate::support::bounded(async {
        let e = plain("exec_refused_lines", config(1000, 4)).await;
        let owner = e.w.owner().await;
        let chat = |body: Value| {
            json!({"custom_id": "x", "method": "POST", "url": "/v1/chat/completions",
                   "body": body})
            .to_string()
        };
        let base = || json!({"model": LINE_MODEL, "messages": [{"role": "user", "content": "hi"}]});
        let with = |key: &str, value: Value| {
            let mut body = base();
            body[key] = value;
            chat(body)
        };
        let table = [
            ("repeated key in the body", format!(
                r#"{{"custom_id":"x","method":"POST","url":"/v1/chat/completions","body":{{"model":"{LINE_MODEL}","model":"{LINE_MODEL}","messages":[{{"role":"user","content":"hi"}}]}}}}"#)),
            ("repeated key in the line", format!(
                r#"{{"custom_id":"x","custom_id":"y","method":"POST","url":"/v1/chat/completions","body":{}}}"#, base())),
            ("a stream", with("stream", json!(true))),
            ("a gateway control", with("litellm", json!({"cache": {"no-cache": true}}))),
            ("not an object", "[1,2]".to_owned()),
            ("another method", json!({"custom_id": "x", "method": "GET",
                "url": "/v1/chat/completions", "body": base()}).to_string()),
        ];
        for (label, line) in table {
            let (made, request) = e.submit(&owner, &[line]).await;
            assert!(matches!(made, Err(AppError::InvalidRequest { .. })), "{label}: {made:?}");
            assert!(e.ops(request).await.is_empty(), "{label}");
        }
        let twice = [chat_line("same", LINE_MODEL), chat_line("same", LINE_MODEL)];
        let (made, _) = e.submit(&owner, &twice).await;
        assert!(matches!(made, Err(AppError::InvalidRequest { .. })), "a repeated custom_id");
        let moderation = json!({"custom_id": "m", "method": "POST", "url": "/v1/moderations",
            "body": {"model": LINE_MODEL, "input": "hi"}})
        .to_string();
        let file = e.file(&owner, file_of(&[moderation])).await;
        let (made, _) = e.submit_file(&owner, &file, "/v1/moderations").await;
        assert!(matches!(made, Err(AppError::InvalidRequest { .. })), "moderations: {made:?}");
        let stored = json!({"custom_id": "r", "method": "POST", "url": "/v1/responses",
            "body": {"model": LINE_MODEL, "input": "hi"}})
        .to_string();
        let file = e.file(&owner, file_of(&[stored])).await;
        let (made, _) = e.submit_file(&owner, &file, "/v1/responses").await;
        assert!(
            matches!(made, Err(AppError::InvalidRequest { .. })),
            "a response that would be stored: {made:?}"
        );
        assert!(e.shard_plans().is_empty());
        assert_eq!(e.jobs_of_kind().await, 0);
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn output_file_contains_one_result_per_line_in_custom_id_order() {
    crate::support::bounded(async {
        let e = plain("exec_output_order", config(2, 3)).await;
        let owner = e.w.owner().await;
        let ids = ["delta", "alpha", "charlie", "bravo", "echo"];
        let lines: Vec<String> = ids.iter().map(|id| chat_line(id, LINE_MODEL)).collect();
        let (made, request) = e.submit(&owner, &lines).await;
        let made = made.unwrap();
        e.drain().await;
        e.settle_job(&made.id).await;
        let output = e.output.file("batch_output.jsonl").unwrap();
        let seen: Vec<&str> = output
            .iter()
            .map(|l| l["custom_id"].as_str().unwrap())
            .collect();
        assert_eq!(seen, ids, "one result per line, in the order of the file");
        for (index, line) in output.iter().enumerate() {
            assert_eq!(
                line["response"]["request_id"],
                format!("{request}-{}", index + 1),
                "each result carries its own line's number"
            );
            assert_eq!(line["response"]["status_code"], 200);
        }
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cancel_stops_remaining_lines_and_releases_their_reservations() {
    crate::support::bounded(async {
        let e = plain("exec_cancel", config(1000, 1)).await;
        let owner = e.w.owner().await;
        e.w.rig.pause_next_call();
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 4)).await;
        let made = made.unwrap();
        e.w.rig.call_entered().await;
        e.service.cancel(&owner, &made.id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        e.w.rig.release_call();
        e.drain().await;
        assert_eq!(
            e.w.rig.stub.calls.load(Ordering::SeqCst),
            1,
            "no line started after the cancel"
        );
        let ops = e.ops(request).await;
        let line = |part: i64| ops.iter().find(|op| op.part == part).unwrap();
        assert_eq!(
            line(1).basis.as_deref(),
            Some("authoritative"),
            "the running line is billed"
        );
        for part in 2..=4 {
            assert_eq!(line(part).state, "settled", "{ops:?}");
            assert_eq!(line(part).basis.as_deref(), Some("proven_zero"));
            assert_eq!(line(part).amount, Some(Decimal::ZERO));
            assert_ne!(
                e.w.reservation(line(part).id).await.0.as_deref(),
                Some("held"),
                "line {part} gave its reservation back"
            );
        }
        e.settle_job(&made.id).await;
        let done = e.status(&owner, &made.id).await;
        assert_eq!(done.status, "cancelled");
        let output = e.output.file("batch_output.jsonl").unwrap();
        assert_eq!(output.len(), 1, "only the line that ran has a result");
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_end_of_an_executed_batch_releases_its_enqueued_tokens() {
    crate::support::bounded(async {
        let rate = RateLimits {
            enqueued_tokens: Some(10_000_000),
            ..RateLimits::default()
        };
        let e = exec("exec_enqueued", hard(WIDE), Some(rate), config(1000, 1)).await;
        let owner = e.w.owner().await;
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 3)).await;
        let completed = made.unwrap();
        assert_eq!(
            e.open_enqueued().await,
            1,
            "the batch holds its tokens while it runs"
        );
        e.drain().await;
        e.settle_job(&completed.id).await;
        assert_eq!(e.open_enqueued().await, 0, "completed");

        e.w.rig.pause_next_call();
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 3)).await;
        let cancelled = made.unwrap();
        e.w.rig.call_entered().await;
        e.service.cancel(&owner, &cancelled.id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        e.w.rig.release_call();
        e.drain().await;
        e.settle_job(&cancelled.id).await;
        assert_eq!(e.open_enqueued().await, 0, "cancelled");

        e.output.fail.store(true, Ordering::SeqCst);
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 2)).await;
        let unstored = made.unwrap();
        e.drain().await;
        e.settle_job(&unstored.id).await;
        assert_eq!(
            e.open_enqueued().await,
            0,
            "results that could not be stored"
        );
        assert_eq!(e.status(&owner, &unstored.id).await.status, "failed");
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_refused_shard_leaves_no_enqueued_tokens_behind() {
    crate::support::bounded(async {
        let rate = RateLimits {
            enqueued_tokens: Some(10_000_000),
            ..RateLimits::default()
        };
        let probe = exec("exec_enq_probe", hard(WIDE), Some(rate), config(2, 1)).await;
        let owner = probe.w.owner().await;
        let (made, _) = probe.submit(&owner, &numbered(LINE_MODEL, 1)).await;
        made.unwrap();
        let one_line = probe.shard_plans()[0].ops[0].bound.amount.amount();
        probe.drain().await;
        probe.w.close().await;
        let tight = hard(&(one_line * Decimal::from(3)).to_string());
        let e = exec("exec_enq_refused", tight, Some(rate), config(2, 1)).await;
        let owner = e.w.owner().await;
        let (made, _) = e.submit(&owner, &numbered(LINE_MODEL, 4)).await;
        assert!(made.is_err());
        assert_eq!(e.open_enqueued().await, 0);
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn executed_batch_belongs_to_its_creator_alone() {
    crate::support::bounded(async {
        let mut e = plain("exec_ownership", config(1000, 2)).await;
        let owner = e.w.owner().await;
        let file = e.file(&owner, file_of(&numbered(LINE_MODEL, 2))).await;
        let (made, _) = e.submit_file(&owner, &file, "/v1/chat/completions").await;
        let made = made.unwrap();
        e.drain().await;
        let peer = e.w.peer().await;
        let other = e.w.other_team().await;
        for who in [&peer, &other] {
            let get = e.service.get(who, &made.id).await;
            assert!(matches!(get, Err(AppError::NotFound)), "get: {get:?}");
            let cancel = e.service.cancel(who, &made.id).await;
            assert!(
                matches!(cancel, Err(AppError::NotFound)),
                "cancel: {cancel:?}"
            );
            let listed = e.service.list(who, None, None).await.unwrap();
            assert!(
                listed.data.is_empty(),
                "list shows nothing of the creator's"
            );
            let (stolen, request) = e.submit_file(who, &file, "/v1/chat/completions").await;
            assert!(
                matches!(stolen, Err(AppError::NotFound)),
                "create over a foreign file: {stolen:?}"
            );
            assert!(e.ops(request).await.is_empty());
        }
        let ghost = e
            .service
            .get(&owner, "batch-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV")
            .await;
        assert!(matches!(ghost, Err(AppError::NotFound)));
        let row = e.w.row(&ManagedId::parse(&made.id).unwrap()).await;
        assert_ne!(row.state, AsyncJobState::Submitting);
        e.w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lines_of_a_group_whose_deployments_are_all_covered_settle_metered_only() {
    crate::support::bounded(async {
        let mut e = plain("exec_covered", config(1000, 4)).await;
        let line_deployment = sqlx::query_scalar!(
            r#"SELECT d.id FROM deployments d JOIN model_groups g ON g.id = d.model_group_id
               WHERE g.name = $1"#,
            LINE_MODEL
        )
        .fetch_one(e.w.rig.pg())
        .await
        .unwrap();
        crate::app::inference::subscription_coverage::cover(
            &e.w.rig,
            litellm_domain::ids::DeploymentId::new(from_uuid(line_deployment)),
        )
        .await;
        e.w.rig.publish().await;
        let owner = e.w.owner().await;
        let (made, request) = e.submit(&owner, &numbered(LINE_MODEL, 3)).await;
        let made = made.unwrap();
        e.drain().await;
        e.settle_job(&made.id).await;
        let lines = sqlx::query!(
            r#"SELECT charge_policy, settled_amount FROM billing_operations
               WHERE request_id = $1 AND part_index >= 1"#,
            to_uuid(request.ulid())
        )
        .fetch_all(e.w.rig.pg())
        .await
        .unwrap();
        assert_eq!(lines.len(), 3);
        assert!(
            lines.iter().all(|l| l.charge_policy == "metered_only"),
            "{lines:?}"
        );
        assert!(lines.iter().all(|l| l.settled_amount > Some(Decimal::ZERO)));
        assert_eq!(
            crate::app::inference::attached::key_account(&e.w.rig)
                .await
                .0,
            Decimal::ZERO,
            "the budget account holds none of it"
        );
        e.w.close().await;
    })
    .await;
}
