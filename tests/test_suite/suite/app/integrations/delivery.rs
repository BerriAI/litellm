//! The delivery worker on the real event log, cursors, leases and dead letters, against locally
//! controllable destinations (plan D11): batching, retry and backoff, the breaker, lease
//! renewal and fencing, slot isolation, scope filtering and secret handling (design §8.19.3).

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::atomic::{AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::SystemClock;
use litellm_app::integrations::{
    CredentialRows, DeliveryConfig, DeliveryServices, DeliveryWorker, IntegrationSecrets,
    InternalConsumer, SecretOpenError, SecretOpener,
};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::credential::{CredentialKind, credential_aad};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, InstanceId, IntegrationId, OrgId, TeamId, UserId,
};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{BatchPolicy, IntegrationKind, IntegrationScope};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::integrations::{PgIntegrations, PgOpsAlertWriter};
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_secrets::KeyRing;
use litellm_ports::clock::Clock;
use litellm_ports::config::{ConfigScope, CredentialRow, SnapshotSource};
use litellm_ports::egress::{Egress, EgressError, EgressProvider};
use litellm_ports::integration::{
    CursorRepo, DeliveryEntitlement, DlqRepo, EventLogRepo, IntegrationRecord, IntegrationRepo,
};
use litellm_ports::secrets::{Envelope, KekId, KekStore, SecretError, SecretResolver};
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, RequestLabels, ServiceMetrics, StatusClass,
    Suppressed,
};
use litellm_test_suite::fake_destination::{
    Behavior, FakeDestination, FakeDestinationDriver, FakeRegistry, PauseGate,
};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::json;
use sqlx::PgPool;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use zeroize::Zeroizing;

use crate::support::{bounded, capture_logs};

pub(super) const WIDE: BatchPolicy = BatchPolicy {
    max_events: 512,
    max_bytes: 4 * 1024 * 1024,
    max_linger: Duration::ZERO,
};

pub(super) type Worker = DeliveryWorker<PgEventLog, PgIntegrations, PgIntegrations, PgIntegrations>;

pub(super) struct ManualClock(AtomicI64);

impl ManualClock {
    pub(super) fn new() -> Arc<ManualClock> {
        let start = Timestamp::now() + SignedDuration::from_secs(5);
        Arc::new(ManualClock(AtomicI64::new(start.as_microsecond())))
    }

    pub(super) fn advance(&self, secs: i64) {
        self.0.fetch_add(secs * 1_000_000, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

/// Model time that runs `factor` times faster than the wall clock.
pub(super) struct ScaledClock {
    base: Timestamp,
    started: Instant,
    factor: u32,
}

impl ScaledClock {
    pub(super) fn new(factor: u32) -> Arc<ScaledClock> {
        Arc::new(ScaledClock {
            base: Timestamp::now() + SignedDuration::from_secs(5),
            started: Instant::now(),
            factor,
        })
    }
}

impl Clock for ScaledClock {
    fn now(&self) -> Timestamp {
        let model = self.started.elapsed() * self.factor;
        self.base + SignedDuration::try_from(model).unwrap()
    }
}

#[derive(Default)]
pub(in crate::app) struct Recorder {
    pub(super) outcomes: Mutex<Vec<DeliveryOutcome>>,
    pub(super) dlq: AtomicU32,
    pub(super) deferred: Mutex<Vec<(String, u64)>>,
}

impl Recorder {
    pub(in crate::app) fn outcomes(&self) -> Vec<DeliveryOutcome> {
        self.outcomes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ServiceMetrics for Recorder {
    fn integration_delivery(&self, _kind: &'static str, outcome: DeliveryOutcome) {
        self.outcomes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(outcome);
    }

    fn integration_lag(&self, _kind: &'static str, _lag: Duration) {}

    fn integration_dlq(&self, _kind: &'static str) {
        self.dlq.fetch_add(1, Ordering::SeqCst);
    }

    fn license_deferred_events(&self, kind: &'static str, evicted: u64) {
        self.deferred
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((kind.to_owned(), evicted));
    }

    fn guardrail(
        &self,
        _driver: &'static str,
        _mode: Mode,
        _status: GuardrailStatus,
        _took: Duration,
    ) {
    }

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn outbox_depth(&self, _depth: u64) {}

    fn deployment_cooldown_opened(&self, _provider: &str) {}

    fn deployment_attempt(&self, _deployment: &DeploymentLabel, _outcome: AttemptOutcome) {}

    fn fallback_outcome(&self, _ok: bool) {}

    fn k8s_pods(&self, _deployment: &str, _pods: u32) {}

    fn k8s_dns_error(&self) {}

    fn upstream_failure(&self, _l: &RequestLabels, _status_class: StatusClass) {}

    fn latency_per_output_token(&self, _deployment: &DeploymentLabel, _per_token: Duration) {}

    fn zero_cost_request(&self, _deployment: &litellm_ports::telemetry::DeploymentLabel) {}

    fn ratelimit_rejected(&self, _scope_type: &'static str) {}

    fn dependency_latency(&self, _dependency: &'static str, _took: Duration) {}

    fn overhead_with_guardrails(&self, _l: &RequestLabels, _took: Duration) {}

    fn media_units(
        &self,
        _kind: &'static str,
        _deployment: &litellm_ports::telemetry::DeploymentLabel,
        _units: u64,
    ) {
    }

    fn oversize_input(&self, _driver: &'static str) {}

    fn metric_series_folded(&self, _metric: &'static str) {}

    fn session_summary_write_failed(&self) {}
}

pub(super) struct NoSecrets;

impl IntegrationSecrets for NoSecrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Ok(()) })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async { Ok(BTreeMap::new()) })
    }
}

pub(super) struct AllEntitled;

impl DeliveryEntitlement for AllEntitled {
    fn entitled(&self, _feature: FeatureId, _scope_key: &str) -> bool {
        true
    }
}

pub(super) struct FixedToken(&'static str);

impl IntegrationSecrets for FixedToken {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Ok(()) })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        let value = SecretValue::new(self.0);
        Box::pin(async move { Ok(BTreeMap::from([("token".to_owned(), value)])) })
    }
}

/// What a test varies about the worker it starts.
pub(super) struct Rig {
    pub(super) driver: FakeDestinationDriver,
    clock: Arc<dyn Clock>,
    internal: Vec<Arc<dyn InternalConsumer>>,
    metrics: Arc<dyn ServiceMetrics>,
    secrets: Arc<dyn IntegrationSecrets>,
    entitlement: Arc<dyn DeliveryEntitlement>,
    pub(super) renew_every: Duration,
    pub(super) round_budget: Duration,
    pub(super) loopback_for_every_scope: bool,
}

impl Rig {
    pub(super) fn new(policy: BatchPolicy) -> Rig {
        Rig::with_driver(FakeDestinationDriver::new(policy))
    }

    pub(super) fn with_driver(driver: FakeDestinationDriver) -> Rig {
        let defaults = DeliveryConfig::new(InstanceId::new(Ulid::new()));
        Rig {
            driver,
            clock: Arc::new(SystemClock),
            internal: Vec::new(),
            metrics: Arc::new(Recorder::default()),
            secrets: Arc::new(NoSecrets),
            entitlement: Arc::new(AllEntitled),
            renew_every: defaults.lease_renew_every,
            round_budget: defaults.round_budget,
            loopback_for_every_scope: false,
        }
    }

    pub(super) fn internal(mut self, consumers: Vec<Arc<dyn InternalConsumer>>) -> Rig {
        self.internal = consumers;
        self
    }

    pub(super) fn clock(mut self, clock: Arc<dyn Clock>) -> Rig {
        self.clock = clock;
        self
    }

    pub(super) fn metrics(mut self, metrics: Arc<dyn ServiceMetrics>) -> Rig {
        self.metrics = metrics;
        self
    }

    pub(super) fn secrets(mut self, secrets: Arc<dyn IntegrationSecrets>) -> Rig {
        self.secrets = secrets;
        self
    }

    pub(super) fn entitlement(mut self, entitlement: Arc<dyn DeliveryEntitlement>) -> Rig {
        self.entitlement = entitlement;
        self
    }

    pub(super) fn renew_every(mut self, every: Duration) -> Rig {
        self.renew_every = every;
        self
    }

    pub(super) fn loopback_for_every_scope(mut self) -> Rig {
        self.loopback_for_every_scope = true;
        self
    }

    pub(super) fn round_budget(mut self, budget: Duration) -> Rig {
        self.round_budget = budget;
        self
    }
}

pub(super) struct Env {
    pub(super) _db: TestDb,
    pub(super) pool: PgPool,
    pub(super) pools: PgPools,
    pub(super) egress: Arc<EgressFactory>,
}

pub(super) async fn setup(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: PoolSizes {
            auth: 1,
            admission: 4,
            admin: 8,
            jobs: 8,
            analytics: 4,
            logging: 1,
        },
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-delivery".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let egress = Arc::new(EgressFactory::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        EgressConfig {
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            request_timeout: Duration::from_secs(30),
        },
    ));
    Env {
        _db: db,
        pool,
        pools,
        egress,
    }
}

pub(super) struct CursorRow {
    pub(super) cursor_seq: i64,
    pub(super) state: String,
    pub(super) lease_epoch: i64,
    pub(super) consecutive_failures: i32,
    pub(super) breaker_state: String,
    pub(super) last_error: Option<String>,
    pub(super) leased: bool,
    pub(super) next_micros: i64,
}

pub(super) struct Running {
    pub(super) shutdown: CancellationToken,
    pub(super) task: JoinHandle<()>,
}

impl Running {
    pub(super) async fn stop(self) {
        self.shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), self.task)
            .await
            .expect("the worker did not stop within 10 s")
            .unwrap();
    }

    pub(super) async fn abort(self) {
        self.task.abort();
        assert!(self.task.await.unwrap_err().is_cancelled());
    }
}

pub(super) fn start(worker: Arc<Worker>) -> Running {
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    let task = tokio::spawn(worker.run(signal));
    Running { shutdown, task }
}

pub(super) async fn eventually<F, Fut>(what: &str, mut condition: F)
where
    F: FnMut() -> Fut,
    Fut: Future<Output = bool>,
{
    let deadline = Instant::now() + Duration::from_secs(25);
    while !condition().await {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

pub(super) fn org_scope(ids: &FixtureIds) -> IntegrationScope {
    IntegrationScope::Org(OrgId::new(ids.org))
}

pub(super) fn team_scope(ids: &FixtureIds) -> IntegrationScope {
    IntegrationScope::Team {
        org: OrgId::new(ids.org),
        team: TeamId::new(ids.team),
    }
}

pub(super) fn key_scope(ids: &FixtureIds) -> IntegrationScope {
    IntegrationScope::Key {
        org: OrgId::new(ids.org),
        team: TeamId::new(ids.team),
        key: ApiKeyId::new(ids.key),
    }
}

impl Env {
    pub(super) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    pub(super) fn worker(&self, rig: Rig) -> Arc<Worker> {
        self.worker_over(rig, |log| log)
    }

    pub(super) fn worker_over<E: EventLogRepo + 'static>(
        &self,
        rig: Rig,
        wrap: impl FnOnce(PgEventLog) -> E,
    ) -> Arc<DeliveryWorker<E, PgIntegrations, PgIntegrations, PgIntegrations>> {
        let mut cfg = DeliveryConfig::new(InstanceId::new(Ulid::new()));
        cfg.poll_interval = Duration::from_millis(20);
        cfg.idle_reclaim = Duration::from_millis(50);
        cfg.lease_renew_every = rig.renew_every;
        cfg.round_budget = rig.round_budget;
        let services = DeliveryServices {
            drivers: Arc::new(FakeRegistry::new(rig.driver)),
            internal: rig.internal,
            egress: if rig.loopback_for_every_scope {
                Arc::new(AllScopesAsGlobal(self.egress.clone()))
            } else {
                self.egress.clone()
            },
            secrets: rig.secrets,
            entitlement: rig.entitlement,
            ops: Arc::new(PgOpsAlertWriter::new(&self.pools, rig.clock.clone())),
            metrics: rig.metrics,
            clock: rig.clock.clone(),
        };
        Arc::new(DeliveryWorker::new(
            wrap(PgEventLog::new(&self.pools, rig.clock)),
            PgIntegrations::new(&self.pools),
            PgIntegrations::new(&self.pools),
            PgIntegrations::new(&self.pools),
            services,
            cfg,
        ))
    }

    pub(super) fn repo(&self) -> PgIntegrations {
        PgIntegrations::new(&self.pools)
    }

    pub(super) async fn add(
        &self,
        name: &str,
        scope: IntegrationScope,
        endpoint: &str,
    ) -> IntegrationId {
        self.add_kind(name, IntegrationKind::GenericApi, scope, endpoint)
            .await
    }

    pub(super) async fn add_kind(
        &self,
        name: &str,
        kind: IntegrationKind,
        scope: IntegrationScope,
        endpoint: &str,
    ) -> IntegrationId {
        let rec = IntegrationRecord {
            id: IntegrationId::new(Ulid::new()),
            kind,
            scope,
            name: name.to_owned(),
            enabled: true,
            config: json!({ "endpoint": endpoint }),
            credential_id: None,
            event_kinds: vec![],
            suppress_inherited: false,
            content: ContentMode::None,
            version: 1,
            created_by: "tests".to_owned(),
        };
        self.repo().create(&rec).await.unwrap();
        rec.id
    }

    pub(super) async fn tenant(&self) -> FixtureIds {
        TenantFixture::insert_org_team_key(&self.pool)
            .await
            .unwrap()
    }

    /// Appends `from..=to` to the event log and moves the watermark.
    pub(super) async fn log_events(
        &self,
        from: i64,
        to: i64,
        owner: Option<&FixtureIds>,
        team: bool,
        key: bool,
    ) {
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id, metadata)
             SELECT s, current_date, gen_random_uuid(), 'ops', $3::uuid, $4::uuid, $5::uuid,
                    jsonb_build_object('n', s)
               FROM generate_series($1::bigint, $2::bigint) s",
            from,
            to,
            owner.map(|ids| to_uuid(ids.org)),
            owner.filter(|_| team).map(|ids| to_uuid(ids.team)),
            owner.filter(|_| key).map(|ids| to_uuid(ids.key))
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!("UPDATE event_log_watermark SET high = $1", to)
            .execute(&self.pool)
            .await
            .unwrap();
    }

    pub(super) async fn event_ids(&self) -> BTreeMap<i64, String> {
        sqlx::query!("SELECT seq, event_id FROM event_log ORDER BY seq")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|row| (row.seq, from_uuid(row.event_id).to_string()))
            .collect()
    }

    pub(super) async fn cursor(&self, id: IntegrationId) -> CursorRow {
        sqlx::query_as!(
            CursorRow,
            r#"SELECT cursor_seq, state, lease_epoch, consecutive_failures, breaker_state, last_error,
                      lease_until IS NOT NULL AS "leased!",
                      (extract(epoch FROM next_attempt_at) * 1000000)::bigint AS "next_micros!"
                 FROM integration_cursors WHERE integration_id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    pub(super) async fn wait_cursor(&self, id: IntegrationId, seq: i64) {
        eventually("the cursor to reach the seq", || async move {
            self.cursor(id).await.cursor_seq == seq
        })
        .await;
    }

    pub(super) async fn wait_failures(&self, id: IntegrationId, failures: i32) {
        eventually("the failure count", || async move {
            self.cursor(id).await.consecutive_failures == failures
        })
        .await;
    }

    pub(super) async fn consent(&self, org: Ulid, id: IntegrationId) {
        sqlx::query!(
            "INSERT INTO plugin_consents (org_id, target_kind, target_id, consented_by)
             VALUES ($1, 'integration', $2, 'tests')",
            to_uuid(org),
            to_uuid(id.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    pub(super) async fn outbox_ops_text(&self) -> String {
        sqlx::query_scalar!(r#"SELECT metadata::text AS "m!" FROM event_outbox WHERE kind = 'ops'"#)
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .join("\n")
    }
}

pub(super) fn micros(t: Timestamp) -> i64 {
    t.as_microsecond()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn success_advances_cursor_in_one_transaction() {
    bounded(async {
        let env = setup("delivery_success").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 5, None, false, false).await;
        let metrics = Arc::new(Recorder::default());
        let running = start(env.worker(Rig::new(WIDE).metrics(metrics.clone())));
        env.wait_cursor(id, 5).await;
        running.stop().await;

        let expected: Vec<String> = env.event_ids().await.into_values().collect();
        assert_eq!(fake.delivered_ids(), expected);
        assert_eq!(fake.received().len(), 1);
        let row = env.cursor(id).await;
        assert_eq!(row.consecutive_failures, 0);
        assert_eq!(row.breaker_state, "closed");
        assert!(row.last_error.is_none());
        assert!(!row.leased, "the worker releases the lease after the round");
        assert_eq!(metrics.outcomes(), vec![DeliveryOutcome::Delivered]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn retryable_backs_off_and_does_not_advance() {
    bounded(async {
        let env = setup("delivery_retry").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let clock = ManualClock::new();
        fake.set(Behavior::StatusRetryAfter(503, "120".to_owned()));
        let running = start(env.worker(Rig::new(WIDE).clock(clock.clone())));

        env.wait_failures(id, 1).await;
        let row = env.cursor(id).await;
        assert_eq!(row.cursor_seq, 0);
        assert_eq!(row.next_micros, micros(clock.now()) + 120_000_000);

        fake.set(Behavior::StatusRetryAfter(503, "99999".to_owned()));
        clock.advance(200);
        env.wait_failures(id, 2).await;
        let row = env.cursor(id).await;
        assert_eq!(
            row.next_micros,
            micros(clock.now()) + 3_600_000_000,
            "Retry-After is capped at 3600 s"
        );

        fake.set(Behavior::Status(500));
        clock.advance(4000);
        env.wait_failures(id, 3).await;
        let row = env.cursor(id).await;
        let wait = row.next_micros - micros(clock.now());
        assert!(
            (4_000_000..=4_800_000).contains(&wait),
            "third failure backs off 4 s plus at most 20% jitter, got {wait} us"
        );
        assert_eq!(row.cursor_seq, 0);
        assert!(row.last_error.is_some());
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redelivery_after_crash_carries_the_same_event_ids() {
    bounded(async {
        let env = setup("delivery_crash").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 4, None, false, false).await;
        let clock = ManualClock::new();
        let gate = Arc::new(PauseGate::default());
        let first = start(
            env.worker(
                Rig::with_driver(FakeDestinationDriver::new(WIDE).pausing_after_send(gate.clone()))
                    .clock(clock.clone()),
            ),
        );
        gate.reached.notified().await;
        first.abort().await;
        let row = env.cursor(id).await;
        assert_eq!(
            row.cursor_seq, 0,
            "the cursor moves only after the worker learns of the success"
        );
        assert!(row.leased);

        clock.advance(61);
        let second = start(env.worker(Rig::new(WIDE).clock(clock.clone())));
        env.wait_cursor(id, 4).await;
        second.stop().await;

        let batches = fake.received();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].event_ids, batches[1].event_ids);
        let expected: Vec<String> = env.event_ids().await.into_values().collect();
        assert_eq!(batches[0].event_ids, expected);
        assert!(env.cursor(id).await.lease_epoch >= 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn permanent_batch_pauses_destination_and_raises_misconfigured() {
    bounded(async {
        let env = setup("delivery_permanent").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 3, None, false, false).await;
        fake.set(Behavior::Status(401));
        let metrics = Arc::new(Recorder::default());
        let running = start(env.worker(Rig::new(WIDE).metrics(metrics.clone())));

        eventually("the destination to be paused", || async {
            env.cursor(id).await.state == "misconfigured"
        })
        .await;
        let row = env.cursor(id).await;
        assert_eq!(row.cursor_seq, 0);
        assert!(row.last_error.is_some());

        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(
            fake.received().len(),
            1,
            "a paused destination is not tried again"
        );
        let alerts = sqlx::query_scalar!(
            r#"SELECT metadata->>'alert_type' AS "t!" FROM event_outbox WHERE kind = 'ops'"#
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(alerts, vec!["integration_misconfigured".to_owned()]);
        assert_eq!(metrics.outcomes(), vec![DeliveryOutcome::PermanentBatch]);
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn breaker_opens_after_ten_failures_and_isolates_other_destinations() {
    bounded(async {
        let env = setup("delivery_breaker").await;
        let broken = FakeDestination::start().await.unwrap();
        let healthy = FakeDestination::start().await.unwrap();
        broken.set(Behavior::Status(500));
        let x = env
            .add("broken", IntegrationScope::Global, &broken.endpoint())
            .await;
        let y = env
            .add("healthy", IntegrationScope::Global, &healthy.endpoint())
            .await;
        env.log_events(1, 3, None, false, false).await;
        let clock = ManualClock::new();
        let running = start(env.worker(Rig::new(WIDE).clock(clock.clone())));

        for failures in 1..=10 {
            env.wait_failures(x, failures).await;
            if failures < 10 {
                clock.advance(600);
            }
        }
        let row = env.cursor(x).await;
        assert_eq!(row.breaker_state, "open");
        assert_eq!(
            row.next_micros,
            micros(clock.now()) + 60_000_000,
            "an open breaker keeps the destination idle until the open period ends"
        );
        env.wait_cursor(y, 3).await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(broken.received().len(), 10);
        assert_eq!(healthy.delivered_ids().len(), 3);

        broken.set(Behavior::Ok);
        clock.advance(61);
        env.wait_cursor(x, 3).await;
        let row = env.cursor(x).await;
        assert_eq!(
            (row.breaker_state.as_str(), row.consecutive_failures),
            ("closed", 0)
        );
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn slow_destination_holds_at_most_one_slot() {
    bounded(async {
        let env = setup("delivery_slots").await;
        let slow = FakeDestination::start().await.unwrap();
        let fast = FakeDestination::start().await.unwrap();
        slow.set(Behavior::Delay(Duration::from_secs(10)));
        let a = env
            .add("slow", IntegrationScope::Global, &slow.endpoint())
            .await;
        for n in 0..63 {
            env.add(
                &format!("fast-{n}"),
                IntegrationScope::Global,
                &fast.endpoint(),
            )
            .await;
        }
        env.log_events(1, 3, None, false, false).await;
        let started = Instant::now();
        let running = start(env.worker(Rig::new(WIDE)));

        eventually("the 63 other destinations", || async {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM integration_cursors WHERE cursor_seq = 3"#
            )
            .fetch_one(&env.pool)
            .await
            .unwrap()
                == 63
        })
        .await;
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "63 destinations took {:?} while one was stuck for 10 s",
            started.elapsed()
        );
        assert_eq!(env.cursor(a).await.cursor_seq, 0);

        env.wait_cursor(a, 3).await;
        running.stop().await;
        assert_eq!(slow.max_concurrent_requests(), 1);
        assert_eq!(slow.received().len(), 1);
        env.close().await;
    })
    .await;
}

async fn settle_like(env: &Env, run: &str, count: usize) -> (Vec<Duration>, i64) {
    let mut tasks = JoinSet::new();
    for n in 0..count {
        let pool = env.pools.admission().clone();
        let run = run.to_owned();
        tasks.spawn(async move {
            let began = Instant::now();
            let mut tx = pool.begin().await.unwrap();
            sqlx::query!(
                "INSERT INTO event_outbox (event_id, kind, metadata)
                 VALUES (gen_random_uuid(), 'ops', jsonb_build_object('run', $1::text, 'n', $2::int))",
                run,
                i32::try_from(n).unwrap()
            )
            .execute(&mut *tx)
            .await
            .unwrap();
            tx.commit().await.unwrap();
            began.elapsed()
        });
    }
    let mut latencies = Vec::new();
    while let Some(done) = tasks.join_next().await {
        latencies.push(done.unwrap());
    }
    latencies.sort();
    let writers = sqlx::query_scalar!(
        r#"SELECT count(DISTINCT xmin::text) AS "n!" FROM event_outbox WHERE metadata->>'run' = $1"#,
        run
    )
    .fetch_one(&env.pool)
    .await
    .unwrap();
    (latencies, writers)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settlement_transactions_unchanged_with_all_destinations_failing() {
    bounded(async {
        let env = setup("delivery_settlement").await;
        let (baseline, baseline_writers) = settle_like(&env, "baseline", 40).await;

        let broken = FakeDestination::start().await.unwrap();
        broken.set(Behavior::Status(500));
        for n in 0..64 {
            env.add(
                &format!("broken-{n}"),
                IntegrationScope::Global,
                &broken.endpoint(),
            )
            .await;
        }
        env.log_events(1, 3, None, false, false).await;
        let running = start(env.worker(Rig::new(WIDE)));
        eventually("every destination to fail once", || async {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM integration_cursors WHERE consecutive_failures > 0"#
            )
            .fetch_one(&env.pool)
            .await
            .unwrap()
                == 64
        })
        .await;
        let (loaded, loaded_writers) = settle_like(&env, "loaded", 40).await;
        running.stop().await;

        assert_eq!(baseline_writers, 40, "one transaction per settlement");
        assert_eq!(loaded_writers, baseline_writers);
        let median = |latencies: &[Duration]| latencies[latencies.len() / 2];
        assert!(
            median(&loaded) <= median(&baseline) + Duration::from_millis(250),
            "settlement latency moved from {:?} to {:?}",
            median(&baseline),
            median(&loaded)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn batches_respect_max_events_and_max_bytes() {
    bounded(async {
        let by_count = BatchPolicy {
            max_events: 3,
            ..WIDE
        };
        let env = setup("delivery_batch_events").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 9, None, false, false).await;
        let running = start(env.worker(Rig::new(by_count)));
        env.wait_cursor(id, 9).await;
        running.stop().await;
        let sizes: Vec<usize> = fake.received().iter().map(|r| r.event_ids.len()).collect();
        assert_eq!(sizes, vec![3, 3, 3]);
        env.close().await;

        let env = setup("delivery_batch_bytes").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 9, None, false, false).await;
        let probe = start(env.worker(Rig::new(WIDE)));
        env.wait_cursor(id, 9).await;
        probe.stop().await;
        let one_event = fake.received()[0].body.len() / 9;
        env.close().await;

        let by_bytes = BatchPolicy {
            max_bytes: one_event * 5 / 2,
            ..WIDE
        };
        let env = setup("delivery_batch_bytes").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 9, None, false, false).await;
        let running = start(env.worker(Rig::new(by_bytes)));
        env.wait_cursor(id, 9).await;
        running.stop().await;
        let sizes: Vec<usize> = fake.received().iter().map(|r| r.event_ids.len()).collect();
        assert_eq!(sizes, vec![2, 2, 2, 2, 1]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn scope_filter_matches_org_team_key_destinations() {
    bounded(async {
        let env = setup("delivery_scopes").await;
        let a = env.tenant().await;
        let b = env.tenant().await;
        let global = FakeDestination::start().await.unwrap();
        let org_a = FakeDestination::start().await.unwrap();
        let org_b = FakeDestination::start().await.unwrap();
        let team_a = FakeDestination::start().await.unwrap();
        let key_a = FakeDestination::start().await.unwrap();
        let g = env
            .add("global", IntegrationScope::Global, &global.endpoint())
            .await;
        env.add("org-a", org_scope(&a), &org_a.endpoint()).await;
        env.add("org-b", org_scope(&b), &org_b.endpoint()).await;
        env.add("team-a", team_scope(&a), &team_a.endpoint()).await;
        env.add("key-a", key_scope(&a), &key_a.endpoint()).await;
        env.consent(a.org, g).await;

        env.log_events(1, 1, Some(&a), true, true).await;
        env.log_events(2, 2, Some(&a), true, false).await;
        env.log_events(3, 3, Some(&a), false, false).await;
        env.log_events(4, 4, Some(&b), true, true).await;
        env.log_events(5, 5, None, false, false).await;
        let running = start(env.worker(Rig::new(WIDE).loopback_for_every_scope()));
        eventually("every destination to reach the watermark", || async {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM integration_cursors WHERE cursor_seq = 5"#
            )
            .fetch_one(&env.pool)
            .await
            .unwrap()
                == 5
        })
        .await;
        running.stop().await;

        let ids = env.event_ids().await;
        let seqs = |fake: &FakeDestination| -> BTreeSet<i64> {
            let delivered: BTreeSet<String> = fake.delivered_ids().into_iter().collect();
            ids.iter()
                .filter(|(_, id)| delivered.contains(*id))
                .map(|(seq, _)| *seq)
                .collect()
        };
        assert_eq!(
            seqs(&global),
            BTreeSet::from([1, 2, 3, 5]),
            "only consenting orgs and platform events"
        );
        assert_eq!(seqs(&org_a), BTreeSet::from([1, 2, 3]));
        assert_eq!(seqs(&org_b), BTreeSet::from([4]));
        assert_eq!(seqs(&team_a), BTreeSet::from([1, 2]));
        assert_eq!(seqs(&key_a), BTreeSet::from([1]));
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_destination_cannot_reach_loopback_even_when_the_platform_allows_it() {
    bounded(async {
        let env = setup("delivery_org_ssrf").await;
        let ids = env.tenant().await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env.add("org", org_scope(&ids), &fake.endpoint()).await;
        env.log_events(1, 2, Some(&ids), false, false).await;
        let running = start(env.worker(Rig::new(WIDE)));
        eventually("the destination to be paused", || async {
            env.cursor(id).await.state == "misconfigured"
        })
        .await;
        assert!(
            fake.received().is_empty(),
            "nothing reached the loopback target"
        );
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lease_is_renewed_during_a_two_minute_send_and_no_second_holder_appears() {
    bounded(async {
        let env = setup("delivery_renewal").await;
        let fake = FakeDestination::start().await.unwrap();
        fake.set(Behavior::Delay(Duration::from_secs(10)));
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        // Model time runs 10 times faster: a 10 s send is a 100 s one against the 60 s lease,
        // and the lease is renewed every 2 s, a third of the lease in model time.
        let clock = ScaledClock::new(10);
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .clock(clock.clone())
                    .renew_every(Duration::from_secs(2)),
            ),
        );
        eventually("the send to start", || async {
            !fake.received().is_empty()
        })
        .await;

        let rival = env.repo();
        let until = Instant::now() + Duration::from_secs(9);
        while Instant::now() < until {
            let taken = rival
                .claim(InstanceId::new(Ulid::new()), 8, clock.now())
                .await
                .unwrap();
            assert!(
                taken.is_empty(),
                "a second holder took the destination during the send"
            );
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        env.wait_cursor(id, 2).await;
        running.stop().await;
        assert_eq!(fake.received().len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lost_lease_aborts_without_advancing() {
    bounded(async {
        let env = setup("delivery_lost_lease").await;
        let fake = FakeDestination::start().await.unwrap();
        fake.set(Behavior::Delay(Duration::from_secs(4)));
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let metrics = Arc::new(Recorder::default());
        let driver = FakeDestinationDriver::new(WIDE);
        let active = driver.active_sends();
        let running = start(env.worker(
            Rig::with_driver(driver)
                .metrics(metrics.clone())
                .renew_every(Duration::from_millis(200)),
        ));
        eventually("the send to start", || async { active.load(Ordering::SeqCst) == 1 }).await;
        let before = env.cursor(id).await.lease_epoch;
        sqlx::query!(
            "UPDATE integration_cursors SET lease_epoch = lease_epoch + 1 WHERE integration_id = $1",
            to_uuid(id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();

        eventually("the send to be abandoned", || async { active.load(Ordering::SeqCst) == 0 }).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        let row = env.cursor(id).await;
        assert_eq!(row.cursor_seq, 0);
        assert_eq!(row.lease_epoch, before + 1);
        assert_eq!(row.consecutive_failures, 0);
        assert!(row.last_error.is_none());
        assert!(metrics.outcomes().is_empty());
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn round_budget_releases_the_lease_and_backs_off() {
    bounded(async {
        let env = setup("delivery_budget").await;
        let fake = FakeDestination::start().await.unwrap();
        fake.set(Behavior::Delay(Duration::from_secs(30)));
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let driver = FakeDestinationDriver::new(WIDE);
        let active = driver.active_sends();
        let running =
            start(env.worker(Rig::with_driver(driver).round_budget(Duration::from_secs(1))));
        env.wait_failures(id, 1).await;
        let row = env.cursor(id).await;
        assert_eq!(row.cursor_seq, 0);
        assert!(row.next_micros > micros(Timestamp::now()));
        eventually("the lease to be released", || async {
            !env.cursor(id).await.leased
        })
        .await;
        assert_eq!(
            active.load(Ordering::SeqCst),
            0,
            "the stuck send was dropped"
        );
        running.stop().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn shutdown_releases_leases_and_leaves_cursor_untouched() {
    bounded(async {
        let env = setup("delivery_shutdown").await;
        let fake = FakeDestination::start().await.unwrap();
        fake.set(Behavior::Delay(Duration::from_secs(30)));
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let driver = FakeDestinationDriver::new(WIDE);
        let active = driver.active_sends();
        let running = start(env.worker(Rig::with_driver(driver)));
        eventually("the send to start", || async {
            active.load(Ordering::SeqCst) == 1
        })
        .await;
        assert!(env.cursor(id).await.leased);

        running.stop().await;
        let row = env.cursor(id).await;
        assert!(!row.leased);
        assert_eq!(row.cursor_seq, 0);
        assert_eq!(row.consecutive_failures, 0);
        assert!(row.last_error.is_none());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn secrets_exist_only_inside_send() {
    bounded(async {
        const TOKEN: &str = "tok-s3cr3t-9f2a61c7";
        let (logs, _guard) = capture_logs();
        let env = setup("delivery_secrets").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let clock = ManualClock::new();
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .clock(clock.clone())
                    .secrets(Arc::new(FixedToken(TOKEN))),
            ),
        );
        env.wait_cursor(id, 2).await;
        assert_eq!(
            fake.received()[0].headers["authorization"],
            format!("Bearer {TOKEN}"),
            "the driver sees the secret while it sends"
        );

        fake.set(Behavior::Status(503));
        env.log_events(3, 3, None, false, false).await;
        env.wait_failures(id, 1).await;
        fake.set(Behavior::Status(401));
        clock.advance(60);
        eventually("the destination to be paused", || async {
            env.cursor(id).await.state == "misconfigured"
        })
        .await;
        running.stop().await;

        let row = env.cursor(id).await;
        assert!(!row.last_error.unwrap_or_default().contains(TOKEN));
        assert!(!logs.text().contains(TOKEN));
        assert!(!env.outbox_ops_text().await.contains(TOKEN));
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn permanent_event_with_index_is_parked_and_the_rest_delivered() {
    bounded(async {
        let env = setup("delivery_poison_index").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 5, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(Behavior::RejectEvent(ids[&3].clone()));
        let metrics = Arc::new(Recorder::default());
        let running = start(env.worker(Rig::new(WIDE).metrics(metrics.clone())));
        env.wait_cursor(id, 5).await;
        running.stop().await;

        let batches = fake.received();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].event_ids.len(), 5);
        let rest: Vec<String> = ids
            .iter()
            .filter(|(seq, _)| **seq != 3)
            .map(|(_, id)| id.clone())
            .collect();
        assert_eq!(batches[1].event_ids, rest);
        let parked = DlqRepo::list(&env.repo(), id, 10).await.unwrap();
        assert_eq!(parked.len(), 1);
        assert_eq!(parked[0].event.seq, 3);
        assert_eq!(metrics.dlq.load(Ordering::SeqCst), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partial_batch_waits_max_linger_and_coalesces_late_events() {
    bounded(async {
        let env = setup("delivery_linger").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 2, None, false, false).await;
        let lingering = BatchPolicy {
            max_events: 10,
            max_linger: Duration::from_secs(1),
            ..WIDE
        };
        let running = start(env.worker(Rig::new(lingering)));
        tokio::time::sleep(Duration::from_millis(300)).await;
        env.log_events(3, 4, None, false, false).await;
        env.wait_cursor(id, 4).await;
        running.stop().await;
        let batches = fake.received();
        assert_eq!(batches.len(), 1, "late events join the waiting batch");
        assert_eq!(batches[0].event_ids.len(), 4);
        env.close().await;
    })
    .await;
}

const ORIGIN: &str = "https://hooks.example.test";
const ENDPOINT: &str = "https://hooks.example.test/ingest";
const FOREIGN_ENDPOINT: &str = "https://collector.attacker.test/ingest";

struct Rows(Vec<CredentialRow>);

impl CredentialRows for Rows {
    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        self.0.iter().find(|row| row.id == id).cloned()
    }
}

struct Resolver;

impl SecretResolver for Resolver {
    fn resolve(
        &self,
        r: &SecretRef,
    ) -> impl Future<Output = Result<SecretValue, SecretError>> + Send {
        let result = match r {
            SecretRef::Env { var } if var == "OPENER_TEST_REF" => {
                Ok(SecretValue::new("resolved-value"))
            }
            _ => Err(SecretError::NotFound),
        };
        std::future::ready(result)
    }
}

fn key_ring() -> KeyRing {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    KeyRing::from_material(kek(), SecretValue::new(encoded)).unwrap()
}

fn kek() -> KekId {
    KekId("kek-1".to_owned())
}

fn destination(
    scope: IntegrationScope,
    credential: Option<CredentialId>,
    endpoint: &str,
) -> IntegrationRecord {
    IntegrationRecord {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::GenericApi,
        scope,
        name: "dest".to_owned(),
        enabled: true,
        config: json!({ "endpoint": endpoint }),
        credential_id: credential,
        event_kinds: vec![],
        suppress_inherited: false,
        content: ContentMode::None,
        version: 1,
        created_by: "tests".to_owned(),
    }
}

type Opener = SecretOpener<PgCredentialRepo, Arc<KeyRing>, Resolver, Rows>;

/// Credentials of two organizations and of the platform, all bound to [`ORIGIN`] except the
/// ones named for what they lack.
struct OpenerFixture {
    env: Env,
    opener: Opener,
    cache: Arc<PlaintextCache>,
    org_a: OrgId,
    team_a: TeamId,
    org_b: OrgId,
    global: CredentialId,
    org_a_cred: CredentialId,
    org_b_cred: CredentialId,
    api_key: CredentialId,
    external: CredentialId,
    personal: CredentialId,
    no_origins: CredentialId,
}

async fn opener_fixture(case: &str) -> OpenerFixture {
    let env = setup(case).await;
    PgKekStore::new(&env.pools)
        .initialize(&kek())
        .await
        .unwrap();
    let ring = Arc::new(key_ring());
    let cache = Arc::new(PlaintextCache::new(Duration::from_secs(300), 100));
    let service = Arc::new(CredentialService::new(
        PgCredentialRepo::new(&env.pools),
        Arc::clone(&ring),
        Arc::clone(&cache),
    ));
    let (a, b) = (env.tenant().await, env.tenant().await);
    let (org_a, org_b) = (OrgId::new(a.org), OrgId::new(b.org));
    let create = |scope, name: &'static str, kind, payload: &'static [u8]| {
        let service = Arc::clone(&service);
        async move {
            service
                .create(
                    scope,
                    None,
                    name,
                    kind,
                    payload,
                    vec![ORIGIN.to_owned()],
                    &kek(),
                )
                .await
                .unwrap()
        }
    };
    let secret = CredentialKind::IntegrationSecret;
    let global = create(
        ConfigScope::Global,
        "g",
        secret,
        br#"{"values":{"token":"inline-tok","signing":"secret://env/OPENER_TEST_REF"}}"#,
    )
    .await;
    let org_a_cred = create(
        ConfigScope::Org(org_a),
        "a",
        secret,
        br#"{"values":{"token":"org-a-tok"}}"#,
    )
    .await;
    let org_b_cred = create(
        ConfigScope::Org(org_b),
        "b",
        secret,
        br#"{"values":{"token":"org-b-tok"}}"#,
    )
    .await;
    let api_key = create(
        ConfigScope::Global,
        "k",
        CredentialKind::ApiKey,
        br#"{"api_key":"k"}"#,
    )
    .await;
    let source = PgSnapshotSource::new(
        &env.pools,
        SecretValue::new(env._db.url()),
        format!("litellm-test-delivery-{}", Ulid::new()),
    );
    let snapshot = source.load_full().await.unwrap();
    let mut rows: Vec<CredentialRow> = snapshot
        .global
        .credentials
        .into_iter()
        .chain(snapshot.orgs.into_values().flat_map(|o| o.credentials))
        .collect();
    let manual = |id: CredentialId, user: Option<UserId>, payload: &[u8]| CredentialRow {
        id,
        owner_org: Some(org_a),
        owner_user_id: user,
        name: id.to_string(),
        kind: secret,
        allowed_provider: None,
        allowed_origins: vec![ORIGIN.to_owned()],
        sealed: ring.seal(&kek(), &credential_aad(id), payload).unwrap(),
        version: 1,
    };
    let external = CredentialId::new(Ulid::new());
    let no_origins = CredentialId::new(Ulid::new());
    rows.push(CredentialRow {
        allowed_origins: Vec::new(),
        ..manual(no_origins, None, br#"{"values":{"token":"no-origin-tok"}}"#)
    });
    let personal = CredentialId::new(Ulid::new());
    rows.push(manual(
        external,
        None,
        br#"{"values":{"token":"secret://env/OPENER_TEST_REF"}}"#,
    ));
    rows.push(manual(
        personal,
        Some(UserId::new(Ulid::new())),
        br#"{"values":{"token":"personal-tok"}}"#,
    ));
    OpenerFixture {
        env,
        opener: SecretOpener::new(service, Resolver, Rows(rows)),
        cache,
        org_a,
        team_a: TeamId::new(a.team),
        org_b,
        global,
        org_a_cred,
        org_b_cred,
        api_key,
        external,
        personal,
        no_origins,
    }
}

impl OpenerFixture {
    async fn open(
        &self,
        scope: IntegrationScope,
        credential: CredentialId,
        endpoint: &str,
    ) -> Result<BTreeMap<String, SecretValue>, SecretOpenError> {
        self.opener
            .open(&destination(scope, Some(credential), endpoint))
            .await
    }

    async fn decrypted(&self, credential: CredentialId) -> bool {
        self.cache.get(credential, 1).await.is_some()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn secret_opener_opens_the_destinations_own_credential() {
    bounded(async {
        let fx = opener_fixture("delivery_opener").await;
        let global = IntegrationScope::Global;
        let org = IntegrationScope::Org(fx.org_a);
        let team = IntegrationScope::Team {
            org: fx.org_a,
            team: fx.team_a,
        };

        let opened = fx.open(global, fx.global, ENDPOINT).await.unwrap();
        assert_eq!(opened["token"].expose(), "inline-tok");
        assert_eq!(opened["signing"].expose(), "resolved-value");
        let opened = fx.open(org, fx.org_a_cred, ENDPOINT).await.unwrap();
        assert_eq!(opened.len(), 1);
        assert_eq!(opened["token"].expose(), "org-a-tok");
        let opened = fx.open(team, fx.org_a_cred, ENDPOINT).await.unwrap();
        assert_eq!(opened["token"].expose(), "org-a-tok");
        let bare = destination(global, None, ENDPOINT);
        assert!(fx.opener.open(&bare).await.unwrap().is_empty());
        assert_eq!(
            fx.open(org, fx.external, ENDPOINT).await.unwrap_err(),
            SecretOpenError::ReferenceNotAllowed
        );
        assert_eq!(
            fx.open(global, fx.api_key, ENDPOINT).await.unwrap_err(),
            SecretOpenError::Invalid
        );
        fx.env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn credential_of_another_scope_is_refused_without_revealing_existence() {
    bounded(async {
        let fx = opener_fixture("delivery_opener_scope").await;
        let org_a = IntegrationScope::Org(fx.org_a);
        let missing = CredentialId::new(Ulid::new());
        let cases = [
            ("org A destination, org B credential", org_a, fx.org_b_cred),
            ("org A destination, platform credential", org_a, fx.global),
            (
                "platform destination, org credential",
                IntegrationScope::Global,
                fx.org_a_cred,
            ),
            (
                "org B destination, org A credential",
                IntegrationScope::Org(fx.org_b),
                fx.org_a_cred,
            ),
            ("org A destination, personal credential", org_a, fx.personal),
            ("org A destination, unknown credential", org_a, missing),
        ];
        for (what, scope, credential) in cases {
            assert_eq!(
                fx.open(scope, credential, ENDPOINT).await.unwrap_err(),
                SecretOpenError::NotFound,
                "{what}: the answer must be the same as for a credential that does not exist"
            );
            assert!(
                !fx.decrypted(credential).await,
                "{what}: nothing was decrypted"
            );
        }
        fx.env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn endpoint_outside_allowed_origins_is_refused_before_decrypting() {
    bounded(async {
        let fx = opener_fixture("delivery_opener_origin").await;
        let org = IntegrationScope::Org(fx.org_a);
        for (credential, endpoint) in [
            (fx.org_a_cred, FOREIGN_ENDPOINT),
            (fx.org_a_cred, "http://hooks.example.test/ingest"),
            (fx.no_origins, ENDPOINT),
        ] {
            assert_eq!(
                fx.open(org, credential, endpoint).await.unwrap_err(),
                SecretOpenError::OriginNotAllowed,
                "{endpoint}"
            );
            let rec = destination(org, Some(credential), endpoint);
            assert_eq!(
                fx.opener.authorize(&rec).await.unwrap_err(),
                SecretOpenError::OriginNotAllowed
            );
            assert!(
                !fx.decrypted(credential).await,
                "{endpoint}: nothing was decrypted"
            );
        }
        let valid = destination(org, Some(fx.org_a_cred), ENDPOINT);
        fx.opener.authorize(&valid).await.unwrap();
        assert!(
            !fx.decrypted(fx.org_a_cred).await,
            "authorize never decrypts"
        );
        fx.env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn updated_endpoint_is_checked_again_on_the_next_open() {
    bounded(async {
        let fx = opener_fixture("delivery_opener_update").await;
        let org = IntegrationScope::Org(fx.org_a);
        let mut rec = destination(org, Some(fx.org_a_cred), ENDPOINT);
        fx.opener.open(&rec).await.unwrap();
        assert!(fx.decrypted(fx.org_a_cred).await);

        rec.config = json!({ "endpoint": FOREIGN_ENDPOINT });
        assert_eq!(
            fx.opener.open(&rec).await.unwrap_err(),
            SecretOpenError::OriginNotAllowed,
            "a plaintext cached for the old endpoint is not handed to the new one"
        );
        fx.env.close().await;
    })
    .await;
}

/// Lets destinations of any scope reach the loopback fakes, so scope filtering can be tested
/// without the SSRF rule (which `org_destination_cannot_reach_loopback...` covers).
struct AllScopesAsGlobal(Arc<EgressFactory>);

impl EgressProvider for AllScopesAsGlobal {
    fn egress_for(
        &self,
        _scope: &IntegrationScope,
        endpoint: &url::Url,
        credential: Option<CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        self.0
            .egress_for(&IntegrationScope::Global, endpoint, credential)
    }
}
