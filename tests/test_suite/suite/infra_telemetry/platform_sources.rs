//! The ledger, configuration propagation and background job gauges (plan Task 35, design §8.9):
//! every value is read from a real database, every label value comes from a closed set, every age
//! is computed by the database clock, and a reading that fails drops its source and nothing else.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ConfigSnapshotSource, ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::jobs::{Job, JobScheduler, Schedule};
use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::scrape_stats::{PgJobRunStats, PgLedgerStats};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_telemetry::ledger_sources::LedgerSource;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::clock::Clock;
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, ConfigSubscription, PartialSnapshotData, RevisionVector,
    SnapshotError, SnapshotSource, SubscriptionEvent,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::ops::Role;
use litellm_ports::telemetry::{
    GaugeSample, LedgerSnapshot, LedgerStats, PlatformMetrics, ScrapeSource, ServiceMetrics,
    StatsError,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use uuid::Uuid;

use crate::infra_postgres::billing::activate_embedded_catalog;
use crate::support::bounded;

const ELECTION_INTERVAL: Duration = Duration::from_millis(200);
const POOLS: &str = "litellm-test-platform-sources";
const LISTEN: &str = "litellm-test-platform-sources-listen";

#[derive(Debug, Clone)]
struct Series {
    name: String,
    labels: BTreeMap<String, String>,
    value: f64,
}

fn parse_labels(mut rest: &str) -> Option<BTreeMap<String, String>> {
    let mut labels = BTreeMap::new();
    while !rest.is_empty() {
        let (key, after) = rest.split_once("=\"")?;
        let mut value = String::new();
        let mut chars = after.char_indices();
        let mut end = None;
        while let Some((at, c)) = chars.next() {
            match c {
                '\\' => {
                    let (_, escaped) = chars.next()?;
                    value.push(if escaped == 'n' { '\n' } else { escaped });
                }
                '"' => {
                    end = Some(at);
                    break;
                }
                other => value.push(other),
            }
        }
        let end = end?;
        labels.insert(key.to_owned(), value);
        let tail = &after[end + 1..];
        rest = tail.strip_prefix(',').unwrap_or(tail);
    }
    Some(labels)
}

fn parse_line(line: &str) -> Option<Series> {
    let (head, value) = line.rsplit_once(' ')?;
    let value = value.parse::<f64>().ok()?;
    let (name, labels) = match head.split_once('{') {
        None => (head, BTreeMap::new()),
        Some((name, rest)) => (name, parse_labels(rest.strip_suffix('}')?)?),
    };
    Some(Series {
        name: name.to_owned(),
        labels,
        value,
    })
}

fn parse(text: &str) -> Vec<Series> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .filter_map(parse_line)
        .collect()
}

fn find(series: &[Series], name: &str, labels: &[(&str, &str)]) -> Option<f64> {
    series
        .iter()
        .find(|s| {
            s.name == name
                && labels
                    .iter()
                    .all(|(k, v)| s.labels.get(*k).map(String::as_str) == Some(*v))
        })
        .map(|s| s.value)
}

fn named<'a>(series: &'a [Series], name: &str) -> Vec<&'a Series> {
    series.iter().filter(|s| s.name == name).collect()
}

fn close_to(actual: f64, expected: f64, slack: f64) -> bool {
    actual >= expected && actual < expected + slack
}

fn config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: POOLS.to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

fn registry() -> MetricsRegistry {
    MetricsRegistry::new(BTreeSet::new()).unwrap()
}

async fn scraped(registry: &MetricsRegistry) -> Vec<Series> {
    parse(&registry.scrape().await)
}

struct Rig {
    db: TestDb,
    pool: PgPool,
    catalog: Uuid,
    tenant: FixtureIds,
}

impl Rig {
    async fn open(case: &str) -> Rig {
        let db = TestDb::fresh(case).unwrap();
        let catalog = activate_embedded_catalog(&db).await;
        let pool = db.pool().await.unwrap();
        let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        Rig {
            db,
            pool,
            catalog,
            tenant,
        }
    }

    async fn pools(&self) -> PgPools {
        PgPools::connect(&config(&self.db)).await.unwrap()
    }

    fn ledger(pools: &PgPools, registry: &MetricsRegistry) {
        registry.register_source(
            "ledger",
            Arc::new(LedgerSource::new(
                Arc::new(PgLedgerStats::new(pools)),
                Duration::ZERO,
            )),
        );
    }

    /// An operation in `state` whose request is `age` old by the database clock; a lease that
    /// expired `lease_expired` seconds ago (negative: that many seconds from now).
    async fn operation(&self, state: &str, age: i64, lease_expired: Option<i64>) {
        sqlx::query!(
            "INSERT INTO billing_operations
               (id, request_id, attempt_index, part_index, slot, role, charge_policy, origin,
                settlement_contract, state, settlement_basis, org_id, team_id, resource_kind,
                resource_id, catalog_version_id, overrides_revision, upper_bound, bound_units,
                period_anchor, event_id, event_at, lease_owner, lease_until, dispatched_at,
                terminal_at)
             VALUES (gen_random_uuid(), gen_random_uuid(), 0, 0, 0, 'primary', 'billable', 'user',
                     'metered', $4, CASE WHEN $4 = 'settled' THEN 'authoritative' END, $2, $3,
                     'model_group', gen_random_uuid(), $1, 0, 0, '{}', clock_timestamp(),
                     gen_random_uuid(), clock_timestamp() - $5::bigint * interval '1 second',
                     CASE WHEN $4 = 'dispatched' THEN gen_random_uuid() END,
                     clock_timestamp() - $6::bigint * interval '1 second',
                     CASE WHEN $4 = 'dispatched' THEN clock_timestamp() END,
                     CASE WHEN $4 IN ('settled', 'cancelled') THEN clock_timestamp() END)",
            self.catalog,
            to_uuid(self.tenant.org),
            to_uuid(self.tenant.team),
            state,
            age,
            lease_expired
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn integration(&self, name: &str, kind: &str, status: &str, cursor: i64, state: &str) {
        let id = Uuid::from(Ulid::new());
        sqlx::query!(
            "INSERT INTO integrations (id, scope, kind, name, status, created_by)
             VALUES ($1, 'global', $2, $3, $4, 'test')",
            id,
            kind,
            name,
            status
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO integration_cursors (integration_id, cursor_seq, state)
             VALUES ($1, $2, $3)",
            id,
            cursor,
            state
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    /// Events `1..=5` sequenced 500, 400, 300, 200 and 100 seconds ago; the watermark at 5.
    async fn five_events(&self) {
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, metadata, sequenced_at)
             SELECT g, current_date, gen_random_uuid(), 'usage', '{}'::jsonb,
                    clock_timestamp() - (600 - g * 100) * interval '1 second'
               FROM generate_series(1, 5) AS g"
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!("UPDATE event_log_watermark SET high = 5")
            .execute(&self.pool)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn operation_gauges_match_a_known_ledger_state() {
    bounded(async {
        let rig = Rig::open("platform_sources_operations").await;
        for age in [10, 40, 25] {
            rig.operation("reserved", age, None).await;
        }
        for age in [100, 70] {
            rig.operation("uncertain", age, None).await;
        }
        rig.operation("settled", 900, None).await;
        rig.operation("cancelled", 900, None).await;
        let pools = rig.pools().await;
        let registry = registry();
        Rig::ledger(&pools, &registry);

        let series = scraped(&registry).await;
        let count = |state| find(&series, "litellm_billing_operations", &[("state", state)]);
        let age = |state| {
            find(
                &series,
                "litellm_billing_oldest_operation_age_seconds",
                &[("state", state)],
            )
        };
        assert_eq!(count("reserved"), Some(3.0));
        assert_eq!(count("uncertain"), Some(2.0));
        assert_eq!(count("dispatched"), Some(0.0));
        assert_eq!(count("async_pending"), Some(0.0));
        assert!(close_to(age("reserved").unwrap(), 40.0, 20.0), "{series:?}");
        assert!(close_to(age("uncertain").unwrap(), 100.0, 20.0));
        assert_eq!(age("dispatched"), Some(0.0));
        assert_eq!(age("async_pending"), Some(0.0));
        assert_eq!(
            named(&series, "litellm_billing_operations").len(),
            4,
            "settled and cancelled operations are not open states"
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn oldest_age_uses_the_pg_clock() {
    bounded(async {
        let rig = Rig::open("platform_sources_pg_clock").await;
        rig.operation("reserved", 1000, None).await;
        sqlx::query!(
            "CREATE FUNCTION public.now() RETURNS timestamptz LANGUAGE sql STABLE
             AS $$ SELECT pg_catalog.now() + interval '10 days' $$"
        )
        .execute(&rig.pool)
        .await
        .unwrap();
        sqlx::query!(
            "DO $$ BEGIN
               EXECUTE format('ALTER DATABASE %I SET search_path = public, pg_catalog',
                              current_database());
             END $$"
        )
        .execute(&rig.pool)
        .await
        .unwrap();
        let pools = rig.pools().await;
        let registry = registry();
        Rig::ledger(&pools, &registry);

        let series = scraped(&registry).await;
        let age = find(
            &series,
            "litellm_billing_oldest_operation_age_seconds",
            &[("state", "reserved")],
        )
        .unwrap();
        assert!(
            close_to(age, 1000.0 + 10.0 * 86_400.0, 30.0),
            "the age follows the clock of the database (shifted ten days here), not the process: {age}"
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn recovery_lag_is_the_longest_expired_lease() {
    bounded(async {
        let rig = Rig::open("platform_sources_recovery_lag").await;
        let pools = rig.pools().await;
        let registry = registry();
        Rig::ledger(&pools, &registry);
        let lag = |series: &[Series]| find(series, "litellm_billing_recovery_lag_seconds", &[]);
        assert_eq!(lag(&scraped(&registry).await), Some(0.0));

        rig.operation("dispatched", 10, Some(90)).await;
        rig.operation("reserved", 10, Some(30)).await;
        rig.operation("dispatched", 10, Some(-600)).await;
        rig.operation("uncertain", 10, Some(500)).await;
        let value = lag(&scraped(&registry).await).unwrap();
        assert!(
            close_to(value, 90.0, 20.0),
            "a live lease and an uncertain operation are not waiting for recovery: {value}"
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn cursor_lag_takes_the_most_lagging_cursor_of_a_kind() {
    bounded(async {
        let rig = Rig::open("platform_sources_cursor_lag").await;
        rig.five_events().await;
        rig.integration("lag-a", "generic_api", "active", 2, "active")
            .await;
        rig.integration("lag-b", "generic_api", "active", 3, "active")
            .await;
        rig.integration("lag-paused", "generic_api", "paused", 0, "active")
            .await;
        rig.integration("lag-stalled", "generic_api", "active", 0, "stalled")
            .await;
        rig.integration("lag-unknown", "tenant_secret_kind", "active", 1, "active")
            .await;
        let pools = rig.pools().await;
        let registry = registry();
        Rig::ledger(&pools, &registry);

        let series = scraped(&registry).await;
        let lag = named(&series, "litellm_integration_cursor_lag_seconds");
        assert_eq!(lag.len(), 1, "{lag:?}");
        assert_eq!(
            lag[0].labels,
            BTreeMap::from([("integration_kind".to_owned(), "generic_api".to_owned())]),
            "no instance id, destination name or tenant kind in the labels"
        );
        assert!(
            close_to(lag[0].value, 300.0, 20.0),
            "the cursor at 2 waits for event 3, sequenced 300 s ago: {}",
            lag[0].value
        );
        assert_eq!(
            find(&series, "litellm_event_log_backlog", &[]),
            Some(4.0),
            "watermark 5 minus the lowest active cursor (1)"
        );
        pools.close().await.unwrap();
    })
    .await;
}

struct Failing {
    broken: AtomicBool,
}

impl LedgerStats for Failing {
    fn snapshot(&self) -> BoxFuture<'_, Result<LedgerSnapshot, StatsError>> {
        Box::pin(async move {
            if self.broken.load(Ordering::SeqCst) {
                return Err(StatsError(
                    "SELECT secret FROM billing_operations via postgres://svc:hunter2@db.internal/ledger"
                        .to_owned(),
                ));
            }
            Ok(LedgerSnapshot {
                operations: Vec::new(),
                recovery_lag_seconds: 0.0,
                event_log_backlog: 7,
                cursor_lag: Vec::new(),
            })
        })
    }
}

struct Fixed;

impl ScrapeSource for Fixed {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async {
            vec![GaugeSample {
                name: "litellm_test_other_source",
                labels: Vec::new(),
                value: 1.0,
            }]
        })
    }
}

#[tokio::test]
async fn scrape_query_failure_drops_the_source_not_the_scrape() {
    bounded(async {
        let stats = Arc::new(Failing {
            broken: AtomicBool::new(true),
        });
        let registry = registry();
        registry.register_source(
            "ledger",
            Arc::new(LedgerSource::new(stats.clone(), Duration::from_secs(60))),
        );
        registry.register_source("other", Arc::new(Fixed));

        let body = registry.scrape().await;
        assert!(body.contains("litellm_test_other_source 1"), "{body}");
        assert!(body.contains("litellm_outbox_depth 0"), "{body}");
        assert!(!body.contains("litellm_billing_operations"), "{body}");
        for leak in ["SELECT", "hunter2", "postgres://", "db.internal"] {
            assert!(!body.contains(leak), "{leak} reached the response: {body}");
        }

        stats.broken.store(false, Ordering::SeqCst);
        let recovered = registry.scrape().await;
        assert!(
            recovered.contains("litellm_event_log_backlog 7"),
            "a failed reading must not be cached as a stale one: {recovered}"
        );

        let rig = Rig::open("platform_sources_closed_pool").await;
        let pools = rig.pools().await;
        let closed = PgLedgerStats::new(&pools);
        pools.close().await.unwrap();
        let broken = self::registry();
        broken.register_source(
            "ledger",
            Arc::new(LedgerSource::new(Arc::new(closed), Duration::ZERO)),
        );
        broken.register_source("other", Arc::new(Fixed));
        let body = broken.scrape().await;
        assert!(body.contains("litellm_test_other_source 1"), "{body}");
        assert!(!body.contains("litellm_billing_operations"), "{body}");
    })
    .await;
}

#[tokio::test]
async fn no_tenant_identifier_appears_in_any_label() {
    bounded(async {
        let rig = Rig::open("platform_sources_no_tenant").await;
        let ids = [rig.tenant.org, rig.tenant.team, rig.tenant.key];
        let forbidden: Vec<String> = ids
            .iter()
            .flat_map(|id| [id.to_string().to_lowercase(), Uuid::from(*id).to_string()])
            .collect();
        for state in ["reserved", "dispatched", "uncertain"] {
            rig.operation(state, 30, Some(5)).await;
        }
        rig.five_events().await;
        rig.integration(
            &format!("dest-{}", ids[0]),
            &format!("kind-{}", ids[1]),
            "active",
            0,
            "active",
        )
        .await;
        rig.integration("dest-ok", "generic_api", "active", 1, "active")
            .await;
        sqlx::query!(
            "INSERT INTO job_runs (job_name, total_failures) VALUES ($1, 3)",
            format!("job-{}", ids[2])
        )
        .execute(&rig.pool)
        .await
        .unwrap();
        let pools = rig.pools().await;
        let registry = registry();
        Rig::ledger(&pools, &registry);
        registry.outbox_depth(4);

        let body = registry.scrape().await;
        let series = parse(&body);
        assert!(!series.is_empty());
        for s in &series {
            for (label, value) in &s.labels {
                let lowered = value.to_lowercase();
                assert!(
                    forbidden.iter().all(|id| !lowered.contains(id)),
                    "{} carries an identifier in {label}={value}",
                    s.name
                );
            }
        }
        let allowed = ["state", "integration_kind", "job", "le"];
        let platform = [
            "litellm_billing_",
            "litellm_event_log_",
            "litellm_integration_cursor_",
            "litellm_job_",
            "litellm_config_",
            "litellm_outbox_",
            "litellm_price_missing_",
            "litellm_admission_",
            "litellm_settlement_",
            "litellm_lock_wait_",
        ];
        for s in series
            .iter()
            .filter(|s| platform.iter().any(|p| s.name.starts_with(p)))
        {
            assert!(
                s.labels.keys().all(|k| allowed.contains(&k.as_str())),
                "{} has a label outside the closed set: {:?}",
                s.name,
                s.labels
            );
        }
        assert!(
            !body.contains("kind-") && !body.contains("dest-"),
            "destination names and tenant kinds never reach the body: {body}"
        );
        pools.close().await.unwrap();
    })
    .await;
}

struct Probe {
    name: &'static str,
    admin: bool,
    fails: bool,
}

impl Job for Probe {
    fn name(&self) -> JobName {
        JobName(self.name)
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_secs(3600))
    }

    fn admin_only(&self) -> bool {
        self.admin
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        if self.fails {
            Err(JobError::Job("probe failed".to_owned()))
        } else {
            Ok(())
        }
    }
}

type Scheduler = JobScheduler<PgJobLock, PgJobRunRepo, SystemClock>;

async fn scheduler(
    db: &TestDb,
    pools: &PgPools,
    role: Role,
    jobs: Vec<Probe>,
) -> (Scheduler, PgJobLock) {
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        pools,
        ELECTION_INTERVAL,
    )
    .await
    .unwrap();
    let mut scheduler = JobScheduler::new(
        lock.clone(),
        PgJobRunRepo::new(pools),
        SystemClock,
        role,
        ELECTION_INTERVAL,
    );
    for job in jobs {
        scheduler.register(Box::new(job));
    }
    (scheduler, lock)
}

const REGISTERED: [(&str, bool); 5] = [
    ("probe_a", true),
    ("probe_b", false),
    ("probe_c", true),
    ("probe_d", false),
    ("probe_e", true),
];

fn registered_probes() -> Vec<Probe> {
    REGISTERED
        .iter()
        .map(|(name, admin)| Probe {
            name,
            admin: *admin,
            fails: false,
        })
        .collect()
}

fn job_series(series: &[Series]) -> Vec<&Series> {
    series
        .iter()
        .filter(|s| s.name.starts_with("litellm_job_"))
        .collect()
}

#[tokio::test]
async fn job_metrics_cover_every_registered_job() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_job_coverage").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let (scheduler, lock) = scheduler(&db, &pools, Role::DataPlane, registered_probes()).await;
        let registry = registry();
        registry.register_source(
            "jobs",
            Arc::new(scheduler.metrics_source(Arc::new(PgJobRunStats::new(&pools)))),
        );

        let series = scraped(&registry).await;
        for (name, _) in REGISTERED {
            for family in [
                "litellm_job_last_success_timestamp_seconds",
                "litellm_job_failures_total",
                "litellm_job_leader",
            ] {
                assert!(
                    find(&series, family, &[("job", name)]).is_some(),
                    "{name} has no {family} series, an admin job on a data-plane instance included"
                );
            }
            assert_eq!(
                find(
                    &series,
                    "litellm_job_last_success_timestamp_seconds",
                    &[("job", name)]
                ),
                Some(0.0),
                "a job that never succeeded reports 0"
            );
        }
        assert_eq!(job_series(&series).len(), 3 * REGISTERED.len());
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn job_label_values_are_a_closed_set() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_job_labels").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        sqlx::query!(
            "INSERT INTO job_runs (job_name, total_failures) VALUES ('tenant\"evil{job}', 9), ('unregistered', 1)"
        )
        .execute(&db.pool().await.unwrap())
        .await
        .unwrap();
        let (scheduler, lock) = scheduler(&db, &pools, Role::DataPlane, registered_probes()).await;
        let registry = registry();
        registry.register_source(
            "jobs",
            Arc::new(scheduler.metrics_source(Arc::new(PgJobRunStats::new(&pools)))),
        );

        let series = scraped(&registry).await;
        let labels: BTreeSet<String> = job_series(&series)
            .iter()
            .flat_map(|s| s.labels.iter())
            .map(|(k, v)| {
                assert_eq!(k, "job");
                v.clone()
            })
            .collect();
        let registered: BTreeSet<String> =
            REGISTERED.iter().map(|(name, _)| (*name).to_owned()).collect();
        assert_eq!(
            labels, registered,
            "only registered job names are label values, whatever job_runs holds"
        );
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

async fn until(
    registry: &MetricsRegistry,
    what: &str,
    ready: impl Fn(&[Series]) -> bool,
) -> Vec<Series> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let series = scraped(registry).await;
        if ready(&series) {
            return series;
        }
        assert!(Instant::now() < deadline, "never saw {what}: {series:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn job_gauges_follow_job_runs_and_leadership() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_job_runs").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let jobs = vec![
            Probe {
                name: "good_job",
                admin: false,
                fails: false,
            },
            Probe {
                name: "bad_job",
                admin: false,
                fails: true,
            },
        ];
        let (scheduler, lock) = scheduler(&db, &pools, Role::All, jobs).await;
        let registry = registry();
        registry.register_source(
            "jobs",
            Arc::new(scheduler.metrics_source(Arc::new(PgJobRunStats::new(&pools)))),
        );
        let stop = CancellationToken::new();
        let running = tokio::spawn(scheduler.run(stop.clone()));

        let series = until(&registry, "both jobs run", |series| {
            find(series, "litellm_job_leader", &[("job", "good_job")]) == Some(1.0)
                && find(series, "litellm_job_failures_total", &[("job", "bad_job")])
                    .is_some_and(|failures| failures >= 1.0)
                && find(
                    series,
                    "litellm_job_last_success_timestamp_seconds",
                    &[("job", "good_job")],
                )
                .is_some_and(|at| at > 1.5e9)
        })
        .await;
        assert_eq!(
            find(
                &series,
                "litellm_job_last_success_timestamp_seconds",
                &[("job", "bad_job")]
            ),
            Some(0.0)
        );
        assert_eq!(
            find(
                &series,
                "litellm_job_failures_total",
                &[("job", "good_job")]
            ),
            Some(0.0)
        );

        stop.cancel();
        tokio::time::timeout(Duration::from_secs(10), running)
            .await
            .unwrap()
            .unwrap();
        let after = scraped(&registry).await;
        for job in ["good_job", "bad_job"] {
            assert_eq!(
                find(&after, "litellm_job_leader", &[("job", job)]),
                Some(0.0),
                "{job} is led by nobody once the scheduler stopped"
            );
        }
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

#[test]
fn outbox_depth_reaches_the_registry() {
    let registry = registry();
    registry.outbox_depth(7);
    assert!(
        parse(&registry.render())
            .iter()
            .any(|s| s.name == "litellm_outbox_depth" && s.value == 7.0)
    );
    registry.outbox_depth(2);
    assert!(
        parse(&registry.render())
            .iter()
            .any(|s| s.name == "litellm_outbox_depth" && s.value == 2.0)
    );
}

#[test]
fn platform_measurements_reach_their_families() {
    let registry = registry();
    registry.price_missing(2);
    registry.admission_took(Duration::from_millis(3));
    registry.settlement_took(Duration::from_millis(4));
    registry.settlement_took(Duration::from_millis(5));
    registry.lock_wait(Duration::from_millis(6));
    registry.config_notify_latency(Duration::from_millis(7));
    registry.config_listen_reconnect();
    let series = parse(&registry.render());
    let one = |name: &str| find(&series, name, &[]);
    assert_eq!(one("litellm_price_missing_total"), Some(2.0));
    assert_eq!(one("litellm_admission_seconds_count"), Some(1.0));
    assert_eq!(one("litellm_settlement_seconds_count"), Some(2.0));
    assert_eq!(one("litellm_lock_wait_seconds_count"), Some(1.0));
    assert_eq!(
        one("litellm_config_notify_latency_seconds_count"),
        Some(1.0)
    );
    assert_eq!(one("litellm_config_listen_reconnects_total"), Some(1.0));
}

#[derive(Clone)]
struct SharedClock(Arc<Mutex<Timestamp>>);

impl SharedClock {
    fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now = now
            .checked_add(SignedDuration::try_from(by).unwrap())
            .unwrap();
    }
}

impl Clock for SharedClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct Flaky {
    inner: PgSnapshotSource,
    down: Arc<AtomicBool>,
}

impl Flaky {
    fn check(&self) -> Result<(), SnapshotError> {
        if self.down.load(Ordering::SeqCst) {
            Err(SnapshotError::Db("source down".to_owned()))
        } else {
            Ok(())
        }
    }
}

impl SnapshotSource for Flaky {
    type Subscription = <PgSnapshotSource as SnapshotSource>::Subscription;

    async fn subscribe(&self) -> Result<Self::Subscription, SnapshotError> {
        self.check()?;
        self.inner.subscribe().await
    }

    async fn load_full(&self) -> Result<ConfigSnapshotData, SnapshotError> {
        self.check()?;
        self.inner.load_full().await
    }

    async fn load_scopes(
        &self,
        scopes: &BTreeSet<ConfigScope>,
    ) -> Result<PartialSnapshotData, SnapshotError> {
        self.check()?;
        self.inner.load_scopes(scopes).await
    }

    async fn read_revisions(&self) -> Result<RevisionVector, SnapshotError> {
        self.check()?;
        self.inner.read_revisions().await
    }
}

async fn snapshot_gauges(source: &ConfigSnapshotSource) -> (f64, f64) {
    let samples = source.collect().await;
    let value = |name: &str| {
        samples
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.value)
            .unwrap()
    };
    (
        value("litellm_config_snapshot_revision"),
        value("litellm_config_snapshot_age_seconds"),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn snapshot_age_grows_while_stale_and_resets_on_reload() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_snapshot_age").unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let down = Arc::new(AtomicBool::new(false));
        let source = Flaky {
            inner: PgSnapshotSource::new(&pools, SecretValue::new(db.url()), LISTEN.to_owned()),
            down: Arc::clone(&down),
        };
        let clock = SharedClock(Arc::new(Mutex::new(Timestamp::now())));
        let (mut reloader, handle): (_, SnapshotHandle) = Reloader::new(
            source,
            PgCatalogStore::new(&pools, Arc::new(UlidGen)),
            clock.clone(),
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        let gauges = ConfigSnapshotSource::new(handle.clone(), Arc::new(clock.clone()));
        assert!(
            gauges.collect().await.is_empty(),
            "no snapshot, no age before the first load"
        );
        reloader.start().await.unwrap();
        assert_eq!(snapshot_gauges(&gauges).await, (0.0, 0.0));

        clock.advance(Duration::from_secs(20));
        assert_eq!(snapshot_gauges(&gauges).await.1, 20.0);

        down.store(true, Ordering::SeqCst);
        reloader.periodic_check().await.unwrap_err();
        assert_eq!(snapshot_gauges(&gauges).await.1, 0.0);
        clock.advance(Duration::from_secs(45));
        assert_eq!(snapshot_gauges(&gauges).await.1, 45.0);
        clock.advance(Duration::from_secs(15));
        assert_eq!(
            snapshot_gauges(&gauges).await.1,
            60.0,
            "a snapshot that cannot be confirmed keeps ageing"
        );

        let mut tx = pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        down.store(false, Ordering::SeqCst);
        reloader.periodic_check().await.unwrap();
        assert_eq!(
            snapshot_gauges(&gauges).await,
            (1.0, 0.0),
            "the reload publishes the new revision and resets the age"
        );
        drop(reloader);
        pool.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

#[derive(Default)]
struct Recorder {
    latencies: Mutex<Vec<Duration>>,
    reconnects: Mutex<u64>,
}

impl PlatformMetrics for Recorder {
    fn price_missing(&self, _count: u64) {}

    fn admission_took(&self, _took: Duration) {}

    fn settlement_took(&self, _took: Duration) {}

    fn lock_wait(&self, _took: Duration) {}

    fn config_notify_latency(&self, took: Duration) {
        self.latencies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(took);
    }

    fn config_listen_reconnect(&self) {
        *self
            .reconnects
            .lock()
            .unwrap_or_else(PoisonError::into_inner) += 1;
    }
}

impl Recorder {
    fn latencies(&self) -> Vec<Duration> {
        self.latencies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn reconnects(&self) -> u64 {
        *self
            .reconnects
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn listen_reconnects_count_only_resubscriptions() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_reconnects").unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let recorder = Arc::new(Recorder::default());
        let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), LISTEN.to_owned())
            .with_metrics(recorder.clone());
        let (reloader, _handle) = Reloader::new(
            source,
            PgCatalogStore::new(&pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        let mut reloader = reloader.with_metrics(recorder.clone());
        reloader.start().await.unwrap();
        assert_eq!(
            recorder.reconnects(),
            0,
            "the first subscription is not a reconnect"
        );

        let killed = sqlx::query_scalar!(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity
              WHERE datname = current_database() AND application_name = $1",
            LISTEN
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(killed.len(), 1);
        reloader.handle(SubscriptionEvent::Lost).await.unwrap();
        assert_eq!(recorder.reconnects(), 1);

        drop(reloader);
        pool.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn notify_latency_is_measured_against_the_database_clock() {
    bounded(async {
        let db = TestDb::fresh("platform_sources_notify_latency").unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let recorder = Arc::new(Recorder::default());
        let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), LISTEN.to_owned())
            .with_metrics(recorder.clone());
        let mut subscription = source.subscribe().await.unwrap();

        let mut tx = pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        sqlx::query!(
            "UPDATE config_revision SET updated_at = updated_at - interval '30 seconds'
              WHERE org_id IS NULL"
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let event = tokio::time::timeout(Duration::from_secs(10), subscription.next())
            .await
            .unwrap();
        assert!(matches!(event, SubscriptionEvent::Notification(_)));

        let deadline = Instant::now() + Duration::from_secs(10);
        while recorder.latencies().is_empty() {
            assert!(Instant::now() < deadline, "no latency was reported");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let took = recorder.latencies()[0].as_secs_f64();
        assert!(
            close_to(took, 30.0, 15.0),
            "the revision was written 30 s before it was read: {took}"
        );
        drop(subscription);
        pool.close().await;
        pools.close().await.unwrap();
    })
    .await;
}
