#![deny(warnings)]
#![forbid(unsafe_code)]
//! G3 hot-account measurement driver (adr_007 §4–§7, plan D2, D3).
//!
//! Drives `PgBillingRepo` directly, open loop: every arrival is spawned at its scheduled time
//! and runs admit → dispatch → fixed upstream delay (50 ms non-stream / 185 ms stream, half
//! each) → settle (`Authoritative`, 128 output tokens). Each run rebuilds the database from
//! `scripts/schema.sql`, seeds the adr_007 §4 tenant dataset, and offers the hot organization's
//! rate plus the background rate (999 organizations, Zipf s = 1.0) through `--instances`
//! independent `PgPools`. The report (`report.toml`) carries nearest-rank quantiles of the raw
//! samples (kept beside it), the largest statement counts seen on the transaction spans, the
//! account lock hold times, sampled lock waits split into account rows and `spend_rollups`
//! rows, `Θ_max = 1/(H_adm + H_set)` from the calibration, and the ladder's `Θ_hot`.
//!
//! The environment label is `conforming` only for a non-smoke run given an operator
//! `--environment-attestation` of the adr_007 §2 topology (every field present) whose calibration
//! lies inside the adr_007 §3 envelope; without an attestation a run is always `non_conforming`.
//! `--smoke` (5 s at 20 req/s, no warm-up, one run) is always `non_conforming`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use clap::Parser;
use litellm_app::UlidGen;
use litellm_domain::billing::{
    BillingEvent, ChargePolicy, OperationRole, SettlementBasis, SettlementContract, Slot,
    UsageOrigin,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, InstanceId, ModelGroupId, OperationId, OrgId,
    RequestId, TeamId,
};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::error::PoolError;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingRepo, BudgetScope, EventMeta, OperationKey, OperationSpec,
    PeriodAnchor, SettleItem, SettlementBatch,
};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::event_payloads::{PayloadRef, SealedPayload};
use litellm_test_suite::tenant::{FixtureOrg, FixtureTeam, TenantFixture};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use tokio::sync::watch;
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Instrument, Level, Subscriber};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{Layer, Registry};
use ulid::Ulid;
use url::Url;

/// adr_007 §4 dataset: organizations, teams per organization, keys per team.
const ORGS: usize = 1000;
const TEAMS_PER_ORG: usize = 5;
const KEYS_PER_TEAM: usize = 4;
/// Every tenth key has a hard budget (10% of keys, adr_007 §4).
const KEY_BUDGET_EVERY: usize = 10;
/// adr_007 §4: 20 model groups with 2 deployments each.
const MODEL_GROUPS: usize = 20;
const DEPLOYMENTS_PER_GROUP: usize = 2;
/// Hard limits large enough never to reject (adr_007 §4).
const HARD_LIMIT: i64 = 1_000_000_000;
/// Admission bound and settled cost of one request (dollars, scale 2 and 3).
const BOUND_CENTS: i64 = 1;
const COST_MILLS: i64 = 5;
/// Mock upstream (adr_007 §4): non-stream answers after 50 ms; a stream ends after
/// 30 ms + 31 × 5 ms = 185 ms. Both return 128 output tokens.
const NON_STREAM_DELAY: Duration = Duration::from_millis(50);
const STREAM_DELAY: Duration = Duration::from_millis(185);
const OUTPUT_TOKENS: u64 = 128;
/// adr_007 §6 G3 ladder: from 50 req/s, +25 req/s every 120 s.
const LADDER_START: u32 = 50;
const LADDER_INCREMENT: u32 = 25;
const LADDER_STEP: Duration = Duration::from_secs(120);
/// adr_007 §6 G3 pass conditions of a rate: completion ≥ 0.99, error ratio ≤ 0.01%.
const MIN_COMPLETION: f64 = 0.99;
const MAX_ERROR_RATIO: f64 = 0.0001;
/// adr_007 §5: arrivals beyond `instances × pool_admission × IN_FLIGHT_FACTOR` are dropped.
const IN_FLIGHT_FACTOR: usize = 4;
/// `--smoke`: hot rate and sampling window; no warm-up, one run.
const SMOKE_HOT_RATE: u32 = 20;
const SMOKE_WINDOW: Duration = Duration::from_secs(5);
/// Lease length the driver's repositories grant (D7 default).
const LEASE_TTL: Duration = Duration::from_secs(600);
/// Interval of the `pg_stat_activity` lock-wait sampler.
const WAIT_SAMPLE_INTERVAL: Duration = Duration::from_millis(10);
/// Longest the requests still in flight after the last phase may take to finish.
const DRAIN_LIMIT: Duration = Duration::from_secs(60);
const POOL_TIMEOUT: Duration = Duration::from_secs(30);
const PG_ADMIN_VAR: &str = "LITELLM_TEST_PG_ADMIN_URL";
/// adr_007 §3 envelope, milliseconds: (p50, p99) of R, r, p and C.
const ENVELOPE: Calibration = Calibration {
    net: Primitive {
        p50_ms: 0.25,
        p99_ms: 0.80,
    },
    redis: Primitive {
        p50_ms: 0.30,
        p99_ms: 1.00,
    },
    statement: Primitive {
        p50_ms: 0.40,
        p99_ms: 1.20,
    },
    commit: Primitive {
        p50_ms: 1.50,
        p99_ms: 4.00,
    },
};
/// Sentinel of the shared phase index outside the measured phases.
const NOT_MEASURING: usize = usize::MAX;
/// Size of the sealed event body of `--content redacted`.
const SEALED_BODY_BYTES: usize = 4096;

#[derive(Debug, thiserror::Error)]
enum BenchError {
    #[error("{0}")]
    Config(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("calibration file: {0}")]
    Calibration(#[from] toml::de::Error),
    #[error("environment attestation file: {0}")]
    Attestation(toml::de::Error),
    #[error("report: {0}")]
    Report(#[from] toml::ser::Error),
    #[error("postgres: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error("pools: {0}")]
    Pool(#[from] PoolError),
    #[error("catalog: {0}")]
    Catalog(String),
    #[error("database rebuild: {0}")]
    Xtask(#[from] xtask::XtaskError),
    #[error("task: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("tracing: {0}")]
    Tracing(#[from] tracing::subscriber::SetGlobalDefaultError),
    #[error("url: {0}")]
    Url(#[from] url::ParseError),
    #[error("tenant fixture: {0}")]
    Fixture(#[from] litellm_test_suite::SupportError),
}

/// Hot organization rate: fixed (req/s) or the adr_007 G3 ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HotRate {
    Fixed(u32),
    Step,
}

fn parse_hot_rate(s: &str) -> Result<HotRate, String> {
    if s == "step" {
        return Ok(HotRate::Step);
    }
    match s.parse::<u32>() {
        Ok(rate) if rate > 0 => Ok(HotRate::Fixed(rate)),
        _ => Err(format!("`{s}` is neither a positive req/s nor `step`")),
    }
}

fn parse_duration(s: &str) -> Result<Duration, String> {
    let signed = jiff::SignedDuration::from_str(s).map_err(|e| format!("`{s}`: {e}"))?;
    Duration::try_from(signed).map_err(|e| format!("`{s}`: {e}"))
}

/// G3 hot-account measurement driver (adr_007 §5, plan D2).
#[derive(Debug, Parser)]
#[command(name = "bench_hot_account")]
struct Cli {
    /// Database URL of the measured traffic (the PgBouncer URL in the adr_007 §2 environment).
    #[arg(long)]
    pg_url: String,
    /// Direct URL of the same database: rebuild, seeding and lock-wait sampling. Its database
    /// is dropped and rebuilt through `LITELLM_TEST_PG_ADMIN_URL` (owned names only).
    #[arg(long)]
    direct_url: String,
    /// TOML file with the p50/p99 (ms) of the adr_007 §3 primitives `R`, `r`, `p`, `C`.
    #[arg(long)]
    calibration: PathBuf,
    /// Simulated gateway instances, each with its own `PgPools`.
    #[arg(long, default_value_t = 2)]
    instances: u32,
    /// Admission pool size per instance (adr_007 §2: 32).
    #[arg(long, default_value_t = 32)]
    pool_admission: u32,
    /// Hot organization rate: `<req/s>` or `step` (the G3 ladder).
    #[arg(long, value_parser = parse_hot_rate, required_unless_present = "smoke")]
    hot_rate: Option<HotRate>,
    /// Background rate per instance, spread over the other organizations (adr_007 G3: 500).
    #[arg(long, default_value_t = 500)]
    background_rate: u32,
    #[arg(long, value_parser = parse_duration, default_value = "120s")]
    warmup: Duration,
    #[arg(long, value_parser = parse_duration, default_value = "600s")]
    window: Duration,
    #[arg(long, default_value_t = 3)]
    runs: u32,
    /// Output directory (created): `report.toml` and the raw samples.
    #[arg(long)]
    out: PathBuf,
    /// TOML file stating the adr_007 §2 topology facts (every field required). Without it the
    /// run is `non_conforming`.
    #[arg(long)]
    environment_attestation: Option<PathBuf>,
    /// 5 s at 20 req/s, no warm-up, one run; always `non_conforming`.
    #[arg(long)]
    smoke: bool,
    /// Event body tier of every settlement: `none`, or `redacted` (a sealed 4 KiB body is written in
    /// the settlement transaction, plan D28).
    #[arg(long, value_enum, default_value_t = ContentTier::None)]
    content: ContentTier,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Primitive {
    p50_ms: f64,
    p99_ms: f64,
}

/// The adr_007 §3 calibration primitives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    #[serde(rename = "R")]
    net: Primitive,
    #[serde(rename = "r")]
    redis: Primitive,
    #[serde(rename = "p")]
    statement: Primitive,
    #[serde(rename = "C")]
    commit: Primitive,
}

impl Calibration {
    fn load(path: &Path) -> Result<Calibration, BenchError> {
        let c: Calibration = toml::from_str(&std::fs::read_to_string(path)?)?;
        let all = [c.net, c.redis, c.statement, c.commit];
        if all.iter().any(|p| {
            !(p.p50_ms.is_finite() && p.p99_ms.is_finite() && p.p50_ms > 0.0) || p.p99_ms < p.p50_ms
        }) {
            return Err(BenchError::Config(
                "calibration values must be finite, positive and p99 ≥ p50".to_owned(),
            ));
        }
        Ok(c)
    }

    /// Every primitive at or below its envelope value at both percentiles (adr_007 §3).
    fn within_envelope(&self) -> bool {
        let pairs = [
            (self.net, ENVELOPE.net),
            (self.redis, ENVELOPE.redis),
            (self.statement, ENVELOPE.statement),
            (self.commit, ENVELOPE.commit),
        ];
        pairs
            .iter()
            .all(|(m, e)| m.p50_ms <= e.p50_ms && m.p99_ms <= e.p99_ms)
    }

    /// `H_adm = 2p + C` (lock statement and one statement after it, then the commit), p50.
    fn h_adm_ms(&self) -> f64 {
        2.0 * self.statement.p50_ms + self.commit.p50_ms
    }

    /// `H_set = 3p + C` (lock statement and two statements after it, then the commit), p50.
    fn h_set_ms(&self) -> f64 {
        3.0 * self.statement.p50_ms + self.commit.p50_ms
    }

    /// `Θ_max = 1 / (H_adm + H_set)` in requests per second.
    fn theta_max_rps(&self) -> f64 {
        1000.0 / (self.h_adm_ms() + self.h_set_ms())
    }
}

/// One host role of the adr_007 §2 topology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Host {
    count: u32,
    vcpu: u32,
    memory_gib: u32,
    instance_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NetworkFacts {
    single_availability_zone: bool,
    single_subnet: bool,
    bandwidth_gbps: u32,
    arch: String,
    os: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GatewayFacts {
    host: Host,
    tokio_worker_threads: u32,
    cargo_profile: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PgBouncerFacts {
    host: Host,
    version: String,
    pool_mode: String,
    default_pool_size: u32,
    max_client_conn: u32,
    max_prepared_statements: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PostgresFacts {
    primary: Host,
    standby: Host,
    version: String,
    pg_test_fsync_fdatasync_8k_avg_ms: f64,
    synchronous_commit: String,
    synchronous_standby_names: String,
    fsync: String,
    full_page_writes: String,
    wal_sync_method: String,
    wal_level: String,
    commit_delay: u32,
    wal_buffers: String,
    shared_buffers: String,
    max_wal_size: String,
    checkpoint_timeout: String,
    checkpoint_completion_target: f64,
    wal_compression: String,
    max_connections: u32,
    autovacuum: String,
    standby_hot_standby: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RedisFacts {
    host: Host,
    version: String,
    primaries: u32,
    replicas: u32,
    cluster_mode: bool,
    appendonly: String,
}

/// The operator's statement of the adr_007 §2 topology (`--environment-attestation`). Every
/// field is required: a file missing one is rejected, so a run is never labelled
/// `conforming` by inference. The content is copied into the report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attestation {
    attested_by: String,
    attested_at: String,
    network: NetworkFacts,
    gateway: GatewayFacts,
    pgbouncer: PgBouncerFacts,
    postgres: PostgresFacts,
    redis: RedisFacts,
    mock_upstream: Host,
    load_generator: Host,
}

impl Attestation {
    fn load(path: &Path) -> Result<Attestation, BenchError> {
        toml::from_str(&std::fs::read_to_string(path)?).map_err(BenchError::Attestation)
    }
}

/// Whether the settlements carry a sealed event body (`--content`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum ContentTier {
    None,
    Redacted,
}

impl ContentTier {
    fn name(self) -> &'static str {
        match self {
            ContentTier::None => "none",
            ContentTier::Redacted => "redacted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Smoke,
    Fixed(u32),
    Step,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Smoke => "smoke",
            Mode::Fixed(_) => "fixed",
            Mode::Step => "step",
        }
    }
}

/// The resolved run parameters.
#[derive(Debug, Clone)]
struct Settings {
    mode: Mode,
    content: ContentTier,
    instances: usize,
    pool_admission: u32,
    background_per_instance: u32,
    warmup: Duration,
    window: Duration,
    runs: u32,
}

impl Settings {
    fn of(cli: &Cli) -> Result<Settings, BenchError> {
        let mode = match (cli.smoke, cli.hot_rate) {
            (true, _) => Mode::Smoke,
            (false, Some(HotRate::Fixed(rate))) => Mode::Fixed(rate),
            (false, Some(HotRate::Step)) => Mode::Step,
            (false, None) => return Err(BenchError::Config("--hot-rate is required".to_owned())),
        };
        if cli.instances == 0 || cli.pool_admission == 0 || cli.runs == 0 {
            return Err(BenchError::Config(
                "--instances, --pool-admission and --runs must be positive".to_owned(),
            ));
        }
        let smoke = mode == Mode::Smoke;
        Ok(Settings {
            mode,
            content: cli.content,
            instances: usize::try_from(cli.instances)
                .map_err(|_| BenchError::Config("--instances is too large".to_owned()))?,
            pool_admission: cli.pool_admission,
            background_per_instance: cli.background_rate,
            warmup: if smoke { Duration::ZERO } else { cli.warmup },
            window: if smoke { SMOKE_WINDOW } else { cli.window },
            runs: if smoke { 1 } else { cli.runs },
        })
    }

    fn background_total(&self) -> u32 {
        let instances = u32::try_from(self.instances).unwrap_or(u32::MAX);
        self.background_per_instance.saturating_mul(instances)
    }

    /// adr_007 §5 in-flight cap: `instances × pool_admission × 4`.
    fn in_flight_cap(&self) -> usize {
        let pool = usize::try_from(self.pool_admission).unwrap_or(usize::MAX);
        self.instances
            .saturating_mul(pool)
            .saturating_mul(IN_FLIGHT_FACTOR)
    }

    /// The first phases of a run; the ladder appends its next step while steps pass.
    fn initial_phases(&self) -> Vec<Phase> {
        let hot = match self.mode {
            Mode::Smoke => SMOKE_HOT_RATE,
            Mode::Fixed(rate) => rate,
            Mode::Step => LADDER_START,
        };
        let mut phases = Vec::new();
        if !self.warmup.is_zero() {
            phases.push(Phase::new(
                "warmup",
                hot,
                self.background_total(),
                self.warmup,
                false,
            ));
        }
        phases.push(match self.mode {
            Mode::Step => self.step(LADDER_START),
            Mode::Smoke | Mode::Fixed(_) => {
                Phase::new("window", hot, self.background_total(), self.window, true)
            }
        });
        phases
    }

    fn step(&self, hot: u32) -> Phase {
        Phase::new(
            &format!("step-{hot}"),
            hot,
            self.background_total(),
            LADDER_STEP,
            true,
        )
    }
}

/// One constant-rate stretch of a run.
#[derive(Debug, Clone)]
struct Phase {
    label: String,
    hot_rps: u32,
    background_rps: u32,
    duration: Duration,
    measured: bool,
}

impl Phase {
    fn new(
        label: &str,
        hot_rps: u32,
        background_rps: u32,
        duration: Duration,
        measured: bool,
    ) -> Phase {
        Phase {
            label: label.to_owned(),
            hot_rps,
            background_rps,
            duration,
            measured,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
struct Key {
    id: Ulid,
    budget: bool,
}

#[derive(Debug)]
struct Team {
    id: Ulid,
    keys: Vec<Key>,
}

#[derive(Debug)]
struct Org {
    id: Ulid,
    teams: Vec<Team>,
}

/// The adr_007 §4 tenant dataset; `orgs[0]` is the hot organization.
#[derive(Debug)]
struct Dataset {
    orgs: Vec<Org>,
    groups: Vec<(ModelGroupId, Vec<DeploymentId>)>,
    price: PriceVersion,
    /// Cumulative Zipf (s = 1.0) weights of `orgs[1..]` by rank.
    zipf: Vec<f64>,
    content: ContentTier,
}

impl Dataset {
    fn generate(price: PriceVersion, content: ContentTier) -> Dataset {
        let mut key_index = 0usize;
        let orgs = (0..ORGS)
            .map(|_| Org {
                id: Ulid::new(),
                teams: (0..TEAMS_PER_ORG)
                    .map(|_| Team {
                        id: Ulid::new(),
                        keys: (0..KEYS_PER_TEAM)
                            .map(|_| {
                                key_index += 1;
                                Key {
                                    id: Ulid::new(),
                                    budget: key_index.is_multiple_of(KEY_BUDGET_EVERY),
                                }
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect();
        let groups = (0..MODEL_GROUPS)
            .map(|_| {
                let deployments = (0..DEPLOYMENTS_PER_GROUP)
                    .map(|_| DeploymentId::new(Ulid::new()))
                    .collect();
                (ModelGroupId::new(Ulid::new()), deployments)
            })
            .collect();
        let mut total = 0.0;
        let zipf = (1..ORGS)
            .map(|rank| {
                total += 1.0 / rank as f64;
                total
            })
            .collect();
        Dataset {
            orgs,
            groups,
            price,
            zipf,
            content,
        }
    }

    /// Index of a background organization (1..ORGS), Zipf by rank.
    fn background_org(&self, rng: &mut StdRng) -> usize {
        let total = self.zipf.last().copied().unwrap_or(0.0);
        let u = rng.gen_range(0.0..total.max(f64::MIN_POSITIVE));
        let rank = self.zipf.partition_point(|w| *w <= u);
        (rank + 1).min(self.orgs.len().saturating_sub(1))
    }
}

/// Inserts the dataset's organizations, teams and keys through the shared tenant fixture (D37).
async fn seed_tenants(pool: &PgPool, data: &Dataset) -> Result<(), BenchError> {
    let orgs: Vec<FixtureOrg> = data
        .orgs
        .iter()
        .enumerate()
        .map(|(i, org)| FixtureOrg {
            id: org.id,
            name: format!("bench-org-{i}"),
            teams: org
                .teams
                .iter()
                .enumerate()
                .map(|(j, team)| FixtureTeam {
                    id: team.id,
                    name: format!("bench-team-{i}-{j}"),
                    keys: team.keys.iter().map(|key| key.id).collect(),
                })
                .collect(),
        })
        .collect();
    TenantFixture::insert_tenants(pool, &orgs).await?;
    Ok(())
}

/// Activates the embedded price catalog (P1 `upsert_embedded`) and returns its price version.
async fn activate_catalog(direct_url: &str) -> Result<PriceVersion, BenchError> {
    let sizes = PoolSizes {
        auth: 1,
        admission: 1,
        admin: 1,
        jobs: 1,
        analytics: 1,
    };
    let pools =
        PgPools::connect(&pools_config(direct_url, sizes, "bench_hot_account-seed")).await?;
    let doc =
        parse_document(EMBEDDED_PRICE_CATALOG).map_err(|e| BenchError::Catalog(e.to_string()))?;
    let outcome = PgCatalogStore::new(&pools, Arc::new(UlidGen))
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc, &[])
        .await
        .map_err(|e| BenchError::Catalog(e.to_string()));
    pools.close().await?;
    Ok(PriceVersion {
        catalog: CatalogVersionId::new(outcome?.id.ulid()),
        overrides: OverridesRevision(0),
    })
}

fn pools_config(url: &str, sizes: PoolSizes, application_name: &str) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(url.to_owned()),
        read_replica_url: None,
        sizes,
        acquire_timeout: POOL_TIMEOUT,
        analytics_statement_timeout: POOL_TIMEOUT,
        admission_statement_timeout: POOL_TIMEOUT,
        application_name: application_name.to_owned(),
        close_timeout: POOL_TIMEOUT,
    }
}

/// Drops and rebuilds the `--direct-url` database from `scripts/schema.sql` (the `xtask
/// db-reset` path, owned database names only), so every run starts from fresh state.
async fn rebuild_database(direct_url: &str) -> Result<(), BenchError> {
    let pool = direct_pool(direct_url).await?;
    let name = sqlx::query_scalar!(r#"SELECT current_database() AS "name!""#)
        .fetch_one(&pool)
        .await?;
    pool.close().await;
    xtask::db::assert_owned_name(&name)?;
    let admin = std::env::var(PG_ADMIN_VAR)
        .map_err(|_| BenchError::Config(format!("{PG_ADMIN_VAR} is not set")))?;
    let target = xtask::db::DbTarget {
        admin_url: Url::parse(&admin)?,
        name,
    };
    tokio::task::spawn_blocking(move || xtask::db::reset(&workspace_root(), &target)).await??;
    Ok(())
}

async fn direct_pool(url: &str) -> Result<PgPool, BenchError> {
    Ok(PgPoolOptions::new()
        .max_connections(2)
        .acquire_timeout(POOL_TIMEOUT)
        .connect(url)
        .await?)
}

// ---------------------------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------------------------

/// What one arrival does.
#[derive(Debug, Clone, Copy)]
struct Plan {
    phase: usize,
    instance: usize,
    hot: bool,
    stream: bool,
    org: usize,
    team: usize,
    key: usize,
    group: usize,
    deployment: usize,
}

/// One finished request: latency from the admit call to the settle commit, or the failure.
#[derive(Debug)]
struct Sample {
    plan: Plan,
    outcome: Result<u64, String>,
}

fn money(units: i64, scale: u32) -> Money {
    Money::new(Decimal::new(units, scale))
}

fn budgets(data: &Dataset, p: &Plan) -> Vec<BudgetScope> {
    let hard = |kind: ScopeKind, id: Ulid| BudgetScope {
        scope: LimitScope::owner(kind, id.to_string()),
        budget: Budget {
            hard_limit: Some(money(HARD_LIMIT, 0)),
            soft_limit: None,
            period: BudgetPeriod::Month,
        },
        policy_version: 1,
    };
    let mut scopes = Vec::with_capacity(3);
    let Some(org) = data.orgs.get(p.org) else {
        return scopes;
    };
    scopes.push(hard(ScopeKind::Org, org.id));
    if let Some(team) = org.teams.get(p.team) {
        scopes.push(hard(ScopeKind::Team, team.id));
        if let Some(key) = team.keys.get(p.key).filter(|k| k.budget) {
            scopes.push(hard(ScopeKind::Key, key.id));
        }
    }
    scopes
}

fn admission(data: &Dataset, p: &Plan) -> Result<AdmissionBatch, String> {
    let org = data.orgs.get(p.org).ok_or("organization out of range")?;
    let team = org.teams.get(p.team).ok_or("team out of range")?;
    let key = team.keys.get(p.key).ok_or("key out of range")?;
    let (group, _) = data.groups.get(p.group).ok_or("model group out of range")?;
    let request = RequestId::from_ulid(Ulid::new());
    Ok(AdmissionBatch {
        effects: Vec::new(),
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: Attribution {
            org: OrgId::new(org.id),
            team: TeamId::new(team.id),
            project: None,
            key: Some(ApiKeyId::new(key.id)),
            user: None,
            membership: None,
            end_user: None,
            tags: Vec::new(),
        },
        budgets: budgets(data, p),
        ops: vec![OperationSpec {
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(*group),
            deployment: None,
            provider: Some("openai".to_owned()),
            captured_model: None,
            server: None,
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: money(BOUND_CENTS, 2),
                units: BTreeMap::new(),
                price_version: data.price,
            },
        }],
    })
}

/// The sealed body of `--content redacted`: opaque bytes of the size of a typical redacted
/// conversation, which the ledger stores without opening.
fn sealed_body(data: &Dataset, p: &Plan) -> Option<SealedPayload> {
    if data.content == ContentTier::None {
        return None;
    }
    let team = data.orgs.get(p.org)?.teams.get(p.team)?;
    Some(SealedPayload {
        payload_ref: PayloadRef::new(Ulid::new()),
        team: TeamId::new(team.id),
        sealed: vec![0x5a; SEALED_BODY_BYTES],
        redaction_version: 1,
        expires_at: jiff::Timestamp::now()
            .checked_add(jiff::SignedDuration::from_hours(7 * 24))
            .ok()?,
    })
}

fn settlement(data: &Dataset, p: &Plan, op: OperationId) -> Result<SettleItem, String> {
    let (group, deployments) = data.groups.get(p.group).ok_or("model group out of range")?;
    let deployment = deployments
        .get(p.deployment)
        .ok_or("deployment out of range")?;
    Ok(SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        },
        usage_detail: UsageDetail::Llm {
            requested_group: *group,
            served_group: *group,
            deployment: *deployment,
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage {
                output_text: OUTPUT_TOKENS,
                ..Usage::default()
            },
            cache_hit: false,
        },
        cost: CostBreakdown {
            total: money(COST_MILLS, 3),
            lines: Vec::new(),
            price_missing: Default::default(),
            price_tier_fallback: Default::default(),
            price_version: data.price,
        },
        evidence: None,
        meta: EventMeta {
            payload: sealed_body(data, p),
            ..EventMeta::default()
        },
        free_quota: None,
    })
}

/// admit → dispatch → upstream delay → settle; the latency runs from the admit call to the
/// return of the settle commit.
async fn billed_request(
    repo: &PgBillingRepo,
    owner: InstanceId,
    data: &Dataset,
    p: &Plan,
) -> Result<u64, String> {
    let batch = admission(data, p)?;
    let started = Instant::now();
    let admitted = repo.admit(batch).await.map_err(|e| format!("admit: {e}"))?;
    let op = admitted
        .ops
        .first()
        .ok_or("admit returned no operation")?
        .id;
    let dispatched = repo
        .dispatch(&[op], owner)
        .await
        .map_err(|e| format!("dispatch: {e}"))?;
    tokio::time::sleep(if p.stream {
        STREAM_DELAY
    } else {
        NON_STREAM_DELAY
    })
    .await;
    let item = settlement(data, p, op)?;
    repo.settle(SettlementBatch {
        effects: Vec::new(),
        release: Vec::new(),
        lease: Some(dispatched.lease),
        items: vec![item],
    })
    .await
    .map_err(|e| format!("settle: {e}"))?;
    Ok(u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX))
}

/// One simulated gateway instance.
#[derive(Debug, Clone)]
struct Instance {
    pools: Arc<PgPools>,
    repo: PgBillingRepo,
    owner: InstanceId,
}

async fn open_instances(url: &str, s: &Settings) -> Result<Vec<Instance>, BenchError> {
    let mut instances = Vec::with_capacity(s.instances);
    for i in 0..s.instances {
        let sizes = PoolSizes {
            auth: 1,
            admission: s.pool_admission,
            admin: 1,
            jobs: 1,
            analytics: 1,
        };
        let name = format!("bench_hot_account-{i}");
        let pools = PgPools::connect(&pools_config(url, sizes, &name)).await?;
        let repo = PgBillingRepo::new(
            &pools,
            BillingConfig {
                lease_ttl: LEASE_TTL,
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        instances.push(Instance {
            pools: Arc::new(pools),
            repo,
            owner: InstanceId::new(Ulid::new()),
        });
    }
    Ok(instances)
}

// ---------------------------------------------------------------------------------------------
// Span observation (statement counts, lock hold times)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Txn {
    Admit,
    Dispatch,
    Settle,
}

impl Txn {
    fn of(span_name: &str) -> Option<Txn> {
        match span_name {
            "billing.admit_txn" => Some(Txn::Admit),
            "billing.dispatch_txn" => Some(Txn::Dispatch),
            "billing.settle_txn" => Some(Txn::Settle),
            _ => None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
struct Maxima {
    admit: u64,
    dispatch: u64,
    settle: u64,
}

impl Maxima {
    fn raise(&mut self, txn: Txn, value: u64) {
        let slot = match txn {
            Txn::Admit => &mut self.admit,
            Txn::Dispatch => &mut self.dispatch,
            Txn::Settle => &mut self.settle,
        };
        *slot = (*slot).max(value);
    }
}

/// A lock hold time of one admission or settlement.
#[derive(Debug, Clone, Copy)]
struct Held {
    phase: usize,
    hot: bool,
    txn: Txn,
    us: u64,
}

#[derive(Debug, Default)]
struct Observed {
    statements: Maxima,
    after_lock: Maxima,
    held: Vec<Held>,
}

type Shared = Arc<Mutex<Observed>>;

/// The `bench.request` span's tag, read back when a transaction span closes under it.
#[derive(Debug, Default, Clone, Copy)]
struct RequestTag {
    hot: bool,
    phase: usize,
}

#[derive(Debug, Default)]
struct TxnFields {
    statements: Option<u64>,
    after_lock: Option<u64>,
    lock_held_us: Option<u64>,
}

impl Visit for TxnFields {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "db.statements" => self.statements = Some(value),
            "db.statements_after_lock" => self.after_lock = Some(value),
            "db.lock_held_us" => self.lock_held_us = Some(value),
            _ => {}
        }
    }

    fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
}

impl Visit for RequestTag {
    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "hot" {
            self.hot = value;
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "phase" {
            self.phase = usize::try_from(value).unwrap_or(NOT_MEASURING);
        }
    }

    fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
}

/// Aggregates the billing transaction spans into [`Observed`].
struct ObserveLayer(Shared);

impl<S> Layer<S> for ObserveLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let name = attrs.metadata().name();
        if name == "bench.request" {
            let mut tag = RequestTag::default();
            attrs.record(&mut tag);
            span.extensions_mut().insert(tag);
        } else if Txn::of(name).is_some() {
            let mut fields = TxnFields::default();
            attrs.record(&mut fields);
            span.extensions_mut().insert(fields);
        }
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id)
            && let Some(fields) = span.extensions_mut().get_mut::<TxnFields>()
        {
            values.record(fields);
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(&id) else { return };
        let Some(txn) = Txn::of(span.name()) else {
            return;
        };
        let Some(fields) = span.extensions_mut().remove::<TxnFields>() else {
            return;
        };
        let tag = span
            .parent()
            .and_then(|parent| parent.extensions().get::<RequestTag>().copied());
        let mut observed = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        observed
            .statements
            .raise(txn, fields.statements.unwrap_or(0));
        observed
            .after_lock
            .raise(txn, fields.after_lock.unwrap_or(0));
        if let (Some(us), Some(tag)) = (fields.lock_held_us, tag) {
            observed.held.push(Held {
                phase: tag.phase,
                hot: tag.hot,
                txn,
                us,
            });
        }
    }
}

fn install_observer() -> Result<Shared, BenchError> {
    let shared = Shared::default();
    let targets = Targets::new()
        .with_target("litellm_infra_postgres::billing", Level::INFO)
        .with_target("bench_hot_account", Level::INFO);
    let subscriber =
        Registry::default().with(ObserveLayer(Arc::clone(&shared)).with_filter(targets));
    tracing::subscriber::set_global_default(subscriber)?;
    Ok(shared)
}

// ---------------------------------------------------------------------------------------------
// Lock-wait sampling (account rows vs `spend_rollups` rows)
// ---------------------------------------------------------------------------------------------

/// Backends of the database waiting on a heavyweight lock at one sampling instant, classified
/// by the statement they wait in: settlement S3 (the `spend_rollups` upsert), the account
/// statements (admission S2/S3, settlement S2), or anything else.
#[derive(Debug, Clone, Copy)]
struct WaitSample {
    phase: usize,
    rollup: i64,
    account: i64,
    other: i64,
}

async fn sample_lock_waits(
    pool: PgPool,
    phase: Arc<AtomicUsize>,
    mut stop: watch::Receiver<bool>,
) -> Result<Vec<WaitSample>, BenchError> {
    let mut tick = tokio::time::interval(WAIT_SAMPLE_INTERVAL);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut samples = Vec::new();
    loop {
        tokio::select! {
            _ = stop.changed() => break,
            _ = tick.tick() => {}
        }
        let current = phase.load(Ordering::Relaxed);
        if current == NOT_MEASURING {
            continue;
        }
        let row = sqlx::query!(
            r#"SELECT count(*) FILTER (WHERE query LIKE '%spend_rollups%') AS "rollup!",
                      count(*) FILTER (WHERE query NOT LIKE '%spend_rollups%'
                                         AND query LIKE '%budget_accounts%') AS "account!",
                      count(*) FILTER (WHERE query NOT LIKE '%spend_rollups%'
                                         AND query NOT LIKE '%budget_accounts%') AS "other!"
                 FROM pg_stat_activity
                WHERE datname = current_database() AND wait_event_type = 'Lock'"#
        )
        .fetch_one(&pool)
        .await?;
        samples.push(WaitSample {
            phase: current,
            rollup: row.rollup,
            account: row.account,
            other: row.other,
        });
    }
    pool.close().await;
    Ok(samples)
}

// ---------------------------------------------------------------------------------------------
// Load generation
// ---------------------------------------------------------------------------------------------

/// Arrivals of one phase: counted when scheduled, dropped when the in-flight cap is reached.
#[derive(Debug, Default, Clone, Copy)]
struct Arrivals {
    hot: u64,
    background: u64,
    dropped: u64,
}

/// The arrival schedule of one constant-rate stream: arrival `k` is due `k / rate` after the
/// phase start.
#[derive(Debug, Clone, Copy)]
struct Clock {
    rate: u32,
    count: u64,
}

impl Clock {
    fn new(rate: u32) -> Clock {
        Clock { rate, count: 0 }
    }

    fn next(&self, start: Instant) -> Option<Instant> {
        (self.rate > 0).then(|| {
            let nanos = self.count.saturating_mul(1_000_000_000) / u64::from(self.rate);
            start + Duration::from_nanos(nanos)
        })
    }
}

/// The state of one run's load generator.
struct Generator<'a> {
    settings: &'a Settings,
    data: Arc<Dataset>,
    instances: &'a [Instance],
    rng: StdRng,
    set: JoinSet<Sample>,
    done: Vec<Sample>,
    arrivals: Vec<Arrivals>,
    next_instance: usize,
    /// Stream flags of the last hot and background arrival (stream and non-stream alternate).
    stream_hot: bool,
    stream_background: bool,
}

impl Generator<'_> {
    /// Offers `phase` for its duration from `start` (open loop: each arrival is spawned at its
    /// scheduled time, late arrivals immediately), and returns the phase's end.
    async fn drive(
        &mut self,
        index: usize,
        phase: &Phase,
        start: Instant,
    ) -> Result<Instant, BenchError> {
        self.arrivals.push(Arrivals::default());
        let end = start + phase.duration;
        let mut hot = Clock::new(phase.hot_rps);
        let mut background = Clock::new(phase.background_rps);
        loop {
            let h = hot.next(start).filter(|at| *at < end);
            let b = background.next(start).filter(|at| *at < end);
            let (is_hot, at) = match (h, b) {
                (Some(h), Some(b)) if h <= b => (true, h),
                (Some(h), None) => (true, h),
                (_, Some(b)) => (false, b),
                (None, None) => break,
            };
            tokio::time::sleep_until(at).await;
            if is_hot {
                hot.count += 1;
            } else {
                background.count += 1;
            }
            self.arrive(index, is_hot)?;
        }
        tokio::time::sleep_until(end).await;
        Ok(end)
    }

    fn arrive(&mut self, phase: usize, hot: bool) -> Result<(), BenchError> {
        self.collect_finished()?;
        let arrivals = self
            .arrivals
            .get_mut(phase)
            .ok_or_else(|| BenchError::Config("phase out of range".to_owned()))?;
        if hot {
            arrivals.hot += 1;
        } else {
            arrivals.background += 1;
        }
        if self.set.len() >= self.settings.in_flight_cap() {
            arrivals.dropped += 1;
            return Ok(());
        }
        let plan = self.plan(phase, hot);
        let instance = self
            .instances
            .get(plan.instance)
            .cloned()
            .ok_or_else(|| BenchError::Config("instance out of range".to_owned()))?;
        let data = Arc::clone(&self.data);
        let span = tracing::info_span!("bench.request", hot, phase = phase as u64);
        self.set.spawn(
            async move {
                let outcome = billed_request(&instance.repo, instance.owner, &data, &plan).await;
                Sample { plan, outcome }
            }
            .instrument(span),
        );
        Ok(())
    }

    fn plan(&mut self, phase: usize, hot: bool) -> Plan {
        let instance = self.next_instance % self.settings.instances;
        self.next_instance = self.next_instance.wrapping_add(1);
        let flag = if hot {
            &mut self.stream_hot
        } else {
            &mut self.stream_background
        };
        *flag = !*flag;
        let stream = *flag;
        let org = if hot {
            0
        } else {
            self.data.background_org(&mut self.rng)
        };
        Plan {
            phase,
            instance,
            hot,
            stream,
            org,
            team: self.rng.gen_range(0..TEAMS_PER_ORG),
            key: self.rng.gen_range(0..KEYS_PER_TEAM),
            group: self.rng.gen_range(0..MODEL_GROUPS),
            deployment: self.rng.gen_range(0..DEPLOYMENTS_PER_GROUP),
        }
    }

    fn collect_finished(&mut self) -> Result<(), BenchError> {
        while let Some(joined) = self.set.try_join_next() {
            self.done.push(joined?);
        }
        Ok(())
    }

    /// Waits for the requests still in flight, up to [`DRAIN_LIMIT`]; the rest are aborted
    /// and stay unfinished (offered, neither completed nor failed).
    async fn drain(&mut self) -> Result<u64, BenchError> {
        let deadline = Instant::now() + DRAIN_LIMIT;
        while !self.set.is_empty() {
            match tokio::time::timeout_at(deadline, self.set.join_next()).await {
                Ok(Some(joined)) => self.done.push(joined?),
                Ok(None) => break,
                Err(_) => {
                    let unfinished = self.set.len() as u64;
                    self.set.abort_all();
                    return Ok(unfinished);
                }
            }
        }
        Ok(0)
    }
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

/// Nearest-rank quantiles (the value at rank `ceil(q·N)`) in milliseconds; a failed or
/// unfinished request is an infinite latency (adr_007 §5).
#[derive(Debug, Clone, Copy, Serialize)]
struct Quantiles {
    n: u64,
    p50: f64,
    p99: f64,
    max: f64,
}

impl Quantiles {
    /// `finite` in microseconds plus `infinite` failures.
    fn of(mut finite: Vec<u64>, infinite: u64) -> Quantiles {
        finite.sort_unstable();
        let n = finite.len() as u64 + infinite;
        let at = |pct: u64| -> f64 {
            let rank = (pct * n).div_ceil(100).max(1);
            match usize::try_from(rank - 1).ok().and_then(|i| finite.get(i)) {
                Some(us) => *us as f64 / 1000.0,
                None if n == 0 => 0.0,
                None => f64::INFINITY,
            }
        };
        Quantiles {
            n,
            p50: at(50),
            p99: at(99),
            max: at(100),
        }
    }
}

#[derive(Debug, Serialize)]
struct Latency {
    hot: Quantiles,
    background: Quantiles,
}

#[derive(Debug, Serialize)]
struct LockHeld {
    admit_hot: Quantiles,
    settle_hot: Quantiles,
    admit_background: Quantiles,
    settle_background: Quantiles,
}

/// Sampled lock waits of one phase; `*_waiters` sum the waiting backends over all samples, so
/// `estimated_*_wait_ms = *_waiters × interval_ms` estimates the total time spent waiting.
#[derive(Debug, Default, Serialize)]
struct LockWaits {
    samples: u64,
    interval_ms: u64,
    account_waiters: i64,
    rollup_waiters: i64,
    other_waiters: i64,
    max_account_waiters: i64,
    max_rollup_waiters: i64,
    estimated_account_wait_ms: i64,
    estimated_rollup_wait_ms: i64,
}

impl LockWaits {
    fn of(samples: &[WaitSample], phase: usize) -> LockWaits {
        let interval_ms = u64::try_from(WAIT_SAMPLE_INTERVAL.as_millis()).unwrap_or(u64::MAX);
        let mut w = LockWaits {
            interval_ms,
            ..LockWaits::default()
        };
        for s in samples.iter().filter(|s| s.phase == phase) {
            w.samples += 1;
            w.account_waiters += s.account;
            w.rollup_waiters += s.rollup;
            w.other_waiters += s.other;
            w.max_account_waiters = w.max_account_waiters.max(s.account);
            w.max_rollup_waiters = w.max_rollup_waiters.max(s.rollup);
        }
        let ms = i64::try_from(interval_ms).unwrap_or(i64::MAX);
        w.estimated_account_wait_ms = w.account_waiters.saturating_mul(ms);
        w.estimated_rollup_wait_ms = w.rollup_waiters.saturating_mul(ms);
        w
    }
}

#[derive(Debug, Serialize)]
struct PhaseReport {
    label: String,
    hot_rate_rps: u32,
    background_rate_rps: u32,
    duration_s: f64,
    offered_hot: u64,
    offered_background: u64,
    dropped: u64,
    completed_hot: u64,
    completed_background: u64,
    errors_hot: u64,
    errors_background: u64,
    /// Completed hot requests / hot arrivals.
    hot_completion_ratio: f64,
    /// Failed hot requests / hot arrivals.
    hot_error_ratio: f64,
    /// Failed requests / all arrivals.
    error_ratio: f64,
    achieved_hot_rps: f64,
    achieved_total_rps: f64,
    /// adr_007 G3 ladder condition: completion ≥ 0.99, hot error ratio ≤ 0.01%, nothing dropped.
    rate_held: bool,
    latency_ms: Latency,
    lock_held_ms: LockHeld,
    lock_waits: LockWaits,
}

/// Counts of finished requests by organization class.
#[derive(Debug, Default)]
struct Finished {
    ok_hot: Vec<u64>,
    ok_background: Vec<u64>,
    errors_hot: u64,
    errors_background: u64,
}

impl Finished {
    fn of(samples: &[Sample], phase: usize) -> Finished {
        let mut f = Finished::default();
        for s in samples.iter().filter(|s| s.plan.phase == phase) {
            match (&s.outcome, s.plan.hot) {
                (Ok(us), true) => f.ok_hot.push(*us),
                (Ok(us), false) => f.ok_background.push(*us),
                (Err(_), true) => f.errors_hot += 1,
                (Err(_), false) => f.errors_background += 1,
            }
        }
        f
    }
}

fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

fn held(held: &[Held], phase: usize, hot: bool, txn: Txn) -> Quantiles {
    let us = held
        .iter()
        .filter(|h| h.phase == phase && h.hot == hot && h.txn == txn)
        .map(|h| h.us)
        .collect();
    Quantiles::of(us, 0)
}

struct RunData<'a> {
    samples: &'a [Sample],
    arrivals: &'a [Arrivals],
    held: &'a [Held],
    waits: &'a [WaitSample],
}

impl PhaseReport {
    fn of(d: &RunData<'_>, index: usize, phase: &Phase) -> PhaseReport {
        let a = d.arrivals.get(index).copied().unwrap_or_default();
        let f = Finished::of(d.samples, index);
        let (ok_hot, ok_bg) = (f.ok_hot.len() as u64, f.ok_background.len() as u64);
        let unfinished_hot = a.hot.saturating_sub(ok_hot + f.errors_hot);
        let unfinished_bg = a.background.saturating_sub(ok_bg + f.errors_background);
        let secs = phase.duration.as_secs_f64();
        let completion = ratio(ok_hot, a.hot);
        let hot_errors = ratio(f.errors_hot, a.hot);
        PhaseReport {
            label: phase.label.clone(),
            hot_rate_rps: phase.hot_rps,
            background_rate_rps: phase.background_rps,
            duration_s: secs,
            offered_hot: a.hot,
            offered_background: a.background,
            dropped: a.dropped,
            completed_hot: ok_hot,
            completed_background: ok_bg,
            errors_hot: f.errors_hot,
            errors_background: f.errors_background,
            hot_completion_ratio: completion,
            hot_error_ratio: hot_errors,
            error_ratio: ratio(f.errors_hot + f.errors_background, a.hot + a.background),
            achieved_hot_rps: ok_hot as f64 / secs,
            achieved_total_rps: (ok_hot + ok_bg) as f64 / secs,
            rate_held: completion >= MIN_COMPLETION
                && hot_errors <= MAX_ERROR_RATIO
                && a.dropped == 0,
            latency_ms: Latency {
                hot: Quantiles::of(f.ok_hot, f.errors_hot + unfinished_hot),
                background: Quantiles::of(f.ok_background, f.errors_background + unfinished_bg),
            },
            lock_held_ms: LockHeld {
                admit_hot: held(d.held, index, true, Txn::Admit),
                settle_hot: held(d.held, index, true, Txn::Settle),
                admit_background: held(d.held, index, false, Txn::Admit),
                settle_background: held(d.held, index, false, Txn::Settle),
            },
            lock_waits: LockWaits::of(d.waits, index),
        }
    }
}

#[derive(Debug, Serialize)]
struct RunReport {
    run: u32,
    /// Arrivals were dropped (in-flight cap) or requests did not finish: the run failed.
    failed: bool,
    unfinished: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_error: Option<String>,
    /// Ladder only: the highest rate of the consecutive held steps from the start.
    #[serde(skip_serializing_if = "Option::is_none")]
    theta_hot_rps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    efficiency: Option<f64>,
    phases: Vec<PhaseReport>,
}

#[derive(Debug, Serialize)]
struct Config {
    instances: usize,
    pool_admission: u32,
    hot_rate: String,
    background_rate_per_instance: u32,
    warmup_s: f64,
    window_s: f64,
    content: &'static str,
    runs: u32,
    in_flight_cap: usize,
}

#[derive(Debug, Serialize)]
struct Report {
    environment: &'static str,
    mode: &'static str,
    git_sha: String,
    theta_max_rps: f64,
    h_adm_ms: f64,
    h_set_ms: f64,
    /// Totals over the measured phases of every run.
    completed: u64,
    errors: u64,
    dropped: u64,
    max_statements: Maxima,
    max_statements_after_lock: Maxima,
    calibration: Calibration,
    #[serde(skip_serializing_if = "Option::is_none")]
    attestation: Option<Attestation>,
    config: Config,
    runs: Vec<RunReport>,
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

struct Bench {
    cli: Cli,
    settings: Settings,
    calibration: Calibration,
    attestation: Option<Attestation>,
    observed: Shared,
}

impl Bench {
    async fn run(&self, run: u32) -> Result<RunReport, BenchError> {
        rebuild_database(&self.cli.direct_url).await?;
        let price = activate_catalog(&self.cli.direct_url).await?;
        let data = Arc::new(Dataset::generate(price, self.settings.content));
        let direct = direct_pool(&self.cli.direct_url).await?;
        seed_tenants(&direct, &data).await?;
        let instances = open_instances(&self.cli.pg_url, &self.settings).await?;
        let phase = Arc::new(AtomicUsize::new(NOT_MEASURING));
        let (stop, stopped) = watch::channel(false);
        let sampler = tokio::spawn(sample_lock_waits(direct, Arc::clone(&phase), stopped));
        let mut generator = Generator {
            settings: &self.settings,
            data,
            instances: &instances,
            rng: StdRng::seed_from_u64(u64::from(run)),
            set: JoinSet::new(),
            done: Vec::new(),
            arrivals: Vec::new(),
            next_instance: 0,
            stream_hot: false,
            stream_background: false,
        };
        let phases = self.offer(&mut generator, &phase).await?;
        let unfinished = generator.drain().await?;
        phase.store(NOT_MEASURING, Ordering::Relaxed);
        stop.send_replace(true);
        let waits = sampler.await??;
        for instance in &instances {
            instance.pools.close().await?;
        }
        let held = std::mem::take(
            &mut self
                .observed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .held,
        );
        let data = RunData {
            samples: &generator.done,
            arrivals: &generator.arrivals,
            held: &held,
            waits: &waits,
        };
        self.write_raw(run, &phases, &data)?;
        Ok(self.run_report(run, unfinished, &phases, &data))
    }

    /// Offers every phase back to back; the ladder appends the next step while the previous
    /// step held its rate (judged when the next step ends, so its requests have finished).
    async fn offer(
        &self,
        g: &mut Generator<'_>,
        current: &AtomicUsize,
    ) -> Result<Vec<Phase>, BenchError> {
        let mut phases = self.settings.initial_phases();
        let mut at = Instant::now();
        let mut index = 0;
        while let Some(phase) = phases.get(index).cloned() {
            current.store(
                if phase.measured { index } else { NOT_MEASURING },
                Ordering::Relaxed,
            );
            at = g.drive(index, &phase, at).await?;
            if self.settings.mode == Mode::Step && phase.measured {
                g.collect_finished()?;
                if Bench::previous_step_held(g, &phases, index) {
                    phases.push(
                        self.settings
                            .step(phase.hot_rps.saturating_add(LADDER_INCREMENT)),
                    );
                }
            }
            index += 1;
        }
        Ok(phases)
    }

    /// Whether the phase before `index` held its rate (true when it is not a ladder step).
    fn previous_step_held(g: &Generator<'_>, phases: &[Phase], index: usize) -> bool {
        let Some(previous) = index.checked_sub(1) else {
            return true;
        };
        let Some(phase) = phases.get(previous).filter(|p| p.measured) else {
            return true;
        };
        let data = RunData {
            samples: &g.done,
            arrivals: &g.arrivals,
            held: &[],
            waits: &[],
        };
        PhaseReport::of(&data, previous, phase).rate_held
    }

    fn run_report(
        &self,
        run: u32,
        unfinished: u64,
        phases: &[Phase],
        d: &RunData<'_>,
    ) -> RunReport {
        let reports: Vec<PhaseReport> = phases
            .iter()
            .enumerate()
            .filter(|(_, p)| p.measured)
            .map(|(i, p)| PhaseReport::of(d, i, p))
            .collect();
        let theta_hot = (self.settings.mode == Mode::Step).then(|| {
            reports
                .iter()
                .take_while(|r| r.rate_held)
                .last()
                .map_or(0, |r| r.hot_rate_rps)
        });
        let dropped: u64 = d.arrivals.iter().map(|a| a.dropped).sum();
        RunReport {
            run,
            failed: dropped > 0 || unfinished > 0,
            unfinished,
            first_error: d
                .samples
                .iter()
                .find_map(|s| s.outcome.as_ref().err().cloned()),
            theta_hot_rps: theta_hot,
            efficiency: theta_hot.map(|t| f64::from(t) / self.calibration.theta_max_rps()),
            phases: reports,
        }
    }

    /// Raw per-request latencies, lock hold times and lock-wait samples of the run (TSV).
    fn write_raw(&self, run: u32, phases: &[Phase], d: &RunData<'_>) -> Result<(), BenchError> {
        let label = |i: usize| phases.get(i).map_or("?", |p| p.label.as_str());
        let mut requests = String::from("phase\thot\tstream\tinstance\tlatency_us\terror\n");
        for s in d.samples {
            let (us, err) = match &s.outcome {
                Ok(us) => (us.to_string(), String::new()),
                Err(e) => ("inf".to_owned(), e.replace(['\t', '\n'], " ")),
            };
            let p = &s.plan;
            requests.push_str(&format!(
                "{}\t{}\t{}\t{}\t{us}\t{err}\n",
                label(p.phase),
                p.hot,
                p.stream,
                p.instance
            ));
        }
        let mut locks = String::from("phase\thot\ttxn\tlock_held_us\n");
        for h in d.held {
            locks.push_str(&format!(
                "{}\t{}\t{:?}\t{}\n",
                label(h.phase),
                h.hot,
                h.txn,
                h.us
            ));
        }
        let mut waits = String::from("phase\taccount\trollup\tother\n");
        for w in d.waits {
            waits.push_str(&format!(
                "{}\t{}\t{}\t{}\n",
                label(w.phase),
                w.account,
                w.rollup,
                w.other
            ));
        }
        let dir = &self.cli.out;
        std::fs::write(dir.join(format!("run-{run}-requests.tsv")), requests)?;
        std::fs::write(dir.join(format!("run-{run}-lock-held.tsv")), locks)?;
        std::fs::write(dir.join(format!("run-{run}-lock-waits.tsv")), waits)?;
        Ok(())
    }

    fn report(&self, runs: Vec<RunReport>) -> Result<Report, BenchError> {
        let observed = self.observed.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &self.settings;
        let sum = |f: fn(&PhaseReport) -> u64| -> u64 {
            runs.iter().flat_map(|r| &r.phases).map(f).sum()
        };
        let conforming = s.mode != Mode::Smoke
            && self.attestation.is_some()
            && self.calibration.within_envelope();
        Ok(Report {
            environment: if conforming {
                "conforming"
            } else {
                "non_conforming"
            },
            mode: s.mode.name(),
            git_sha: git_sha()?,
            theta_max_rps: self.calibration.theta_max_rps(),
            h_adm_ms: self.calibration.h_adm_ms(),
            h_set_ms: self.calibration.h_set_ms(),
            completed: sum(|p| p.completed_hot + p.completed_background),
            errors: sum(|p| p.errors_hot + p.errors_background),
            dropped: sum(|p| p.dropped),
            max_statements: observed.statements,
            max_statements_after_lock: observed.after_lock,
            calibration: self.calibration,
            attestation: self.attestation.clone(),
            config: Config {
                instances: s.instances,
                pool_admission: s.pool_admission,
                hot_rate: match s.mode {
                    Mode::Smoke => SMOKE_HOT_RATE.to_string(),
                    Mode::Fixed(rate) => rate.to_string(),
                    Mode::Step => "step".to_owned(),
                },
                background_rate_per_instance: s.background_per_instance,
                content: s.content.name(),
                warmup_s: s.warmup.as_secs_f64(),
                window_s: s.window.as_secs_f64(),
                runs: s.runs,
                in_flight_cap: s.in_flight_cap(),
            },
            runs,
        })
    }
}

/// `git rev-parse HEAD` of the workspace, suffixed `-dirty` when the tree has changes.
fn git_sha() -> Result<String, BenchError> {
    let git = |args: &[&str]| -> Result<String, BenchError> {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(workspace_root())
            .args(args)
            .output()?;
        if !out.status.success() {
            return Err(BenchError::Config(format!("git {} failed", args.join(" "))));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    let sha = git(&["rev-parse", "HEAD"])?;
    let dirty = !git(&["status", "--porcelain"])?.is_empty();
    Ok(if dirty { format!("{sha}-dirty") } else { sha })
}

async fn bench(cli: Cli) -> Result<(), BenchError> {
    let settings = Settings::of(&cli)?;
    let calibration = Calibration::load(&cli.calibration)?;
    let attestation = cli
        .environment_attestation
        .as_deref()
        .map(Attestation::load)
        .transpose()?;
    std::fs::create_dir_all(&cli.out)?;
    let observed = install_observer()?;
    let bench = Bench {
        cli,
        settings,
        calibration,
        attestation,
        observed,
    };
    let mut runs = Vec::new();
    for run in 1..=bench.settings.runs {
        let report = bench.run(run).await?;
        eprintln!(
            "bench_hot_account: run {run} done (failed = {}, theta_hot = {:?})",
            report.failed, report.theta_hot_rps
        );
        runs.push(report);
    }
    let report = bench.report(runs)?;
    std::fs::write(bench.cli.out.join("report.toml"), toml::to_string(&report)?)?;
    eprintln!(
        "bench_hot_account: environment = {}, completed = {}, errors = {}, dropped = {}",
        report.environment, report.completed, report.errors, report.dropped
    );
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match bench(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bench_hot_account: {e}");
            ExitCode::FAILURE
        }
    }
}
