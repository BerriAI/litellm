//! `bench_sql_checks seed-async-jobs` (adr_007 G5): `count` running batch jobs due now, spread
//! over every organization of a seeded benchmark database. Each job takes the production path:
//! the operation is admitted and dispatched through `PgBillingRepo`, the provider job reference is
//! sealed under the team data key of the real key ring, and `PgBillingRepo::accept_async` hands
//! the operation and the job over in one transaction. The KEK comes from the bench configuration
//! file, never from the environment.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::jobs::async_jobs::job_aad;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, InstanceId, ModelGroupId, OrgId, RequestId, TeamId, UserId,
};
use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::responses::Owner;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::from_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::async_jobs::NewAsyncJob;
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingRepo, OperationKey, OperationSpec, PeriodAnchor,
};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::responses::SealedBytes;
use litellm_ports::secrets::{Envelope, KekId, KekStore, TeamDekRepo};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::Deserialize;
use ulid::Ulid;
use url::Url;
use xtask::bench_outbox::{TargetPolicy, check_target};

use crate::SupportError;
use crate::sql_checks::parse_policy;
use crate::tenant::{GroupPolicy, ModelFixture};

pub const SEED_JOBS_USAGE: &str = "usage: bench_sql_checks seed-async-jobs --db-url <url> --count <n> \
     --bench-config <toml> --upstream-url <url> [--policy bench|owned-test-case]";

/// Jobs admitted and handed over at the same time.
const CONCURRENCY: usize = 16;
/// Admission bound of one job's operation, in dollars.
const BOUND_CENTS: i64 = 1;
const LEASE_TTL: Duration = Duration::from_secs(600);
const JOB_DEADLINE: SignedDuration = SignedDuration::from_hours(48);
const POOL_TIMEOUT: Duration = Duration::from_secs(60);
const GROUP_NAME: &str = "bench-async";
/// The reference the mock upstream is asked for; the mock ignores its value.
const PROVIDER_REFERENCE: &[u8] = b"batch_bench";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KekConfig {
    id: String,
    /// Base64 (standard alphabet) of 32 bytes.
    material: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchConfig {
    kek: KekConfig,
}

/// Parsed command line of `seed-async-jobs`. Holds a database URL, so no `Debug`.
#[derive(Clone)]
pub struct SeedJobsArgs {
    pub db_url: Url,
    pub count: u64,
    pub bench_config: PathBuf,
    pub upstream_url: Url,
    pub policy: TargetPolicy,
}

impl SeedJobsArgs {
    /// Parses the flags after the subcommand name.
    pub fn parse(flags: &[String]) -> Result<SeedJobsArgs, SupportError> {
        let usage = || SupportError::Fixture(SEED_JOBS_USAGE.to_owned());
        let (mut db_url, mut count, mut config, mut upstream) = (None, None, None, None);
        let mut policy = TargetPolicy::BenchDatabase;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(usage)?;
            match flag.as_str() {
                "--db-url" => db_url = Some(Url::parse(value)?),
                "--count" => count = Some(value.parse().map_err(|_| usage())?),
                "--bench-config" => config = Some(PathBuf::from(value)),
                "--upstream-url" => upstream = Some(Url::parse(value)?),
                "--policy" => policy = parse_policy(value).ok_or_else(usage)?,
                _ => return Err(usage()),
            }
        }
        Ok(SeedJobsArgs {
            db_url: db_url.ok_or_else(usage)?,
            count: count.filter(|count| *count > 0).ok_or_else(usage)?,
            bench_config: config.ok_or_else(usage)?,
            upstream_url: upstream.ok_or_else(usage)?,
            policy,
        })
    }
}

/// What a seeding run created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedJobsReport {
    pub jobs: u64,
    pub organizations: u64,
}

impl SeedJobsReport {
    pub fn to_toml(self) -> String {
        format!(
            "jobs = {}\norganizations = {}\n",
            self.jobs, self.organizations
        )
    }
}

fn fixture(what: &str, error: impl std::fmt::Display) -> SupportError {
    SupportError::Fixture(format!("{what}: {error}"))
}

type DataKey = <KeyRing as Envelope>::DataKey;

/// One organization's first team and key, with the team's data key.
struct Tenant {
    org: Ulid,
    team: Ulid,
    key: Ulid,
    user: Ulid,
    dek: Arc<DataKey>,
}

fn load_config(path: &PathBuf) -> Result<BenchConfig, SupportError> {
    let text = std::fs::read_to_string(path)?;
    toml::from_str(&text).map_err(|error| fixture("bench configuration", error))
}

async fn tenants(
    pools: &PgPools,
    ring: &KeyRing,
    kek: &KekId,
) -> Result<Vec<Tenant>, SupportError> {
    let rows = sqlx::query!(
        r#"SELECT DISTINCT ON (org_id)
                  org_id AS "org_id!", team_id AS "team_id!", id AS "key_id!", owner_user_id
             FROM api_keys WHERE state = 'active' AND team_id IS NOT NULL
            ORDER BY org_id, id"#
    )
    .fetch_all(pools.admin())
    .await?;
    if rows.is_empty() {
        return Err(SupportError::Fixture(
            "the database has no organization; run bench_seed first".to_owned(),
        ));
    }
    let deks = PgTeamDekRepo::new(pools);
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let user = row
            .owner_user_id
            .ok_or_else(|| SupportError::Fixture("a seeded key has no owner user".to_owned()))?;
        let team = from_uuid(row.team_id);
        let stored = deks
            .get_or_create(TeamId::new(team), kek, || ring.new_wrapped_data_key(kek))
            .await
            .map_err(|error| fixture("team data key", error))?;
        let dek = ring
            .unwrap_data_key(&stored.kek_id, &stored.wrapped_dek)
            .map_err(|error| fixture("team data key", error))?;
        out.push(Tenant {
            org: from_uuid(row.org_id),
            team,
            key: from_uuid(row.key_id),
            user: from_uuid(user),
            dek: Arc::new(dek),
        });
    }
    Ok(out)
}

/// A one-operation batch of a new request, reserving one cent with no budget scope.
pub fn admission_batch(
    org: Ulid,
    team: Ulid,
    key: Ulid,
    group: ModelGroupId,
    price: PriceVersion,
) -> AdmissionBatch {
    let request = RequestId::from_ulid(Ulid::new());
    AdmissionBatch {
        effects: Vec::new(),
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: Attribution {
            org: OrgId::new(org),
            team: TeamId::new(team),
            project: None,
            key: Some(ApiKeyId::new(key)),
            user: None,
            membership: None,
            end_user: None,
            tags: Vec::new(),
        },
        budgets: Vec::new(),
        ops: vec![OperationSpec {
            priced_at: Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(group),
            deployment: None,
            provider: Some("openai".to_owned()),
            captured_model: None,
            parent_resource: None,
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: Money::new(Decimal::new(BOUND_CENTS, 2)),
                units: std::collections::BTreeMap::new(),
                price_version: price,
            },
        }],
    }
}

struct Shared<'a> {
    repo: &'a PgBillingRepo,
    ring: &'a KeyRing,
    group: ModelGroupId,
    deployment: litellm_domain::ids::DeploymentId,
    price: PriceVersion,
}

/// Admits, dispatches and hands over the job number `index`.
async fn seed_one(
    shared: &Shared<'_>,
    tenants: &[Tenant],
    index: usize,
) -> Result<(), SupportError> {
    let tenant = tenants
        .get(index % tenants.len().max(1))
        .ok_or_else(|| SupportError::Fixture("no tenant to seed a job for".to_owned()))?;
    let admitted = shared
        .repo
        .admit(admission_batch(
            tenant.org,
            tenant.team,
            tenant.key,
            shared.group,
            shared.price,
        ))
        .await
        .map_err(|error| fixture("admission", error))?;
    let op = admitted
        .ops
        .first()
        .ok_or_else(|| SupportError::Fixture("admission returned no operation".to_owned()))?
        .id;
    let lease = shared
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .map_err(|error| fixture("dispatch", error))?
        .lease;
    let job = ManagedId::generate("batch", Ulid::new())
        .map_err(|_| SupportError::Fixture("a job id could not be generated".to_owned()))?;
    let sealed = shared
        .ring
        .seal_with_data_key(&tenant.dek, &job_aad(&job), PROVIDER_REFERENCE)
        .map_err(|error| fixture("sealing the provider reference", error))?;
    let deadline = Timestamp::now()
        .checked_add(JOB_DEADLINE)
        .map_err(|error| fixture("job deadline", error))?;
    let new = NewAsyncJob {
        job,
        internal_id: Ulid::new(),
        kind: JobKind::Batch,
        owner: Owner {
            org: OrgId::new(tenant.org),
            team: TeamId::new(tenant.team),
            user: Some(UserId::new(tenant.user)),
            service_account: None,
        },
        key: ApiKeyId::new(tenant.key),
        deployment: shared.deployment,
        placement: vec![shared.group],
        metadata: serde_json::json!({}),
        provider_job_ref: SealedBytes::new(sealed),
        parent: None,
        binding: None,
        deadline_at: deadline,
        first_poll_in: Duration::ZERO,
    };
    shared
        .repo
        .accept_async(op, new, lease)
        .await
        .map_err(|error| fixture("accept_async", error))?;
    Ok(())
}

async fn activate_catalog(pools: &PgPools) -> Result<PriceVersion, SupportError> {
    let doc =
        parse_document(EMBEDDED_PRICE_CATALOG).map_err(|error| fixture("price catalog", error))?;
    let outcome = PgCatalogStore::new(pools, Arc::new(UlidGen))
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc, &[])
        .await
        .map_err(|error| fixture("price catalog", error))?;
    Ok(PriceVersion {
        catalog: CatalogVersionId::new(outcome.id.ulid()),
        overrides: OverridesRevision(0),
    })
}

/// Seeds the jobs; the target must pass the policy check and already hold the benchmark tenants.
pub async fn run_seed_jobs(args: &SeedJobsArgs) -> Result<SeedJobsReport, SupportError> {
    check_target(&args.db_url, args.policy)?;
    let config = load_config(&args.bench_config)?;
    let kek = KekId(config.kek.id);
    let ring = KeyRing::from_material(kek.clone(), SecretValue::new(config.kek.material))
        .map_err(|error| fixture("bench KEK", error))?;
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(args.db_url.as_str()),
        read_replica_url: None,
        sizes: PoolSizes {
            auth: 1,
            admission: 8,
            admin: 2,
            jobs: 8,
            analytics: 1,
            logging: 1,
        },
        acquire_timeout: POOL_TIMEOUT,
        analytics_statement_timeout: POOL_TIMEOUT,
        admission_statement_timeout: POOL_TIMEOUT,
        application_name: "litellm-bench-seed-async-jobs".to_owned(),
        close_timeout: POOL_TIMEOUT,
    })
    .await
    .map_err(|error| fixture("connecting", error))?;
    let result = seed(&pools, &ring, &kek, args).await;
    let closed = pools.close().await;
    let report = result?;
    closed.map_err(|error| fixture("closing the pools", error))?;
    Ok(report)
}

async fn seed(
    pools: &PgPools,
    ring: &KeyRing,
    kek: &KekId,
    args: &SeedJobsArgs,
) -> Result<SeedJobsReport, SupportError> {
    PgKekStore::new(pools)
        .initialize(kek)
        .await
        .map_err(|error| fixture("kek state", error))?;
    let tenants = tenants(pools, ring, kek).await?;
    let price = activate_catalog(pools).await?;
    let pool = pools.admin().clone();
    let group = ModelFixture::group(
        &pool,
        None,
        GROUP_NAME,
        ModelGroupKind::Exact,
        &GroupPolicy::default(),
    )
    .await?;
    let deployment = ModelFixture::deployment(
        &pool,
        group,
        "openai",
        &Endpoint::Url {
            base_url: args.upstream_url.clone(),
        },
        "bench",
        &DeploymentParams::default(),
    )
    .await?;
    let repo = PgBillingRepo::new(
        pools,
        BillingConfig {
            lease_ttl: LEASE_TTL,
            accrual_lookback_days: 7,
        },
        Arc::new(UlidGen),
    );
    let shared = Shared {
        repo: &repo,
        ring,
        group,
        deployment,
        price,
    };
    let count = usize::try_from(args.count).map_err(|_| fixture("count", "too large"))?;
    let mut results = futures_util::stream::iter(0..count)
        .map(|index| seed_one(&shared, &tenants, index))
        .buffer_unordered(CONCURRENCY);
    while let Some(outcome) = results.next().await {
        outcome?;
    }
    Ok(SeedJobsReport {
        jobs: args.count,
        organizations: tenants.len() as u64,
    })
}
