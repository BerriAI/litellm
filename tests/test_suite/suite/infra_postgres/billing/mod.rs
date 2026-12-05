use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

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
    ApiKeyId, CatalogVersionId, DeploymentId, ModelGroupId, OperationId, OrgId, RequestId, TeamId,
};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingError, BillingRepo, BudgetScope, Lease, OperationKey,
    OperationSpec, PeriodAnchor, SettleItem, SettleOutcome, SettlementBatch,
};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_test_suite::pg::{TestDb, sqlstate, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::bounded;

mod admit;
mod async_jobs;
mod backlog_check;
mod concurrency;
mod effects;
mod metrics;
mod p8_events;
pub(crate) mod payload_txn;
mod schema;
mod session_accounts;
mod settle_and_arm;
mod transitions;

/// Lease length granted by the test repositories.
pub(crate) const LEASE_TTL: Duration = Duration::from_secs(600);

/// Activates the real embedded price catalog in `db` (P1 `upsert_embedded`) and returns its
/// `catalog_versions.id`, which every `billing_operations` row references.
pub(crate) async fn activate_embedded_catalog(db: &TestDb) -> Uuid {
    let pools = PgPools::connect(&pools_config(db, test_pool_sizes()))
        .await
        .unwrap();
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let outcome = PgCatalogStore::new(&pools, Arc::new(UlidGen))
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc, &[])
        .await
        .unwrap();
    pools.close().await.unwrap();
    to_uuid(outcome.id.ulid())
}

/// The `application_name` of the ledger's pools (the backends a case may terminate).
pub(crate) const LEDGER_APP: &str = "litellm-test-billing";

pub(crate) fn pools_config(db: &TestDb, sizes: PoolSizes) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes,
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: LEDGER_APP.to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

pub(crate) fn money(text: &str) -> Money {
    Money::new(Decimal::from_str(text).unwrap())
}

pub(crate) fn dec(text: &str) -> Decimal {
    Decimal::from_str(text).unwrap()
}

pub(crate) fn monthly(hard: &str) -> Budget {
    Budget {
        hard_limit: Some(money(hard)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

/// A repository over a fresh database with the real catalog active and one tenant.
pub(crate) struct Ledger {
    pub(crate) db: TestDb,
    pub(crate) pools: PgPools,
    pub(crate) pool: PgPool,
    pub(crate) repo: PgBillingRepo,
    pub(crate) price: PriceVersion,
    pub(crate) tenant: FixtureIds,
    pub(crate) group: ModelGroupId,
}

impl Ledger {
    /// `admission` is the admission pool size (concurrency cases contend through it).
    pub(crate) async fn open(case: &str, admission: u32) -> Ledger {
        Ledger::open_with(case, admission, Duration::from_secs(30)).await
    }

    /// As [`Ledger::open`], with the statement timeout of the admission pool.
    pub(crate) async fn open_with(
        case: &str,
        admission: u32,
        statement_timeout: Duration,
    ) -> Ledger {
        let db = TestDb::fresh(case).unwrap();
        let catalog = activate_embedded_catalog(&db).await;
        let pools = PgPools::connect(&PoolsConfig {
            admission_statement_timeout: statement_timeout,
            ..pools_config(
                &db,
                PoolSizes {
                    admission,
                    ..test_pool_sizes()
                },
            )
        })
        .await
        .unwrap();
        let pool = db.pool().await.unwrap();
        let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let repo = PgBillingRepo::new(
            &pools,
            BillingConfig {
                lease_ttl: LEASE_TTL,
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        Ledger {
            db,
            pools,
            pool,
            repo,
            price: PriceVersion {
                catalog: CatalogVersionId::new(from_uuid(catalog)),
                overrides: OverridesRevision(0),
            },
            tenant,
            group: ModelGroupId::new(Ulid::new()),
        }
    }

    pub(crate) async fn close(self) {
        self.pools.close().await.unwrap();
        self.pool.close().await;
        drop(self.db);
    }

    /// Further pools on the ledger's database (same `application_name`) that give up acquiring
    /// a connection after one second: the cases that close PostgreSQL see the failure within
    /// the case instead of after the default thirty-second wait. The caller closes them.
    pub(crate) async fn quick_pools(&self) -> PgPools {
        PgPools::connect(&PoolsConfig {
            acquire_timeout: Duration::from_secs(1),
            ..pools_config(&self.db, test_pool_sizes())
        })
        .await
        .unwrap()
    }

    pub(crate) fn attribution(&self, tenant: FixtureIds) -> Attribution {
        Attribution {
            org: OrgId::new(tenant.org),
            team: TeamId::new(tenant.team),
            project: None,
            key: Some(ApiKeyId::new(tenant.key)),
            user: None,
            membership: None,
            end_user: None,
            tags: Vec::new(),
        }
    }

    pub(crate) fn scope(&self, kind: ScopeKind) -> LimitScope {
        scope_of(self.tenant, kind)
    }

    /// The budget scope of the fixture tenant's `kind` entity, policy version 1.
    pub(crate) fn budget(&self, kind: ScopeKind, budget: Budget) -> BudgetScope {
        BudgetScope {
            scope: self.scope(kind),
            budget,
            policy_version: 1,
        }
    }

    /// The primary operation (slot 0, part 0) of `request`'s attempt `attempt`.
    pub(crate) fn op(
        &self,
        request: RequestId,
        attempt: u16,
        bound: &str,
        charge: ChargePolicy,
    ) -> OperationSpec {
        OperationSpec {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: attempt,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(self.group),
            deployment: None,
            provider: Some("openai".to_owned()),
            captured_model: None,
            parent_resource: None,
            contract: SettlementContract::Metered,
            charge,
            bound: UpperBound {
                amount: money(bound),
                units: BTreeMap::new(),
                price_version: self.price,
            },
        }
    }

    /// A one-operation batch of a new request of the fixture tenant.
    pub(crate) fn batch(&self, budgets: Vec<BudgetScope>, bound: &str) -> AdmissionBatch {
        let request = RequestId::from_ulid(Ulid::new());
        AdmissionBatch {
            effects: Vec::new(),
            request_id: request,
            anchor: PeriodAnchor::Transaction,
            attribution: self.attribution(self.tenant),
            budgets,
            ops: vec![self.op(request, 0, bound, ChargePolicy::Billable)],
        }
    }

    /// `(period_start, reserved, settled, hard_limit, policy_version)` of every account of the
    /// owner scope `kind`/`id`, newest period first.
    pub(crate) async fn accounts(
        &self,
        kind: ScopeKind,
        id: &str,
    ) -> Vec<(String, Decimal, Decimal, Option<Decimal>, i64)> {
        sqlx::query!(
            r#"SELECT period_start::text AS "period_start!", reserved, settled, hard_limit,
                      policy_version
                 FROM budget_accounts
                WHERE scope_kind = $1 AND scope_id = $2 AND resource_kind IS NULL
                ORDER BY period_start DESC"#,
            kind.as_str(),
            id
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| {
            (
                r.period_start,
                r.reserved,
                r.settled,
                r.hard_limit,
                r.policy_version,
            )
        })
        .collect()
    }

    /// `reserved` of the fixture tenant's current-period `kind` account.
    pub(crate) async fn reserved(&self, kind: ScopeKind) -> Decimal {
        let scope = self.scope(kind);
        let accounts = self.accounts(kind, &scope.id).await;
        assert_eq!(accounts.len(), 1, "{kind} accounts: {accounts:?}");
        accounts[0].1
    }

    pub(crate) async fn count(&self, table: Table) -> i64 {
        let pool = &self.pool;
        let n = match table {
            Table::Operations => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
                    .fetch_one(pool)
                    .await
            }
            Table::Reservations => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM budget_reservations"#)
                    .fetch_one(pool)
                    .await
            }
            Table::Accounts => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM budget_accounts"#)
                    .fetch_one(pool)
                    .await
            }
            Table::SpendEvents => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
                    .fetch_one(pool)
                    .await
            }
            Table::Rollups => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_rollups"#)
                    .fetch_one(pool)
                    .await
            }
            Table::Outbox => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox"#)
                    .fetch_one(pool)
                    .await
            }
        };
        n.unwrap()
    }

    /// The UTC first day of PostgreSQL's current month.
    pub(crate) async fn current_month(&self) -> String {
        sqlx::query_scalar!(
            r#"SELECT date_trunc('month', now() AT TIME ZONE 'UTC')::date::text AS "m!""#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Table {
    Operations,
    Reservations,
    Accounts,
    SpendEvents,
    Rollups,
    Outbox,
}

pub(crate) fn scope_of(tenant: FixtureIds, kind: ScopeKind) -> LimitScope {
    let id = match kind {
        ScopeKind::Key => tenant.key,
        ScopeKind::Team => tenant.team,
        ScopeKind::Org => tenant.org,
        other => panic!("no fixture entity for {other}"),
    };
    LimitScope::owner(kind, id.to_string())
}

/// Settles `item` alone in one ledger transaction; the outcome of its operation.
pub(crate) async fn settle_item(
    l: &Ledger,
    lease: Option<Lease>,
    item: SettleItem,
) -> Result<SettleOutcome, BillingError> {
    let op = item.op;
    let settled = l
        .repo
        .settle(SettlementBatch {
            effects: Vec::new(),
            release: Vec::new(),
            lease,
            items: vec![item],
        })
        .await?;
    Ok(settled
        .items
        .into_iter()
        .find(|settled| settled.op == op)
        .unwrap()
        .outcome)
}

/// A settlement of `op` with zero usage whose priced cost is `total` under the admission's
/// price version (the amount is what the ledger records; pricing itself is the domain's).
pub(crate) fn settlement(
    l: &Ledger,
    op: OperationId,
    total: Money,
    basis: SettlementBasis,
) -> SettleItem {
    SettleItem {
        op,
        event: BillingEvent::Settle { basis },
        usage_detail: UsageDetail::Llm {
            requested_group: l.group,
            served_group: l.group,
            deployment: DeploymentId::new(Ulid::new()),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        cost: CostBreakdown {
            total,
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: l.price,
        },
        evidence: None,
        meta: Default::default(),
        free_quota: None,
        settle_at_reservation: None,
    }
}

impl Ledger {
    /// `(reserved, settled)` of the single account of a resource scope.
    async fn resource_account(&self, scope: &LimitScope) -> (Decimal, Decimal) {
        let resource = scope.resource.unwrap();
        let rows = sqlx::query!(
            "SELECT reserved, settled FROM budget_accounts
              WHERE scope_kind = $1 AND scope_id = $2 AND resource_kind = $3 AND resource_id = $4",
            scope.kind.as_str(),
            scope.id,
            resource.kind().as_str(),
            to_uuid(resource.id())
        )
        .fetch_all(&self.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1, "accounts of {scope}");
        (rows[0].reserved, rows[0].settled)
    }
}

impl Ledger {
    /// A new deployment of the ledger's model group (the group row is created on first use), for
    /// the ledger tables that reference `deployments`.
    pub(crate) async fn deployment(&self) -> DeploymentId {
        sqlx::query!(
            "INSERT INTO model_groups (id, name) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            to_uuid(self.group.ulid()),
            format!("ledger-group-{}", self.group)
        )
        .execute(&self.pool)
        .await
        .unwrap();
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model)
             VALUES ($1, $2, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, 'gpt-4o')",
            to_uuid(id),
            to_uuid(self.group.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
        DeploymentId::new(id)
    }

    /// The `state` column of `op`.
    pub(crate) async fn state(&self, op: OperationId) -> String {
        sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

/// `(db.statements, db.statements_after_lock)` of every closed span `name`, in closing order.
pub(crate) fn statement_counts(
    cap: &litellm_test_suite::spans::SpanCapture,
    name: &str,
) -> Vec<(String, String)> {
    cap.closed(name)
        .into_iter()
        .map(|fields| {
            (
                fields["db.statements"].clone(),
                fields["db.statements_after_lock"].clone(),
            )
        })
        .collect()
}

/// `(total, after lock)` as the span fields record them.
pub(crate) fn counted(total: u64, after_lock: u64) -> (String, String) {
    (total.to_string(), after_lock.to_string())
}

/// The real embedded catalog entry of `gpt-4o`.
pub(crate) fn gpt4o() -> litellm_domain::cost::catalog::CatalogEntry {
    parse_document(EMBEDDED_PRICE_CATALOG)
        .unwrap()
        .entry("gpt-4o")
        .unwrap()
        .clone()
}

/// `usage` priced by the domain `apply` against the real `gpt-4o` entry under the ledger's
/// admission price version, at `at`.
pub(crate) fn gpt4o_cost(l: &Ledger, usage: &Usage, at: jiff::Timestamp) -> CostBreakdown {
    let entry = gpt4o();
    let cost = litellm_domain::cost::apply::apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        usage,
        &litellm_domain::cost::apply::PricingContext {
            at,
            explicit_cache: false,
            price_version: l.price,
        },
    )
    .unwrap();
    assert!(cost.is_complete());
    cost
}

/// An LLM usage detail of the ledger's model group served by `deployment`.
pub(crate) fn llm_detail(l: &Ledger, deployment: DeploymentId, usage: Usage) -> UsageDetail {
    UsageDetail::Llm {
        requested_group: l.group,
        served_group: l.group,
        deployment,
        provider: "openai".to_owned(),
        captured_model: None,
        usage,
        cache_hit: false,
    }
}
