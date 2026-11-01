use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::time::Duration;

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
    AdmissionBatch, Attribution, BudgetScope, OperationKey, OperationSpec, PeriodAnchor, SettleItem,
};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::bounded;

mod admit;
mod concurrency;
mod schema;

/// Lease length granted by the test repositories.
const LEASE_TTL: Duration = Duration::from_secs(600);

/// Activates the real embedded price catalog in `db` (P1 `upsert_embedded`) and returns its
/// `catalog_versions.id`, which every `billing_operations` row references.
async fn activate_embedded_catalog(db: &TestDb) -> Uuid {
    let pools = PgPools::connect(&pools_config(db, test_pool_sizes()))
        .await
        .unwrap();
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let outcome = PgCatalogStore::new(&pools)
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc)
        .await
        .unwrap();
    pools.close().await.unwrap();
    to_uuid(outcome.id.ulid())
}

fn pools_config(db: &TestDb, sizes: PoolSizes) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes,
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-billing".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

fn sqlstate(err: sqlx::Error) -> Option<String> {
    err.as_database_error()
        .and_then(|e| e.code())
        .map(|c| c.into_owned())
}

fn money(text: &str) -> Money {
    Money::new(Decimal::from_str(text).unwrap())
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str(text).unwrap()
}

fn monthly(hard: &str) -> Budget {
    Budget {
        hard_limit: Some(money(hard)),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

/// A repository over a fresh database with the real catalog active and one tenant.
struct Ledger {
    db: TestDb,
    pools: PgPools,
    pool: PgPool,
    repo: PgBillingRepo,
    price: PriceVersion,
    tenant: FixtureIds,
    group: ModelGroupId,
}

impl Ledger {
    /// `admission` is the admission pool size (concurrency cases contend through it).
    async fn open(case: &str, admission: u32) -> Ledger {
        let db = TestDb::fresh(case).unwrap();
        let catalog = activate_embedded_catalog(&db).await;
        let pools = PgPools::connect(&pools_config(
            &db,
            PoolSizes {
                admission,
                ..test_pool_sizes()
            },
        ))
        .await
        .unwrap();
        let pool = db.pool().await.unwrap();
        let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let repo = PgBillingRepo::new(
            &pools,
            BillingConfig {
                lease_ttl: LEASE_TTL,
            },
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

    async fn close(self) {
        self.pools.close().await.unwrap();
        self.pool.close().await;
        drop(self.db);
    }

    fn attribution(&self, tenant: FixtureIds) -> Attribution {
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

    fn scope(&self, kind: ScopeKind) -> LimitScope {
        scope_of(self.tenant, kind)
    }

    /// The budget scope of the fixture tenant's `kind` entity, policy version 1.
    fn budget(&self, kind: ScopeKind, budget: Budget) -> BudgetScope {
        BudgetScope {
            scope: self.scope(kind),
            budget,
            policy_version: 1,
        }
    }

    /// The primary operation (slot 0, part 0) of `request`'s attempt `attempt`.
    fn op(
        &self,
        request: RequestId,
        attempt: u16,
        bound: &str,
        charge: ChargePolicy,
    ) -> OperationSpec {
        OperationSpec {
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
    fn batch(&self, budgets: Vec<BudgetScope>, bound: &str) -> AdmissionBatch {
        let request = RequestId::from_ulid(Ulid::new());
        AdmissionBatch {
            request_id: request,
            anchor: PeriodAnchor::Transaction,
            attribution: self.attribution(self.tenant),
            budgets,
            ops: vec![self.op(request, 0, bound, ChargePolicy::Billable)],
        }
    }

    /// `(period_start, reserved, settled, hard_limit, policy_version)` of every account of the
    /// owner scope `kind`/`id`, newest period first.
    async fn accounts(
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
    async fn reserved(&self, kind: ScopeKind) -> Decimal {
        let scope = self.scope(kind);
        let accounts = self.accounts(kind, &scope.id).await;
        assert_eq!(accounts.len(), 1, "{kind} accounts: {accounts:?}");
        accounts[0].1
    }

    async fn count(&self, table: Table) -> i64 {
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
    async fn current_month(&self) -> String {
        sqlx::query_scalar!(
            r#"SELECT date_trunc('month', now() AT TIME ZONE 'UTC')::date::text AS "m!""#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

#[derive(Debug, Clone, Copy)]
enum Table {
    Operations,
    Reservations,
    Accounts,
    SpendEvents,
    Rollups,
    Outbox,
}

fn scope_of(tenant: FixtureIds, kind: ScopeKind) -> LimitScope {
    let id = match kind {
        ScopeKind::Key => tenant.key,
        ScopeKind::Team => tenant.team,
        ScopeKind::Org => tenant.org,
        other => panic!("no fixture entity for {other}"),
    };
    LimitScope::owner(kind, id.to_string())
}

/// A settlement of `op` with zero usage whose priced cost is `total` under the admission's
/// price version (the amount is what the ledger records; pricing itself is the domain's).
fn settlement(l: &Ledger, op: OperationId, total: Money, basis: SettlementBasis) -> SettleItem {
    SettleItem {
        op,
        event: BillingEvent::Settle { basis },
        usage_detail: UsageDetail::Llm {
            requested_group: l.group,
            served_group: l.group,
            deployment: DeploymentId::new(Ulid::new()),
            provider: "openai".to_owned(),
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
