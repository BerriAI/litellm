//! Identifiers written by the PostgreSQL repositories come from the injected `IdGen` (P3 D5,
//! E-FR-1 N2; design §11: `Clock` and `IdGen` are the only replaceable seams), so a replay
//! produces the same ids.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use litellm_app::billing::ManualResolution;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::{InstanceId, OperationId, UserId};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{BudgetPeriod, ScopeKind};
use litellm_domain::money::Money;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{BillingRepo, Lease, SettleItem, SettlementBatch};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::clock::IdGen;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::billing::{LEASE_TTL, Ledger, money, monthly, settlement};
use crate::support::{bounded, catalog_without};

/// The test `IdGen`: `Ulid::from_parts(1, n)` for n = 1, 2, …
#[derive(Debug, Default)]
struct SequentialIds(AtomicU64);

impl IdGen for SequentialIds {
    fn ulid(&self) -> Ulid {
        let n = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        Ulid::from_parts(1, u128::from(n))
    }
}

/// The `n`-th id of [`SequentialIds`], as stored.
fn seq(n: u64) -> Uuid {
    to_uuid(Ulid::from_parts(1, u128::from(n)))
}

/// A billing repository on the ledger's pools whose ids come from a fresh [`SequentialIds`].
fn sequential_repo(l: &Ledger) -> PgBillingRepo {
    PgBillingRepo::new(
        &l.pools,
        BillingConfig {
            lease_ttl: LEASE_TTL,
            accrual_lookback_days: 7,
        },
        Arc::new(SequentialIds::default()),
    )
}

/// Admits one operation bounded by `bound` on a team budget of `hard` and dispatches it.
async fn admitted(
    l: &Ledger,
    repo: &PgBillingRepo,
    hard: &str,
    bound: &str,
) -> (OperationId, Lease) {
    let batch = l.batch(vec![l.budget(ScopeKind::Team, monthly(hard))], bound);
    let op = repo.admit(batch).await.unwrap().ops[0].id;
    let lease = repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn settle(repo: &PgBillingRepo, lease: Lease, item: SettleItem) {
    repo.settle(SettlementBatch {
        effects: Vec::new(),
        release: Vec::new(),
        lease: Some(lease),
        items: vec![item],
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn billing_ids_come_from_idgen() {
    bounded(async {
        let l = Ledger::open("pg_ids_admit", 2).await;
        let repo = sequential_repo(&l);
        let (op, _) = admitted(&l, &repo, "10.00", "0.50").await;
        assert_eq!(to_uuid(op.ulid()), seq(1));
        let row = sqlx::query!("SELECT id, event_id FROM billing_operations")
            .fetch_one(&l.pool)
            .await
            .unwrap();
        assert_eq!((row.id, row.event_id), (seq(1), seq(2)));
        // A reservation is keyed by its operation (`budget_reservations` has no id of its own).
        let reservations = sqlx::query_scalar!("SELECT operation_id FROM budget_reservations")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(reservations, vec![seq(1)]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_event_ids_come_from_idgen() {
    bounded(async {
        let l = Ledger::open("pg_ids_settle", 2).await;
        let repo = sequential_repo(&l);
        let (op, lease) = admitted(&l, &repo, "1.00", "1.00").await;
        // Settling the whole budget crosses its 85 %, 95 % and 100 % thresholds.
        let item = settlement(&l, op, money("1.00"), SettlementBasis::Authoritative);
        settle(&repo, lease, item).await;
        let spend = sqlx::query_scalar!("SELECT event_id FROM spend_events")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(spend, vec![seq(2)]);
        let usage = sqlx::query_scalar!("SELECT event_id FROM event_outbox WHERE kind = 'usage'")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(usage, vec![seq(2)]);
        let mut alerts =
            sqlx::query_scalar!("SELECT event_id FROM event_outbox WHERE kind = 'budget_alert'")
                .fetch_all(&l.pool)
                .await
                .unwrap();
        alerts.sort();
        assert_eq!(alerts, vec![seq(3), seq(4), seq(5)]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn resolution_and_adjustment_ids_come_from_idgen() {
    bounded(async {
        let l = Ledger::open("pg_ids_resolution", 2).await;
        let repo = sequential_repo(&l);
        let (op, lease) = admitted(&l, &repo, "10.00", "0.50").await;
        let unknown = settlement(&l, op, Money::ZERO, SettlementBasis::Unknown);
        settle(&repo, lease, unknown).await;
        assert_eq!(l.state(op).await, "uncertain");
        let user = UserId::new(l.tenant.user);
        let admin = Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role: Role::BillingAdmin,
                scope: RoleScope::Platform,
            }],
        };
        ManualResolution::new(repo.clone(), InstanceId::new(Ulid::new()))
            .resolve_as(&admin, op, money("0.20"), serde_json::json!({}))
            .await
            .unwrap();
        let resolution = sqlx::query_scalar!("SELECT id FROM billing_resolutions")
            .fetch_one(&l.pool)
            .await
            .unwrap();
        assert_eq!(resolution, seq(3));
        let account = AccountKey {
            scope: l.scope(ScopeKind::Team),
            period: BudgetPeriod::Month,
            period_start: l.current_month().await.parse().unwrap(),
        };
        repo.adjust_budget(
            account,
            money("0.50"),
            "contract renewal".to_owned(),
            user,
            None,
        )
        .await
        .unwrap();
        let adjustment = sqlx::query_scalar!("SELECT id FROM budget_adjustments")
            .fetch_one(&l.pool)
            .await
            .unwrap();
        assert_eq!(adjustment, seq(4));
        let audit = sqlx::query_scalar!("SELECT id FROM audit_log WHERE action = 'budget.adjust'")
            .fetch_one(&l.pool)
            .await
            .unwrap();
        assert_eq!(audit, seq(5));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn catalog_version_ids_come_from_idgen() {
    bounded(async {
        let l = Ledger::open("pg_ids_catalog", 2).await;
        // A catalog whose digest differs from the active one: a new version row.
        let raw = catalog_without("gpt-4o");
        let doc = parse_document(&raw).unwrap();
        let outcome = PgCatalogStore::new(&l.pools, Arc::new(SequentialIds::default()))
            .upsert_embedded(DocKind::PriceCatalog, &raw, &doc, &[])
            .await
            .unwrap();
        assert_eq!(to_uuid(outcome.id.ulid()), seq(1));
        l.close().await;
    })
    .await;
}
