//! Constraints of the ledger tables in `scripts/schema.sql` (§8.7, §8.7.1, §8.19.3, §9).

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::{activate_embedded_catalog, bounded, sqlstate};

/// A `billing_operations` row; the columns not listed take fixed valid values.
struct Op {
    id: Uuid,
    request_id: Uuid,
    attempt_index: i32,
    part_index: i64,
    slot: i32,
    role: &'static str,
    attached_role: Option<&'static str>,
    state: &'static str,
    settlement_basis: Option<&'static str>,
    resolved_by_resolution: bool,
    org: Uuid,
    team: Uuid,
}

impl Op {
    fn reserved(tenant: FixtureIds) -> Op {
        Op {
            id: to_uuid(Ulid::new()),
            request_id: to_uuid(Ulid::new()),
            attempt_index: 0,
            part_index: 0,
            slot: 0,
            role: "primary",
            attached_role: None,
            state: "reserved",
            settlement_basis: None,
            resolved_by_resolution: false,
            org: to_uuid(tenant.org),
            team: to_uuid(tenant.team),
        }
    }
}

struct Ledger {
    _db: TestDb,
    pool: PgPool,
    catalog: Uuid,
    tenant: FixtureIds,
}

async fn ledger(case: &str) -> Ledger {
    let db = TestDb::fresh(case).unwrap();
    let catalog = activate_embedded_catalog(&db).await;
    let pool = db.pool().await.unwrap();
    let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    Ledger {
        _db: db,
        pool,
        catalog,
        tenant,
    }
}

impl Ledger {
    /// Inserts `op`; terminal states get `terminal_at`, as the schema requires.
    async fn insert(&self, op: &Op) -> Result<(), sqlx::Error> {
        sqlx::query!(
            "INSERT INTO billing_operations
               (id, request_id, attempt_index, part_index, slot, role, attached_role,
                charge_policy, origin, settlement_contract, state, settlement_basis,
                resolved_by_resolution, org_id, team_id, resource_kind, resource_id,
                catalog_version_id, overrides_revision, upper_bound, bound_units,
                period_anchor, event_id, event_at, terminal_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, 'billable', 'user', 'metered', $8, $9, $10,
                     $11, $12, 'model_group', gen_random_uuid(), $13, 0, 0, '{}',
                     transaction_timestamp(), gen_random_uuid(), transaction_timestamp(),
                     CASE WHEN $8 IN ('settled', 'cancelled') THEN clock_timestamp() END)",
            op.id,
            op.request_id,
            op.attempt_index,
            op.part_index,
            op.slot,
            op.role,
            op.attached_role,
            op.state,
            op.settlement_basis,
            op.resolved_by_resolution,
            op.org,
            op.team,
            self.catalog
        )
        .execute(&self.pool)
        .await
        .map(|_| ())
    }
}

#[tokio::test]
async fn settled_requires_basis_unless_resolved() {
    bounded(async {
        let l = ledger("billing_schema_settled_basis").await;
        let bare = Op {
            state: "settled",
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&bare).await.unwrap_err()).as_deref(),
            Some("23514")
        );
        let resolved = Op {
            state: "settled",
            resolved_by_resolution: true,
            ..Op::reserved(l.tenant)
        };
        l.insert(&resolved).await.unwrap();
        let with_basis = Op {
            state: "settled",
            settlement_basis: Some("authoritative"),
            ..Op::reserved(l.tenant)
        };
        l.insert(&with_basis).await.unwrap();
        let resolved_but_open = Op {
            resolved_by_resolution: true,
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&resolved_but_open).await.unwrap_err()).as_deref(),
            Some("23514")
        );
    })
    .await;
}

#[tokio::test]
async fn attached_role_matches_role() {
    bounded(async {
        let l = ledger("billing_schema_attached_role").await;
        let attached_without_role = Op {
            role: "attached",
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&attached_without_role).await.unwrap_err()).as_deref(),
            Some("23514")
        );
        let primary_with_role = Op {
            attached_role: Some("compaction"),
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&primary_with_role).await.unwrap_err()).as_deref(),
            Some("23514")
        );
        let attached = Op {
            role: "attached",
            attached_role: Some("compaction"),
            ..Op::reserved(l.tenant)
        };
        l.insert(&attached).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn operation_key_is_unique() {
    bounded(async {
        let l = ledger("billing_schema_operation_key").await;
        let first = Op {
            attempt_index: 2,
            part_index: 7,
            slot: 1,
            ..Op::reserved(l.tenant)
        };
        l.insert(&first).await.unwrap();
        let same_key = Op {
            id: to_uuid(Ulid::new()),
            request_id: first.request_id,
            attempt_index: 2,
            part_index: 7,
            slot: 1,
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&same_key).await.unwrap_err()).as_deref(),
            Some("23505")
        );
        let other_slot = Op {
            request_id: first.request_id,
            attempt_index: 2,
            part_index: 7,
            slot: 2,
            ..Op::reserved(l.tenant)
        };
        l.insert(&other_slot).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn team_must_belong_to_org() {
    bounded(async {
        let l = ledger("billing_schema_team_org").await;
        let other = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        let foreign_team = Op {
            org: to_uuid(other.org),
            ..Op::reserved(l.tenant)
        };
        assert_eq!(
            sqlstate(l.insert(&foreign_team).await.unwrap_err()).as_deref(),
            Some("23503")
        );
        l.insert(&Op::reserved(other)).await.unwrap();
    })
    .await;
}

async fn insert_outbox(pool: &PgPool, dedup_key: Option<&str>) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
         VALUES (gen_random_uuid(), 'ops', '{}', $1)",
        dedup_key
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn outbox_dedup_is_unique_only_when_set() {
    bounded(async {
        let db = TestDb::fresh("billing_schema_outbox_dedup").unwrap();
        let pool = db.pool().await.unwrap();
        insert_outbox(&pool, None).await.unwrap();
        insert_outbox(&pool, None).await.unwrap();
        insert_outbox(&pool, Some("budget_alert:org:x:2026-11:80"))
            .await
            .unwrap();
        let dup = insert_outbox(&pool, Some("budget_alert:org:x:2026-11:80"))
            .await
            .unwrap_err();
        assert_eq!(sqlstate(dup).as_deref(), Some("23505"));
    })
    .await;
}

async fn insert_account(pool: &PgPool, resource: Option<(&str, Uuid)>) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO budget_accounts
           (id, scope_kind, scope_id, resource_kind, resource_id, period_type, period_start,
            hard_limit, policy_version)
         VALUES (gen_random_uuid(), 'org', 'org-1', $1, $2, 'month', DATE '2026-11-01', 100, 1)",
        resource.map(|(kind, _)| kind),
        resource.map(|(_, id)| id)
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn account_natural_key_unique_with_null_resource() {
    bounded(async {
        let db = TestDb::fresh("billing_schema_account_key").unwrap();
        let pool = db.pool().await.unwrap();
        insert_account(&pool, None).await.unwrap();
        let dup = insert_account(&pool, None).await.unwrap_err();
        assert_eq!(sqlstate(dup).as_deref(), Some("23505"));
        insert_account(&pool, Some(("model_group", to_uuid(Ulid::new()))))
            .await
            .unwrap();
        let half = sqlx::query!(
            "INSERT INTO budget_accounts
               (id, scope_kind, scope_id, resource_kind, period_type, period_start, policy_version)
             VALUES (gen_random_uuid(), 'org', 'org-1', 'model_group', 'month', DATE '2026-11-01', 1)"
        )
        .execute(&pool)
        .await
        .unwrap_err();
        assert_eq!(sqlstate(half).as_deref(), Some("23514"));
    })
    .await;
}
