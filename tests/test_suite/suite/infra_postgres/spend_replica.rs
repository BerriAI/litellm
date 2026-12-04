//! The spend reads of the management API and the export job read the replica when one is
//! configured (plan P10 Tasks 24 and 25; D20): the primary and the replica are seeded with
//! different numbers and the answer is the replica's.

use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::spend_admin::PgSpendReadRepo;
use litellm_infra_postgres::spend_exports::PgSpendExports;
use litellm_ports::spend::{Granularity, RollupGroup, SpendQuery, SpendReadRepo};
use litellm_ports::spend_exports::{ClaimedExport, ExportFormat, SpendExportJobRepo};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

async fn seed(pool: &PgPool, scope_type: &str, scope_id: &str, cost: &str) {
    sqlx::query!(
        "INSERT INTO spend_rollups
           (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
            cost, requests)
         VALUES ($1, $2, 'day', DATE '2026-03-10', 'model_group', $3, 'openai', $4::text::numeric, 1)",
        scope_type,
        scope_id,
        Uuid::from_u128(1),
        cost
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn pools(primary: &TestDb, replica: &TestDb) -> PgPools {
    PgPools::connect(&PoolsConfig {
        url: SecretValue::new(primary.url()),
        read_replica_url: Some(SecretValue::new(replica.url())),
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-spend-replica".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn replica_is_used_when_configured() {
    let primary = TestDb::fresh("spend_replica_primary").unwrap();
    let replica = TestDb::fresh("spend_replica_replica").unwrap();
    let team = Ulid::new().to_string();
    seed(&primary.pool().await.unwrap(), "team", &team, "1.00").await;
    seed(&replica.pool().await.unwrap(), "team", &team, "2.00").await;
    let pools = pools(&primary, &replica).await;
    let rows = PgSpendReadRepo::new(&pools)
        .rollups(&SpendQuery {
            scope_type: "team",
            scope_ids: vec![team],
            from: "2026-03-01".to_owned(),
            to: "2026-04-01".to_owned(),
            granularity: Granularity::Day,
            group: RollupGroup::Resource,
            after: None,
            limit: 10,
        })
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].cost.amount().to_string(),
        "2.00",
        "the replica's number, not the primary's"
    );
}

#[tokio::test]
async fn export_reads_from_the_replica_when_configured() {
    let primary = TestDb::fresh("export_replica_primary").unwrap();
    let replica = TestDb::fresh("export_replica_replica").unwrap();
    let org = OrgId::new(Ulid::new());
    let team = Ulid::new();
    let scope = format!("{org}:{team}");
    seed(&primary.pool().await.unwrap(), "org_team", &scope, "1.00").await;
    seed(&replica.pool().await.unwrap(), "org_team", &scope, "2.00").await;
    let pools = pools(&primary, &replica).await;
    let rows = PgSpendExports::new(&pools)
        .read_rows(
            &ClaimedExport {
                id: Ulid::new(),
                org,
                format: ExportFormat::Csv,
                from: "2026-03-01".to_owned(),
                to: "2026-04-01".to_owned(),
            },
            None,
            10,
        )
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].cost.amount().to_string(), "2.00");
    assert_eq!(rows[0].team_id, team.to_string());
}
