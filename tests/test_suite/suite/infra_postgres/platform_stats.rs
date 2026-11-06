//! The reads behind the platform gauges (plan Task 34): the user and team counts and the tightest
//! organization budget of the current period, against a real database.

use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_infra_postgres::platform_stats::PgPlatformStats;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::telemetry::PlatformStats;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use super::bounded;

fn config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-platform-stats".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

fn id() -> Uuid {
    Uuid::from(Ulid::new())
}

async fn org(pool: &PgPool, name: &str) -> OrgId {
    let ulid = Ulid::new();
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        Uuid::from(ulid),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    OrgId::new(ulid)
}

async fn user(pool: &PgPool, email: &str, status: &str, deleted: bool) -> Uuid {
    let user = id();
    sqlx::query!(
        "INSERT INTO users (id, email, status, deleted_at)
         VALUES ($1, $2, $3, CASE WHEN $4 THEN now() END)",
        user,
        email,
        status,
        deleted
    )
    .execute(pool)
    .await
    .unwrap();
    user
}

async fn team(pool: &PgPool, org: OrgId, name: &str, system: bool, deleted: bool) -> Uuid {
    let team = id();
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name, is_system, deleted_at)
         VALUES ($1, $2, $3, $4, CASE WHEN $5 THEN now() END)",
        team,
        Uuid::from(org.ulid()),
        name,
        system,
        deleted
    )
    .execute(pool)
    .await
    .unwrap();
    team
}

async fn membership(pool: &PgPool, user: Uuid, org: OrgId, team: Option<Uuid>) {
    let role = if team.is_some() {
        "member"
    } else {
        "org_admin"
    };
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)",
        id(),
        user,
        Uuid::from(org.ulid()),
        team,
        role
    )
    .execute(pool)
    .await
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
async fn account(
    pool: &PgPool,
    org: OrgId,
    period: &str,
    stale: bool,
    hard: i64,
    settled: i64,
    reserved: i64,
    adjustments: i64,
) {
    sqlx::query!(
        "INSERT INTO budget_accounts
           (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version,
            settled, reserved, adjustments)
         VALUES ($1, 'org', $2, $3,
                 CASE WHEN $4 THEN DATE '2000-01-01'
                      WHEN $3 = 'day' THEN (now() AT TIME ZONE 'UTC')::date
                      WHEN $3 = 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                      WHEN $3 = 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                      ELSE DATE '1970-01-01' END,
                 $5, 1, $6, $7, $8)",
        id(),
        org.to_string(),
        period,
        stale,
        Decimal::from(hard),
        Decimal::from(settled),
        Decimal::from(reserved),
        Decimal::from(adjustments)
    )
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn counts_follow_live_users_teams_and_team_memberships() {
    bounded(async {
        let db = TestDb::fresh("platform_counts").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let stats = PgPlatformStats::new(&pools);
        let pool = db.pool().await.unwrap();
        let before = stats.counts().await.unwrap();

        let org = org(&pool, "counted").await;
        let active = user(&pool, "active@example.test", "active", false).await;
        user(&pool, "disabled@example.test", "disabled", false).await;
        user(&pool, "gone@example.test", "active", true).await;
        let live = team(&pool, org, "live", false, false).await;
        team(&pool, org, "system", true, false).await;
        team(&pool, org, "deleted", false, true).await;
        membership(&pool, active, org, Some(live)).await;
        membership(&pool, active, org, None).await;

        let after = stats.counts().await.unwrap();
        assert_eq!(after.active_users - before.active_users, 1);
        assert_eq!(after.total_users - before.total_users, 2);
        assert_eq!(after.teams - before.teams, 1);
        assert_eq!(after.team_members - before.team_members, 1);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn org_budget_is_the_tightest_account_of_the_current_period() {
    bounded(async {
        let db = TestDb::fresh("platform_budgets").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let stats = PgPlatformStats::new(&pools);
        let pool = db.pool().await.unwrap();
        let tight = org(&pool, "tight").await;
        let loose = org(&pool, "loose").await;
        let forever = org(&pool, "forever").await;
        let unasked = org(&pool, "unasked").await;

        account(&pool, tight, "month", false, 100, 30, 5, 10).await;
        account(&pool, tight, "total", false, 1_000, 0, 0, 0).await;
        account(&pool, tight, "day", true, 1, 1, 0, 0).await;
        account(&pool, loose, "week", false, 50, 0, 0, 0).await;
        account(&pool, forever, "total", false, 10, 4, 0, 0).await;
        account(&pool, unasked, "month", false, 7, 0, 0, 0).await;

        let only_tight = stats.org_budgets(&[tight]).await.unwrap();
        assert_eq!(only_tight.len(), 1, "{only_tight:?}");
        let balance = only_tight[0];
        assert_eq!(balance.org, tight);
        assert_eq!(balance.remaining, Decimal::from(75), "100 + 10 - 30 - 5");
        assert_eq!(balance.max, Decimal::from(100));
        let hours = balance.remaining_hours.unwrap();
        assert!(hours > 0.0 && hours <= 31.0 * 24.0, "{hours}");

        let mut all = stats.org_budgets(&[tight, loose, forever]).await.unwrap();
        all.sort_by_key(|balance| balance.org.to_string());
        let mut asked = [tight, loose, forever];
        asked.sort_by_key(|org| org.to_string());
        assert_eq!(all.iter().map(|b| b.org).collect::<Vec<_>>(), asked);
        let weekly = all.iter().find(|b| b.org == loose).unwrap();
        assert_eq!(weekly.remaining, Decimal::from(50));
        assert!(weekly.remaining_hours.unwrap() <= 7.0 * 24.0);
        let total = all.iter().find(|b| b.org == forever).unwrap();
        assert_eq!(total.remaining, Decimal::from(6));
        assert_eq!(total.remaining_hours, None, "a total budget never resets");
        assert!(all.iter().all(|b| b.org != unasked));
        pools.close().await.unwrap();
    })
    .await;
}
