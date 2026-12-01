//! What the spend detectors read from PostgreSQL (plan Task 67): per-user spend with its baseline,
//! top-N rollups, fallbacks, unpriced events, the DEFAULT partition and the budget accounts the
//! projection reads.

use litellm_domain::ids::{ModelGroupId, OrgId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::spend_alerts::PgSpendAlerts;
use litellm_ports::alerting::{RankBy, SpendAlertSource};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::types::Uuid;
use std::time::Duration;
use ulid::Ulid;

use super::bounded;

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSpendAlerts,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: PoolSizes {
            auth: 1,
            admission: 2,
            admin: 2,
            jobs: 2,
            analytics: 2,
            logging: 1,
        },
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-spend-alerts".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let source = PgSpendAlerts::new(&pools);
    Env {
        _db: db,
        pool,
        pools,
        source,
    }
}

#[allow(clippy::too_many_arguments)]
async fn event(
    pool: &PgPool,
    at: &str,
    org: Ulid,
    team: Ulid,
    user: Option<Ulid>,
    cost: &str,
    price_missing: bool,
    groups: Option<(ModelGroupId, ModelGroupId)>,
) {
    sqlx::query!(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role, origin,
            org_id, team_id, user_id, resource_kind, resource_id, charge_policy, status,
            catalog_version_id, overrides_revision, cost, price_missing, detail, cost_breakdown,
            requested_group_id, served_group_id)
         VALUES ($1::text::timestamptz, gen_random_uuid(), gen_random_uuid(), gen_random_uuid(), 0, 0, 0,
                 'primary', 'user', $2, $3, $4, 'model_group', gen_random_uuid(), 'billable', 'settled',
                 gen_random_uuid(), 0, $5, $6, '{}', '{}', $7, $8)",
        at,
        to_uuid(org),
        to_uuid(team),
        user.map(to_uuid),
        dec(cost),
        price_missing,
        groups.map(|(requested, _)| to_uuid(requested.ulid())),
        groups.map(|(_, served)| to_uuid(served.ulid()))
    )
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn user_spend_sums_the_day_the_month_and_the_baseline() {
    bounded(async {
        let env = env("spend_alerts_user").await;
        let fixture = TenantFixture::insert_org_team_key(&env.pool).await.unwrap();
        let (org, team) = (fixture.org, fixture.team);
        let user = Ulid::new();
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, 'spender@example.com')",
            to_uuid(user)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        for (at, cost) in [
            ("2026-11-10T10:00:00Z", "5"),
            ("2026-11-09T23:59:00Z", "3"),
            ("2026-11-07T08:00:00Z", "7"),
            ("2026-11-02T08:00:00Z", "2"),
            ("2026-10-31T23:00:00Z", "100"),
            ("2026-11-11T00:00:00Z", "50"),
        ] {
            event(&env.pool, at, org, team, Some(user), cost, false, None).await;
        }
        event(
            &env.pool,
            "2026-11-10T10:00:00Z",
            org,
            team,
            None,
            "999",
            false,
            None,
        )
        .await;
        let rows = env
            .source
            .user_spend("2026-11-10".parse().unwrap(), 5)
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].user, UserId::new(user));
        assert_eq!(rows[0].org, OrgId::new(org));
        assert_eq!(rows[0].day, dec("5"));
        assert_eq!(rows[0].month, dec("17"));
        assert_eq!(rows[0].baseline_daily, dec("2"));
        env.pool.close().await;
        env.pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fallbacks_unpriced_events_and_the_default_partition() {
    bounded(async {
        let env = env("spend_alerts_events").await;
        let fixture = TenantFixture::insert_org_team_key(&env.pool).await.unwrap();
        let (org, team) = (fixture.org, fixture.team);
        let (a, b) = (
            ModelGroupId::new(Ulid::new()),
            ModelGroupId::new(Ulid::new()),
        );
        assert_eq!(env.source.default_partition_rows().await.unwrap(), 0);
        for _ in 0..3 {
            event(
                &env.pool,
                "2026-11-10T10:00:00Z",
                org,
                team,
                None,
                "1",
                false,
                Some((a, b)),
            )
            .await;
        }
        event(
            &env.pool,
            "2026-11-10T11:00:00Z",
            org,
            team,
            None,
            "1",
            false,
            Some((b, a)),
        )
        .await;
        event(
            &env.pool,
            "2026-11-10T12:00:00Z",
            org,
            team,
            None,
            "1",
            false,
            Some((a, a)),
        )
        .await;
        event(
            &env.pool,
            "2026-11-10T12:00:00Z",
            org,
            team,
            None,
            "1",
            false,
            None,
        )
        .await;
        event(
            &env.pool,
            "2026-11-11T12:00:00Z",
            org,
            team,
            None,
            "1",
            false,
            Some((a, b)),
        )
        .await;
        event(
            &env.pool,
            "2026-11-10T09:00:00Z",
            org,
            team,
            None,
            "0",
            true,
            None,
        )
        .await;
        event(
            &env.pool,
            "2026-11-10T13:00:00Z",
            org,
            team,
            None,
            "0",
            true,
            None,
        )
        .await;
        let stats = env
            .source
            .fallbacks("2026-11-10".parse().unwrap())
            .await
            .unwrap();
        assert_eq!(stats.len(), 2);
        assert_eq!(
            (stats[0].requested, stats[0].served, stats[0].requests),
            (a, b, 3)
        );
        assert_eq!(
            (stats[1].requested, stats[1].served, stats[1].requests),
            (b, a, 1)
        );
        let since = "2026-11-10T10:00:00Z".parse().unwrap();
        assert_eq!(env.source.price_missing_since(since).await.unwrap(), 1);
        assert!(env.source.default_partition_rows().await.unwrap() >= 1);
        env.pool.close().await;
        env.pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn top_spend_ranks_by_team_key_and_model_group() {
    bounded(async {
        let env = env("spend_alerts_top").await;
        let group = Uuid::new_v4();
        for (scope, id, day, cost) in [
            ("team", "team-a", "2026-11-10", "5"),
            ("team", "team-a", "2026-11-11", "4"),
            ("team", "team-b", "2026-11-10", "20"),
            ("team", "team-c", "2026-11-01", "99"),
            ("key", "key-a", "2026-11-10", "7"),
            ("org_team", "org:team", "2026-11-10", "30"),
        ] {
            sqlx::query!(
                "INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start, resource_kind,
                                            resource_id, provider, cost)
                 VALUES ($1, $2, 'day', $3::text::date, 'model_group', $4, 'openai', $5)",
                scope,
                id,
                day,
                group,
                dec(cost)
            )
            .execute(&env.pool)
            .await
            .unwrap();
        }
        let range = ("2026-11-10".parse().unwrap(), "2026-11-12".parse().unwrap());
        let teams = env.source.top_spend(range.0, range.1, RankBy::Team, 10).await.unwrap();
        let shown: Vec<(&str, Decimal)> = teams.iter().map(|r| (r.id.as_str(), r.cost)).collect();
        assert_eq!(shown, [("team-b", dec("20")), ("team-a", dec("9"))]);
        let one = env.source.top_spend(range.0, range.1, RankBy::Team, 1).await.unwrap();
        assert_eq!(one.len(), 1);
        let keys = env.source.top_spend(range.0, range.1, RankBy::Key, 10).await.unwrap();
        assert_eq!(keys[0].id, "key-a");
        let groups = env.source.top_spend(range.0, range.1, RankBy::ModelGroup, 10).await.unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].id, group.to_string());
        assert_eq!(groups[0].cost, dec("30"));
        env.pool.close().await;
        env.pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn accounts_with_a_hard_limit_carry_their_organization_and_adjusted_limit() {
    bounded(async {
        let env = env("spend_alerts_accounts").await;
        let fixture = TenantFixture::insert_org_team_key(&env.pool).await.unwrap();
        for (kind, id, period, hard, adjustments) in [
            ("team", fixture.team.to_string(), "month", Some("100"), "20"),
            ("org", fixture.org.to_string(), "week", Some("50"), "0"),
            ("team", fixture.team.to_string(), "total", Some("10"), "0"),
            ("team", fixture.team.to_string(), "day", Some("10"), "0"),
            ("tag", "some-tag".to_owned(), "month", Some("10"), "0"),
            ("team", Ulid::new().to_string(), "month", None, "0"),
        ] {
            sqlx::query!(
                "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start, hard_limit,
                                              policy_version, settled, adjustments)
                 VALUES (gen_random_uuid(), $1, $2, $3, '2026-11-01', $4, 1, 40, $5)",
                kind,
                id,
                period,
                hard.map(dec),
                dec(adjustments)
            )
            .execute(&env.pool)
            .await
            .unwrap();
        }
        let accounts = env
            .source
            .accounts_with_hard_limit("2026-11-10".parse().unwrap())
            .await
            .unwrap();
        assert_eq!(accounts.len(), 3);
        let by = |kind: &str| accounts.iter().find(|a| a.scope_kind == kind && a.period_type != "x").unwrap().clone();
        let team = accounts.iter().find(|a| a.scope_kind == "team").unwrap();
        assert_eq!(team.hard_limit, dec("120"));
        assert_eq!(team.settled, dec("40"));
        assert_eq!(team.org, Some(OrgId::new(fixture.org)));
        let org = by("org");
        assert_eq!(org.org, Some(OrgId::new(fixture.org)));
        let tag = accounts.iter().find(|a| a.scope_kind == "tag").unwrap();
        assert_eq!(tag.org, None);
        let _ = ScopeKind::Team;
        env.pool.close().await;
        env.pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn captured_sums_one_provider_day_and_the_check_row_is_idempotent() {
    bounded(async {
        let env = env("spend_alerts_capture_rows").await;
        for (scope, provider, day, cost) in [
            ("org_team", "openai", "2026-11-10", "4"),
            ("org_team", "openai", "2026-11-10", "6"),
            ("team", "openai", "2026-11-10", "100"),
            ("org_team", "anthropic", "2026-11-10", "50"),
            ("org_team", "openai", "2026-11-09", "70"),
        ] {
            sqlx::query!(
                "INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start, resource_kind,
                                            resource_id, provider, cost)
                 VALUES ($1, gen_random_uuid()::text, 'day', $2::text::date, 'model_group', gen_random_uuid(), $3, $4)",
                scope,
                day,
                provider,
                dec(cost)
            )
            .execute(&env.pool)
            .await
            .unwrap();
        }
        let day = "2026-11-10".parse().unwrap();
        assert_eq!(env.source.captured(day, "openai").await.unwrap(), dec("10"));
        assert_eq!(env.source.captured(day, "none").await.unwrap(), dec("0"));
        env.source
            .record_capture(day, "openai", dec("10"), dec("20"), Some(dec("0.5")))
            .await
            .unwrap();
        env.source
            .record_capture(day, "openai", dec("12"), dec("20"), Some(dec("0.6")))
            .await
            .unwrap();
        let rows = sqlx::query!("SELECT captured, ratio FROM spend_capture_checks")
            .fetch_all(&env.pool)
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].captured, dec("12"));
        assert_eq!(rows[0].ratio, Some(dec("0.6")));
        env.pool.close().await;
        env.pools.close().await.unwrap();
    })
    .await;
}
