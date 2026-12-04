//! The privileged step sequence of the cutover runbook, run against a real `litellm-server`
//! process: every step that changes the system as an administrator leaves an `audit_log` row.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, InstanceId, ModelGroupId};
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::billing::BillingRepo;
use litellm_test_suite::async_job_seed::admission_batch;
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use serial_test::serial;
use sqlx::PgPool;

use ulid::Ulid;

use crate::infra_postgres::billing::activate_embedded_catalog;
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use crate::server::{Fixture, STARTUP};

/// Lease of the operation that is made uncertain; the test waits twice this long before `expire`.
const LEASE: Duration = Duration::from_millis(300);

async fn audit_rows(pool: &PgPool, action: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
        action
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn master_call(
    server: &litellm_test_suite::server::ServerProcess,
    method: &str,
    path: &str,
    extra: &[(&str, &str)],
    body: &Value,
) -> (u16, Value) {
    call_as(server, MASTER, method, path, extra, body).await
}

/// One management call with the bearer `token`.
async fn call_as(
    server: &litellm_test_suite::server::ServerProcess,
    token: &str,
    method: &str,
    path: &str,
    extra: &[(&str, &str)],
    body: &Value,
) -> (u16, Value) {
    let auth = format!("Bearer {token}");
    let mut headers = vec![
        ("Authorization", auth.as_str()),
        ("Content-Type", "application/json"),
    ];
    headers.extend_from_slice(extra);
    let (status, text) = http(server, method, path, &headers, &body.to_string()).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

/// Runs one privileged call and requires that it wrote exactly one `action` audit row.
async fn audited(
    pool: &PgPool,
    action: &str,
    expected_status: u16,
    call: impl std::future::Future<Output = (u16, Value)>,
) -> Value {
    let before = audit_rows(pool, action).await;
    let (status, body) = call.await;
    assert_eq!(status, expected_status, "{action}: {body}");
    assert_eq!(
        audit_rows(pool, action).await,
        before + 1,
        "{action} left no audit row"
    );
    body
}

/// Organization, team and key creation and the `resolve` of an uncertain operation, the
/// privileged steps of the runbook, each through the master key a break-glass operator holds.
/// The uncertain operation is made through the billing repository before the server starts: a
/// dispatched operation whose lease runs out is taken over by `expire`, the recovery path.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rehearsal_privileged_steps_leave_audit_rows() {
    let fx = Fixture::new("e2e_drills_audit");
    let uncertain = uncertain_operation(&fx).await;
    let server = fx.spawn(
        "e2e_drills_audit",
        &with_master_key(&fx),
        &["--role", "admin"],
    );
    server.wait_ready(STARTUP).await.unwrap();
    let pool = fx.db.pool().await.unwrap();

    let (status, admin) = master_call(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &[],
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}),
    )
    .await;
    assert_eq!(status, 201, "{admin}");

    let org = audited(
        &pool,
        "organization.create",
        201,
        master_call(
            &server,
            "POST",
            "/admin/v1/organizations",
            &[],
            &json!({"name": "rehearsal-org"}),
        ),
    )
    .await;
    let team = audited(
        &pool,
        "team.create",
        201,
        master_call(
            &server,
            "POST",
            "/admin/v1/teams",
            &[],
            &json!({"org_id": org["id"], "name": "rehearsal-team"}),
        ),
    )
    .await;
    // A key's owner must hold a membership that covers the key's team (design §6.1).
    let (status, member) = master_call(
        &server,
        "POST",
        &format!("/admin/v1/teams/{}/members", team["id"].as_str().unwrap()),
        &[],
        &json!({"user_id": admin["user_id"], "role": "member"}),
    )
    .await;
    assert_eq!(status, 201, "{member}");
    let key = audited(
        &pool,
        "key.create",
        201,
        master_call(
            &server,
            "POST",
            "/admin/v1/keys",
            &[("Idempotency-Key", "rehearsal-key-1")],
            &json!({
                "team_id": team["id"],
                "name": "rehearsal-key",
                "scopes": ["inference"],
                "owner": {"user_id": admin["user_id"]},
            }),
        ),
    )
    .await;
    assert!(key["secret"].as_str().is_some_and(|s| s.starts_with("sk-")));

    // The list needs a window of at most 31 days (design 8.7.1); the operation was made now.
    let today = jiff::Timestamp::now();
    let day = jiff::SignedDuration::from_hours(24);
    let (from, to) = (
        today
            .checked_sub(day)
            .unwrap()
            .to_zoned(jiff::tz::TimeZone::UTC)
            .date(),
        today
            .checked_add(day)
            .unwrap()
            .to_zoned(jiff::tz::TimeZone::UTC)
            .date(),
    );
    let listed = master_call(
        &server,
        "GET",
        &format!("/admin/v1/billing-operations?state=uncertain&from={from}&to={to}"),
        &[],
        &json!({}),
    )
    .await;
    assert_eq!(listed.0, 200, "{}", listed.1);
    assert!(
        listed.1.to_string().contains(&uncertain),
        "the uncertain operation is listed: {}",
        listed.1
    );
    // Resolving an operation is a platform or billing administrator's act (design 8.7.1): the
    // break-glass master key holds neither role, so the administrator's own key makes the call.
    let (status, admin_key) = master_call(
        &server,
        "POST",
        "/admin/v1/keys",
        &[("Idempotency-Key", "rehearsal-admin-key-1")],
        &json!({
            "team_id": team["id"],
            "name": "rehearsal-admin-key",
            "scopes": ["admin:write"],
            "owner": {"user_id": admin["user_id"]},
        }),
    )
    .await;
    assert_eq!(status, 201, "{admin_key}");
    let admin_secret = admin_key["secret"].as_str().unwrap().to_owned();
    let resolved = audited(
        &pool,
        "billing.resolve",
        200,
        call_as(
            &server,
            &admin_secret,
            "POST",
            &format!("/admin/v1/billing-operations/{uncertain}/resolve"),
            &[("Idempotency-Key", "rehearsal-resolve-1")],
            &json!({"not_executed": true, "evidence": {"ticket": "RUNBOOK-REHEARSAL"}}),
        ),
    )
    .await;
    assert!(
        matches!(resolved["state"].as_str(), Some("settled" | "cancelled")),
        "the resolution ends the operation: {resolved}"
    );
    pool.close().await;
}

/// A dispatched operation of a new request whose lease ran out, taken over by recovery's own
/// `expire`, so that it is `uncertain` in the server's database before the server starts.
async fn uncertain_operation(fx: &Fixture) -> String {
    let catalog = activate_embedded_catalog(&fx.db).await;
    let price = PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(catalog)),
        overrides: OverridesRevision(0),
    };
    let pool = fx.db.pool().await.unwrap();
    let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(fx.db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-drill-uncertain".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgBillingRepo::new(
        &pools,
        BillingConfig {
            lease_ttl: LEASE,
            accrual_lookback_days: 7,
        },
        Arc::new(UlidGen),
    );
    let batch = admission_batch(
        tenant.org,
        tenant.team,
        tenant.key,
        ModelGroupId::new(Ulid::new()),
        price,
    );
    let op = repo.admit(batch).await.unwrap().ops[0].id;
    repo.dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap();
    tokio::time::sleep(LEASE * 2).await;
    repo.expire(op, 1, InstanceId::new(Ulid::new()))
        .await
        .unwrap();
    let state = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        state, "uncertain",
        "the lease expiry makes the operation uncertain"
    );
    pools.close().await.unwrap();
    pool.close().await;
    op.to_string()
}
