//! The privileged step sequence of the cutover runbook, run against a real `litellm-server`
//! process: every step that changes the system as an administrator leaves an `audit_log` row.

use serde_json::{Value, json};
use serial_test::serial;
use sqlx::PgPool;

use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use crate::server::{Fixture, STARTUP};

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
    let auth = format!("Bearer {MASTER}");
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
    call: impl std::future::Future<Output = (u16, Value)>,
) -> Value {
    let before = audit_rows(pool, action).await;
    let (status, body) = call.await;
    assert_eq!(status, 201, "{action}: {body}");
    assert_eq!(
        audit_rows(pool, action).await,
        before + 1,
        "{action} left no audit row"
    );
    body
}

/// Organization, team and key creation of the runbook, each through the master key a
/// break-glass operator holds. The `resolve` step of the runbook needs an uncertain operation and
/// is not part of this test: no helper creates one in a database a running server owns.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rehearsal_privileged_steps_leave_audit_rows() {
    let fx = Fixture::new("e2e_drills_audit");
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
        master_call(
            &server,
            "POST",
            "/admin/v1/teams",
            &[],
            &json!({"org_id": org["id"], "name": "rehearsal-team"}),
        ),
    )
    .await;
    let key = audited(
        &pool,
        "key.create",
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
    pool.close().await;
}
