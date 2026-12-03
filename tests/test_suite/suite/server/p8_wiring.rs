//! P8 server wiring (plan Task 70; design §8.12, §8.16, §8.19.3, §8.22): the leader-elected P8
//! jobs, the per-instance delivery loops, the management routes by role, the new configuration
//! sections and what a failing destination does to the instance.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_test_suite::dist_dir;
use litellm_test_suite::fake_destination::{Behavior, FakeDestination};
use litellm_test_suite::server::{ServerProcess, run};
use serde_json::json;
use serial_test::serial;
use ulid::Ulid;

use super::p6_wiring::{MASTER, http, with_master_key};
use super::startup::startup_steps;
use super::{Fixture, STARTUP, STARTUP_STEPS, set};
use crate::infra_postgres::event_log::usage_event;

const P8_JOBS: [&str; 6] = [
    "outbox_sequencer",
    "entitlement_sweeper",
    "alert_detector_outage",
    "alert_detector_slow",
    "alert_detector_hanging",
    "alert_pipeline_watchdog",
];

fn check(case: &str, config: &toml::Table) -> (Option<i32>, String) {
    let path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&path, toml::to_string(config).unwrap()).unwrap();
    let out = run(&["check-config", path.to_str().unwrap()], &[]).unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

async fn wait_for_leaders(fx: &Fixture, jobs: &[&str]) -> BTreeSet<String> {
    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        let led: BTreeSet<String> = sqlx::query_scalar!(
            "SELECT job_name FROM job_runs WHERE leader_instance_id IS NOT NULL"
        )
        .fetch_all(&pool)
        .await
        .unwrap()
        .into_iter()
        .collect();
        if jobs.iter().all(|job| led.contains(*job)) {
            pool.close().await;
            return led;
        }
        assert!(
            Instant::now() < deadline,
            "jobs without a leader: {:?}",
            jobs.iter()
                .filter(|job| !led.contains(**job))
                .collect::<Vec<_>>()
        );
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_steps_unchanged_and_scheduler_registers_p8_jobs() {
    let fx = Fixture::new("server_p8_jobs");
    let server = fx.spawn("server_p8_jobs", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
    wait_for_leaders(&fx, &P8_JOBS).await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn data_plane_runs_delivery_loops_but_not_admin_jobs() {
    let fx = Fixture::new("server_p8_data_plane");
    let data_plane = fx.spawn(
        "server_p8_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    data_plane
        .wait_for_log(|line| line["message"] == "delivery_loops_started", STARTUP)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;
    let pool = fx.db.pool().await.unwrap();
    let led = sqlx::query_scalar!(
        "SELECT job_name FROM job_runs WHERE leader_instance_id IS NOT NULL AND job_name = ANY($1)",
        &P8_JOBS.map(str::to_owned)[..]
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert!(led.is_empty(), "a data-plane instance led {led:?}");
    let consumers =
        sqlx::query_scalar!("SELECT count(*) FROM integrations WHERE kind = 'internal'")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        consumers,
        Some(5),
        "the alert router, guardrail logging, logging-only checks, smart router rollup and shadow evaluation consumers are registered"
    );
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_surfaces_absent_on_data_plane() {
    let fx = Fixture::new("server_p8_surfaces");
    let data_plane = fx.spawn(
        "server_p8_surfaces_dp",
        &with_master_key(&fx),
        &["--role", "data-plane"],
    );
    let admin = fx.spawn(
        "server_p8_surfaces_admin",
        &with_master_key(&fx),
        &["--role", "admin"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    admin.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");
    for path in [
        "/admin/v1/integrations",
        "/admin/v1/alert-channels",
        "/admin/v1/alerts",
    ] {
        let (status, _) = http(
            &data_plane,
            "GET",
            path,
            &[("Authorization", auth.as_str())],
            "",
        )
        .await;
        assert_eq!(status, 404, "{path} on the data plane");
        let (status, _) = http(&admin, "GET", path, &[], "").await;
        assert_eq!(
            status, 401,
            "{path} on the admin plane asks for credentials"
        );
    }
}

#[test]
fn bad_p8_config_exits_2_with_key_paths_only() {
    let fx = Fixture::new("server_p8_config");
    let cases: [(&str, toml::Value, &str); 5] = [
        (
            "integrations.delivery_slots",
            5000.into(),
            "integrations.delivery_slots",
        ),
        (
            "integrations.deferred_capacity",
            "12 parsecs".into(),
            "deferred_capacity",
        ),
        ("integrations.bogus", true.into(), "bogus"),
        ("alerting.sidecar_queue", 0.into(), "sidecar_queue"),
        ("guardrails.default_timeout", "0s".into(), "default_timeout"),
    ];
    for (index, (key, value, expected)) in cases.into_iter().enumerate() {
        let mut config = fx.config();
        let secret_marker = "secret-marker-must-not-appear";
        set(&mut config, key, value);
        set(
            &mut config,
            "integrations.allowed_hosts.generic_api",
            toml::Value::Array(vec![toml::Value::String(secret_marker.to_owned())]),
        );
        let case = format!("server_p8_config_{index}");
        let (code, stderr) = check(&case, &config);
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(expected), "{key}: {stderr}");
        assert!(!stderr.contains(secret_marker), "{key}: {stderr}");
    }
    let mut unknown_kind = fx.config();
    set(
        &mut unknown_kind,
        "integrations.allowed_hosts.no_such_kind",
        toml::Value::Array(vec![toml::Value::String("example.test".to_owned())]),
    );
    let (code, stderr) = check("server_p8_config_kind", &unknown_kind);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("integrations.allowed_hosts"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn internal_consumers_are_upserted_idempotently_across_two_instances() {
    let fx = Fixture::new("server_p8_consumers");
    let first = fx.spawn(
        "server_p8_consumers_a",
        &fx.config(),
        &["--role", "data-plane"],
    );
    let second = fx.spawn(
        "server_p8_consumers_b",
        &fx.config(),
        &["--role", "data-plane"],
    );
    first.wait_ready(STARTUP).await.unwrap();
    second.wait_ready(STARTUP).await.unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;
    let pool = fx.db.pool().await.unwrap();
    let rows =
        sqlx::query!("SELECT name, config FROM integrations WHERE kind = 'internal' ORDER BY name")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0].config, json!({"consumer": "alert_router"}));
    assert_eq!(rows[1].config, json!({"consumer": "guardrail_logging"}));
    assert_eq!(
        rows[2].config,
        json!({"consumer": "guardrail_logging_only"})
    );
    assert_eq!(rows[3].config, json!({"consumer": "smart_router_rollup"}));
    assert_eq!(
        rows[4].config,
        json!({"consumer": "smart_router_shadow_eval"})
    );
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn invitation_route_is_exposed_only_with_a_delivery_implementation() {
    let fx = Fixture::new("server_p8_invitation");
    let server = fx.spawn("server_p8_invitation", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let body = json!({"org_id": Ulid::new().to_string(), "email": "nobody@example.test", "role": "member"})
        .to_string();
    let (status, _) = http(
        &server,
        "POST",
        "/admin/v1/invitations",
        &[("Content-Type", "application/json")],
        &body,
    )
    .await;
    assert_eq!(status, 401, "the route is mounted and asks for credentials");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_p8_job_reports_last_success_metric() {
    let fx = Fixture::new("server_p8_metrics");
    let server = fx.spawn("server_p8_metrics", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let (status, text) = server.get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!(status, 200);
    for job in P8_JOBS.into_iter().chain([
        "event_log_retention",
        "finops_export",
        "alert_detector_user_spend",
    ]) {
        let series = format!("litellm_job_last_success_timestamp_seconds{{job=\"{job}\"");
        assert!(text.contains(&series), "no last-success series for {job}");
    }
}

async fn all_destinations_down(fx: &Fixture, server: &ServerProcess, fake: &FakeDestination) {
    let auth = format!("Bearer {MASTER}");
    let json_headers = [
        ("Authorization", auth.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, reply) = http(
        server,
        "POST",
        "/admin/v1/bootstrap",
        &json_headers,
        &json!({"email": "first-admin@example.test", "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{reply}");
    let pool = fx.db.pool().await.unwrap();
    let org = sqlx::query_scalar!("SELECT id FROM organizations ORDER BY created_at LIMIT 1")
        .fetch_one(&pool)
        .await
        .unwrap();
    let (status, reply) = http(
        server,
        "POST",
        "/admin/v1/integrations",
        &json_headers,
        &json!({
            "scope": {"type": "global"},
            "kind": "generic_api",
            "name": "down",
            "config": {"endpoint": fake.endpoint(), "log_format": "ndjson"},
        })
        .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{reply}");
    sqlx::query!(
        "INSERT INTO plugin_consents (org_id, target_kind, target_id, consented_by) \
         SELECT $1, 'integration', id, 'test' FROM integrations WHERE name = 'down'",
        org,
    )
    .execute(&pool)
    .await
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(40);
    let mut n = 0;
    while fake.received().is_empty() {
        n += 1;
        let event = usage_event(n, Ulid::from(org), Ulid::new(), None);
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata) \
             VALUES ($1, 'usage', $2, $3, $4)",
            uuid::Uuid::from(event.event_id.ulid()),
            org,
            uuid::Uuid::from(event.team.ulid()),
            serde_json::to_value(&event).unwrap(),
        )
        .execute(&pool)
        .await
        .unwrap();
        assert!(Instant::now() < deadline, "the destination was never tried");
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    pool.close().await;
    let (status, _) = server.get("/health/ready").await.unwrap();
    assert_eq!(status, 200, "readiness does not depend on destinations");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn all_destinations_down_does_not_change_request_latency_or_readiness() {
    let fx = Fixture::new("server_p8_down");
    let fake = FakeDestination::start().await.unwrap();
    fake.set(Behavior::Status(503));
    let mut config = with_master_key(&fx);
    set(
        &mut config,
        "http.egress.allow_private_cidrs",
        toml::Value::Array(vec![toml::Value::String("127.0.0.0/8".to_owned())]),
    );
    let server = fx.spawn("server_p8_down", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    all_destinations_down(&fx, &server, &fake).await;
    let started = Instant::now();
    let (status, _) = server.get("/health/live").await.unwrap();
    assert_eq!(status, 200);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn spend_capture_endpoint_that_could_leak_the_admin_key_exits_2() {
    let fx = Fixture::new("server_p8_spend_capture");
    let admin_key = "sk-admin-marker-must-not-appear";
    for (index, endpoint) in [
        "http://api.example.com/v1/organization/costs",
        "https://user:pass@api.example.com/costs",
        "https://api.example.com/costs?next=1",
        "not a url",
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = fx.config();
        set(
            &mut config,
            "alerting.spend_capture.openai.admin_key",
            admin_key.into(),
        );
        set(
            &mut config,
            "alerting.spend_capture.openai.endpoint",
            endpoint.into(),
        );
        let (code, stderr) = check(&format!("server_p8_spend_capture_{index}"), &config);
        assert_eq!(code, Some(2), "{endpoint}: {stderr}");
        assert!(
            stderr.contains("alerting.spend_capture.openai.endpoint"),
            "{endpoint}: {stderr}"
        );
        assert!(!stderr.contains(admin_key), "{stderr}");
    }
}
