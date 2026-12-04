//! The server as the management plane assembles it (plan P10 Task 46; design §8.12, §4.1): the
//! management API and the console by role, the request log writer and its jobs, the `[admin]`,
//! `[console]`, `[request_log]` and `[system]` sections, and what the two instances of a split
//! deployment share.

use std::time::{Duration, Instant};

use litellm_test_suite::server::{ServerProcess, run};
use serde_json::{Value, json};
use serial_test::serial;
use sqlx::PgPool;

use super::config::check_config;
use super::p3_wiring::{Live, Setup, post_request, send};
use super::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use super::startup::startup_steps;
use super::{Fixture, STARTUP, STARTUP_STEPS, set, str_field};

/// The leader-elected jobs of the request log and of the spend exports.
const P10_JOBS: [&str; 6] = [
    "request_log_partitions",
    "request_log_retention",
    "request_log_short_retention",
    "request_log_erasure",
    "spend_export",
    "spend_export_cleanup",
];

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

/// A request log writer that holds a batch for 3 s, so that only the drain at SIGTERM (or the
/// batch interval) writes it.
fn slow_batches(config: &mut toml::Table) {
    set(config, "request_log.batch_interval", text("3s"));
}

fn request_log_off(config: &mut toml::Table) {
    set(config, "request_log.enabled", toml::Value::Boolean(false));
}

fn console_off(config: &mut toml::Table) {
    set(config, "console.enabled", toml::Value::Boolean(false));
}

async fn logged_requests(pool: &PgPool) -> i64 {
    // The chat calls only: the harness asks `/v1/models` before it chats, and that is a logged call too.
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM request_logs WHERE outcome = 'success' AND route_family = 'chat'"#
    )
        .fetch_one(pool)
        .await
        .unwrap()
}

/// The settled spend events of the database and their summed cost.
async fn ledger(pool: &PgPool) -> (i64, String) {
    let row = sqlx::query!(
        r#"SELECT count(*) AS "events!", COALESCE(sum(cost), 0)::text AS "cost!" FROM spend_events"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.events, row.cost)
}

async fn wait_for_logged_requests(pool: &PgPool, wanted: i64) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while logged_requests(pool).await < wanted {
        assert!(
            Instant::now() < deadline,
            "the request log never held {wanted} rows"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_and_console_routes_exist_for_all_and_admin_roles_and_are_absent_for_data_plane() {
    let fx = Fixture::new("server_p10_roles");
    let all = fx.spawn("server_p10_roles_all", &fx.config(), &["--role", "all"]);
    let admin = fx.spawn("server_p10_roles_admin", &fx.config(), &["--role", "admin"]);
    let data_plane = fx.spawn(
        "server_p10_roles_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    for server in [&all, &admin, &data_plane] {
        server.wait_ready(STARTUP).await.unwrap();
    }
    for server in [&all, &admin] {
        let (status, body) = http(server, "GET", "/admin/v1/license", &[], "").await;
        assert_eq!(
            status, 401,
            "the management API asks for credentials: {body}"
        );
        // The console is not built into the test binary: `/ui` answers either way, never 404.
        let (status, body) = http(server, "GET", "/ui", &[], "").await;
        assert!(matches!(status, 200 | 503), "/ui answered {status}: {body}");
        let (status, body) = http(server, "GET", "/", &[], "").await;
        assert!(
            (300..400).contains(&status),
            "the root redirects to the console: {status} {body}"
        );
    }
    for path in ["/admin/v1/license", "/ui"] {
        let (status, body) = http(&data_plane, "GET", path, &[], "").await;
        assert_eq!(
            status, 404,
            "{path} must not exist on the data plane: {body}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn vector_store_admin_routes_are_served_by_all_and_admin_and_not_by_data_plane() {
    let fx = Fixture::new("server_p10_vector_store_roles");
    let all = fx.spawn("server_p10_vs_roles_all", &fx.config(), &["--role", "all"]);
    let admin = fx.spawn(
        "server_p10_vs_roles_admin",
        &fx.config(),
        &["--role", "admin"],
    );
    let data_plane = fx.spawn(
        "server_p10_vs_roles_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    for server in [&all, &admin, &data_plane] {
        server.wait_ready(STARTUP).await.unwrap();
    }
    for server in [&all, &admin] {
        for path in [
            "/admin/v1/vector-stores",
            "/admin/v1/vector-stores/vs-lgw_x",
        ] {
            let (status, body) = http(server, "GET", path, &[], "").await;
            assert_eq!(status, 401, "{path} asks for credentials: {body}");
        }
    }
    for path in [
        "/admin/v1/vector-stores",
        "/admin/v1/vector-stores/vs-lgw_x",
    ] {
        let (status, body) = http(&data_plane, "GET", path, &[], "").await;
        assert_eq!(
            status, 404,
            "{path} must not exist on the data plane: {body}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn console_toggle_off_removes_ui_routes_but_keeps_the_admin_api() {
    let fx = Fixture::new("server_p10_console_off");
    let mut config = fx.config();
    console_off(&mut config);
    let server = fx.spawn("server_p10_console_off", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    for path in ["/ui", "/", "/swagger", "/robots.txt"] {
        let (status, body) = http(&server, "GET", path, &[], "").await;
        assert_eq!(status, 404, "{path} is a console route: {body}");
    }
    let (status, body) = http(&server, "GET", "/admin/v1/license", &[], "").await;
    assert_eq!(status, 401, "the management API stays: {body}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_steps_unchanged_and_p10_jobs_registered() {
    let fx = Fixture::new("server_p10_steps");
    let server = fx.spawn("server_p10_steps", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| super::is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);

    let pool = fx.db.pool().await.unwrap();
    let names: Vec<String> = P10_JOBS.iter().map(|name| (*name).to_owned()).collect();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let rows = sqlx::query!(
            "SELECT job_name, leader_instance_id FROM job_runs WHERE job_name = ANY($1)",
            &names[..]
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        let led = rows
            .iter()
            .filter(|row| row.leader_instance_id.is_some())
            .count();
        if rows.len() == P10_JOBS.len() && led == P10_JOBS.len() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "{} of {} jobs elected: {:?}",
            led,
            P10_JOBS.len(),
            rows.iter()
                .map(|row| row.job_name.as_str())
                .collect::<Vec<_>>()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    pool.close().await;
}

fn writer_started(server: &ServerProcess) -> bool {
    server
        .log_lines()
        .iter()
        .any(|line| str_field(line, "event") == Some("request_log_writer_started"))
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn request_log_writer_runs_on_data_plane_roles_and_flushes_on_sigterm_within_grace() {
    {
        let fx = Fixture::new("server_p10_writer_roles");
        let all = fx.spawn("server_p10_writer_all", &fx.config(), &["--role", "all"]);
        let data_plane = fx.spawn(
            "server_p10_writer_data_plane",
            &fx.config(),
            &["--role", "data-plane"],
        );
        let admin = fx.spawn(
            "server_p10_writer_admin",
            &fx.config(),
            &["--role", "admin"],
        );
        for server in [&all, &data_plane, &admin] {
            server.wait_ready(STARTUP).await.unwrap();
        }
        assert!(writer_started(&all), "the all role runs the writer");
        assert!(
            writer_started(&data_plane),
            "the data plane runs the writer"
        );
        assert!(!writer_started(&admin), "the admin role admits no request");
    }

    let mut live = Live::open(
        "server_p10_writer_flush",
        Setup {
            tune: slow_batches,
            ..Setup::default()
        },
    )
    .await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    live.gateway.server.sigterm().unwrap();
    let started = Instant::now();
    let status = live
        .gateway
        .server
        .wait_exit(Duration::from_secs(20))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", live.server().output_text());
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "the server stopped within its grace periods"
    );
    assert!(
        logged_requests(live.pool()).await >= 1,
        "the record of the answered call was written before the process ended"
    );
}

/// The settled ledger and the success rows of one answered chat call under `tune`.
async fn answered_call(
    case: &str,
    tune: fn(&mut toml::Table),
    wanted_rows: i64,
) -> (Value, (i64, String), i64) {
    let live = Live::open(
        case,
        Setup {
            tune,
            ..Setup::default()
        },
    )
    .await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    if wanted_rows > 0 {
        wait_for_logged_requests(live.pool(), wanted_rows).await;
    } else {
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    let answer = reply.json()["choices"].clone();
    (
        answer,
        ledger(live.pool()).await,
        logged_requests(live.pool()).await,
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn full_request_step_order_with_request_log_enqueue() {
    let (logged_answer, logged_ledger, logged_rows) =
        answered_call("server_p10_step_order_logged", |_| {}, 1).await;
    let (plain_answer, plain_ledger, plain_rows) =
        answered_call("server_p10_step_order_plain", request_log_off, 0).await;
    assert_eq!(
        logged_answer, plain_answer,
        "enqueueing the record changes nothing the caller sees"
    );
    assert_eq!(
        logged_ledger, plain_ledger,
        "the call settles the same ledger with and without the request log"
    );
    assert_eq!(logged_ledger.0, 1, "one settled event for the one call");
    assert_eq!(logged_rows, 1, "step 10 wrote the one record");
    assert_eq!(plain_rows, 0, "a disabled request log writes nothing");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn bad_p10_config_exits_2_with_key_paths_only() {
    let fx = Fixture::new("server_p10_bad_config");
    let cases: [(&str, toml::Value, &str); 11] = [
        (
            "request_log.batch_interval",
            text("30s"),
            "request_log.batch_interval",
        ),
        (
            "admin.rate_limit.read_per_min",
            toml::Value::Integer(0),
            "admin.rate_limit.read_per_min",
        ),
        (
            "admin.limits.bulk_max_items",
            toml::Value::Integer(0),
            "admin.limits.bulk_max_items",
        ),
        (
            "admin.limits.export_max_rows",
            toml::Value::Integer(0),
            "admin.limits.export_max_rows",
        ),
        (
            "console.root_redirect",
            text("//evil-host.example/x"),
            "console.root_redirect",
        ),
        (
            "console.data_plane_url",
            text("ftp://evil-host.example"),
            "console.data_plane_url",
        ),
        (
            "console.console_url",
            text("https://user:secret@console.example.test/"),
            "console.console_url",
        ),
        (
            "console.console_url",
            text("https://console.example.test/?next=elsewhere"),
            "console.console_url",
        ),
        (
            "request_log.queue_capacity",
            toml::Value::Integer(0),
            "request_log.queue_capacity",
        ),
        (
            "request_log.rollup_days",
            toml::Value::Integer(0),
            "request_log.rollup_days",
        ),
        (
            "system.egress_ips",
            toml::Value::Array(vec![text("not-an-ip-evil")]),
            "system.egress_ips",
        ),
    ];
    for (index, (key, value, reported)) in cases.into_iter().enumerate() {
        let mut config = fx.config();
        set(&mut config, key, value);
        let (code, stderr) = check_config(
            &format!("server_p10_bad_config_{index}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(reported), "{key}: {stderr}");
        assert!(
            !stderr.contains("evil"),
            "{key}: the value of the key is echoed: {stderr}"
        );
    }
}

async fn bearer_json(
    server: &ServerProcess,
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

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_throttle_and_idempotency_work_across_two_instances() {
    let fx = Fixture::new("server_p10_two_instances");
    let mut config = with_master_key(&fx);
    set(
        &mut config,
        "admin.rate_limit.read_per_min",
        toml::Value::Integer(3),
    );
    let a = fx.spawn("server_p10_two_instances_a", &config, &["--role", "admin"]);
    let b = fx.spawn("server_p10_two_instances_b", &config, &["--role", "admin"]);
    for server in [&a, &b] {
        server.wait_ready(STARTUP).await.unwrap();
    }
    let (status, body) = bearer_json(
        &a,
        "POST",
        "/admin/v1/bootstrap",
        &[],
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}),
    )
    .await;
    assert_eq!(status, 201, "{body}");

    // One organization, and one export request sent to both instances under the same key.
    let (status, org) = bearer_json(
        &a,
        "POST",
        "/admin/v1/organizations",
        &[],
        &json!({"name": "p10-two-instances"}),
    )
    .await;
    assert_eq!(status, 201, "{org}");
    let request = json!({
        "org_id": org["id"],
        "format": "csv",
        "from": "2026-03-01",
        "to": "2026-03-31",
    });
    let key = [("Idempotency-Key", "two-instances-export-1")];
    let (first_status, first) =
        bearer_json(&a, "POST", "/admin/v1/spend/exports", &key, &request).await;
    assert_eq!(first_status, 201, "{first}");
    let (second_status, second) =
        bearer_json(&b, "POST", "/admin/v1/spend/exports", &key, &request).await;
    assert_eq!(
        second_status, 200,
        "the second instance replays the first answer: {second}"
    );
    assert_eq!(first["id"], second["id"], "one export for one key");

    // Reads alternate between the instances; each sees only two of the first four calls, so a
    // 429 within the first five proves the counter is shared.
    let mut first_refusal = None;
    for call in 0..7 {
        let server = if call % 2 == 0 { &a } else { &b };
        let (status, _) = bearer_json(server, "GET", "/admin/v1/license", &[], &json!({})).await;
        if status == 429 {
            first_refusal = Some(call);
            break;
        }
    }
    let refused_at = first_refusal.expect("the shared read limit was never reached");
    assert!(
        refused_at <= 4,
        "the instances count separately: the first refusal came at call {refused_at}"
    );
}

#[test]
fn openapi_subcommand_prints_the_document_without_starting_the_server() {
    let out = run(&["openapi"], &[]).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let document: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(document["openapi"].is_string());
    for path in [
        "/admin/v1/organizations",
        "/admin/v1/request-logs",
        "/admin/v1/system/kek",
    ] {
        assert!(
            document["paths"][path].is_object(),
            "{path} is not in the management document"
        );
    }
    let out = run(&["openapi", "data-plane"], &[]).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let document: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(document["paths"]["/v1/chat/completions"].is_object());
    assert!(document["paths"]["/admin/v1/organizations"].is_null());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn split_roles_serve_console_and_data_plane_with_cross_origin_playground_call() {
    const CONSOLE_ORIGIN: &str = "https://console.example.test";
    let fx = Fixture::new("server_p10_split_roles");
    let mut data_config = fx.config();
    set(
        &mut data_config,
        "server.inbound.data_plane_cors_origins",
        toml::Value::Array(vec![text(CONSOLE_ORIGIN)]),
    );
    let data_plane = fx.spawn(
        "server_p10_split_data_plane",
        &data_config,
        &["--role", "data-plane"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    let mut admin_config = fx.config();
    set(
        &mut admin_config,
        "console.data_plane_url",
        text(&data_plane.base_url()),
    );
    let admin = fx.spawn(
        "server_p10_split_admin",
        &admin_config,
        &["--role", "admin"],
    );
    admin.wait_ready(STARTUP).await.unwrap();

    let (status, body) = http(&admin, "GET", "/ui/v1/config", &[], "").await;
    assert_eq!(status, 200, "{body}");
    let config: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        config["data_plane_base_url"],
        json!(data_plane.base_url()),
        "the console is told where the data plane is"
    );
    let (status, body) = http(&admin, "POST", "/v1/chat/completions", &[], "{}").await;
    assert_eq!(status, 404, "the admin role serves no inference: {body}");

    // The playground's call: from the console's origin to the data plane, with no key here, so
    // the answer is 401 and carries the CORS headers of the configured origin only.
    let allowed = send(
        data_plane.port(),
        &post_request(
            "/v1/chat/completions",
            None,
            &[("Origin", CONSOLE_ORIGIN)],
            "{}",
        ),
    )
    .await;
    assert_eq!(allowed.status, 401, "{}", allowed.body);
    assert_eq!(
        allowed.header("access-control-allow-origin"),
        Some(CONSOLE_ORIGIN)
    );
    let other = send(
        data_plane.port(),
        &post_request(
            "/v1/chat/completions",
            None,
            &[("Origin", "https://other.example.test")],
            "{}",
        ),
    )
    .await;
    assert_eq!(other.header("access-control-allow-origin"), None);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn policy_previews_and_templates_are_served_by_all_and_admin_and_absent_on_data_plane() {
    let fx = Fixture::new("server_policy_roles");
    let all = fx.spawn("server_policy_roles_all", &fx.config(), &["--role", "all"]);
    let admin = fx.spawn(
        "server_policy_roles_admin",
        &fx.config(),
        &["--role", "admin"],
    );
    let data_plane = fx.spawn(
        "server_policy_roles_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    for server in [&all, &admin, &data_plane] {
        server.wait_ready(STARTUP).await.unwrap();
    }
    for server in [&all, &admin] {
        for (method, path) in [
            ("GET", "/admin/v1/policy-templates"),
            ("POST", "/admin/v1/policy-templates/suggest"),
            ("POST", "/admin/v1/policies/resolve"),
            ("POST", "/admin/v1/policies/test-pipeline"),
            ("GET", "/admin/v1/teams/01ARZ3NDEKTSV4RRFFQ69G5FAV/policies"),
        ] {
            let (status, body) = http(server, method, path, &[], "{}").await;
            assert_eq!(status, 401, "{method} {path} asks for credentials: {body}");
        }
    }
    for (method, path) in [
        ("GET", "/admin/v1/policy-templates"),
        ("POST", "/admin/v1/policies/resolve"),
    ] {
        let (status, body) = http(&data_plane, method, path, &[], "{}").await;
        assert_eq!(
            status, 404,
            "{method} {path} must not exist on the data plane: {body}"
        );
    }
}
