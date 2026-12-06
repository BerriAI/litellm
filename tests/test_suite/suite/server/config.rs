use std::time::{Duration, Instant};

use litellm_test_suite::server::{free_port, replace_file, run};
use litellm_test_suite::{dist_dir, workspace_root};
use serial_test::serial;

use super::{Fixture, STARTUP, is_step, set, str_field};

/// Runs `check-config` on `text` written to `dist/test_suite/<case>/`; exit code and stderr.
pub(super) fn check_config(case: &str, text: &str) -> (Option<i32>, String) {
    let path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&path, text).unwrap();
    let out = run(&["check-config", path.to_str().unwrap()], &[]).unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_reports_errors_with_key_paths() {
    let fx = Fixture::new("server_check_config");
    let valid = toml::to_string(&fx.config()).unwrap();
    assert_eq!(check_config("server_check_config_valid", &valid).0, Some(0));

    let mut unknown = fx.config();
    set(
        &mut unknown,
        "postgres.urll",
        toml::Value::String("x".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_check_config_unknown",
        &toml::to_string(&unknown).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("postgres"), "{stderr}");
    assert!(stderr.contains("urll"), "{stderr}");

    let mut no_url = fx.config();
    set(
        &mut no_url,
        "catalog.refresh_enabled",
        toml::Value::Boolean(true),
    );
    let (code, stderr) = check_config(
        "server_check_config_refresh",
        &toml::to_string(&no_url).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("catalog.refresh_url"), "{stderr}");

    let mut query_url = fx.config();
    set(
        &mut query_url,
        "catalog.refresh_enabled",
        toml::Value::Boolean(true),
    );
    set(
        &mut query_url,
        "catalog.refresh_url",
        toml::Value::String("https://example.com/catalog.json?token=abc".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_check_config_refresh_query",
        &toml::to_string(&query_url).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("`catalog`"), "{stderr}");
    assert!(stderr.contains("query"), "{stderr}");
    assert!(!stderr.contains("token=abc"), "{stderr}");

    let mut bad_ref = fx.config();
    let kek = bad_ref["kek"].as_array_mut().unwrap()[0]
        .as_table_mut()
        .unwrap();
    kek.insert(
        "source".to_owned(),
        toml::Value::String("secret://no-such-backend/x".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_check_config_secret_ref",
        &toml::to_string(&bad_ref).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("kek[0].source"), "{stderr}");

    let mut bad_origin = fx.config();
    set(
        &mut bad_origin,
        "server.inbound.data_plane_cors_origins",
        toml::Value::Array(vec![toml::Value::String(
            "https://ok.example\nx".to_owned(),
        )]),
    );
    let (code, stderr) = check_config(
        "server_check_config_origin",
        &toml::to_string(&bad_origin).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("server.inbound.data_plane_cors_origins"),
        "{stderr}"
    );

    let example = workspace_root().join("config/litellm.example.toml");
    let out = run(&["check-config", example.to_str().unwrap()], &[]).unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn catalog_refresh_is_disabled_by_default() {
    let fx = Fixture::new("server_catalog_default");
    let server = fx.spawn("server_catalog_default", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let pool = fx.db.pool().await.unwrap();
    // The admin jobs of this `all` instance were elected and ran: the scheduler is up.
    let deadline = Instant::now() + Duration::from_secs(30);
    let jobs = loop {
        let jobs: Vec<String> = sqlx::query_scalar!("SELECT job_name FROM job_runs")
            .fetch_all(&pool)
            .await
            .unwrap();
        if ["heartbeat_cleanup", "kek_rewrap", "dek_crypto_shred"]
            .iter()
            .all(|job| jobs.iter().any(|j| j == job))
        {
            break jobs;
        }
        assert!(Instant::now() < deadline, "admin jobs never ran: {jobs:?}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert!(!jobs.iter().any(|job| job == "catalog_refresh"), "{jobs:?}");
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn log_level_hot_reload_and_restart_required_warning() {
    let fx = Fixture::new("server_hot_reload");
    let server = fx.spawn("server_hot_reload", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert!(
        !server
            .log_lines()
            .iter()
            .any(|line| line["level"] == "DEBUG")
    );

    let mut config: toml::Table =
        toml::from_str(&std::fs::read_to_string(server.config_path()).unwrap()).unwrap();
    set(
        &mut config,
        "log.level",
        toml::Value::String("debug".to_owned()),
    );
    replace_file(server.config_path(), &toml::to_string(&config).unwrap()).unwrap();
    server
        .wait_for_log(|line| line["level"] == "DEBUG", Duration::from_secs(10))
        .await
        .unwrap();
    // Debug output (including third-party crates) carries no secret either.
    tokio::time::sleep(Duration::from_secs(2)).await;
    let output = server.output_text();
    assert!(
        !output.contains(&fx.kek),
        "KEK material leaked at debug level"
    );
    assert!(
        !output.contains(&fx.pg_password),
        "PostgreSQL password leaked at debug level"
    );

    let other_port = free_port().unwrap();
    set(
        &mut config,
        "server.listen",
        toml::Value::String(format!("127.0.0.1:{other_port}")),
    );
    replace_file(server.config_path(), &toml::to_string(&config).unwrap()).unwrap();
    let warning = server
        .wait_for_log(
            |line| line["message"] == "config_change_requires_restart",
            Duration::from_secs(10),
        )
        .await
        .unwrap();
    assert_eq!(warning["level"], "WARN");
    assert!(
        str_field(&warning, "keys")
            .unwrap()
            .contains("server.listen")
    );
    let (status, _) = server.get("/health/live").await.unwrap();
    assert_eq!(status, 200);
    assert!(
        tokio::net::TcpStream::connect(("127.0.0.1", other_port))
            .await
            .is_err()
    );
}

#[test]
fn schema_hash_subcommand_prints_embedded_hash() {
    let out = run(&["schema-hash"], &[]).unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        xtask::db::schema_sha256(&workspace_root()).unwrap()
    );
}

/// A secret-looking value (a Redis URL with a password) unique to one test run.
fn pasted_secret() -> String {
    format!("redis://:pw{}@cache.internal:6379", ulid::Ulid::new()).to_lowercase()
}

/// `fx.config()` with `path = value`.
fn with(fx: &Fixture, path: &str, value: toml::Value) -> String {
    let mut config = fx.config();
    set(&mut config, path, value);
    toml::to_string(&config).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_never_echoes_a_mistyped_value() {
    let fx = Fixture::new("server_config_no_echo");
    let secret = pasted_secret();
    // A string where a list, a mode, a duration and a number belong: each type or format
    // error names the key and its category only.
    for (n, (key, category)) in [
        ("redis.urls", "invalid type"),
        ("redis.mode", "unknown variant"),
        ("heartbeat.interval", "invalid duration"),
        ("server.http1.max_buf_size", "invalid type"),
    ]
    .into_iter()
    .enumerate()
    {
        let text = with(&fx, key, toml::Value::String(secret.clone()));
        let (code, stderr) = check_config(&format!("server_config_no_echo_{n}"), &text);
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
        assert!(stderr.contains(category), "{key}: {stderr}");
        assert!(
            !stderr.contains(&secret),
            "{key} echoed its value: {stderr}"
        );
        assert!(!stderr.contains("cache.internal"), "{key}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_with_a_mistyped_secret_exits_2_without_echoing_it() {
    let fx = Fixture::new("server_config_no_echo_start");
    let secret = pasted_secret();
    let mut config = fx.config();
    set(
        &mut config,
        "redis.urls",
        toml::Value::String(secret.clone()),
    );
    let mut server = fx.spawn("server_config_no_echo_start", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "error_kind"), Some("config_invalid"));
    assert_eq!(str_field(&failed, "step"), Some("bootstrap_config"));
    assert!(str_field(&failed, "error").unwrap().contains("redis.urls"));
    assert!(
        !server.output_text().contains(&secret),
        "{}",
        server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn hot_reload_failure_never_echoes_a_mistyped_value() {
    let fx = Fixture::new("server_reload_no_echo");
    let server = fx.spawn("server_reload_no_echo", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let secret = pasted_secret();
    let reload_failures = |server: &litellm_test_suite::server::ServerProcess| {
        server
            .log_lines()
            .into_iter()
            .filter(|line| line["message"] == "config_reload_failed")
            .collect::<Vec<_>>()
    };
    for (n, key) in ["redis.urls", "redis.mode"].into_iter().enumerate() {
        let text = with(&fx, key, toml::Value::String(secret.clone()));
        // `listen` is rewritten by the spawn helper; keep the running port so only `key` is wrong.
        let mut config: toml::Table = toml::from_str(&text).unwrap();
        let running: toml::Table =
            toml::from_str(&std::fs::read_to_string(server.config_path()).unwrap()).unwrap();
        set(
            &mut config,
            "server.listen",
            running["server"]["listen"].clone(),
        );
        replace_file(server.config_path(), &toml::to_string(&config).unwrap()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        let failures = loop {
            let failures = reload_failures(&server);
            if failures.len() > n {
                break failures;
            }
            assert!(Instant::now() < deadline, "{}", server.output_text());
            tokio::time::sleep(Duration::from_millis(100)).await;
        };
        let warning = &failures[n];
        assert_eq!(warning["level"], "WARN");
        assert!(
            str_field(warning, "error").unwrap().contains(key),
            "{warning}"
        );
    }
    assert!(
        !server.output_text().contains(&secret),
        "{}",
        server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_rejects_malformed_connection_urls() {
    let fx = Fixture::new("server_config_urls");
    let cases = [
        (
            "postgres.url",
            toml::Value::String("not a url".to_owned()),
            "postgres.url",
            "PostgreSQL URL",
        ),
        (
            "postgres.listen_url",
            toml::Value::String("http://db.internal/litellm".to_owned()),
            "postgres.listen_url",
            "PostgreSQL URL",
        ),
        (
            "redis.url",
            toml::Value::String("cache.internal:6379".to_owned()),
            "redis.url",
            "Redis URL",
        ),
    ];
    for (n, (path, value, key, reason)) in cases.into_iter().enumerate() {
        let (code, stderr) =
            check_config(&format!("server_config_urls_{n}"), &with(&fx, path, value));
        assert_eq!(code, Some(2), "{path}: {stderr}");
        assert!(stderr.contains(key), "{path}: {stderr}");
        assert!(stderr.contains(reason), "{path}: {stderr}");
        assert!(
            !stderr.contains("internal"),
            "{path} echoed its value: {stderr}"
        );
    }

    let mut cluster = fx.config();
    set(
        &mut cluster,
        "redis.mode",
        toml::Value::String("cluster".to_owned()),
    );
    super::unset(&mut cluster, "redis.url");
    set(
        &mut cluster,
        "redis.urls",
        toml::Value::Array(vec![
            toml::Value::String("redis://127.0.0.1:7000".to_owned()),
            toml::Value::String("nonsense".to_owned()),
        ]),
    );
    let (code, stderr) = check_config(
        "server_config_urls_cluster",
        &toml::to_string(&cluster).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("redis.urls[1]"), "{stderr}");
    assert!(stderr.contains("Redis URL"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_enforces_interval_ordering() {
    let fx = Fixture::new("server_config_intervals");
    for (n, (settings, key)) in [
        (
            [
                ("config_sync.check_interval", "2m"),
                ("config_sync.deadline", "2m"),
            ],
            "config_sync.check_interval",
        ),
        (
            [
                ("readiness.probe_interval", "20s"),
                ("readiness.probe_max_age", "15s"),
            ],
            "readiness.probe_interval",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = fx.config();
        for (path, value) in settings {
            set(&mut config, path, toml::Value::String(value.to_owned()));
        }
        let (code, stderr) = check_config(
            &format!("server_config_intervals_{n}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
        assert!(stderr.contains("must be shorter than"), "{key}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn trusted_proxies_bounds() {
    let fx = Fixture::new("server_config_trusted_proxies");
    let key = "server.trusted_proxies.xff_hops";
    for hops in [0, 9] {
        let text = with(&fx, key, toml::Value::Integer(hops));
        let (code, stderr) = check_config(&format!("server_config_xff_hops_{hops}"), &text);
        assert_eq!(code, Some(2), "{hops}: {stderr}");
        assert!(stderr.contains(key), "{hops}: {stderr}");
        assert!(!stderr.contains("cidrs"), "{hops}: {stderr}");
    }
    let mut valid = fx.config();
    set(&mut valid, key, toml::Value::Integer(8));
    set(
        &mut valid,
        "server.trusted_proxies.cidrs",
        toml::Value::Array(vec![
            toml::Value::String("10.0.0.0/8".to_owned()),
            toml::Value::String("2001:db8::/32".to_owned()),
        ]),
    );
    let (code, stderr) = check_config(
        "server_config_trusted_proxies_valid",
        &toml::to_string(&valid).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let bad_cidr = with(
        &fx,
        "server.trusted_proxies.cidrs",
        toml::Value::Array(vec![toml::Value::String("10.0.0.0/33".to_owned())]),
    );
    let (code, stderr) = check_config("server_config_trusted_proxies_cidr", &bad_cidr);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("server.trusted_proxies.cidrs"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_validates_the_org_egress_switch() {
    let fx = Fixture::new("server_config_egress");
    let key = "http.egress.org_hostname_targets_behind_proxy";
    let refuse = toml::Value::String("refuse".to_owned());

    let (code, stderr) = check_config(
        "server_config_egress_no_proxy",
        &with(&fx, key, refuse.clone()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains(key), "{stderr}");
    assert!(stderr.contains("requires http.proxy"), "{stderr}");

    let mut proxied = fx.config();
    set(&mut proxied, key, refuse);
    set(
        &mut proxied,
        "http.proxy",
        toml::Value::String("http://127.0.0.1:3128".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_config_egress_proxy",
        &toml::to_string(&proxied).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");

    let unknown = with(&fx, key, toml::Value::String("allow".to_owned()));
    let (code, stderr) = check_config("server_config_egress_unknown", &unknown);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains(key), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_bounds_the_guardrail_keys() {
    let fx = Fixture::new("server_config_guardrails");
    for (key, value) in [
        ("guardrails.output_chars_per_token", 0),
        ("guardrails.output_chars_per_token", 4097),
        ("guardrails.results_retention_days", 0),
        ("guardrails.results_retention_days", 3651),
    ] {
        let text = with(&fx, key, toml::Value::Integer(value));
        let (code, stderr) = check_config(&format!("server_config_{key}_{value}"), &text);
        assert_eq!(code, Some(2), "{key}={value}: {stderr}");
        assert!(
            stderr.contains(key.rsplit('.').next().unwrap()),
            "{key}={value}: {stderr}"
        );
    }
    let mut valid = fx.config();
    set(
        &mut valid,
        "guardrails.output_chars_per_token",
        toml::Value::Integer(128),
    );
    set(
        &mut valid,
        "guardrails.results_retention_days",
        toml::Value::Integer(30),
    );
    let (code, stderr) = check_config(
        "server_config_guardrails_valid",
        &toml::to_string(&valid).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    // User ruling 2026-12-06 (ruling 73): both ends of the range are accepted as written.
    for edge in [1, 4096] {
        let text = with(
            &fx,
            "guardrails.output_chars_per_token",
            toml::Value::Integer(edge),
        );
        let (code, stderr) = check_config(&format!("server_config_guardrails_chars_{edge}"), &text);
        assert_eq!(code, Some(0), "output_chars_per_token={edge}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_reads_the_global_no_log_switch_as_a_boolean() {
    let fx = Fixture::new("server_config_no_log_switch");
    let mut valid = fx.config();
    set(
        &mut valid,
        "logging.global_disable_no_log_param",
        toml::Value::Boolean(true),
    );
    let (code, stderr) = check_config(
        "server_config_no_log_switch_valid",
        &toml::to_string(&valid).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let text = with(
        &fx,
        "logging.global_disable_no_log_param",
        toml::Value::Integer(1),
    );
    let (code, stderr) = check_config("server_config_no_log_switch_type", &text);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("global_disable_no_log_param"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn body_retention_cap_is_configurable_and_at_least_one_day() {
    let fx = Fixture::new("server_body_retention_cap");
    let mut ok = fx.config();
    set(
        &mut ok,
        "retention.body_retention_cap_days",
        toml::Value::Integer(90),
    );
    let (code, _) = check_config(
        "server_body_retention_cap_ok",
        &toml::to_string(&ok).unwrap(),
    );
    assert_eq!(code, Some(0));
    let mut zero = fx.config();
    set(
        &mut zero,
        "retention.body_retention_cap_days",
        toml::Value::Integer(0),
    );
    let (code, stderr) = check_config(
        "server_body_retention_cap_zero",
        &toml::to_string(&zero).unwrap(),
    );
    assert_ne!(code, Some(0));
    assert!(
        stderr.contains("retention.body_retention_cap_days"),
        "{stderr}"
    );
}

/// Ruling 130: the telemetry report retention keeps at least one day; zero is refused at load.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn telemetry_report_retention_of_zero_days_is_refused_naming_the_key() {
    let fx = Fixture::new("server_telemetry_report_retention");
    let mut config = fx.config();
    set(
        &mut config,
        "retention.telemetry_report_days",
        toml::Value::Integer(0),
    );
    let (code, stderr) = check_config(
        "server_telemetry_report_retention_zero",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("retention.telemetry_report_days"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn smart_router_retention_is_at_least_one_day_and_the_marker_retention_covers_the_event_log()
{
    let fx = Fixture::new("server_smart_router_retention");
    for (case, key, value) in [
        ("baseline_zero", "retention.autorouter_baseline_days", 0),
        ("marker_zero", "retention.smart_rollup_event_days", 0),
    ] {
        let mut config = fx.config();
        set(&mut config, key, toml::Value::Integer(value));
        let (code, stderr) = check_config(
            &format!("server_smart_router_retention_{case}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{case}: {stderr}");
        assert!(stderr.contains(key), "{case}: {stderr}");
    }
    let mut short = fx.config();
    set(
        &mut short,
        "retention.smart_rollup_event_days",
        toml::Value::Integer(1),
    );
    set_text(&mut short, "integrations.event_log_retention", "7d");
    let (code, stderr) = check_config(
        "server_smart_router_retention_marker_short",
        &toml::to_string(&short).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("retention.smart_rollup_event_days"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn smart_routing_durations_are_bounded() {
    let fx = Fixture::new("server_smart_routing_bounds");
    for (case, key, value) in [
        ("query_zero", "smart_routing.semantic_query_timeout", "0s"),
        ("query_long", "smart_routing.semantic_query_timeout", "61s"),
        (
            "recheck_zero",
            "smart_routing.embeddings_pending_recheck",
            "0s",
        ),
        (
            "adaptive_zero",
            "smart_routing.adaptive_cells_refresh",
            "0s",
        ),
        ("ttl_short", "smart_routing.session_state_ttl", "30s"),
        ("ttl_long", "smart_routing.session_state_ttl", "31d"),
        ("test_zero", "smart_routing.test_routing_timeout", "0s"),
        ("test_long", "smart_routing.test_routing_timeout", "121s"),
        (
            "replay_timeout_zero",
            "smart_routing.shadow_eval_call_timeout",
            "0s",
        ),
        (
            "replay_timeout_long",
            "smart_routing.shadow_eval_call_timeout",
            "601s",
        ),
    ] {
        let mut config = fx.config();
        set(&mut config, key, toml::Value::String(value.to_owned()));
        let (code, stderr) = check_config(
            &format!("server_smart_routing_{case}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{case}: {stderr}");
        assert!(stderr.contains(key), "{case}: {stderr}");
    }
    let mut ok = fx.config();
    set(
        &mut ok,
        "smart_routing.semantic_query_timeout",
        toml::Value::String("5s".to_owned()),
    );
    let (code, stderr) = check_config("server_smart_routing_ok", &toml::to_string(&ok).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

fn set_text(config: &mut toml::Table, path: &str, value: &str) {
    set(config, path, toml::Value::String(value.to_owned()));
}

/// `check-config` of the base config with `edit` applied: the exit code and stderr.
fn cache_config(case: &str, edit: impl Fn(&mut toml::Table)) -> (Option<i32>, String) {
    let fx = Fixture::new(case);
    let mut config = fx.config();
    edit(&mut config);
    check_config(case, &toml::to_string(&config).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn semantic_cache_section_needs_its_backend_settings() {
    let ok = |case: &str, edit: &dyn Fn(&mut toml::Table)| cache_config(case, edit);
    let (code, stderr) = ok("server_cache_semantic_redis", &|c| {
        set_text(c, "cache.semantic.backend", "redis")
    });
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = ok("server_cache_semantic_qdrant", &|c| {
        set_text(c, "cache.semantic.backend", "qdrant");
        set_text(
            c,
            "cache.semantic.qdrant.url",
            "http://qdrant.internal:6333/",
        );
        set_text(c, "cache.semantic.qdrant.collection", "litellm_semantic");
    });
    assert_eq!(code, Some(0), "{stderr}");

    let (code, stderr) = ok("server_cache_semantic_qdrant_missing", &|c| {
        set_text(c, "cache.semantic.backend", "qdrant")
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("cache.semantic.qdrant"), "{stderr}");
    let (code, stderr) = ok("server_cache_semantic_redis_with_qdrant", &|c| {
        set_text(c, "cache.semantic.backend", "redis");
        set_text(
            c,
            "cache.semantic.qdrant.url",
            "http://qdrant.internal:6333/",
        );
        set_text(c, "cache.semantic.qdrant.collection", "x");
    });
    assert_eq!(code, Some(2), "{stderr}");
    let (code, stderr) = ok("server_cache_semantic_path", &|c| {
        set_text(c, "cache.semantic.backend", "qdrant");
        set_text(
            c,
            "cache.semantic.qdrant.url",
            "http://qdrant.internal:6333/v1",
        );
        set_text(c, "cache.semantic.qdrant.collection", "x");
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("cache.semantic.qdrant.url"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn object_cache_section_validates_bucket_region_and_credentials() {
    let s3 = |c: &mut toml::Table| {
        set_text(c, "cache.object.backend", "s3");
        set_text(
            c,
            "cache.object.endpoint",
            "https://s3.eu-west-1.amazonaws.com/",
        );
        set_text(c, "cache.object.bucket", "litellm-cache");
        set_text(c, "cache.object.region", "eu-west-1");
    };
    let (code, stderr) = cache_config("server_cache_object_s3", s3);
    assert_eq!(code, Some(0), "{stderr}");

    type RefusedConfig = (&'static str, Box<dyn Fn(&mut toml::Table)>, &'static str);
    let refused: Vec<RefusedConfig> = vec![
        (
            "region_missing",
            Box::new(|c| {
                set_text(c, "cache.object.backend", "s3");
                set_text(c, "cache.object.endpoint", "https://s3.amazonaws.com/");
                set_text(c, "cache.object.bucket", "litellm-cache");
            }),
            "cache.object.region",
        ),
        (
            "one_key_only",
            Box::new(move |c| {
                s3(c);
                set_text(c, "cache.object.access_key_id", "secret://env/AWS_ID");
            }),
            "cache.object.access_key_id",
        ),
        (
            "bucket_with_a_slash",
            Box::new(move |c| {
                s3(c);
                set_text(c, "cache.object.bucket", "a/b");
            }),
            "cache.object.bucket",
        ),
        (
            "endpoint_with_a_path",
            Box::new(move |c| {
                s3(c);
                set_text(
                    c,
                    "cache.object.endpoint",
                    "https://s3.amazonaws.com/bucket",
                );
            }),
            "cache.object.endpoint",
        ),
        (
            "foreign_gcs_field",
            Box::new(|c| {
                set_text(c, "cache.object.backend", "gcs");
                set_text(
                    c,
                    "cache.object.endpoint",
                    "https://storage.googleapis.com/",
                );
                set_text(c, "cache.object.bucket", "litellm-cache");
                set_text(c, "cache.object.region", "eu");
            }),
            "cache.object.region",
        ),
        (
            "partial_azure_identity",
            Box::new(|c| {
                set_text(c, "cache.object.backend", "azure_blob");
                set_text(
                    c,
                    "cache.object.endpoint",
                    "https://acct.blob.core.windows.net/",
                );
                set_text(c, "cache.object.bucket", "litellm-cache");
                set_text(c, "cache.object.tenant_id", "tenant");
            }),
            "cache.object.tenant_id",
        ),
        (
            "object_cap_over_the_egress_limit",
            Box::new(move |c| {
                s3(c);
                set(
                    c,
                    "cache.object.max_object_bytes",
                    toml::Value::Integer(2_000_000),
                );
            }),
            "cache.object.max_object_bytes",
        ),
    ];
    for (name, edit, key) in refused {
        let (code, stderr) = cache_config(&format!("server_cache_object_{name}"), edit);
        assert_eq!(code, Some(2), "{name}: {stderr}");
        assert!(stderr.contains(key), "{name}: {stderr}");
    }
}

/// `[cache.redis_batch]` (appendix A.3.4 redis batch, ruling 70): the defaults load, and a flush
/// size or interval out of range, or the section beside an object store L2, is refused rather
/// than clamped.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn redis_batch_section_is_refused_out_of_range_and_beside_an_object_l2() {
    let (code, stderr) = cache_config("server_cache_redis_batch_defaults", |c| {
        set(
            c,
            "cache.redis_batch",
            toml::Value::Table(toml::Table::new()),
        );
    });
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = cache_config("server_cache_redis_batch_bounds", |c| {
        set(c, "cache.redis_batch.flush_size", toml::Value::Integer(1));
        set_text(c, "cache.redis_batch.flush_interval", "60s");
    });
    assert_eq!(code, Some(0), "{stderr}");

    type RefusedConfig = (&'static str, Box<dyn Fn(&mut toml::Table)>, &'static str);
    let refused: Vec<RefusedConfig> = vec![
        (
            "size_zero",
            Box::new(|c| set(c, "cache.redis_batch.flush_size", toml::Value::Integer(0))),
            "cache.redis_batch.flush_size",
        ),
        (
            "size_over_the_cap",
            Box::new(|c| {
                set(
                    c,
                    "cache.redis_batch.flush_size",
                    toml::Value::Integer(10_001),
                )
            }),
            "cache.redis_batch.flush_size",
        ),
        (
            "interval_zero",
            Box::new(|c| set_text(c, "cache.redis_batch.flush_interval", "0s")),
            "cache.redis_batch.flush_interval",
        ),
        (
            "interval_over_the_cap",
            Box::new(|c| set_text(c, "cache.redis_batch.flush_interval", "61s")),
            "cache.redis_batch.flush_interval",
        ),
        (
            "beside_an_object_l2",
            Box::new(|c| {
                set_text(c, "cache.object.backend", "s3");
                set_text(
                    c,
                    "cache.object.endpoint",
                    "https://s3.eu-west-1.amazonaws.com/",
                );
                set_text(c, "cache.object.bucket", "litellm-cache");
                set_text(c, "cache.object.region", "eu-west-1");
                set(c, "cache.redis_batch.flush_size", toml::Value::Integer(10));
            }),
            "cache.redis_batch",
        ),
    ];
    for (name, edit, key) in refused {
        let (code, stderr) = cache_config(&format!("server_cache_redis_batch_{name}"), edit);
        assert_eq!(code, Some(2), "{name}: {stderr}");
        assert!(stderr.contains(key), "{name}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn semantic_payload_cap_and_flush_bounds_are_validated() {
    let qdrant = |c: &mut toml::Table| {
        set_text(c, "cache.semantic.backend", "qdrant");
        set_text(
            c,
            "cache.semantic.qdrant.url",
            "http://qdrant.internal:6333/",
        );
        set_text(c, "cache.semantic.qdrant.collection", "litellm_semantic");
    };
    let (code, stderr) = cache_config("server_cache_semantic_cap_default", qdrant);
    assert_eq!(code, Some(0), "the default cap fits: {stderr}");

    let (code, stderr) = cache_config("server_cache_semantic_cap_over", |c| {
        qdrant(c);
        set(
            c,
            "cache.semantic.max_payload_bytes",
            toml::Value::Integer(400_000),
        );
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("cache.semantic.max_payload_bytes"),
        "{stderr}"
    );

    let (code, stderr) = cache_config("server_cache_semantic_cap_redis", |c| {
        set_text(c, "cache.semantic.backend", "redis");
        set(
            c,
            "cache.semantic.max_payload_bytes",
            toml::Value::Integer(400_000),
        );
    });
    assert_eq!(
        code,
        Some(0),
        "a Redis backend is not bound by the egress answer limit: {stderr}"
    );

    for (name, key, value) in [
        ("zero_scan", "cache.semantic.flush_scan_count", 0),
        ("zero_steps", "cache.semantic.flush_scan_steps", 0),
    ] {
        let (code, stderr) = cache_config(&format!("server_cache_semantic_{name}"), |c| {
            set_text(c, "cache.semantic.backend", "redis");
            set(c, key, toml::Value::Integer(value));
        });
        assert_ne!(code, Some(0), "{name}: {stderr}");
    }

    let s3 = |c: &mut toml::Table| {
        set_text(c, "cache.object.backend", "s3");
        set_text(
            c,
            "cache.object.endpoint",
            "https://s3.eu-west-1.amazonaws.com/",
        );
        set_text(c, "cache.object.bucket", "litellm-cache");
        set_text(c, "cache.object.region", "eu-west-1");
    };
    let (code, stderr) = cache_config("server_cache_object_page_over", |c| {
        s3(c);
        set(
            c,
            "cache.object.flush_page_size",
            toml::Value::Integer(1001),
        );
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("cache.object.flush_page_size"), "{stderr}");
    let (code, stderr) = cache_config("server_cache_object_flush_zero", |c| {
        s3(c);
        set(c, "cache.object.flush_max_pages", toml::Value::Integer(0));
    });
    assert_ne!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ui_plugins_section_accepts_its_bounds_and_refuses_values_outside_them() {
    let fx = Fixture::new("server_check_config_ui_plugins");
    let text = |key: &str, value: toml::Value| {
        let mut config = fx.config();
        set(&mut config, key, value);
        toml::to_string(&config).unwrap()
    };
    let string = |value: &str| toml::Value::String(value.to_owned());
    for (case, key, value) in [
        ("lifetime_min", "ui_plugins.claim_lifetime", string("5s")),
        ("lifetime_max", "ui_plugins.claim_lifetime", string("5m")),
        ("body_min", "ui_plugins.max_body_bytes", string("1KiB")),
        ("body_max", "ui_plugins.max_body_bytes", string("100MiB")),
        (
            "headers",
            "ui_plugins.custom_key_headers",
            toml::Value::Array(vec![string("x-deployment-key")]),
        ),
    ] {
        let (code, stderr) = check_config(
            &format!("server_check_config_ui_plugins_{case}"),
            &text(key, value),
        );
        assert_eq!(code, Some(0), "{case}: {stderr}");
    }
    for (case, key, value) in [
        ("lifetime_low", "ui_plugins.claim_lifetime", string("4s")),
        ("lifetime_high", "ui_plugins.claim_lifetime", string("301s")),
        ("body_low", "ui_plugins.max_body_bytes", string("0KiB")),
        ("body_high", "ui_plugins.max_body_bytes", string("101MiB")),
        (
            "header_case",
            "ui_plugins.custom_key_headers",
            toml::Value::Array(vec![string("X-Deployment-Key")]),
        ),
        (
            "header_name",
            "ui_plugins.custom_key_headers",
            toml::Value::Array(vec![string("not a header")]),
        ),
    ] {
        let (code, stderr) = check_config(
            &format!("server_check_config_ui_plugins_{case}"),
            &text(key, value),
        );
        assert_eq!(code, Some(2), "{case}: {stderr}");
        assert!(stderr.contains("ui_plugins"), "{case}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_health_reference_must_belong_to_the_backend_of_its_section() {
    let fx = Fixture::new("server_check_config_health_reference");
    let with_vault = |reference: &str| {
        let mut config = fx.config();
        set(
            &mut config,
            "secrets.vault.addr",
            toml::Value::String("https://vault.example.test:8200".to_owned()),
        );
        set(
            &mut config,
            "secrets.vault.auth.token.token",
            toml::Value::String("secret://env/VAULT_TOKEN".to_owned()),
        );
        set(
            &mut config,
            "secrets.vault.health_reference",
            toml::Value::String(reference.to_owned()),
        );
        toml::to_string(&config).unwrap()
    };
    let (code, stderr) = check_config(
        "server_check_config_health_reference_ok",
        &with_vault("secret://vault/kv/health#ok"),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = check_config(
        "server_check_config_health_reference_other_backend",
        &with_vault("secret://aws-sm/some-secret"),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("secrets.vault.health_reference"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn claude_code_telemetry_cap_is_configurable_and_never_zero() {
    let fx = Fixture::new("server_claude_code_telemetry_cap");
    let (code, stderr) = check_config(
        "server_claude_code_telemetry_cap_ok",
        &with(
            &fx,
            "inference.claude_code_telemetry_max_bytes",
            toml::Value::Integer(1_048_576),
        ),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = check_config(
        "server_claude_code_telemetry_cap_zero",
        &with(
            &fx,
            "inference.claude_code_telemetry_max_bytes",
            toml::Value::Integer(0),
        ),
    );
    assert_ne!(code, Some(0));
    assert!(
        stderr.contains("inference.claude_code_telemetry_max_bytes"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn beta_headers_private_networks_are_empty_by_default_and_never_metadata_ranges() {
    let fx = Fixture::new("server_beta_headers_cidrs");
    let cidrs = |ranges: &[&str]| {
        toml::Value::Array(
            ranges
                .iter()
                .map(|range| toml::Value::String((*range).to_owned()))
                .collect(),
        )
    };
    let (code, stderr) = check_config(
        "server_beta_headers_cidrs_default",
        &with(
            &fx,
            "catalog.beta_headers.refresh_url",
            toml::Value::String("https://example.com/beta.json".to_owned()),
        ),
    );
    assert_eq!(code, Some(0), "an empty list is the default: {stderr}");
    let (code, stderr) = check_config(
        "server_beta_headers_cidrs_internal",
        &with(
            &fx,
            "catalog.beta_headers.allow_private_cidrs",
            cidrs(&["10.0.0.0/8"]),
        ),
    );
    assert_eq!(code, Some(0), "{stderr}");
    for range in ["169.254.0.0/16", "100.100.100.200/32", "224.0.0.0/4"] {
        let (code, stderr) = check_config(
            "server_beta_headers_cidrs_forbidden",
            &with(
                &fx,
                "catalog.beta_headers.allow_private_cidrs",
                cidrs(&[range]),
            ),
        );
        assert_eq!(code, Some(2), "{range}: {stderr}");
        assert!(
            stderr.contains("catalog.beta_headers.allow_private_cidrs"),
            "{range}: {stderr}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_bounds_the_cli_login_key_lifetime() {
    let fx = Fixture::new("server_check_config_cli_ttl");
    let case = |name: &str, value: Option<&str>| {
        let mut config = fx.config();
        if let Some(value) = value {
            set(
                &mut config,
                "keys.cli_login_ttl",
                toml::Value::String(value.to_owned()),
            );
        }
        check_config(
            &format!("server_check_config_cli_ttl_{name}"),
            &toml::to_string(&config).unwrap(),
        )
    };
    assert_eq!(case("default", None).0, Some(0));
    assert_eq!(case("one_day", Some("1d")).0, Some(0));
    assert_eq!(case("one_year", Some("365d")).0, Some(0));
    for (name, value) in [("zero", "0s"), ("too_long", "366d"), ("forever", "100y")] {
        let (code, stderr) = case(name, Some(value));
        assert_eq!(code, Some(2), "{value}: {stderr}");
        assert!(stderr.contains("keys.cli_login_ttl"), "{stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn price_catalog_private_networks_never_overlap_metadata_ranges() {
    let fx = Fixture::new("server_catalog_cidrs");
    let enabled = |ranges: &[&str]| {
        let mut config = fx.config();
        set(
            &mut config,
            "catalog.refresh_enabled",
            toml::Value::Boolean(true),
        );
        set(
            &mut config,
            "catalog.refresh_url",
            toml::Value::String("https://example.com/prices.json".to_owned()),
        );
        set(
            &mut config,
            "catalog.allow_private_cidrs",
            toml::Value::Array(
                ranges
                    .iter()
                    .map(|range| toml::Value::String((*range).to_owned()))
                    .collect(),
            ),
        );
        toml::to_string(&config).unwrap()
    };
    let (code, stderr) = check_config("server_catalog_cidrs_internal", &enabled(&["10.0.0.0/8"]));
    assert_eq!(code, Some(0), "{stderr}");
    for range in ["169.254.0.0/16", "100.100.100.200/32", "224.0.0.0/4"] {
        let (code, stderr) = check_config("server_catalog_cidrs_forbidden", &enabled(&[range]));
        assert_eq!(code, Some(2), "{range}: {stderr}");
        assert!(
            stderr.contains("catalog.allow_private_cidrs"),
            "{range}: {stderr}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_accepts_only_supervised_task_names_for_the_fault_hook() {
    let fx = Fixture::new("server_check_config_fault_hook");
    let case = |name: &str, value: &str| {
        let mut config = fx.config();
        set(
            &mut config,
            "server.fault_end_task",
            toml::Value::String(value.to_owned()),
        );
        check_config(
            &format!("server_check_config_fault_hook_{name}"),
            &toml::to_string(&config).unwrap(),
        )
    };
    assert_eq!(case("known", "config_watcher").0, Some(0));
    let (code, stderr) = case("unknown", "no_such_loop");
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("server.fault_end_task"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn lease_ttl_above_the_reconciliation_sla_is_refused_and_equal_to_it_is_accepted() {
    let fx = Fixture::new("server_config_lease_ttl_cap");
    let case = |name: &str, lease_ttl: &str, sla: &str| {
        let mut config = fx.config();
        set(
            &mut config,
            "billing.lease_ttl",
            toml::Value::String(lease_ttl.to_owned()),
        );
        set(
            &mut config,
            "billing.retention.reconciliation_sla",
            toml::Value::String(sla.to_owned()),
        );
        check_config(
            &format!("server_config_lease_ttl_cap_{name}"),
            &toml::to_string(&config).unwrap(),
        )
    };
    let (code, stderr) = case("equal", "3d", "3d");
    assert_eq!(code, Some(0), "{stderr}");
    for (name, lease_ttl, sla) in [("above", "4d", "3d"), ("huge", "1000000years", "30d")] {
        let (code, stderr) = case(name, lease_ttl, sla);
        assert_eq!(code, Some(2), "{name}: {stderr}");
        assert!(stderr.contains("billing.lease_ttl"), "{name}: {stderr}");
        assert!(
            stderr.contains("lease_ttl_above_reconciliation_sla"),
            "{name}: {stderr}"
        );
        assert!(!stderr.contains(lease_ttl), "{name}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn reconciliation_sla_above_1200_months_is_refused_and_1200_months_is_accepted() {
    let fx = Fixture::new("server_config_reconciliation_sla_cap");
    let case = |name: &str, sla: &str| {
        let mut config = fx.config();
        set(
            &mut config,
            "billing.retention.reconciliation_sla",
            toml::Value::String(sla.to_owned()),
        );
        check_config(
            &format!("server_config_reconciliation_sla_cap_{name}"),
            &toml::to_string(&config).unwrap(),
        )
    };
    let (code, stderr) = case("max", "1200months");
    assert_eq!(code, Some(0), "{stderr}");
    for (name, sla) in [("above", "1201months"), ("huge", "1000000years")] {
        let (code, stderr) = case(name, sla);
        assert_eq!(code, Some(2), "{name}: {stderr}");
        assert!(
            stderr.contains("billing.retention.reconciliation_sla"),
            "{name}: {stderr}"
        );
        assert!(
            stderr.contains("must be at most 1200 months"),
            "{name}: {stderr}"
        );
        assert!(!stderr.contains(sla), "{name}: {stderr}");
    }
}
