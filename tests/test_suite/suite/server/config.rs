use std::time::{Duration, Instant};

use litellm_test_suite::server::{free_port, replace_file, run};
use litellm_test_suite::{dist_dir, workspace_root};
use serial_test::serial;

use super::{Fixture, STARTUP, is_step, set, str_field};

/// Runs `check-config` on `text` written to `dist/test_suite/<case>/`; exit code and stderr.
fn check_config(case: &str, text: &str) -> (Option<i32>, String) {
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
        if ["heartbeat_cleanup", "kek_rewrap"]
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
