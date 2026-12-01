use std::time::{Duration, Instant, SystemTime};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::server::{ServerProcess, free_port};
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{
    Fixture, STARTUP, STARTUP_STEPS, instance_id, is_step, readiness, set, str_field, unset,
};

pub(super) fn startup_steps(server: &ServerProcess) -> Vec<String> {
    server
        .log_lines()
        .iter()
        .filter_map(|line| str_field(line, "startup_step").map(str::to_owned))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_steps_follow_section_8_12_order() {
    let fx = Fixture::new("server_steps");
    let server = fx.spawn("server_steps", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);

    // Neither the KEK material nor the PostgreSQL password reaches any output.
    let output = server.output_text();
    assert!(
        !output.contains(&fx.kek),
        "KEK material leaked into the output"
    );
    assert!(
        !output.contains(&fx.pg_password),
        "PostgreSQL password leaked into the output"
    );
}

/// Seconds since the epoch of a log line's RFC 3339 `timestamp`.
fn logged_at(line: &serde_json::Value) -> SystemTime {
    let ts: jiff::Timestamp = line["timestamp"].as_str().unwrap().parse().unwrap();
    SystemTime::from(ts)
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ready_only_after_startup_completes() {
    let fx = Fixture::new("server_ready_order");
    let server = fx.spawn("server_ready_order", &fx.config(), &[]);
    let deadline = Instant::now() + STARTUP;
    let first_ok = loop {
        if let Ok((200, _)) = server.get("/health/ready").await {
            break SystemTime::now();
        }
        assert!(Instant::now() < deadline, "{}", server.output_text());
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    let ready = server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert!(
        logged_at(&ready) <= first_ok,
        "/health/ready answered 200 before the ready step"
    );
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn schema_mismatch_refuses_to_start() {
    let fx = Fixture::new("server_schema_mismatch");
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!("UPDATE schema_meta SET schema_sha256 = repeat('0', 64)")
        .execute(&pool)
        .await
        .unwrap();
    pool.close().await;
    let mut server = fx.spawn("server_schema_mismatch", &fx.config(), &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(3), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "error_kind"), Some("schema_mismatch"));
    assert_eq!(str_field(&failed, "step"), Some("postgres"));
    assert!(!startup_steps(&server).contains(&"http_listen".to_owned()));
    let connect = tokio::net::TcpStream::connect(("127.0.0.1", server.port())).await;
    assert!(connect.is_err(), "the port was listening");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn redis_unreachable_still_becomes_ready_with_degraded_check() {
    let fx = Fixture::new("server_redis_down");
    let mut config = fx.config();
    let closed = free_port().unwrap();
    set(
        &mut config,
        "redis.url",
        toml::Value::String(format!("redis://127.0.0.1:{closed}")),
    );
    let server = fx.spawn("server_redis_down", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let (status, body) = readiness(&server).await;
    assert_eq!(status, 200);
    assert_eq!(body["checks"]["redis"], "degraded");
    assert_eq!(body["checks"]["postgres"], "ok");
    // The MCP session store lives in Redis: the gateway is mounted and starts, and a caller with no
    // credential is refused (by the host policy, the authentication or the store), never answered.
    let (status, body) = server.get("/mcp").await.unwrap();
    assert!(
        matches!(status, 401 | 403 | 503),
        "the MCP route answers a refusal while Redis is down, not {status}: {body}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sync_replicated_durability_on_single_node_is_never_ready() {
    let fx = Fixture::new("server_sync_replicated");
    let mut config = fx.config();
    unset(&mut config, "postgres.durability");
    let server = fx.spawn("server_sync_replicated", &config, &[]);
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let (status, body) = readiness(&server).await;
        assert_eq!(status, 503, "{body}");
        if body["checks"]["postgres"] == "sync_replication_unavailable" {
            break;
        }
        assert!(Instant::now() < deadline, "{body}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // Several probe rounds later it is still not ready.
    tokio::time::sleep(Duration::from_secs(3)).await;
    let (status, body) = readiness(&server).await;
    assert_eq!(status, 503);
    assert_eq!(body["checks"]["postgres"], "sync_replication_unavailable");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn instance_without_active_kek_refuses_to_start() {
    let fx = Fixture::new("server_kek_missing");
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!("INSERT INTO kek_state (id, active_kek_id, phase) VALUES (1, 'k2', 'idle')")
        .execute(&pool)
        .await
        .unwrap();
    pool.close().await;
    let mut server = fx.spawn("server_kek_missing", &fx.config(), &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(4), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "error_kind"), Some("kek_not_loaded"));
    assert!(!startup_steps(&server).contains(&"http_listen".to_owned()));
}

/// `(leader_instance_id, leader_epoch)` of `job`, once it has a leader.
async fn leader_of(pool: &sqlx::PgPool, job: &str) -> Option<(sqlx::types::Uuid, i64)> {
    sqlx::query!(
        "SELECT leader_instance_id, leader_epoch FROM job_runs WHERE job_name = $1",
        job
    )
    .fetch_optional(pool)
    .await
    .unwrap()
    .and_then(|row| row.leader_instance_id.map(|id| (id, row.leader_epoch)))
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_flips_health_then_exits_cleanly() {
    let fx = Fixture::new("server_sigterm");
    let first = fx.spawn("server_sigterm_a", &fx.config(), &[]);
    let second = fx.spawn("server_sigterm_b", &fx.config(), &[]);
    first.wait_ready(STARTUP).await.unwrap();
    second.wait_ready(STARTUP).await.unwrap();
    let ids = [
        to_uuid(instance_id(&first).await.ulid()),
        to_uuid(instance_id(&second).await.ulid()),
    ];
    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let (leader, epoch) = loop {
        if let Some(found) = leader_of(&pool, "heartbeat_cleanup").await {
            break found;
        }
        assert!(Instant::now() < deadline, "no leader elected");
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    let (mut leading, other, other_id) = if leader == ids[0] {
        (first, second, ids[1])
    } else {
        assert_eq!(leader, ids[1]);
        (second, first, ids[0])
    };

    leading.sigterm().unwrap();
    let flip_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match leading.get("/health/live").await {
            Ok((503, _)) | Err(_) => break,
            Ok((200, _)) => assert!(Instant::now() < flip_deadline, "still live after SIGTERM"),
            Ok((status, body)) => panic!("unexpected /health/live {status}: {body}"),
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // `shutdown_grace` is 5s; the process exits within it, cleanly.
    let status = leading.wait_exit(Duration::from_secs(6)).await.unwrap();
    assert_eq!(status.code(), Some(0), "{}", leading.output_text());

    // The lock was released: the other instance takes over within a few election rounds.
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some((now_leader, now_epoch)) = leader_of(&pool, "heartbeat_cleanup").await
            && now_leader == other_id
        {
            assert!(now_epoch > epoch);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "lock not taken over: {}",
            other.output_text()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn header_read_timeout_closes_slow_connections() {
    let fx = Fixture::new("server_header_timeout");
    let mut config = fx.config();
    set(
        &mut config,
        "server.header_read_timeout",
        toml::Value::String("1s".to_owned()),
    );
    let server = fx.spawn("server_header_timeout", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let h2_preface_and_settings: &[u8] =
        b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00";
    for (case, sent) in [
        (
            "partial http/1.1 head",
            &b"GET /health/live HTTP/1.1\r\n"[..],
        ),
        ("nothing at all", &b""[..]),
        ("h2c preface and settings only", h2_preface_and_settings),
    ] {
        let elapsed = time_until_closed(server.port(), sent).await;
        // header_read_timeout (1s) plus scheduling slack.
        assert!(
            elapsed < Duration::from_secs(2),
            "{case}: closed only after {elapsed:?}"
        );
    }
    // Once the first request arrived the bound is disarmed: an h2c connection idle for longer
    // than header_read_timeout still serves a second request.
    let stream = tokio::net::TcpStream::connect(("127.0.0.1", server.port()))
        .await
        .unwrap();
    let (mut sender, connection) = hyper::client::conn::http2::handshake(
        hyper_util::rt::TokioExecutor::new(),
        hyper_util::rt::TokioIo::new(stream),
    )
    .await
    .unwrap();
    let driver = tokio::spawn(connection);
    for pause in [Duration::ZERO, Duration::from_millis(1500)] {
        tokio::time::sleep(pause).await;
        let request = http::Request::get(format!("{}/health/live", server.base_url()))
            .body(axum::body::Body::empty())
            .unwrap();
        let response = sender.send_request(request).await.unwrap();
        assert_eq!(response.status(), 200);
    }
    driver.abort();
}

/// Connects, sends `sent`, then waits (up to 5s) until the server closes the connection.
async fn time_until_closed(port: u16, sent: &[u8]) -> Duration {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    stream.write_all(sent).await.unwrap();
    let started = Instant::now();
    let mut sink = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut sink)).await;
    assert!(read.is_ok(), "connection still open after 5s");
    started.elapsed()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn http2_prior_knowledge_is_served() {
    let fx = Fixture::new("server_h2c");
    let server = fx.spawn("server_h2c", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let stream = tokio::net::TcpStream::connect(("127.0.0.1", server.port()))
        .await
        .unwrap();
    let (mut sender, connection) = hyper::client::conn::http2::handshake(
        hyper_util::rt::TokioExecutor::new(),
        hyper_util::rt::TokioIo::new(stream),
    )
    .await
    .unwrap();
    let driver = tokio::spawn(connection);
    let request = http::Request::get(format!("{}/health/live", server.base_url()))
        .body(axum::body::Body::empty())
        .unwrap();
    let response = sender.send_request(request).await.unwrap();
    assert_eq!(response.version(), http::Version::HTTP_2);
    assert_eq!(response.status(), 200);
    driver.abort();
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_during_startup_stops_the_remaining_steps() {
    let fx = Fixture::new("server_sigterm_startup");
    // Accepts TCP (kernel backlog) but never answers: the postgres step hangs.
    let silent = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let dsn = format!(
        "postgres://litellm@127.0.0.1:{}/never",
        silent.local_addr().unwrap().port()
    );
    let mut config = fx.config();
    set(
        &mut config,
        "postgres.url",
        toml::Value::String(dsn.clone()),
    );
    set(&mut config, "postgres.listen_url", toml::Value::String(dsn));
    set(
        &mut config,
        "postgres.pools.acquire_timeout",
        toml::Value::String("60s".to_owned()),
    );
    let mut server = fx.spawn("server_sigterm_startup", &config, &[]);
    server
        .wait_for_log(|line| is_step(line, "secrets_kek"), STARTUP)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;
    server.sigterm().unwrap();
    let status = server.wait_exit(Duration::from_secs(5)).await.unwrap();
    assert_eq!(status.code(), Some(0), "{}", server.output_text());
    let stopped = server
        .wait_for_log(|line| line["message"] == "shutdown_started", STARTUP)
        .await
        .unwrap();
    assert_eq!(stopped["fields"]["during_startup"], true);
    assert_eq!(str_field(&stopped, "step"), Some("secrets_kek"));
    assert_eq!(startup_steps(&server), ["bootstrap_config", "secrets_kek"]);
    drop(silent);
}

/// Starts the server with exactly `env` and waits for it to give up: exit code, the
/// `startup_failed` line and the whole output.
async fn failed_startup(
    case: &str,
    config: &toml::Table,
    env: &[(&str, &str)],
) -> (Option<i32>, serde_json::Value, String) {
    let mut server =
        ServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], env).unwrap();
    let status = server.wait_exit(STARTUP).await.unwrap();
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    (status.code(), failed, server.output_text())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_failures_map_to_exit_codes() {
    let fx = Fixture::new("server_exit_codes");
    let pg_url = fx.pg_url();
    let kek = fx.kek.clone();
    let env = [
        ("LITELLM_PG_URL", pg_url.as_str()),
        ("LITELLM_KEK_K1", kek.as_str()),
    ];
    let closed = format!(
        "postgres://litellm@127.0.0.1:{}/closed",
        free_port().unwrap()
    );
    let mut unreachable = fx.config();
    set(
        &mut unreachable,
        "postgres.url",
        toml::Value::String(closed.clone()),
    );
    set(
        &mut unreachable,
        "postgres.listen_url",
        toml::Value::String(closed),
    );
    set(
        &mut unreachable,
        "postgres.pools.acquire_timeout",
        toml::Value::String("2s".to_owned()),
    );
    let mut unknown_key = fx.config();
    set(
        &mut unknown_key,
        "server.no_such_key",
        toml::Value::Boolean(true),
    );
    let mut partial_azure = fx.config();
    set(
        &mut partial_azure,
        "secrets.azure.tenant_id",
        toml::Value::String("tenant".to_owned()),
    );
    let mut missing_var = fx.config();
    set(
        &mut missing_var,
        "postgres.url",
        toml::Value::String("secret://env/LITELLM_NO_SUCH_URL".to_owned()),
    );
    // Valid base64, but 16 bytes instead of 32.
    let short_kek = "AAAAAAAAAAAAAAAAAAAAAA==";
    let short_kek_env = [
        ("LITELLM_PG_URL", pg_url.as_str()),
        ("LITELLM_KEK_K1", short_kek),
    ];
    // (case, config, environment, exit code, step, error_kind)
    type Env<'a> = &'a [(&'a str, &'a str)];
    let cases: [(&str, &toml::Table, Env<'_>, i32, &str, &str); 5] = [
        (
            "config",
            &unknown_key,
            &env,
            2,
            "bootstrap_config",
            "config_invalid",
        ),
        (
            "secrets_config",
            &partial_azure,
            &env,
            2,
            "secrets_kek",
            "secrets_config_invalid",
        ),
        (
            "pg_unreachable",
            &unreachable,
            &env,
            4,
            "postgres",
            "postgres_unreachable",
        ),
        (
            "missing_var",
            &missing_var,
            &env,
            4,
            "secrets_kek",
            "secret_resolve_failed",
        ),
        (
            "kek_length",
            &fx.config(),
            &short_kek_env,
            4,
            "secrets_kek",
            "kek_load_failed",
        ),
    ];
    for (name, config, env, code, step, kind) in cases {
        let (status, failed, output) =
            failed_startup(&format!("server_exit_{name}"), config, env).await;
        assert_eq!(status, Some(code), "{name}: {output}");
        assert_eq!(str_field(&failed, "step"), Some(step), "{name}: {failed}");
        assert_eq!(
            str_field(&failed, "error_kind"),
            Some(kind),
            "{name}: {failed}"
        );
        assert!(!output.contains(&fx.kek), "{name}: KEK material leaked");
        assert!(!output.contains(&fx.pg_password), "{name}: password leaked");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn malformed_resolved_connection_urls_exit_2() {
    let fx = Fixture::new("server_resolved_urls");
    let kek = fx.kek.clone();
    let mut redis_by_ref = fx.config();
    set(
        &mut redis_by_ref,
        "redis.url",
        toml::Value::String("secret://env/LITELLM_REDIS_URL".to_owned()),
    );
    let bad_pg = format!("pg-host:5432/litellm?password={}", fx.pg_password);
    let bad_redis = format!("cache:6379?password={}", fx.pg_password);
    let pg_url = fx.pg_url();
    let cases = [
        (
            "postgres",
            fx.config(),
            vec![
                ("LITELLM_PG_URL", bad_pg.as_str()),
                ("LITELLM_KEK_K1", kek.as_str()),
            ],
            "postgres.url",
        ),
        (
            "redis",
            redis_by_ref,
            vec![
                ("LITELLM_PG_URL", pg_url.as_str()),
                ("LITELLM_KEK_K1", kek.as_str()),
                ("LITELLM_REDIS_URL", bad_redis.as_str()),
            ],
            "redis.url",
        ),
    ];
    for (name, config, env, key) in cases {
        let (status, failed, output) =
            failed_startup(&format!("server_resolved_url_{name}"), &config, &env).await;
        assert_eq!(status, Some(2), "{name}: {output}");
        assert_eq!(str_field(&failed, "step"), Some("secrets_kek"), "{failed}");
        assert_eq!(
            str_field(&failed, "error_kind"),
            Some("secret_url_invalid"),
            "{failed}"
        );
        assert!(
            str_field(&failed, "error").unwrap().contains(key),
            "{failed}"
        );
        assert!(
            !output.contains(&fx.pg_password),
            "{name}: value leaked: {output}"
        );
    }
}
