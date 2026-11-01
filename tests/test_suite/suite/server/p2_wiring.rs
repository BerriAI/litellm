//! P2 server wiring (plan Task 23a): the `[auth]` section and the master key checks of
//! `check-config` and startup, and `idempotency_cleanup` led by admin instances only.

use std::time::{Duration, Instant};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::server::ServerProcess;
use serial_test::serial;

use super::config::check_config;
use super::{Fixture, STARTUP, STARTUP_STEPS, instance_id, is_step, set, str_field};

const MASTER_KEY_ENV: &str = "LITELLM_MASTER_KEY";
const MASTER_KEY_REF: &str = "secret://env/LITELLM_MASTER_KEY";

/// A master key of 28 characters, four short of the minimum.
fn short_master_key() -> String {
    format!("mk{}", ulid::Ulid::new()).to_lowercase()
}

/// A valid master key of 36 characters.
fn master_key() -> String {
    format!("mk-master-{}", ulid::Ulid::new()).to_lowercase()
}

/// `fx.config()` with every `[auth]` key at its documented default and the master key by
/// reference.
fn auth_defaults(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    let auth: toml::Table = toml::from_str(&format!(
        r#"
cache_ttl = "60s"
cache_capacity = 100000
negative_ttl = "10s"
fail_threshold = 20
break_glass = false
master_key = "{MASTER_KEY_REF}"
"#
    ))
    .unwrap();
    config.insert("auth".to_owned(), toml::Value::Table(auth));
    config
}

/// Starts a server with the fixture's environment plus the master key variable.
fn spawn_with_master_key(
    fx: &Fixture,
    case: &str,
    config: &toml::Table,
    master_key: &str,
) -> ServerProcess {
    let mut env = fx.env();
    env.push((MASTER_KEY_ENV, master_key.to_owned()));
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    ServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], &env).unwrap()
}

fn startup_steps(server: &ServerProcess) -> Vec<String> {
    server
        .log_lines()
        .iter()
        .filter_map(|line| str_field(line, "startup_step").map(str::to_owned))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn auth_defaults_load_and_startup_steps_are_unchanged() {
    let fx = Fixture::new("server_p2_auth_defaults");
    let without = toml::to_string(&fx.config()).unwrap();
    let (code, stderr) = check_config("server_p2_auth_absent", &without);
    assert_eq!(code, Some(0), "{stderr}");
    let config = auth_defaults(&fx);
    let (code, stderr) = check_config(
        "server_p2_auth_explicit",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");

    let key = master_key();
    let server = spawn_with_master_key(&fx, "server_p2_auth_defaults", &config, &key);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
    assert!(
        !server.output_text().contains(&key),
        "master key leaked into the output"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn short_master_key_or_unknown_auth_key_exits_2_without_echo() {
    let fx = Fixture::new("server_p2_master_key");
    let short = short_master_key();

    let mut inline = auth_defaults(&fx);
    set(
        &mut inline,
        "auth.master_key",
        toml::Value::String(short.clone()),
    );
    let (code, stderr) = check_config(
        "server_p2_master_key_inline",
        &toml::to_string(&inline).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("auth.master_key"), "{stderr}");
    assert!(stderr.contains("at least 32 characters"), "{stderr}");
    assert!(!stderr.contains(&short), "master key echoed: {stderr}");

    let mut unknown = auth_defaults(&fx);
    set(&mut unknown, "auth.bogus", toml::Value::Integer(1));
    let (code, stderr) = check_config(
        "server_p2_auth_unknown",
        &toml::to_string(&unknown).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("bogus"), "{stderr}");

    // By reference the value is only known at startup: the `secrets_kek` step refuses it.
    let mut server =
        spawn_with_master_key(&fx, "server_p2_master_key_ref", &auth_defaults(&fx), &short);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "step"), Some("secrets_kek"), "{failed}");
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("master_key_invalid"),
        "{failed}"
    );
    let error = str_field(&failed, "error").unwrap();
    assert!(error.contains("auth.master_key"), "{failed}");
    assert!(error.contains("at least 32 characters"), "{failed}");
    assert!(
        !server.output_text().contains(&short),
        "master key leaked: {}",
        server.output_text()
    );
}

/// `leader_instance_id` of `idempotency_cleanup`, when the job has a leader (the statement of
/// `server::startup::leader_of`, so it shares its offline metadata).
async fn cleanup_leader(pool: &sqlx::PgPool) -> Option<sqlx::types::Uuid> {
    sqlx::query!(
        "SELECT leader_instance_id, leader_epoch FROM job_runs WHERE job_name = $1",
        "idempotency_cleanup"
    )
    .fetch_optional(pool)
    .await
    .unwrap()
    .and_then(|row| row.leader_instance_id)
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn idempotency_cleanup_is_led_by_admin_instances_only() {
    let fx = Fixture::new("server_p2_cleanup");
    let data_plane = fx.spawn(
        "server_p2_cleanup_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    let data_plane_id = to_uuid(instance_id(&data_plane).await.ulid());
    let pool = fx.db.pool().await.unwrap();
    // Longer than the scheduler's election interval (5 s): alone, the data plane would have
    // been elected by now if it ran admin jobs.
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(cleanup_leader(&pool).await, None);

    let admin = fx.spawn(
        "server_p2_cleanup_admin",
        &fx.config(),
        &["--role", "admin"],
    );
    admin.wait_ready(STARTUP).await.unwrap();
    let admin_id = to_uuid(instance_id(&admin).await.ulid());
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match cleanup_leader(&pool).await {
            Some(leader) => {
                assert_eq!(leader, admin_id, "idempotency_cleanup led by a non-admin");
                assert_ne!(leader, data_plane_id);
                break;
            }
            None => {
                assert!(Instant::now() < deadline, "idempotency_cleanup not elected");
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    }
    pool.close().await;
}
