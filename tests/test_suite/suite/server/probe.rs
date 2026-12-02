//! `litServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], &env).unwrap()llm-server healthcheck` and `drain`: probes an image without a shell can run. They read
//! only the `[server]` table of the configuration, so every `run` here gets an empty environment
//! unless it is the point of the case.

use std::process::Output;

use litellm_test_suite::dist_dir;
use litellm_test_suite::server::{ServerProcess, free_port, run};
use serial_test::serial;

use super::{Fixture, STARTUP, set};

const DRAIN_ENV: &str = "LITELLM_DRAIN_TOKEN";

/// A probe configuration file with the given `[server]` body; returns its path.
fn config_file(case: &str, server_body: &str) -> String {
    let path = dist_dir(case).unwrap().join("probe.toml");
    std::fs::write(&path, format!("[server]\n{server_body}\n")).unwrap();
    path.to_str().unwrap().to_owned()
}

fn code(output: &Output) -> Option<i32> {
    output.status.code()
}

fn all_output(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The fixture's environment plus the drain token variable.
fn env_with_token(fx: &Fixture, token: &str) -> Vec<(&'static str, String)> {
    let mut env = fx.env();
    env.push((DRAIN_ENV, token.to_owned()));
    env
}

fn spawn_with_env(
    case: &str,
    config: &toml::Table,
    env: &[(&'static str, String)],
) -> ServerProcess {
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    ServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], &env).unwrap_or_else(|e| {
        panic!("{case}: {e} ({})", fx.db.name());
    })
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn healthcheck_is_0_when_live_and_1_when_port_closed() {
    let fx = Fixture::new("server_probe_live");
    let server = fx.spawn("server_probe_live", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let live = config_file(
        "server_probe_live_cfg",
        &format!("listen = \"127.0.0.1:{}\"", server.port()),
    );
    let ok = run(&["--config", &live, "healthcheck"], &[]).unwrap();
    assert_eq!(code(&ok), Some(0), "{}", all_output(&ok));

    let closed = config_file(
        "server_probe_closed_cfg",
        &format!("listen = \"127.0.0.1:{}\"", free_port().unwrap()),
    );
    let refused = run(&["--config", &closed, "healthcheck"], &[]).unwrap();
    assert_eq!(code(&refused), Some(1), "{}", all_output(&refused));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn healthcheck_ready_flag_is_1_while_not_ready_and_0_when_ready() {
    // Maintenance mode is live but deliberately not ready.
    let fx = Fixture::new("server_probe_ready");
    let mut config = fx.config();
    set(
        &mut config,
        "billing.maintenance",
        toml::Value::Boolean(true),
    );
    let maintenance = fx.spawn("server_probe_ready_maintenance", &config, &[]);
    maintenance
        .wait_for_log(|line| super::is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let path = config_file(
        "server_probe_ready_maintenance_cfg",
        &format!("listen = \"127.0.0.1:{}\"", maintenance.port()),
    );
    let live = run(&["--config", &path, "healthcheck"], &[]).unwrap();
    assert_eq!(code(&live), Some(0), "{}", all_output(&live));
    let not_ready = run(&["--config", &path, "healthcheck", "--ready"], &[]).unwrap();
    assert_eq!(code(&not_ready), Some(1), "{}", all_output(&not_ready));
    drop(maintenance);

    let serving = fx.spawn("server_probe_ready_serving", &fx.config(), &[]);
    serving.wait_ready(STARTUP).await.unwrap();
    let path = config_file(
        "server_probe_ready_serving_cfg",
        &format!("listen = \"127.0.0.1:{}\"", serving.port()),
    );
    let ready = run(&["--config", &path, "healthcheck", "--ready"], &[]).unwrap();
    assert_eq!(code(&ready), Some(0), "{}", all_output(&ready));
}

#[test]
fn drain_without_env_token_exits_2() {
    let referenced = config_file(
        "server_probe_drain_noenv",
        "drain_token = \"secret://env/LITELLM_DRAIN_TOKEN\"",
    );
    let output = run(&["--config", &referenced, "drain"], &[]).unwrap();
    assert_eq!(code(&output), Some(2), "{}", all_output(&output));

    let none = config_file("server_probe_drain_notoken", "");
    let output = run(&["--config", &none, "drain"], &[]).unwrap();
    assert_eq!(code(&output), Some(2), "{}", all_output(&output));
    assert!(all_output(&output).contains("server.drain_token"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn drain_with_right_token_exits_0_and_wrong_token_exits_1() {
    let fx = Fixture::new("server_probe_drain");
    let token = format!("drain-{}", ulid::Ulid::new()).to_lowercase();
    let wrong = format!("wrong-{}", ulid::Ulid::new()).to_lowercase();
    let mut config = fx.config();
    set(
        &mut config,
        "server.drain_token",
        toml::Value::String(format!("secret://env/{DRAIN_ENV}")),
    );
    let server = spawn_with_env("server_probe_drain", &config, &env_with_token(&fx, &token));
    server.wait_ready(STARTUP).await.unwrap();
    let path = config_file(
        "server_probe_drain_cfg",
        &format!(
            "listen = \"127.0.0.1:{}\"\ndrain_token = \"secret://env/{DRAIN_ENV}\"\ndrain_timeout = \"5s\"",
            server.port()
        ),
    );

    let refused = run(&["--config", &path, "drain"], &[(DRAIN_ENV, &wrong)]).unwrap();
    assert_eq!(code(&refused), Some(1), "{}", all_output(&refused));
    let drained = run(&["--config", &path, "drain"], &[(DRAIN_ENV, &token)]).unwrap();
    assert_eq!(code(&drained), Some(0), "{}", all_output(&drained));

    // The token never reaches any output, of the probe or of the server.
    for output in [&refused, &drained] {
        let text = all_output(output);
        assert!(!text.contains(&token) && !text.contains(&wrong), "{text}");
    }
    assert!(!server.output_text().contains(&token), "token leaked");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn wildcard_listen_address_connects_to_loopback() {
    let fx = Fixture::new("server_probe_wildcard");
    let server = fx.spawn("server_probe_wildcard", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let path = config_file(
        "server_probe_wildcard_cfg",
        &format!("listen = \"0.0.0.0:{}\"", server.port()),
    );
    let output = run(&["--config", &path, "healthcheck"], &[]).unwrap();
    assert_eq!(code(&output), Some(0), "{}", all_output(&output));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn healthcheck_works_without_any_secret_env_vars_set() {
    // The server's own configuration holds secret://env references; the probe never reads them.
    let fx = Fixture::new("server_probe_noenv");
    let server = fx.spawn("server_probe_noenv", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    // The probe file is the server's whole configuration with only the address pointed at it.
    let mut table = fx.config();
    set(
        &mut table,
        "server.listen",
        toml::Value::String(format!("127.0.0.1:{}", server.port())),
    );
    let path = dist_dir("server_probe_noenv_cfg")
        .unwrap()
        .join("full.toml");
    std::fs::write(&path, toml::to_string(&table).unwrap()).unwrap();
    assert!(toml::to_string(&table).unwrap().contains("secret://env/"));
    let output = run(&["--config", path.to_str().unwrap(), "healthcheck"], &[]).unwrap();
    assert_eq!(code(&output), Some(0), "{}", all_output(&output));
}

#[test]
fn config_flag_is_accepted_after_the_subcommand() {
    let closed = config_file(
        "server_probe_flag_cfg",
        &format!("listen = \"127.0.0.1:{}\"", free_port().unwrap()),
    );
    // Exit 1 (nothing listens) proves clap accepted the flag; a rejected flag exits 2.
    for args in [
        ["--config", closed.as_str(), "healthcheck"],
        ["healthcheck", "--config", closed.as_str()],
    ] {
        let output = run(&args, &[]).unwrap();
        assert_eq!(code(&output), Some(1), "{args:?}: {}", all_output(&output));
    }
}

#[test]
fn missing_server_table_exits_2_with_a_message_naming_the_key_path() {
    let path = dist_dir("server_probe_no_server_table")
        .unwrap()
        .join("probe.toml");
    std::fs::write(&path, "[log]\nlevel = \"info\"\n").unwrap();
    let output = run(&["--config", path.to_str().unwrap(), "healthcheck"], &[]).unwrap();
    assert_eq!(code(&output), Some(2), "{}", all_output(&output));
    assert!(
        all_output(&output).contains("`server`"),
        "{}",
        all_output(&output)
    );
}
