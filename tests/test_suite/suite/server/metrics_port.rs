//! `[telemetry.metrics]` as the server applies it (plan Task 32, D2, D30): the exit-2 rules of
//! `check-config` and startup for a listener open beyond the loopback, the resolution of the
//! token and the TLS references, and what the running port serves. Each server is a child
//! process over a real database.

use litellm_test_suite::dist_dir;
use litellm_test_suite::server::{ServerProcess, free_port, run};
use serial_test::serial;

use super::{Fixture, STARTUP, set, str_field};
use crate::infra_telemetry::listener::{bearer, certificate, tls_get};

const TOKEN: &str = "metrics-bearer-token-0123456789";
const TOKEN_ENV: &str = "LITELLM_METRICS_TOKEN";
const CERT_ENV: &str = "LITELLM_METRICS_CERT";
const KEY_ENV: &str = "LITELLM_METRICS_KEY";

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn reference(var: &str) -> toml::Value {
    text(&format!("secret://env/{var}"))
}

/// A configuration whose metrics port is open beyond the loopback on a free port.
fn open_config(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.metrics.listen",
        text(&format!("0.0.0.0:{}", free_port().unwrap())),
    );
    config
}

fn check(case: &str, config: &toml::Table) -> (Option<i32>, String) {
    let path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&path, toml::to_string(config).unwrap()).unwrap();
    let out = run(&["check-config", path.to_str().unwrap()], &[]).unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn spawn_with(
    fx: &Fixture,
    case: &str,
    config: &toml::Table,
    extra_env: &[(&str, &str)],
) -> ServerProcess {
    let mut env: Vec<(&str, String)> = fx.env();
    env.extend(extra_env.iter().map(|(k, v)| (*k, (*v).to_owned())));
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    ServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], &env).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn non_loopback_bind_without_token_exits_2() {
    let fx = Fixture::new("metrics_port_no_token");
    let (code, stderr) = check("metrics_port_no_token", &open_config(&fx));
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("telemetry.metrics.bearer_token_ref"),
        "{stderr}"
    );

    let mut plaintext_without_token = open_config(&fx);
    set(
        &mut plaintext_without_token,
        "telemetry.metrics.allow_plaintext",
        toml::Value::Boolean(true),
    );
    let (code, stderr) = check("metrics_port_no_token_plaintext", &plaintext_without_token);
    assert_eq!(
        code,
        Some(2),
        "plaintext is no substitute for a token: {stderr}"
    );
    assert!(
        stderr.contains("telemetry.metrics.bearer_token_ref"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn non_loopback_with_token_but_no_tls_exits_2_unless_plaintext_is_acknowledged() {
    let fx = Fixture::new("metrics_port_tls_rule");
    let mut config = open_config(&fx);
    set(
        &mut config,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    let (code, stderr) = check("metrics_port_tls_rule_refused", &config);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("telemetry.metrics.tls_cert_ref"),
        "{stderr}"
    );

    let mut acknowledged = open_config(&fx);
    set(
        &mut acknowledged,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    set(
        &mut acknowledged,
        "telemetry.metrics.allow_plaintext",
        toml::Value::Boolean(true),
    );
    assert_eq!(
        check("metrics_port_tls_rule_plaintext", &acknowledged).0,
        Some(0)
    );

    let mut secured = open_config(&fx);
    set(
        &mut secured,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    set(
        &mut secured,
        "telemetry.metrics.tls_cert_ref",
        reference(CERT_ENV),
    );
    set(
        &mut secured,
        "telemetry.metrics.tls_key_ref",
        reference(KEY_ENV),
    );
    assert_eq!(check("metrics_port_tls_rule_tls", &secured).0, Some(0));

    let mut half = fx.config();
    set(
        &mut half,
        "telemetry.metrics.tls_cert_ref",
        reference(CERT_ENV),
    );
    let (code, stderr) = check("metrics_port_tls_rule_half", &half);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.metrics.tls_key_ref"), "{stderr}");

    let mut same_port = fx.config();
    set(&mut same_port, "server.listen", text("127.0.0.1:4100"));
    set(
        &mut same_port,
        "telemetry.metrics.listen",
        text("127.0.0.1:4100"),
    );
    let (code, stderr) = check("metrics_port_tls_rule_same", &same_port);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.metrics.listen"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn acknowledged_plaintext_port_warns_and_serves_only_with_the_token() {
    let fx = Fixture::new("metrics_port_plaintext");
    let mut config = open_config(&fx);
    set(
        &mut config,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    set(
        &mut config,
        "telemetry.metrics.allow_plaintext",
        toml::Value::Boolean(true),
    );
    let server = spawn_with(
        &fx,
        "metrics_port_plaintext",
        &config,
        &[(TOKEN_ENV, TOKEN)],
    );
    server.wait_ready(STARTUP).await.unwrap();
    let warned = server
        .wait_for_log(|line| line["message"] == "metrics_plaintext", STARTUP)
        .await
        .unwrap();
    assert_eq!(warned["level"], "WARN", "{warned}");

    let (status, body) = server.get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!((status, body.as_str()), (401, ""));
    let authorization = bearer(TOKEN);
    let (status, _) = server
        .get_metrics("/metrics", &[("Authorization", &authorization)])
        .await
        .unwrap();
    assert_eq!(status, 200);
    let (status, _) = server.get_metrics("/health/live", &[]).await.unwrap();
    assert_eq!(status, 200, "probes never need the token");
    assert!(
        !server.output_text().contains(TOKEN),
        "the token reached the output"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_short_resolved_token_exits_2_without_echoing_it() {
    let fx = Fixture::new("metrics_port_short_token");
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    let mut server = spawn_with(
        &fx,
        "metrics_port_short_token",
        &config,
        &[(TOKEN_ENV, "short-secret")],
    );
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("metrics_token_invalid")
    );
    assert!(!server.output_text().contains("short-secret"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn unusable_tls_material_exits_2_without_echoing_it() {
    let fx = Fixture::new("metrics_port_bad_tls");
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.metrics.tls_cert_ref",
        reference(CERT_ENV),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_key_ref",
        reference(KEY_ENV),
    );
    let mut server = spawn_with(
        &fx,
        "metrics_port_bad_tls",
        &config,
        &[
            (CERT_ENV, "garbage-certificate-text"),
            (KEY_ENV, "garbage-key-text"),
        ],
    );
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("metrics_tls_invalid")
    );
    let output = server.output_text();
    assert!(!output.contains("garbage-certificate-text"), "{output}");
    assert!(!output.contains("garbage-key-text"), "{output}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn tls_port_built_from_references_serves_https_with_that_certificate() {
    let fx = Fixture::new("metrics_port_tls");
    let issued = certificate();
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.metrics.bearer_token_ref",
        reference(TOKEN_ENV),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_cert_ref",
        reference(CERT_ENV),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_key_ref",
        reference(KEY_ENV),
    );
    let server = spawn_with(
        &fx,
        "metrics_port_tls",
        &config,
        &[
            (TOKEN_ENV, TOKEN),
            (CERT_ENV, issued.cert.expose()),
            (KEY_ENV, issued.key.expose()),
        ],
    );
    server.wait_ready(STARTUP).await.unwrap();
    let authorization = bearer(TOKEN);
    let (reply, presented) = tls_get(
        server.metrics_port(),
        &issued.der,
        "/metrics",
        &[("Authorization", &authorization)],
    )
    .await;
    assert_eq!(reply.status, 200);
    assert_eq!(presented, vec![issued.der.clone()]);
    let (denied, _) = tls_get(server.metrics_port(), &issued.der, "/metrics", &[]).await;
    assert_eq!(denied.status, 401);
    let plain = server.get_metrics("/health/live", &[]).await;
    assert!(
        !matches!(plain, Ok((200, _))),
        "plaintext HTTP must not be served on the TLS port"
    );
    assert!(!server.output_text().contains(issued.key.expose()));
}
