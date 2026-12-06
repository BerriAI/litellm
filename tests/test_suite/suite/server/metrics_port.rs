//! `[telemetry.metrics]` as the server applies it (plan Task 32, D2, D30): the exit-2 rules of
//! `check-config` and startup for a listener open beyond the loopback, the resolution of the
//! token and the TLS references, and what the running port serves. Each server is a child
//! process over a real database.

use std::time::{Duration, Instant};

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::OrgId;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_test_suite::dist_dir;
use litellm_test_suite::server::{ServerProcess, free_port, run};
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture};
use serial_test::serial;
use url::Url;

use super::p3_wiring::Gateway;
use super::{Fixture, STARTUP, set, str_field};
use crate::infra_telemetry::listener::{bearer, certificate, tls_get};

const TOKEN: &str = "metrics-bearer-token-0123456789";
/// The fixture's secret files of the metrics listener's token and TLS material.
const TOKEN_SECRET: &str = "metrics_token";
const CERT_SECRET: &str = "metrics_cert";
const KEY_SECRET: &str = "metrics_key";

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

/// The `secret://file/` reference of the fixture's secret file `name`.
fn reference(fx: &Fixture, name: &str) -> toml::Value {
    text(&fx.secret_ref(name))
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

/// Writes each `(name, value)` of `secrets` as the fixture's secret file `name`, then starts a
/// server.
fn spawn_with(
    fx: &Fixture,
    case: &str,
    config: &toml::Table,
    secrets: &[(&str, &str)],
) -> ServerProcess {
    for (name, value) in secrets {
        fx.secret_file(name, value);
    }
    fx.spawn(case, config, &[])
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
        reference(&fx, TOKEN_SECRET),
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
        reference(&fx, TOKEN_SECRET),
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
        reference(&fx, TOKEN_SECRET),
    );
    set(
        &mut secured,
        "telemetry.metrics.tls_cert_ref",
        reference(&fx, CERT_SECRET),
    );
    set(
        &mut secured,
        "telemetry.metrics.tls_key_ref",
        reference(&fx, KEY_SECRET),
    );
    assert_eq!(check("metrics_port_tls_rule_tls", &secured).0, Some(0));

    let mut half = fx.config();
    set(
        &mut half,
        "telemetry.metrics.tls_cert_ref",
        reference(&fx, CERT_SECRET),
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
        reference(&fx, TOKEN_SECRET),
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
        &[(TOKEN_SECRET, TOKEN)],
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
        reference(&fx, TOKEN_SECRET),
    );
    let mut server = spawn_with(
        &fx,
        "metrics_port_short_token",
        &config,
        &[(TOKEN_SECRET, "short-secret")],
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
        reference(&fx, CERT_SECRET),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_key_ref",
        reference(&fx, KEY_SECRET),
    );
    let mut server = spawn_with(
        &fx,
        "metrics_port_bad_tls",
        &config,
        &[
            (CERT_SECRET, "garbage-certificate-text"),
            (KEY_SECRET, "garbage-key-text"),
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
        reference(&fx, TOKEN_SECRET),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_cert_ref",
        reference(&fx, CERT_SECRET),
    );
    set(
        &mut config,
        "telemetry.metrics.tls_key_ref",
        reference(&fx, KEY_SECRET),
    );
    let server = spawn_with(
        &fx,
        "metrics_port_tls",
        &config,
        &[
            (TOKEN_SECRET, TOKEN),
            (CERT_SECRET, issued.cert.expose()),
            (KEY_SECRET, issued.key.expose()),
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

pub(crate) const PRIVATE_GROUP: &str = "tenant-private-g";

/// A gateway whose organization owns the model group `tenant-private-g`, with that organization
/// on the metrics whitelist when `listed`.
async fn gateway_with_private_group(case: &str, listed: bool) -> (Gateway, OrgId) {
    gateway_with_private_group_over(case, listed, "http://127.0.0.1:9/v1").await
}

/// [`gateway_with_private_group`] whose gateway-wide group `chat-main` is served by the
/// OpenAI-compatible endpoint at `upstream_base`.
pub(crate) async fn gateway_with_private_group_over(
    case: &str,
    listed: bool,
    upstream_base: &str,
) -> (Gateway, OrgId) {
    let gateway = Gateway::open_configured(
        case,
        upstream_base,
        "mistral-small-latest",
        None,
        move |ids, config| {
            if listed {
                set(
                    config,
                    "telemetry.metrics.org_whitelist",
                    toml::Value::Array(vec![text(&OrgId::new(ids.org).to_string())]),
                );
            }
        },
    )
    .await;
    let org = OrgId::new(gateway.ids().org);
    let group = ModelFixture::group(
        gateway.pool(),
        Some(org),
        PRIVATE_GROUP,
        ModelGroupKind::Exact,
        &GroupPolicy::default(),
    )
    .await
    .unwrap();
    ModelFixture::deployment(
        gateway.pool(),
        group,
        "mistral",
        &Endpoint::Url {
            base_url: Url::parse("https://tenant.example/v1").unwrap(),
        },
        "mistral-small-latest",
        &DeploymentParams::default(),
    )
    .await
    .unwrap();
    gateway.publish_org_config(PRIVATE_GROUP).await;
    (gateway, org)
}

/// The metrics body once the request to the organization's group has been counted.
pub(crate) async fn metrics_after_private_request(gateway: &Gateway) -> String {
    gateway.chat_model(PRIVATE_GROUP).await;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = gateway.server().get_metrics("/metrics", &[]).await.unwrap();
        assert_eq!(status, 200, "{body}");
        if body.contains("litellm_requests_total{") {
            return body;
        }
        assert!(
            Instant::now() < deadline,
            "the request was never counted:\n{body}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_whitelisted_organizations_requests_are_labelled_with_it() {
    let (gateway, org) = gateway_with_private_group("metrics_org_listed", true).await;
    let body = metrics_after_private_request(&gateway).await;
    let counted = body
        .lines()
        .find(|line| line.starts_with("litellm_requests_total{"))
        .expect("a request series");
    assert!(counted.contains(&format!(r#"org="{org}""#)), "{counted}");
    assert!(
        counted.contains(&format!(r#"model_group="{PRIVATE_GROUP}""#)),
        "{counted}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn another_organizations_requests_fold_into_org_private() {
    let (gateway, org) = gateway_with_private_group("metrics_org_folded", false).await;
    let body = metrics_after_private_request(&gateway).await;
    let counted = body
        .lines()
        .find(|line| line.starts_with("litellm_requests_total{"))
        .expect("a request series");
    assert!(counted.contains(r#"org="other""#), "{counted}");
    assert!(
        counted.contains(r#"model_group="org_private""#),
        "{counted}"
    );
    for private in [org.to_string(), PRIVATE_GROUP.to_owned()] {
        assert!(!body.contains(&private), "{private} leaked:\n{body}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn the_running_server_serves_the_deployment_gauges() {
    let (gateway, _) = gateway_with_private_group("metrics_org_gauges", false).await;
    let (_, body) = gateway.server().get_metrics("/metrics", &[]).await.unwrap();
    let state = body
        .lines()
        .filter(|line| line.starts_with("litellm_deployment_state{"))
        .collect::<Vec<_>>();
    assert_eq!(
        state.len(),
        2,
        "the global deployment and the folded one:\n{body}"
    );
    assert!(
        state
            .iter()
            .any(|line| line.contains(r#"model_group="chat-main""#) && line.ends_with(" 0")),
        "{state:?}"
    );
    assert!(
        state
            .iter()
            .any(|line| line.contains(r#"deployment="org_private""#) && line.ends_with(" 0")),
        "{state:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn prometheus_tenant_labels_refuse_request_id_and_widening_with_exit_2() {
    let fx = Fixture::new("metrics_port_tenant_labels");
    let case = "metrics_port_tenant_labels";
    let labels = |values: &[&str]| toml::Value::Array(values.iter().map(|v| text(v)).collect());

    let mut request_id = fx.config();
    set(
        &mut request_id,
        "telemetry.prometheus.tenant_labels",
        labels(&["team", "request_id"]),
    );
    let (code, stderr) = check(case, &request_id);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("telemetry.prometheus") && stderr.contains("request_id"),
        "{stderr}"
    );

    let mut widened = fx.config();
    set(
        &mut widened,
        "telemetry.prometheus.tenant_labels",
        labels(&["team"]),
    );
    set(
        &mut widened,
        "telemetry.prometheus.metrics.litellm_requests_total.labels",
        labels(&["team", "user"]),
    );
    let (code, stderr) = check(case, &widened);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.prometheus"), "{stderr}");
}

/// The names in `job_runs` once the elections have settled: one row per job a leader was elected
/// for, and the table stops growing.
async fn elected_jobs(gateway: &Gateway) -> Vec<String> {
    let deadline = Instant::now() + Duration::from_secs(40);
    let mut previous = Vec::new();
    let mut unchanged = 0;
    loop {
        let mut names = sqlx::query_scalar!("SELECT job_name FROM job_runs")
            .fetch_all(gateway.pool())
            .await
            .unwrap();
        names.sort();
        unchanged = if !names.is_empty() && names == previous {
            unchanged + 1
        } else {
            0
        };
        if unchanged >= 3 {
            return names;
        }
        assert!(
            Instant::now() < deadline,
            "elections never settled: {names:?}"
        );
        previous = names;
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_job_the_server_runs_has_job_series_and_the_platform_gauges_are_served() {
    let (gateway, _) = gateway_with_private_group("metrics_job_coverage", false).await;
    let jobs = elected_jobs(&gateway).await;
    let (status, body) = gateway.server().get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!(status, 200, "{body}");
    for job in &jobs {
        for family in [
            "litellm_job_last_success_timestamp_seconds",
            "litellm_job_failures_total",
            "litellm_job_leader",
        ] {
            assert!(
                body.contains(&format!(r#"{family}{{job="{job}"}} "#)),
                "{job} has no {family} series:\n{body}"
            );
        }
    }
    for series in [
        r#"litellm_billing_operations{state="reserved"} 0"#,
        r#"litellm_billing_oldest_operation_age_seconds{state="uncertain"} 0"#,
        "litellm_billing_recovery_lag_seconds 0",
        "litellm_event_log_backlog 0",
        "litellm_config_snapshot_revision ",
        "litellm_config_snapshot_age_seconds ",
        "litellm_outbox_depth ",
    ] {
        assert!(body.contains(series), "{series} is not served:\n{body}");
    }
}
