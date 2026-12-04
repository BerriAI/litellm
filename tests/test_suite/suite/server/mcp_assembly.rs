//! The MCP data plane as the server assembles it (plan P7 Task 40, design §8.10.5, §8.12): the
//! startup order is unchanged, the MCP routes are mounted by role, the gateway answers behind the
//! host check and authentication, shutdown drains it, and the server does not link the sandbox
//! runner or the license signer.

use std::collections::BTreeSet;
use std::process::Command;
use std::time::Duration;

use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::workspace_root;
use serde_json::Value;
use serial_test::serial;

use super::p6_wiring::http;
use super::startup::startup_steps;
use super::{Fixture, STARTUP, STARTUP_STEPS, set};

fn mcp_config(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    set(&mut config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
    config
}

async fn ready(server: &ServerProcess) {
    server.wait_ready(STARTUP).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_steps_are_unchanged_by_the_mcp_assembly() {
    let fx = Fixture::new("server_mcp_steps");
    let server = fx.spawn("server_mcp_steps", &mcp_config(&fx), &[]);
    ready(&server).await;
    server
        .wait_for_log(|line| line["message"] == "mcp_gateway_ready", STARTUP)
        .await
        .unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_routes_exist_on_data_plane_and_all_but_not_admin_resources_on_data_plane() {
    let fx = Fixture::new("server_mcp_roles");
    let data_plane = fx.spawn(
        "server_mcp_roles_data_plane",
        &mcp_config(&fx),
        &["--role", "data-plane"],
    );
    let all = fx.spawn("server_mcp_roles_all", &mcp_config(&fx), &["--role", "all"]);
    let admin = fx.spawn(
        "server_mcp_roles_admin",
        &mcp_config(&fx),
        &["--role", "admin"],
    );
    for server in [&data_plane, &all, &admin] {
        ready(server).await;
    }
    for server in [&data_plane, &all] {
        let (status, body) = http(server, "GET", "/mcp/enabled", &[], "").await;
        assert_eq!(status, 401, "{body}");
        let (status, body) = http(server, "POST", "/mcp", &[], "{}").await;
        assert_eq!(status, 401, "{body}");
    }
    let (status, body) = http(&admin, "GET", "/mcp/enabled", &[], "").await;
    assert_eq!(status, 404, "{body}");
    assert!(
        !admin
            .log_lines()
            .iter()
            .any(|line| line["message"] == "mcp_gateway_ready"),
        "the admin role built the MCP data plane"
    );

    // Management resources are mounted on admin and all, never on the data plane.
    let (status, body) = http(&data_plane, "GET", "/admin/v1/network/client-ip", &[], "").await;
    assert_eq!(status, 404, "{body}");
    for server in [&all, &admin] {
        let (status, body) = http(server, "GET", "/admin/v1/network/client-ip", &[], "").await;
        assert_eq!(status, 401, "{body}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn hostile_host_and_origin_are_refused_before_authentication() {
    let fx = Fixture::new("server_mcp_host");
    let server = fx.spawn("server_mcp_host", &mcp_config(&fx), &[]);
    ready(&server).await;
    let (status, body) = http(
        &server,
        "GET",
        "/mcp/enabled",
        &[("Origin", "https://evil.example")],
        "",
    )
    .await;
    assert_eq!(status, 403, "{body}");
    assert!(body.contains("origin_not_allowed"), "{body}");
    let unconfigured = Fixture::new("server_mcp_host_unset");
    let open = unconfigured.spawn("server_mcp_host_unset", &unconfigured.config(), &[]);
    ready(&open).await;
    let (status, body) = http(&open, "GET", "/mcp/enabled", &[], "").await;
    assert_eq!(status, 403, "an unset allowlist admits nobody: {body}");
    assert!(body.contains("host_not_allowed"), "{body}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_drains_the_mcp_gateway_and_exits_within_the_grace() {
    let fx = Fixture::new("server_mcp_drain");
    let mut server = fx.spawn("server_mcp_drain", &mcp_config(&fx), &[]);
    ready(&server).await;
    server.sigterm().unwrap();
    server
        .wait_for_log(
            |line| line["message"] == "mcp_drain_started",
            Duration::from_secs(10),
        )
        .await
        .unwrap();
    let status = server.wait_exit(Duration::from_secs(15)).await.unwrap();
    assert!(status.success(), "{status:?}");
    let lines = server.log_lines();
    let drain = lines
        .iter()
        .position(|line| line["message"] == "mcp_drain_started")
        .unwrap();
    let done = lines
        .iter()
        .position(|line| line["message"] == "shutdown_complete")
        .unwrap();
    assert!(drain < done);
}

#[test]
fn server_dependency_graph_excludes_sandbox_runner_and_license_signer() {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--offline"])
        .current_dir(workspace_root())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
    let nodes = metadata["resolve"]["nodes"].as_array().unwrap();
    let node = |id: &str| nodes.iter().find(|node| node["id"] == id).unwrap();
    let root = nodes
        .iter()
        .find(|node| {
            node["id"]
                .as_str()
                .is_some_and(|id| id.contains("litellm-server"))
        })
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut seen = BTreeSet::new();
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        for dep in node(&id)["dependencies"].as_array().unwrap() {
            pending.push(dep.as_str().unwrap().to_owned());
        }
    }
    for forbidden in ["litellm-sandbox-runner", "litellm-license-signer"] {
        assert!(
            !seen.iter().any(|id| id.contains(forbidden)),
            "the server links {forbidden}"
        );
    }
}
