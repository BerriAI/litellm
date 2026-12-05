//! P9 server wiring (plan Task 54; design §8.23.8): the `[rag]` section that bounds PDF text
//! extraction, checked offline by `check-config` and logged at startup.

use std::time::{Duration, Instant};

use litellm_test_suite::runner_harness::{RigOptions, RunnerRig};
use serial_test::serial;

use super::config::check_config;
use super::p3_wiring::{Live, Setup, post_request, send};
use super::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use super::{Fixture, STARTUP, set, str_field};
use litellm_infra_postgres::ids::to_uuid;

fn rag_config(fx: &Fixture, key: &str, value: toml::Value) -> String {
    let mut config = fx.config();
    set(&mut config, key, value);
    toml::to_string(&config).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rag_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_rag_check");
    let cases: [(&str, toml::Value); 9] = [
        ("rag.pdf_buffer_limit", 1024.into()),
        ("rag.pdf_buffer_limit", (1_i64 << 40).into()),
        ("rag.pdf_max_concurrent", 0.into()),
        ("rag.pdf_max_concurrent", 1000.into()),
        ("rag.pdf_max_concurrent_per_org", 0.into()),
        ("rag.pdf_max_concurrent_per_org", 3.into()),
        ("rag.pdf_worker_memory_mib", 1.into()),
        ("rag.pdf_worker_cpu_seconds", 0.into()),
        (
            "rag.pdf_worker_path",
            "/nonexistent/litellm-pdf-worker".into(),
        ),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_p9_rag_range_{n}"),
            &rag_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
        assert!(!stderr.contains("nonexistent"), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_p9_rag_unknown",
        &rag_config(&fx, "rag.pdf_workers", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("pdf_workers"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rag_defaults_and_boundary_values_are_accepted() {
    let fx = Fixture::new("server_p9_rag_ok");
    let mut config = fx.config();
    set(&mut config, "rag.pdf_buffer_limit", (1_i64 << 20).into());
    set(&mut config, "rag.pdf_max_concurrent", 64.into());
    set(&mut config, "rag.pdf_max_concurrent_per_org", 64.into());
    set(&mut config, "rag.pdf_worker_memory_mib", 64.into());
    set(&mut config, "rag.pdf_worker_cpu_seconds", 600.into());
    let (code, stderr) = check_config("server_p9_rag_edges", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = check_config(
        "server_p9_rag_defaults",
        &toml::to_string(&fx.config()).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_logs_the_effective_pdf_extraction_settings() {
    let fx = Fixture::new("server_p9_rag_log");
    let worker = litellm_test_suite::workspace_root().join("Cargo.toml");
    let mut config = fx.config();
    set(&mut config, "rag.pdf_max_concurrent", 5.into());
    set(&mut config, "rag.pdf_max_concurrent_per_org", 2.into());
    set(&mut config, "rag.pdf_buffer_limit", (8_i64 << 20).into());
    set(
        &mut config,
        "rag.pdf_worker_path",
        worker.to_str().unwrap().into(),
    );
    let server = fx.spawn("server_p9_rag_log", &config, &[]);
    let line = server
        .wait_for_log(
            |line| line["message"] == "pdf_extraction_configured",
            STARTUP,
        )
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["pdf_isolation"], "worker_process", "{line}");
    assert_eq!(fields["pdf_max_concurrent"], 5, "{line}");
    assert_eq!(fields["pdf_max_concurrent_per_org"], 2, "{line}");
    assert_eq!(fields["pdf_buffer_limit_bytes"], 8 << 20, "{line}");

    let defaults = fx.spawn("server_p9_rag_log_defaults", &fx.config(), &[]);
    let line = defaults
        .wait_for_log(
            |line| line["message"] == "pdf_extraction_configured",
            STARTUP,
        )
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["pdf_isolation"], "in_process", "{line}");
    assert_eq!(fields["pdf_max_concurrent"], 2, "{line}");
    assert_eq!(fields["pdf_max_concurrent_per_org"], 1, "{line}");
    assert_eq!(fields["pdf_buffer_limit_bytes"], 64 << 20, "{line}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn the_pdf_worker_sandbox_is_required_unless_the_operator_turns_it_off() {
    let fx = Fixture::new("server_p9_rag_sandbox");
    let worker = litellm_test_suite::workspace_root().join("Cargo.toml");
    for (require, flag) in [(None, "required"), (Some(false), "best_effort")] {
        let mut config = fx.config();
        set(
            &mut config,
            "rag.pdf_worker_path",
            worker.to_str().unwrap().into(),
        );
        if let Some(require) = require {
            set(
                &mut config,
                "rag.pdf_worker_require_sandbox",
                require.into(),
            );
        }
        let server = fx.spawn(&format!("server_p9_rag_sandbox_{flag}"), &config, &[]);
        let line = server
            .wait_for_log(
                |line| line["message"] == "pdf_extraction_configured",
                STARTUP,
            )
            .await
            .unwrap();
        assert_eq!(line["fields"]["pdf_worker_sandbox"], flag, "{line}");
        if cfg!(not(target_os = "linux")) {
            let warn = server
                .wait_for_log(|line| line["message"] == "pdf_worker_unsandboxed", STARTUP)
                .await
                .unwrap();
            assert_eq!(warn["level"], "WARN", "{warn}");
        }
    }
    let (code, stderr) = check_config(
        "server_p9_rag_sandbox_type",
        &rag_config(&fx, "rag.pdf_worker_require_sandbox", "no".into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("rag.pdf_worker_require_sandbox"),
        "{stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn prompts_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_prompts_check");
    let cases: [(&str, toml::Value); 6] = [
        ("prompts.sync_interval", "29s".into()),
        ("prompts.sync_interval", "25h".into()),
        ("prompts.max_instructions", 999.into()),
        ("prompts.max_instructions", 10_000_001.into()),
        ("prompts.max_output_bytes", 1023.into()),
        (
            "prompts.max_output_bytes",
            (16_i64 * 1024 * 1024 + 1).into(),
        ),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_p9_prompts_range_{n}"),
            &rag_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_p9_prompts_unknown",
        &rag_config(&fx, "prompts.max_depth", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("max_depth"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn prompts_boundary_values_are_accepted() {
    let fx = Fixture::new("server_p9_prompts_ok");
    let mut config = fx.config();
    set(&mut config, "prompts.max_instructions", 1_000.into());
    set(&mut config, "prompts.max_output_bytes", 1024.into());
    set(&mut config, "prompts.sync_interval", "30s".into());
    let (code, stderr) = check_config("server_p9_prompts_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(&mut config, "prompts.max_instructions", 10_000_000.into());
    set(
        &mut config,
        "prompts.max_output_bytes",
        (16_i64 * 1024 * 1024).into(),
    );
    set(&mut config, "prompts.sync_interval", "24h".into());
    let (code, stderr) = check_config("server_p9_prompts_high", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn p9_admin_routes_answer_the_platform_admin_and_refuse_everyone_else() {
    let fx = Fixture::new("server_p9_admin_routes");
    let server = fx.spawn("server_p9_admin_routes", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let bearer = format!("Bearer {MASTER}");
    let auth = [("Authorization", bearer.as_str())];
    let json_auth = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &json_auth,
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");

    let paths = [
        "/admin/v1/search-tools",
        "/admin/v1/prompts",
        "/admin/v1/sandbox-profiles",
        "/admin/v1/policies",
    ];
    for path in paths {
        let (status, body) = http(&server, "GET", path, &auth, "").await;
        assert_eq!(status, 200, "{path}: {body}");
        let listed: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(listed["items"], serde_json::json!([]), "{path}: {body}");
    }

    let (status, body) = http(
        &server,
        "GET",
        "/admin/v1/search-tools/providers",
        &auth,
        "",
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let providers: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        providers["items"],
        serde_json::json!([
            "agentcore",
            "apiserpent",
            "brave",
            "dataforseo",
            "deepseek",
            "duckduckgo",
            "exa_ai",
            "fastcrw",
            "firecrawl",
            "google_pse",
            "linkup",
            "nimble",
            "parallel_ai",
            "searchapi",
            "searxng",
            "serper",
            "tavily",
            "tinyfish",
            "you_com"
        ]),
        "{body}"
    );

    let wrong = [(
        "Authorization",
        "Bearer p6-wiring-not-the-master-key-000000",
    )];
    for path in paths {
        let (status, body) = http(&server, "GET", path, &[], "").await;
        assert_eq!(status, 401, "{path}: {body}");
        let (status, body) = http(&server, "GET", path, &wrong, "").await;
        assert_eq!(status, 401, "{path}: {body}");
    }
    assert!(!server.output_text().contains(MASTER));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn search_routes_refuse_a_caller_without_a_valid_key() {
    let live = Live::open("server_p9_search_auth", Setup::default()).await;
    let port = live.server().port();
    let body = r#"{"query":"a"}"#;
    for path in ["/v1/search", "/search", "/v1/search/web", "/search/web"] {
        let reply = send(port, &post_request(path, None, &[], body)).await;
        assert_eq!(reply.status, 401, "{path}: {}", reply.body);
        let reply = send(
            port,
            &post_request(path, Some("sk-not-a-gateway-key"), &[], body),
        )
        .await;
        assert_eq!(reply.status, 401, "{path}: {}", reply.body);
    }
    let listing = "GET /v1/search/tools HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let reply = send(port, listing).await;
    assert_eq!(reply.status, 401, "{}", reply.body);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_virtual_key_reaches_the_search_routes_and_sees_only_registered_tools() {
    let live = Live::open("server_p9_search_key", Setup::default()).await;
    let port = live.server().port();
    let key = live.key().to_owned();
    let listing = format!(
        "GET /v1/search/tools HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {key}\r\n\r\n"
    );
    let reply = send(port, &listing).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let listed: serde_json::Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(listed["data"], serde_json::json!([]), "{}", reply.body);

    let body = r#"{"query":"a"}"#;
    let reply = send(port, &post_request("/v1/search/web", Some(&key), &[], body)).await;
    assert_eq!(reply.status, 404, "{}", reply.body);
    let reply = send(port, &post_request("/v1/search", Some(&key), &[], body)).await;
    assert_eq!(reply.status, 400, "{}", reply.body);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn search_allowance_routes_need_the_admin_and_hide_unknown_entities() {
    let fx = Fixture::new("server_p9_search_allowance");
    let server = fx.spawn("server_p9_search_allowance", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let bearer = format!("Bearer {MASTER}");
    let json_auth = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &json_auth,
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let unknown = ulid::Ulid::new();
    let paths = [
        format!("/admin/v1/teams/{unknown}/search-tools"),
        format!("/admin/v1/projects/{unknown}/search-tools"),
        format!("/admin/v1/users/{unknown}/search-tools"),
        format!("/admin/v1/organizations/{unknown}/search-tool-deny-by-default"),
    ];
    let put_body = [
        r#"{"search_tools":["web"]}"#,
        r#"{"search_tools":["web"]}"#,
        r#"{"search_tools":["web"]}"#,
        r#"{"deny_by_default":true}"#,
    ];
    for (path, body) in paths.iter().zip(put_body) {
        let (status, reply) = http(&server, "GET", path, &[], "").await;
        assert_eq!(status, 401, "{path}: {reply}");
        let (status, reply) = http(&server, "PUT", path, &[], body).await;
        assert_eq!(status, 401, "{path}: {reply}");
        let (status, reply) = http(&server, "GET", path, &json_auth, "").await;
        assert_eq!(status, 404, "{path}: {reply}");
        let (status, reply) = http(&server, "PUT", path, &json_auth, body).await;
        assert_eq!(status, 404, "{path}: {reply}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a2a_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_a2a_check");
    let cases: [(&str, toml::Value); 8] = [
        ("a2a.forward_timeout", "0s".into()),
        ("a2a.forward_timeout", "2h".into()),
        ("a2a.sse_keepalive", "0s".into()),
        ("a2a.sse_keepalive", "10m".into()),
        ("a2a.response_max_bytes", 1024.into()),
        ("a2a.response_max_bytes", (1_i64 << 40).into()),
        ("a2a.session_ttl", "30s".into()),
        ("a2a.session_ttl", "31d".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_p9_a2a_range_{n}"),
            &rag_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_p9_a2a_unknown",
        &rag_config(&fx, "a2a.agents", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("agents"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a2a_boundary_values_are_accepted() {
    let fx = Fixture::new("server_p9_a2a_ok");
    let mut config = fx.config();
    set(&mut config, "a2a.forward_timeout", "1s".into());
    set(&mut config, "a2a.sse_keepalive", "1s".into());
    set(&mut config, "a2a.response_max_bytes", (1_i64 << 20).into());
    set(&mut config, "a2a.session_ttl", "1m".into());
    let (code, stderr) = check_config("server_p9_a2a_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(&mut config, "a2a.forward_timeout", "1h".into());
    set(&mut config, "a2a.sse_keepalive", "5m".into());
    set(&mut config, "a2a.session_ttl", "30d".into());
    set(
        &mut config,
        "a2a.response_max_bytes",
        (256_i64 << 20).into(),
    );
    let (code, stderr) = check_config("server_p9_a2a_high", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

/// The origin the gateway puts in A2A cards and in the callback address of harness sessions.
pub(crate) const PUBLIC_ORIGIN: &str = "http://127.0.0.1:4000";

pub(crate) fn with_public_base_url(config: &mut toml::Table) {
    set(config, "server.public_base_url", PUBLIC_ORIGIN.into());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a2a_routes_authenticate_the_caller_and_hide_unknown_agents() {
    let live = Live::open(
        "server_p9_a2a_routes",
        Setup {
            tune: with_public_base_url,
            ..Setup::default()
        },
    )
    .await;
    let port = live.server().port();
    let key = live.key().to_owned();
    let cards = [
        "/a2a/ghost/.well-known/agent-card.json",
        "/a2a/ghost/.well-known/agent.json",
    ];
    for path in cards {
        let anonymous =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let reply = send(port, &anonymous).await;
        assert_eq!(reply.status, 401, "{path}: {}", reply.body);
        let keyed = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {key}\r\n\r\n"
        );
        let reply = send(port, &keyed).await;
        assert_eq!(reply.status, 404, "{path}: {}", reply.body);
    }
    let rpc = r#"{"jsonrpc":"2.0","id":1,"method":"message/send","params":{}}"#;
    for path in [
        "/a2a/ghost",
        "/a2a/ghost/message/send",
        "/v1/a2a/ghost/message/send",
    ] {
        let reply = send(port, &post_request(path, None, &[], rpc)).await;
        assert_eq!(reply.status, 401, "{path}: {}", reply.body);
        let reply = send(
            port,
            &post_request(path, Some("sk-not-a-gateway-key"), &[], rpc),
        )
        .await;
        assert_eq!(reply.status, 401, "{path}: {}", reply.body);
        let reply = send(port, &post_request(path, Some(&key), &[], rpc)).await;
        assert_eq!(reply.status, 404, "{path}: {}", reply.body);
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn without_a_public_base_url_the_a2a_routes_are_not_mounted_and_startup_says_so() {
    let live = Live::open("server_p9_a2a_unmounted", Setup::default()).await;
    assert!(
        live.server()
            .output_text()
            .contains("a2a_routes_not_mounted")
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_settings_routes_need_the_platform_admin_and_guard_against_lost_updates() {
    let fx = Fixture::new("server_p9_mcp_settings");
    let server = fx.spawn("server_p9_mcp_settings", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let bearer = format!("Bearer {MASTER}");
    let json_auth = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &json_auth,
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");

    let path = "/admin/v1/mcp-settings/semantic-filter";
    let (status, body) = http(&server, "GET", path, &[], "").await;
    assert_eq!(status, 401, "{body}");
    let (status, body) = http(
        &server,
        "PUT",
        path,
        &[("Content-Type", "application/json")],
        "{}",
    )
    .await;
    assert_eq!(status, 401, "{body}");

    let (status, body) = http(&server, "GET", path, &json_auth, "").await;
    assert_eq!(status, 200, "{body}");
    let read: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(read["version"], serde_json::Value::Null, "{body}");
    assert_eq!(read["settings"]["enabled"], false, "{body}");

    let enabled = serde_json::json!({
        "enabled": true,
        "embedding_model_group": "embed",
        "top_k": 5,
        "similarity_threshold": 0.4,
        "min_tools": 8
    })
    .to_string();
    let without_group = enabled.replace("\"embed\"", "null");
    let (status, body) = http(&server, "PUT", path, &json_auth, &without_group).await;
    assert_eq!(status, 400, "{body}");
    let (status, body) = http(&server, "PUT", path, &json_auth, &enabled).await;
    assert_eq!(status, 200, "{body}");
    let saved: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(saved["version"], 1, "{body}");
    assert_eq!(saved["settings"]["top_k"], 5, "{body}");

    let (status, body) = http(&server, "PUT", path, &json_auth, &enabled).await;
    assert_eq!(status, 412, "{body}");
    let stale = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
        ("If-Match", "7"),
    ];
    let (status, body) = http(&server, "PUT", path, &stale, &enabled).await;
    assert_eq!(status, 412, "{body}");
    let current = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
        ("If-Match", "1"),
    ];
    let (status, body) = http(&server, "PUT", path, &current, &enabled).await;
    assert_eq!(status, 200, "{body}");
    let again: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(again["version"], 2, "{body}");

    let unknown = ulid::Ulid::new();
    let org_path = format!("/admin/v1/organizations/{unknown}/mcp-settings/semantic-filter");
    let (status, body) = http(&server, "GET", &org_path, &[], "").await;
    assert_eq!(status, 401, "{body}");
    let (status, body) = http(&server, "PUT", &org_path, &json_auth, r#"{"top_k":3}"#).await;
    assert_eq!(status, 404, "{body}");
    let (status, body) = http(&server, "PUT", &org_path, &json_auth, r#"{"top_k":500}"#).await;
    assert_ne!(status, 200, "{body}");
}

fn harness_config(fx: &Fixture, rig: &RunnerRig) -> toml::Table {
    let mut config = fx.config();
    with_harness_runner(&mut config, rig);
    config
}

/// Points `config` at the harness runner of `rig`: its address, CA, the gateway's client
/// identity, the request signing key and the envelope key, and the public base URL the session
/// CLIs call back.
pub(crate) fn with_harness_runner(config: &mut toml::Table, rig: &RunnerRig) {
    let dir = &rig.dir;
    let client_cert = dir.join("gateway-client.pem");
    let envelope = dir.join("envelope-public.pem");
    std::fs::write(&client_cert, &rig.pki.gateway.cert_pem).unwrap();
    std::fs::write(&envelope, &rig.envelope_public_pem).unwrap();
    let signing = std::fs::read_to_string(dir.join("gateway-signing.pem")).unwrap();
    let path = |file: &std::path::Path| toml::Value::from(file.to_str().unwrap());
    with_public_base_url(config);
    set(config, "harness.runner_url", rig.base.as_str().into());
    set(config, "harness.runner_ca_file", path(&dir.join("ca.pem")));
    set(config, "harness.client_cert_file", path(&client_cert));
    set(
        config,
        "harness.client_key",
        rig.pki.gateway.key_pem.as_str().into(),
    );
    set(config, "harness.signing_key", signing.into());
    set(config, "harness.signing_key_id", "gw1".into());
    set(config, "harness.envelope_public_key_file", path(&envelope));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_configured_runner_mounts_the_harness_api_and_registers_the_reaper() {
    let rig = RunnerRig::start("server_p9_harness_runner", RigOptions::default())
        .await
        .unwrap();
    let fx = Fixture::new("server_p9_harness");
    let server = fx.spawn("server_p9_harness", &harness_config(&fx, &rig), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let configured = server
        .wait_for_log(
            |line| str_field(line, "event") == Some("harness_runner_configured"),
            STARTUP,
        )
        .await
        .unwrap();
    assert_eq!(
        str_field(&configured, "callback_base"),
        Some("http://127.0.0.1:4000/harness"),
        "the runner appends /v1, so the session CLIs reach /harness/v1"
    );

    let (status, body) = http(&server, "GET", "/v1/harness/capabilities", &[], "").await;
    assert_eq!(status, 401, "{body}");
    let (status, body) = http(&server, "GET", "/harness/v1/models", &[], "").await;
    assert_eq!(status, 401, "{body}");

    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let ran = sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM job_runs WHERE job_name = 'harness_reaper'"
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        if ran > 0 {
            break;
        }
        assert!(Instant::now() < deadline, "the harness reaper never ran");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    pool.close().await;
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn without_a_runner_there_is_no_harness_api_and_no_reaper() {
    let fx = Fixture::new("server_p9_harness_none");
    let server = fx.spawn("server_p9_harness_none", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();

    let (status, body) = http(&server, "GET", "/v1/harness/capabilities", &[], "").await;
    assert_eq!(status, 404, "{body}");

    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let jobs: Vec<String> = sqlx::query_scalar!("SELECT job_name FROM job_runs")
            .fetch_all(&pool)
            .await
            .unwrap();
        if jobs.iter().any(|job| job == "heartbeat_cleanup") {
            assert!(!jobs.iter().any(|job| job == "harness_reaper"), "{jobs:?}");
            break;
        }
        assert!(Instant::now() < deadline, "the scheduler never ran");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn harness_keys_that_cannot_work_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_harness_check");
    let rig = RunnerRig::start("server_p9_harness_check_runner", RigOptions::default())
        .await
        .unwrap();
    let complete = harness_config(&fx, &rig);
    let without = |key: &str| {
        let mut config = complete.clone();
        let (section, name) = key.split_once('.').unwrap();
        config
            .get_mut(section)
            .and_then(|table| table.as_table_mut())
            .unwrap()
            .remove(name);
        toml::to_string(&config).unwrap()
    };
    for (n, key) in [
        "harness.runner_ca_file",
        "harness.client_cert_file",
        "harness.client_key",
        "harness.signing_key",
        "harness.envelope_public_key_file",
    ]
    .into_iter()
    .enumerate()
    {
        let (code, stderr) = check_config(&format!("server_p9_harness_missing_{n}"), &without(key));
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let mut plain = complete.clone();
    set(
        &mut plain,
        "harness.runner_url",
        "http://runner.internal".into(),
    );
    let (code, stderr) = check_config("server_p9_harness_http", &toml::to_string(&plain).unwrap());
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("harness.runner_url"), "{stderr}");
    let mut unreachable = complete.clone();
    unreachable
        .get_mut("server")
        .and_then(|table| table.as_table_mut())
        .unwrap()
        .remove("public_base_url");
    let (code, stderr) = check_config(
        "server_p9_harness_no_base",
        &toml::to_string(&unreachable).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("server.public_base_url"), "{stderr}");
    for (n, (key, value)) in [
        ("harness.request_timeout", "1s"),
        ("harness.request_timeout", "2h"),
        ("harness.heartbeat_timeout", "1s"),
        ("harness.session_ttl", "10s"),
        ("harness.session_ttl", "30d"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = complete.clone();
        set(&mut config, key, value.into());
        let (code, stderr) = check_config(
            &format!("server_p9_harness_range_{n}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let (code, stderr) = check_config("server_p9_harness_ok", &toml::to_string(&complete).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    let mut unknown = complete;
    set(&mut unknown, "harness.runners", 2.into());
    let (code, stderr) = check_config(
        "server_p9_harness_unknown",
        &toml::to_string(&unknown).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("runners"), "{stderr}");
    rig.stop().await;
}

/// The `[sandbox_client]` section that points at the same rig as `harness_config` does.
fn sandbox_client_config(fx: &Fixture, rig: &RunnerRig) -> toml::Table {
    let harness = harness_config(fx, rig);
    let mut config = fx.config();
    for (key, value) in harness["harness"].as_table().unwrap() {
        let renamed = match key.as_str() {
            "runner_url"
            | "runner_ca_file"
            | "client_cert_file"
            | "client_key"
            | "signing_key"
            | "signing_key_id"
            | "envelope_public_key_file" => key.as_str(),
            _ => continue,
        };
        set(
            &mut config,
            &format!("sandbox_client.{renamed}"),
            value.clone(),
        );
    }
    config
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_configured_sandbox_client_serves_stdio_servers_and_mounts_the_stdio_admin_routes() {
    let rig = RunnerRig::start("server_sandbox_client_runner", RigOptions::default())
        .await
        .unwrap();
    let fx = Fixture::new("server_sandbox_client");
    let server = fx.spawn(
        "server_sandbox_client",
        &sandbox_client_config(&fx, &rig),
        &[],
    );
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| line["message"] == "stdio_runner_configured", STARTUP)
        .await
        .unwrap();
    for path in ["/admin/v1/mcp-stdio-specs", "/admin/v1/sandbox-instances"] {
        let (status, body) = http(&server, "GET", path, &[], "").await;
        assert_eq!(status, 401, "{path}: {body}");
    }
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn without_a_sandbox_client_no_stdio_runner_is_configured() {
    let fx = Fixture::new("server_sandbox_client_none");
    let server = fx.spawn("server_sandbox_client_none", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    assert!(
        !server
            .log_lines()
            .iter()
            .any(|line| line["message"] == "stdio_runner_configured"),
        "no runner, no stdio connector"
    );
    let (status, body) = http(&server, "GET", "/admin/v1/mcp-stdio-specs", &[], "").await;
    assert_eq!(
        status, 401,
        "the spec routes are served without a runner: {body}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sandbox_client_keys_that_cannot_work_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_sandbox_client_check");
    let rig = RunnerRig::start("server_sandbox_client_check_runner", RigOptions::default())
        .await
        .unwrap();
    let complete = sandbox_client_config(&fx, &rig);
    let (code, stderr) = check_config(
        "server_sandbox_client_ok",
        &toml::to_string(&complete).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    for (n, key) in [
        "sandbox_client.runner_ca_file",
        "sandbox_client.client_cert_file",
        "sandbox_client.client_key",
        "sandbox_client.signing_key",
        "sandbox_client.envelope_public_key_file",
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = complete.clone();
        let (section, name) = key.split_once('.').unwrap();
        config
            .get_mut(section)
            .and_then(|table| table.as_table_mut())
            .unwrap()
            .remove(name);
        let (code, stderr) = check_config(
            &format!("server_sandbox_client_missing_{n}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let mut plain = complete.clone();
    set(
        &mut plain,
        "sandbox_client.runner_url",
        "http://runner.internal".into(),
    );
    let (code, stderr) = check_config(
        "server_sandbox_client_http",
        &toml::to_string(&plain).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("sandbox_client.runner_url"), "{stderr}");
    for (n, (key, value)) in [
        ("sandbox_client.request_timeout", toml::Value::from("1s")),
        ("sandbox_client.max_pooled", 0.into()),
        ("sandbox_client.idle_ttl", "1s".into()),
        ("sandbox_client.allowed_commands", vec![" "].into()),
        ("sandbox_client.unknown_key", 1.into()),
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = complete.clone();
        set(&mut config, key, value);
        let (code, stderr) = check_config(
            &format!("server_sandbox_client_range_{n}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("sandbox_client"), "{key}: {stderr}");
    }
    rig.stop().await;
}

/// One request over its own connection, with the key in `Authorization` when given.
pub(crate) fn raw(method: &str, path: &str, key: Option<&str>, body: &str) -> String {
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    if let Some(key) = key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    if !body.is_empty() {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    format!("{head}\r\n{body}")
}

/// A second organization with its own key, in the database of the running gateway, and a restart so
/// that the server knows it.
pub(crate) async fn with_second_org(
    live: &mut Live,
    case: &str,
) -> (litellm_test_suite::tenant::FixtureIds, String) {
    let key = super::p3_wiring::test_key();
    let ids = litellm_test_suite::tenant::TenantFixture::insert_org_team_key_with_secret(
        live.pool(),
        &key,
    )
    .await
    .unwrap();
    live.restart(case, |_| {}).await;
    (ids, key)
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn memory_routes_answer_and_one_organization_never_sees_anothers_rows() {
    let mut live = Live::open("server_p9_memory_plane", Setup::default()).await;
    let one = live.key().to_owned();
    let (_, two) = with_second_org(&mut live, "server_p9_memory_plane_restart").await;
    let port = live.server().port();
    let canary = "org-one-memory-canary";
    let created = send(
        port,
        &raw(
            "POST",
            "/v1/memory",
            Some(&one),
            &serde_json::json!({"key": "shared-name", "value": canary}).to_string(),
        ),
    )
    .await;
    assert!(
        created.status == 200 || created.status == 201,
        "{}",
        created.body
    );
    let read = send(port, &raw("GET", "/v1/memory/shared-name", Some(&one), "")).await;
    assert_eq!(read.status, 200, "{}", read.body);
    assert!(read.body.contains(canary));
    // the other organization neither reads the row nor learns that the key exists
    let foreign = send(port, &raw("GET", "/v1/memory/shared-name", Some(&two), "")).await;
    assert_eq!(foreign.status, 404, "{}", foreign.body);
    let listed = send(port, &raw("GET", "/v1/memory", Some(&two), "")).await;
    assert_eq!(listed.status, 200, "{}", listed.body);
    assert!(!listed.body.contains(canary) && !listed.body.contains("shared-name"));
    let reuse = send(
        port,
        &raw(
            "POST",
            "/v1/memory",
            Some(&two),
            &serde_json::json!({"key": "shared-name", "value": "org-two"}).to_string(),
        ),
    )
    .await;
    assert!(reuse.status == 200 || reuse.status == 201, "{}", reuse.body);
    let still = send(port, &raw("GET", "/v1/memory/shared-name", Some(&one), "")).await;
    assert!(still.body.contains(canary) && !still.body.contains("org-two"));
    let anonymous = send(port, &raw("GET", "/v1/memory", None, "")).await;
    assert_eq!(anonymous.status, 401);
    assert!(!live.server().output_text().contains(canary));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn skill_routes_answer_and_one_organization_never_sees_anothers_skills() {
    let mut live = Live::open("server_p9_skills_plane", Setup::default()).await;
    let one = live.key().to_owned();
    let owner = format!("user:{}", live.ids().user);
    let skill = ulid::Ulid::new();
    sqlx::query!(
        "INSERT INTO skills (id, owner_org, name, team_id, owner_principal)
         VALUES ($1, $2, 'org-one-skill', $3, $4)",
        to_uuid(skill),
        to_uuid(live.ids().org),
        to_uuid(live.ids().team),
        owner
    )
    .execute(live.pool())
    .await
    .unwrap();
    let (_, two) = with_second_org(&mut live, "server_p9_skills_plane_restart").await;
    let port = live.server().port();
    let local = "?custom_llm_provider=litellm_proxy";
    let mine = send(
        port,
        &raw("GET", &format!("/v1/skills{local}"), Some(&one), ""),
    )
    .await;
    assert_eq!(mine.status, 200, "{}", mine.body);
    assert!(mine.body.contains("org-one-skill"), "{}", mine.body);
    let theirs = send(
        port,
        &raw("GET", &format!("/v1/skills{local}"), Some(&two), ""),
    )
    .await;
    assert_eq!(theirs.status, 200, "{}", theirs.body);
    assert!(!theirs.body.contains("org-one-skill"), "{}", theirs.body);
    let foreign = send(
        port,
        &raw(
            "GET",
            &format!("/v1/skills/litellm_skill_{skill}{local}"),
            Some(&two),
            "",
        ),
    )
    .await;
    assert_eq!(foreign.status, 404, "{}", foreign.body);
    let anonymous = send(port, &raw("GET", &format!("/v1/skills{local}"), None, "")).await;
    assert_eq!(anonymous.status, 401, "{}", anonymous.body);
    // the public index answers without a key and lists nothing private
    let index = send(
        port,
        &raw("GET", "/.well-known/skills/index.json", None, ""),
    )
    .await;
    assert_eq!(index.status, 200, "{}", index.body);
    assert!(!index.body.contains("org-one-skill"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn marketplace_serves_by_reader_and_auth_required_refuses_anonymous_and_url_keys() {
    let mut live = Live::open("server_p9_marketplace_plane", Setup::default()).await;
    let one = live.key().to_owned();
    let org_one = live.ids().org;
    for (owner, name) in [(None, "global-plugin"), (Some(org_one), "org-one-plugin")] {
        sqlx::query!(
            "INSERT INTO claude_code_plugins (id, owner_org, name, manifest)
             VALUES ($1, $2, $3, $4)",
            to_uuid(ulid::Ulid::new()),
            owner.map(to_uuid),
            name,
            serde_json::json!({"source": {"source": "github", "repo": "o/r"}})
        )
        .execute(live.pool())
        .await
        .unwrap();
    }
    let (_, two) = with_second_org(&mut live, "server_p9_marketplace_plane_restart").await;
    let port = live.server().port();
    let path = "/claude-code/marketplace.json";
    let anonymous = send(port, &raw("GET", path, None, "")).await;
    assert_eq!(anonymous.status, 200, "{}", anonymous.body);
    assert!(anonymous.body.contains("global-plugin") && !anonymous.body.contains("org-one-plugin"));
    let mine = send(port, &raw("GET", path, Some(&one), "")).await;
    assert!(mine.body.contains("global-plugin") && mine.body.contains("org-one-plugin"));
    let theirs = send(port, &raw("GET", path, Some(&two), "")).await;
    assert!(theirs.body.contains("global-plugin") && !theirs.body.contains("org-one-plugin"));
    let in_url = send(port, &raw("GET", &format!("{path}?key={one}"), None, "")).await;
    assert_eq!(in_url.status, 200, "{}", in_url.body);
    assert!(in_url.body.contains("org-one-plugin"));
    let bad = send(port, &raw("GET", path, Some("sk-not-a-gateway-key"), "")).await;
    assert_eq!(bad.status, 401);

    sqlx::query!(
        "INSERT INTO settings (namespace, value) VALUES ('claude-code-marketplace', $1)",
        serde_json::json!({"auth_required": true})
    )
    .execute(live.pool())
    .await
    .unwrap();
    let refused = send(port, &raw("GET", path, None, "")).await;
    assert_eq!(refused.status, 401, "{}", refused.body);
    assert_eq!(refused.header("www-authenticate"), Some("Bearer"));
    let refused_url = send(port, &raw("GET", &format!("{path}?key={one}"), None, "")).await;
    assert_eq!(refused_url.status, 401, "{}", refused_url.body);
    assert_eq!(refused_url.header("www-authenticate"), Some("Bearer"));
    let allowed = send(port, &raw("GET", path, Some(&one), "")).await;
    assert_eq!(allowed.status, 200, "{}", allowed.body);
    assert!(!live.server().output_text().contains(&one));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn the_skill_hub_is_off_until_the_hub_settings_publish_it_and_lists_global_plugins_only() {
    let live = Live::open("server_p9_skill_hub", Setup::default()).await;
    let port = live.server().port();
    for (owner, name) in [
        (None, "global-plugin"),
        (Some(live.ids().org), "private-plugin"),
    ] {
        sqlx::query!(
            "INSERT INTO claude_code_plugins (id, owner_org, name, manifest)
             VALUES ($1, $2, $3, $4)",
            to_uuid(ulid::Ulid::new()),
            owner.map(to_uuid),
            name,
            serde_json::json!({"source": {"source": "github", "repo": "o/r"}})
        )
        .execute(live.pool())
        .await
        .unwrap();
    }
    let off = send(port, &raw("GET", "/public/skill_hub", None, "")).await;
    assert_eq!(off.status, 404, "{}", off.body);
    sqlx::query!(
        "INSERT INTO settings (namespace, value) VALUES ('hub', $1)",
        serde_json::json!({"public_catalog": true, "introduction": null, "useful_links": []})
    )
    .execute(live.pool())
    .await
    .unwrap();
    let on = send(port, &raw("GET", "/public/skill_hub", None, "")).await;
    assert_eq!(on.status, 200, "{}", on.body);
    assert!(on.body.contains("global-plugin") && !on.body.contains("private-plugin"));
    sqlx::query!(
        "INSERT INTO settings (namespace, value) VALUES ('claude-code-marketplace', $1)",
        serde_json::json!({"auth_required": true})
    )
    .execute(live.pool())
    .await
    .unwrap();
    let required = send(port, &raw("GET", "/public/skill_hub", None, "")).await;
    assert_eq!(required.status, 200, "{}", required.body);
    assert!(
        !required.body.contains("global-plugin"),
        "{}",
        required.body
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_routes_of_memories_skills_and_plugins_answer_the_platform_admin_only() {
    let fx = Fixture::new("server_p9_resource_admin");
    let server = fx.spawn("server_p9_resource_admin", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let bearer = format!("Bearer {MASTER}");
    let auth = [("Authorization", bearer.as_str())];
    let json_auth = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &json_auth,
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let paths = [
        "/admin/v1/memories",
        "/admin/v1/skills",
        "/admin/v1/claude-code-plugins",
    ];
    for path in paths {
        let (status, body) = http(&server, "GET", path, &auth, "").await;
        assert_eq!(status, 200, "{path}: {body}");
        let listed: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(listed["items"], serde_json::json!([]), "{path}: {body}");
        let (status, body) = http(&server, "GET", path, &[], "").await;
        assert_eq!(status, 401, "{path}: {body}");
    }
    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/claude-code-plugins",
        &json_auth,
        &serde_json::json!({
            "name": "fresh-plugin",
            "manifest": {"source": {"source": "github", "repo": "o/r"}}
        })
        .to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let (status, body) = http(&server, "GET", "/admin/v1/claude-code-plugins", &auth, "").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("fresh-plugin"), "{body}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_key_in_the_marketplace_url_leaves_no_trace_in_the_request_log_the_logs_or_the_headers() {
    let live = Live::open("server_p9_marketplace_key_trace", Setup::default()).await;
    let key = live.key().to_owned();
    let secret = key.rsplit('-').next().unwrap().to_owned();
    assert!(secret.len() >= 32, "the test key has a 32 character secret");
    let port = live.server().port();
    let path = "/claude-code/marketplace.json";
    let valid = send(port, &raw("GET", &format!("{path}?key={key}"), None, "")).await;
    assert_eq!(valid.status, 200, "{}", valid.body);
    let invalid_key = super::p3_wiring::test_key();
    let invalid_secret = invalid_key.rsplit('-').next().unwrap().to_owned();
    let invalid = send(
        port,
        &raw("GET", &format!("{path}?key={invalid_key}"), None, ""),
    )
    .await;
    assert_eq!(invalid.status, 401, "{}", invalid.body);
    for reply in [&valid, &invalid] {
        let headers = format!("{:?}", reply.headers);
        assert!(
            !headers.contains(&secret) && !headers.contains(&invalid_secret),
            "{headers}"
        );
        assert!(!reply.body.contains(&secret) && !reply.body.contains(&invalid_secret));
    }
    // the request log writes both calls; no stored column of any row holds a key secret
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let rows = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM request_logs WHERE route_family = 'other'"#
        )
        .fetch_one(live.pool())
        .await
        .unwrap();
        if rows >= 2 {
            break;
        }
        if Instant::now() >= deadline {
            let held = sqlx::query_scalar!(
                r#"SELECT COALESCE(string_agg(COALESCE(route_family, '-') || ':' || n, ','), '') AS "held!"
                   FROM (SELECT route_family, count(*) AS n FROM request_logs GROUP BY route_family) t"#
            )
            .fetch_one(live.pool())
            .await
            .unwrap();
            panic!(
                "the request log never held the two calls; it holds [{held}]; the gateway wrote:\n{}",
                live.server().output_text()
            );
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    for secret in [&secret, &invalid_secret] {
        let hits = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM request_logs r WHERE row_to_json(r)::text LIKE '%' || $1 || '%'"#,
            secret
        )
        .fetch_one(live.pool())
        .await
        .unwrap();
        assert_eq!(hits, 0, "a request log row holds a key secret");
        let bodies = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM request_log_bodies b WHERE row_to_json(b)::text LIKE '%' || $1 || '%'"#,
            secret
        )
        .fetch_one(live.pool())
        .await
        .unwrap();
        assert_eq!(bodies, 0);
        // neither the logs nor the span fields of the process
        assert!(!live.server().output_text().contains(secret.as_str()));
        // nor a label of any metric family
        let (scraped, metrics) = live.server().get_metrics("/metrics", &[]).await.unwrap();
        assert_eq!(scraped, 200, "{metrics}");
        assert!(
            !metrics.contains(secret.as_str()),
            "a metric label holds a key secret"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn policy_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_policy_check");
    let cases: [(&str, toml::Value); 6] = [
        ("policy.templates_refresh_interval", "30s".into()),
        ("policy.templates_refresh_interval", "31d".into()),
        ("policy.templates_timeout", "0s".into()),
        ("policy.draft_cache_capacity", 0.into()),
        ("policy.cel_max_in_flight", 0.into()),
        ("policy.templates_url", "ftp://example.com/t.json".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_policy_range_{n}"),
            &rag_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("policy"), "{key}: {stderr}");
    }
    let mut config = fx.config();
    set(
        &mut config,
        "policy.templates_refresh_interval",
        "1m".into(),
    );
    let (code, stderr) = check_config("server_policy_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(
        &mut config,
        "policy.templates_refresh_interval",
        "30d".into(),
    );
    let (code, stderr) = check_config("server_policy_high", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn search_retry_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_search_check");
    // What the message names: the key's leaf, except for a map key that is not an error class,
    // which the path reader cannot name (`per_class.?`), so the map's own path and the refusal are.
    let cases: [(&str, toml::Value, &[&str]); 6] = [
        ("search.retry.base_ms", 0.into(), &["base_ms"]),
        ("search.retry.base_ms", 60_001.into(), &["base_ms"]),
        ("search.retry.max_ms", 60_001.into(), &["max_ms"]),
        ("search.retry.per_class.server", 11.into(), &["server"]),
        (
            "search.retry.per_class.not_a_class",
            1.into(),
            &["search.retry.per_class", "unknown variant"],
        ),
        ("search.retry.attempts", 2.into(), &["attempts"]),
    ];
    for (n, (key, value, named)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_p9_search_range_{n}"),
            &rag_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        for part in named {
            assert!(stderr.contains(part), "{key}: {stderr}");
        }
    }
    let mut config = fx.config();
    set(&mut config, "search.retry.base_ms", 100.into());
    set(&mut config, "search.retry.max_ms", 50.into());
    let (code, stderr) = check_config(
        "server_p9_search_max_below_base",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("search.retry.max_ms"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn search_retry_boundary_values_are_accepted() {
    let fx = Fixture::new("server_p9_search_ok");
    let mut config = fx.config();
    set(&mut config, "search.retry.base_ms", 1.into());
    set(&mut config, "search.retry.max_ms", 60_000.into());
    set(&mut config, "search.retry.per_class.server", 10.into());
    set(&mut config, "search.retry.per_class.rate_limited", 0.into());
    let (code, stderr) = check_config(
        "server_p9_search_bounds",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
}
