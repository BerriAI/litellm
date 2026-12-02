//! P9 server wiring (plan Task 54; design §8.23.8): the `[rag]` section that bounds PDF text
//! extraction, checked offline by `check-config` and logged at startup.

use std::time::{Duration, Instant};

use litellm_test_suite::runner_harness::{RigOptions, RunnerRig};
use serial_test::serial;

use super::config::check_config;
use super::p3_wiring::{Live, Setup, post_request, send};
use super::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use super::{Fixture, STARTUP, set, str_field};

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
async fn prompts_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p9_prompts_check");
    let cases: [(&str, toml::Value); 4] = [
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
    let (code, stderr) = check_config("server_p9_prompts_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(&mut config, "prompts.max_instructions", 10_000_000.into());
    set(
        &mut config,
        "prompts.max_output_bytes",
        (16_i64 * 1024 * 1024).into(),
    );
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
            "apiserpent",
            "brave",
            "dataforseo",
            "deepseek",
            "exa_ai",
            "fastcrw",
            "firecrawl",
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
    let cases: [(&str, toml::Value); 6] = [
        ("a2a.forward_timeout", "0s".into()),
        ("a2a.forward_timeout", "2h".into()),
        ("a2a.sse_keepalive", "0s".into()),
        ("a2a.sse_keepalive", "10m".into()),
        ("a2a.response_max_bytes", 1024.into()),
        ("a2a.response_max_bytes", (1_i64 << 40).into()),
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
    let (code, stderr) = check_config("server_p9_a2a_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(&mut config, "a2a.forward_timeout", "1h".into());
    set(&mut config, "a2a.sse_keepalive", "5m".into());
    set(
        &mut config,
        "a2a.response_max_bytes",
        (256_i64 << 20).into(),
    );
    let (code, stderr) = check_config("server_p9_a2a_high", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

fn with_public_base_url(config: &mut toml::Table) {
    set(
        config,
        "server.public_base_url",
        "http://127.0.0.1:4000".into(),
    );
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
    let dir = &rig.dir;
    let client_cert = dir.join("gateway-client.pem");
    let envelope = dir.join("envelope-public.pem");
    std::fs::write(&client_cert, &rig.pki.gateway.cert_pem).unwrap();
    std::fs::write(&envelope, &rig.envelope_public_pem).unwrap();
    let signing = std::fs::read_to_string(dir.join("gateway-signing.pem")).unwrap();
    let path = |file: &std::path::Path| toml::Value::from(file.to_str().unwrap());
    let mut config = fx.config();
    with_public_base_url(&mut config);
    set(&mut config, "harness.runner_url", rig.base.as_str().into());
    set(
        &mut config,
        "harness.runner_ca_file",
        path(&dir.join("ca.pem")),
    );
    set(&mut config, "harness.client_cert_file", path(&client_cert));
    set(
        &mut config,
        "harness.client_key",
        rig.pki.gateway.key_pem.as_str().into(),
    );
    set(&mut config, "harness.signing_key", signing.into());
    set(&mut config, "harness.signing_key_id", "gw1".into());
    set(
        &mut config,
        "harness.envelope_public_key_file",
        path(&envelope),
    );
    config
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
    set(&mut config, "policy.templates_refresh_interval", "1m".into());
    let (code, stderr) = check_config("server_policy_low", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
    set(&mut config, "policy.templates_refresh_interval", "30d".into());
    let (code, stderr) = check_config("server_policy_high", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}
