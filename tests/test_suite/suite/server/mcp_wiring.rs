//! The `[mcp]` section of the bootstrap configuration (plan P7 Task 40, design §8.10.5): offline
//! checks through `check-config` and the effective values the server logs at startup.

use serial_test::serial;

use super::config::check_config;
use super::{Fixture, STARTUP, set};

fn mcp_config(fx: &Fixture, key: &str, value: toml::Value) -> String {
    let mut config = fx.config();
    set(&mut config, key, value);
    toml::to_string(&config).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_mcp_check");
    let cases: [(&str, toml::Value); 27] = [
        ("mcp.replay_window_secs", 0.into()),
        ("mcp.replay_window_secs", 86_401.into()),
        ("mcp.per_owner_session_cap", 0.into()),
        ("mcp.replay_max_events", 0.into()),
        ("mcp.max_message_bytes", 1023.into()),
        ("mcp.max_sse_event_bytes", 1023.into()),
        ("mcp.page_cap", 0.into()),
        ("mcp.page_cap", 10_001.into()),
        ("mcp.bridge_max_rounds", 0.into()),
        ("mcp.bridge_max_rounds", 101.into()),
        ("mcp.semantic_filter_fetch_limit", 0.into()),
        ("mcp.semantic_filter_fetch_limit", 100_001.into()),
        ("mcp.semantic_filter_tools_header_max", 0.into()),
        ("mcp.semantic_filter_tools_header_max", 8193.into()),
        ("mcp.semantic_filter_index_ttl", "0s".into()),
        ("mcp.semantic_filter_index_ttl", "never".into()),
        ("mcp.jwt_signer_jwks_cache", "604801s".into()),
        ("mcp.jwt_signer_jwks_cache", "never".into()),
        ("mcp.session_idle_timeout", "never".into()),
        ("mcp.allowed_hosts", vec!["ok.example", " "].into()),
        ("mcp.allowed_origins", vec![""].into()),
        ("mcp.allowed_clients", vec!["cursor", ""].into()),
        ("mcp.protocol_versions", vec!["1999-01-01"].into()),
        ("mcp.internal_cidrs", vec!["10.0.0.0/33"].into()),
        ("mcp.user_management_mode", "everyone".into()),
        ("mcp.tool_prefix_separator", "ab".into()),
        ("mcp.tool_prefix_separator", "a".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_mcp_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_mcp_unknown",
        &mcp_config(&fx, "mcp.session_cap", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("session_cap"), "{stderr}");
    let (code, stderr) = check_config(
        "server_mcp_secret_value",
        &mcp_config(
            &fx,
            "mcp.user_management_mode",
            "canary-mcp-mode-5c1d".into(),
        ),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(!stderr.contains("canary-mcp-mode-5c1d"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_defaults_and_boundary_values_are_accepted() {
    let fx = Fixture::new("server_mcp_ok");
    let (code, stderr) = check_config(
        "server_mcp_defaults",
        &toml::to_string(&fx.config()).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let mut config = fx.config();
    for (key, value) in [
        ("mcp.replay_window_secs", toml::Value::from(86_400)),
        ("mcp.replay_max_events", 1_000_000.into()),
        ("mcp.per_owner_session_cap", 1.into()),
        ("mcp.max_message_bytes", 1024.into()),
        ("mcp.page_cap", 10_000.into()),
        ("mcp.bridge_max_rounds", 100.into()),
        ("mcp.semantic_filter_fetch_limit", 100_000.into()),
        ("mcp.semantic_filter_tools_header_max", 8192.into()),
        ("mcp.semantic_filter_index_ttl", "3600s".into()),
        ("mcp.jwt_signer_jwks_cache", "0s".into()),
        ("mcp.session_idle_timeout", "90s".into()),
        (
            "mcp.allowed_hosts",
            vec!["gateway.example", "[::1]:8080"].into(),
        ),
        (
            "mcp.allowed_origins",
            vec!["https://app.example.com"].into(),
        ),
        (
            "mcp.protocol_versions",
            vec!["2025-11-25", "2026-07-28"].into(),
        ),
        ("mcp.internal_cidrs", vec!["10.0.0.0/8", "fd00::/8"].into()),
        ("mcp.user_management_mode", "view_all".into()),
        ("mcp.tool_prefix_separator", "_".into()),
    ] {
        set(&mut config, key, value);
    }
    let (code, stderr) = check_config("server_mcp_edges", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_logs_the_effective_mcp_settings() {
    let fx = Fixture::new("server_mcp_log");
    let mut config = fx.config();
    set(&mut config, "mcp.per_owner_session_cap", 7.into());
    set(&mut config, "mcp.replay_window_secs", 42.into());
    set(&mut config, "mcp.user_management_mode", "view_all".into());
    set(
        &mut config,
        "mcp.allowed_hosts",
        vec!["a.example", "b.example"].into(),
    );
    let server = fx.spawn("server_mcp_log", &config, &[]);
    let line = server
        .wait_for_log(|line| line["message"] == "mcp_configured", STARTUP)
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["per_owner_session_cap"], 7, "{line}");
    assert_eq!(fields["replay_window_secs"], 42, "{line}");
    assert_eq!(fields["user_management_mode"], "view_all", "{line}");
    assert_eq!(fields["allowed_hosts"], 2, "{line}");
    assert_eq!(fields["tool_prefix_separator"], "-", "{line}");
    assert_eq!(fields["session_idle_timeout_secs"], 1800, "{line}");
}

fn table(raw: &str) -> toml::Value {
    toml::from_str(raw).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn oauth_authorization_server_keys_are_checked_offline() {
    let fx = Fixture::new("server_oauth_check");
    let keys = |kids: [&str; 2]| {
        toml::Value::Array(vec![
            table(&format!(
                "kid = \"{}\"\nsecret_ref = \"secret://env/OAUTH_KEY_ONE\"",
                kids[0]
            )),
            table(&format!(
                "kid = \"{}\"\nsecret_ref = \"secret://env/OAUTH_KEY_TWO\"",
                kids[1]
            )),
        ])
    };
    let cases: [(&str, toml::Value); 6] = [
        ("oauth.signing_keys", keys(["a", "a"])),
        ("oauth.signing_keys", keys(["a", " "])),
        (
            "oauth.trusted_redirect_origins",
            vec!["https://app.example.com/callback"].into(),
        ),
        ("oauth.native_callbacks", vec!["cursor://cb", " "].into()),
        (
            "oauth.idjag_apps",
            toml::Value::Array(vec![
                table("client_id = \"app\""),
                table("client_id = \"app\""),
            ]),
        ),
        ("oauth.signing_key", 1.into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_oauth_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("oauth"), "{key}: {stderr}");
    }
    let mut config = fx.config();
    for (key, value) in [
        ("oauth.signing_keys", keys(["k1", "k2"])),
        (
            "oauth.trusted_redirect_origins",
            vec!["app.example.com", "*.example.org:8443"].into(),
        ),
        (
            "oauth.native_callbacks",
            vec!["cursor://anysphere.cursor-mcp/oauth/callback"].into(),
        ),
        (
            "oauth.idjag_apps",
            toml::Value::Array(vec![
                table("client_id = \"public-app\""),
                table("client_id = \"secret-app\"\nsecret_ref = \"secret://env/OAUTH_APP_SECRET\""),
            ]),
        ),
    ] {
        set(&mut config, key, value);
    }
    let (code, stderr) = check_config("server_oauth_ok", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn public_catalog_limits_are_checked_offline() {
    let fx = Fixture::new("server_public_catalog_check");
    for (n, (key, value)) in [
        ("public_catalog.rate_limit_per_window", toml::Value::from(0)),
        ("public_catalog.tracked_addresses", 0.into()),
        ("public_catalog.rate_limit_window", "0s".into()),
        ("public_catalog.rate_limit_window", "500ms".into()),
        ("public_catalog.rate_limit_window", "soon".into()),
        ("public_catalog.remote_timeout", "0s".into()),
        ("public_catalog.remote_timeout", "61s".into()),
        ("public_catalog.remote_max_bytes", 10.into()),
        ("public_catalog.cost_map_max_bytes", 10.into()),
        ("public_catalog.cost_map_max_bytes", 300_000_000.into()),
        (
            "public_catalog.blog_posts_url",
            "http://docs.example.test/rss.xml".into(),
        ),
        ("public_catalog.autorouter_presets_url", "not a url".into()),
        (
            "public_catalog.blog_posts_url",
            "https://user:pw@docs.example.test/rss.xml".into(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (code, stderr) = check_config(
            &format!("server_public_catalog_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("public_catalog"), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_public_catalog_unknown",
        &mcp_config(&fx, "public_catalog.burst", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("burst"), "{stderr}");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        1.into(),
    );
    set(&mut config, "public_catalog.rate_limit_window", "1s".into());
    set(&mut config, "public_catalog.tracked_addresses", 1.into());
    let (code, stderr) = check_config(
        "server_public_catalog_edges",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_logs_the_effective_public_catalog_limit() {
    let fx = Fixture::new("server_public_catalog_log");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        2.into(),
    );
    set(
        &mut config,
        "public_catalog.rate_limit_window",
        "90s".into(),
    );
    set(&mut config, "public_catalog.tracked_addresses", 5.into());
    let server = fx.spawn("server_public_catalog_log", &config, &[]);
    let line = server
        .wait_for_log(
            |line| line["message"] == "public_catalog_configured",
            STARTUP,
        )
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["rate_limit_per_window"], 2, "{line}");
    assert_eq!(fields["rate_limit_window_secs"], 90, "{line}");
    assert_eq!(fields["tracked_addresses"], 5, "{line}");
}

/// The configured address limit reaches the running binary: with two requests allowed per window
/// the third catalog request from the same address is refused with `429` and `Retry-After`.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn public_catalog_rate_limit_from_the_config_file_refuses_the_third_request() {
    let fx = Fixture::new("server_public_catalog_limit");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        2.into(),
    );
    set(&mut config, "public_catalog.rate_limit_window", "1h".into());
    let server = fx.spawn("server_public_catalog_limit", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    // Switch the hub on in the database the server reads; the two requests below are the whole
    // budget of the window.
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO settings (namespace, value)
         VALUES ('hub', '{\"public_catalog\": true, \"introduction\": null, \"useful_links\": []}'::jsonb)"
    )
    .execute(&pool)
    .await
    .unwrap();
    for n in 1..=2 {
        let (status, _, body) = server.get_with_head("/public/model_hub").await.unwrap();
        assert_eq!(status, 200, "request {n}: {body}");
    }
    let (status, head, body) = server.get_with_head("/public/model_hub").await.unwrap();
    assert_eq!(status, 429, "{body}");
    let head = head.to_lowercase();
    assert!(head.contains("retry-after: 3600"), "{head}");
    // The window is the address's, shared by the other catalog routes.
    let (status, _, _) = server.get_with_head("/public/agent_hub").await.unwrap();
    assert_eq!(status, 429);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn bad_mcp_config_exits_2_with_only_the_key_path() {
    let fx = Fixture::new("server_mcp_bad_config");
    for (case, key, value) in [
        (
            "replay_window",
            "mcp.replay_window_secs",
            toml::Value::from(0),
        ),
        (
            "session_cap",
            "mcp.per_owner_session_cap",
            toml::Value::from(0),
        ),
        ("health_interval", "mcp.health_check_interval", "1s".into()),
        (
            "openapi_interval",
            "mcp.openapi_refresh_interval",
            "1s".into(),
        ),
    ] {
        let (code, stderr) = check_config(
            &format!("server_mcp_bad_{case}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
        assert!(!stderr.contains("1s"), "the value is not echoed: {stderr}");
    }
}

/// The leader-elected jobs of the MCP side: no role is excluded from them.
const MCP_JOBS: [&str; 4] = [
    "mcp_health_check",
    "mcp_discovery_retry",
    "oauth_record_cleanup",
    "openapi_spec_refresh",
];

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn jobs_are_registered_and_elected_on_every_role() {
    for role in ["all", "data-plane", "admin"] {
        let case = format!("server_mcp_jobs_{}", role.replace('-', "_"));
        let fx = Fixture::new(&case);
        let server = fx.spawn(&case, &fx.config(), &["--role", role]);
        server.wait_ready(STARTUP).await.unwrap();
        let pool = fx.db.pool().await.unwrap();
        let names: Vec<String> = MCP_JOBS.iter().map(|name| (*name).to_owned()).collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let led = sqlx::query!(
                "SELECT job_name FROM job_runs WHERE job_name = ANY($1) AND leader_instance_id IS NOT NULL",
                &names[..]
            )
            .fetch_all(&pool)
            .await
            .unwrap();
            if led.len() == MCP_JOBS.len() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{role}: {} of {} MCP jobs elected: {:?}",
                led.len(),
                MCP_JOBS.len(),
                led.iter()
                    .map(|row| row.job_name.as_str())
                    .collect::<Vec<_>>()
            );
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
        pool.close().await;
    }
}
