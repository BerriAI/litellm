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
    let cases: [(&str, toml::Value); 19] = [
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
