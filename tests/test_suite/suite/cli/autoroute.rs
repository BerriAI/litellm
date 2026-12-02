use clap::{CommandFactory as _, Parser as _};
use litellm_cli::cmd::Cli;

use super::{Home, run_cli, stderr};
use crate::client::fixture::{Reply, Script};

// The routes are those of feature/routing-subscriptions (`router_profiles.rs`); the fixture
// answers their wire shapes, so this proves the CLI's sequence, not the server.
async fn gateway(existing: bool) -> Script {
    Script::start(move |seen| match (seen.method.as_str(), seen.target.as_str()) {
        ("POST", "/admin/v1/router-profiles/validate") => Reply::json(200, r#"{"valid":true,"issues":[]}"#),
        ("GET", "/admin/v1/router-profiles") if existing => Reply::json(
            200,
            r#"{"items":[{"id":"p1","name":"fast","kind":"complexity","version":2}],"next_cursor":null}"#,
        ),
        ("GET", "/admin/v1/router-profiles") => Reply::json(200, r#"{"items":[],"next_cursor":null}"#),
        ("GET", "/admin/v1/router-profiles/p1") => Reply::json(200, r#"{"id":"p1"}"#).with("etag", "\"2\""),
        ("POST", "/admin/v1/router-profiles") => Reply::json(201, r#"{"id":"p1","version":1}"#),
        ("PATCH", "/admin/v1/router-profiles/p1") => Reply::json(200, r#"{"id":"p1","version":3}"#),
        _ => Reply::json(404, "{}"),
    })
    .await
}

const API_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", "admin-key")];
const DOCUMENT: &str = r#"{"kind":"complexity","config":{"tiers":[]},"default_target":"gpt"}"#;

#[tokio::test]
async fn configure_creates_then_updates_the_same_profile_idempotently() {
    let home = Home::new("cli_autoroute");
    let first = gateway(false).await;
    let created = run_cli(
        &home,
        first.url().as_str(),
        API_KEY,
        Some(DOCUMENT),
        &["autoroute", "configure", "fast", "-"],
    )
    .await;
    assert!(created.status.success(), "{}", stderr(&created));
    let post = first
        .seen()
        .into_iter()
        .find(|s| s.method == "POST" && s.target == "/admin/v1/router-profiles")
        .unwrap();
    assert!(post.headers.contains_key("idempotency-key"));
    let body: serde_json::Value = serde_json::from_slice(&post.body).unwrap();
    assert_eq!(body["name"], "fast");

    let second = gateway(true).await;
    let updated = run_cli(
        &home,
        second.url().as_str(),
        API_KEY,
        Some(DOCUMENT),
        &["autoroute", "configure", "fast", "-"],
    )
    .await;
    assert!(updated.status.success(), "{}", stderr(&updated));
    let seen = second.seen();
    assert!(
        seen.iter()
            .all(|s| !(s.method == "POST" && s.target == "/admin/v1/router-profiles")),
        "no second create"
    );
    let patch = seen.iter().find(|s| s.method == "PATCH").unwrap();
    assert_eq!(patch.headers["if-match"], "\"2\"");
}

#[tokio::test]
async fn an_invalid_profile_is_reported_and_nothing_is_written() {
    let script = Script::start(|seen| {
        if seen.target.ends_with("/validate") {
            Reply::json(
                200,
                r#"{"valid":false,"issues":[{"path":"config.tiers","code":"required"}]}"#,
            )
        } else {
            Reply::json(500, "{}")
        }
    })
    .await;
    let home = Home::new("cli_autoroute_invalid");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        Some(DOCUMENT),
        &["autoroute", "configure", "fast", "-"],
    )
    .await;
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(script.seen().len(), 1);
}

#[test]
fn start_and_stop_are_not_commands_and_help_explains_why() {
    assert!(Cli::try_parse_from(["litellm", "autoroute", "start"]).is_err());
    assert!(Cli::try_parse_from(["litellm", "autoroute", "stop"]).is_err());
    let command = Cli::command();
    let autoroute = command.find_subcommand("autoroute").unwrap();
    let help = autoroute
        .get_subcommands()
        .find(|c| c.get_name() == "configure")
        .unwrap()
        .get_about()
        .unwrap()
        .to_string();
    assert!(help.contains("no `start` or `stop`"));
}
