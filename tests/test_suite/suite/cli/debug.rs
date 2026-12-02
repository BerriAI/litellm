use std::os::unix::fs::PermissionsExt as _;

use litellm_cli::cmd::debug::{RECENT_TURNS, turns_to_expand};
use serde_json::json;

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const API_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", "admin-key")];

fn logs() -> Reply {
    Reply::json(
        200,
        r#"{"items":[{"request_id":"r1","outcome":"success","http_status":200},{"request_id":"r2","outcome":"upstream_error","http_status":502},{"request_id":"r3","outcome":"success","http_status":200},{"request_id":"r4","outcome":"success","http_status":200},{"request_id":"r5","outcome":"success","http_status":200}],"next_cursor":null}"#,
    )
}

#[test]
fn failed_turns_and_the_recent_ones_are_expanded() {
    let turns: Vec<_> = (0..6)
        .map(|i| json!({"request_id": format!("r{i}"), "outcome": if i == 1 { "upstream_error" } else { "success" }, "http_status": if i == 1 { 502 } else { 200 }}))
        .collect();
    let picked = turns_to_expand(&turns);
    assert_eq!(picked, [1, 3, 4, 5]);
    assert_eq!(RECENT_TURNS, 3);
}

#[tokio::test]
async fn report_includes_bodies_only_with_read_body_permission() {
    let script = Script::start(|seen| {
        if seen.target.ends_with("/body") {
            Reply::json(200, r#"{"messages":["hello body"]}"#)
        } else {
            logs()
        }
    })
    .await;
    let home = Home::new("cli_debug_bodies");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["debug", "claude", "sess1"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("hello body"));
    let body_requests = script
        .seen()
        .iter()
        .filter(|s| s.target.ends_with("/body"))
        .count();
    assert_eq!(body_requests, 4, "r2 (failed) and the last three turns");
}

#[tokio::test]
async fn forbidden_body_degrades_to_metadata_only_and_the_report_file_is_0600() {
    let script = Script::start(|seen| {
        if seen.target.ends_with("/body") {
            Reply::json(403, r#"{"error":{"code":"forbidden","message":"no"}}"#)
        } else {
            logs()
        }
    })
    .await;
    let home = Home::new("cli_debug_forbidden");
    let out = home.root.join("report.md");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["debug", "claude", "sess1", "--out", out.to_str().unwrap()],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let report = std::fs::read_to_string(&out).unwrap();
    assert!(report.starts_with("Bodies are not included"));
    assert!(report.contains("r2"));
    assert_eq!(
        std::fs::metadata(&out).unwrap().permissions().mode() & 0o777,
        0o600
    );
    // After the first refusal no further body is asked for.
    assert_eq!(
        script
            .seen()
            .iter()
            .filter(|s| s.target.ends_with("/body"))
            .count(),
        1
    );
}

#[tokio::test]
async fn unknown_session_exits_5() {
    let script = Script::start(|_| Reply::json(200, r#"{"items":[],"next_cursor":null}"#)).await;
    let home = Home::new("cli_debug_unknown");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["debug", "claude", "nope"],
    )
    .await;
    assert_eq!(output.status.code(), Some(5));
}

#[tokio::test]
async fn install_claude_command_is_idempotent_and_backed_up() {
    let home = Home::new("cli_debug_install");
    let commands = home.home().join(".claude/commands");
    std::fs::create_dir_all(&commands).unwrap();
    let target = commands.join("litellm-debug.md");
    std::fs::write(&target, "my own command\n").unwrap();
    let run = || {
        run_cli(
            &home,
            "http://127.0.0.1:1",
            &[],
            None,
            &["debug", "install-claude-command"],
        )
    };
    assert!(run().await.status.success());
    let installed = std::fs::read_to_string(&target).unwrap();
    assert!(installed.contains("litellm debug claude"));
    let backups: Vec<_> = std::fs::read_dir(&commands)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bak"))
        .collect();
    assert_eq!(backups.len(), 1);
    assert!(run().await.status.success());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), installed);
    let after: Vec<_> = std::fs::read_dir(&commands)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bak"))
        .collect();
    assert_eq!(after.len(), 1, "an unchanged command makes no new backup");
}
