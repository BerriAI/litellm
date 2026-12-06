use std::os::unix::fs::PermissionsExt as _;
use std::time::Instant;

use litellm_cli::cmd::agents::integration_key_name;
use litellm_cli::cmd::statusline::safe_session_id;
use litellm_cli::store::{CredentialStore, FileStore, SavedKey};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const KEY: &str = "sk-statusline-key-555";
const SUMMARY: &str =
    r#"{"session_id":"s1","requests":3,"cost_display":"$0.0123","last_served_model":"model-a"}"#;

fn home_with_key(case: &str, agent: &str) -> Home {
    let home = Home::new(case);
    FileStore::new(&home.config_dir())
        .save_key(
            "default",
            &integration_key_name(agent),
            &SavedKey {
                secret: SecretValue::new(KEY),
                expires_at: None,
            },
        )
        .unwrap();
    home
}

#[test]
fn session_ids_are_plain_identifiers() {
    assert!(safe_session_id("abc-123_DEF"));
    for bad in ["", "../x", "a/b", "a b", "a.json", &"x".repeat(129)] {
        assert!(!safe_session_id(bad), "{bad}");
    }
}

#[tokio::test]
async fn cache_holds_only_the_gateway_answer_and_one_request_per_ttl() {
    let script = Script::start(|_| Reply::json(200, SUMMARY)).await;
    let home = home_with_key("cli_statusline_cache", "claude");
    let input = r#"{"session_id":"s1","unrelated":"ignored"}"#;
    let args = ["statusline", "--claude"];
    let first = run_cli(&home, script.url().as_str(), &[], Some(input), &args).await;
    let second = run_cli(&home, script.url().as_str(), &[], Some(input), &args).await;
    assert!(
        first.status.success() && second.status.success(),
        "{}",
        stderr(&first)
    );
    assert_eq!(stdout(&first), "model-a | 3 req | $0.0123\n");
    assert_eq!(stdout(&second), stdout(&first));
    assert_eq!(
        script.seen().len(),
        1,
        "the second call must be served from the cache"
    );
    assert_eq!(
        script.seen()[0].headers["authorization"],
        format!("Bearer {KEY}")
    );
    let cache = home.config_dir().join("statusline/s1.json");
    let text = std::fs::read_to_string(&cache).unwrap();
    assert!(!text.contains(KEY));
    assert_eq!(
        std::fs::metadata(&cache).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[tokio::test]
async fn gateway_down_prints_degraded_text_and_exits_0() {
    let home = home_with_key("cli_statusline_down", "claude");
    let output = run_cli(
        &home,
        "http://127.0.0.1:1",
        &[],
        Some(r#"{"session_id":"s1"}"#),
        &["statusline", "--claude"],
    )
    .await;
    assert_eq!(output.status.code(), Some(0));
    assert!(stdout(&output).contains("unavailable"));
    assert!(!stdout(&output).contains(KEY) && !stderr(&output).contains(KEY));
}

#[tokio::test]
async fn malformed_stdin_does_not_panic() {
    let home = home_with_key("cli_statusline_bad_input", "claude");
    for input in [
        "",
        "not json",
        "{\"session_id\": 5}",
        "{\"session_id\":\"../etc\"}",
    ] {
        let output = run_cli(
            &home,
            "http://127.0.0.1:1",
            &[],
            Some(input),
            &["statusline"],
        )
        .await;
        assert_eq!(output.status.code(), Some(0), "{input}");
        assert!(stdout(&output).contains("unavailable"));
    }
}

#[tokio::test]
async fn cold_start_prints_within_300ms_with_a_warm_cache() {
    let script = Script::start(|_| Reply::json(200, SUMMARY)).await;
    let home = home_with_key("cli_statusline_cold", "claude");
    let args = ["statusline"];
    let warm = run_cli(
        &home,
        script.url().as_str(),
        &[],
        Some(r#"{"session_id":"s1"}"#),
        &args,
    )
    .await;
    assert!(warm.status.success());
    let started = Instant::now();
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[],
        Some(r#"{"session_id":"s1"}"#),
        &args,
    )
    .await;
    assert!(output.status.success());
    assert!(
        started.elapsed().as_millis() < 300,
        "took {:?}",
        started.elapsed()
    );
}

/// The input of a Codex Stop hook: `hook_event_name`, `session_id` and `transcript_path`. Source:
/// the Python reference (`git show a713ed6bab:tests/unit/proxy/client/cli/test_statusline_script.py`,
/// `TestCodexMode::test_the_stop_hook_prints_a_system_message_from_the_proxys_record`, and the
/// module doc of `litellm/proxy/client/cli/commands/statusline_script.py`: "Codex pipes its Stop
/// event instead (hook_event_name, session_id)"), checked 2026-12-06. Not verified against a real
/// Codex (live debt, design §8.27.1 "Codex Stop hook").
const CODEX_STOP_INPUT: &str =
    r#"{"hook_event_name":"Stop","session_id":"s1","transcript_path":"/nope"}"#;

#[tokio::test]
async fn codex_hook_mode_reads_the_stop_hook_json_and_prints_the_summary() {
    let script = Script::start(|_| Reply::json(200, SUMMARY)).await;
    let home = home_with_key("cli_statusline_codex_summary", "codex");
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[],
        Some(CODEX_STOP_INPUT),
        &["statusline", "--codex-hook"],
    )
    .await;
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(
        stdout(&output),
        r#"{"systemMessage":"\nmodel-a | 3 req | $0.0123"}"#,
        "the hook output is the systemMessage JSON and nothing else"
    );
    let seen = script.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].target, "/v1/sessions/s1/summary");
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}"),
        "the hook uses the key saved for the Codex integration"
    );
}

#[tokio::test]
async fn codex_hook_mode_never_fails_the_hook_when_the_gateway_is_down() {
    let home = home_with_key("cli_statusline_codex_hook", "codex");
    let output = run_cli(
        &home,
        "http://127.0.0.1:1",
        &[],
        Some(CODEX_STOP_INPUT),
        &["statusline", "--codex-hook"],
    )
    .await;
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        stdout(&output),
        "",
        "Codex rejects hook output that is not JSON, so a failure prints nothing"
    );
    assert!(!stderr(&output).contains(KEY));
}
