use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use litellm_cli::cmd::keys::{create_body, parse_rows, row_key};

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const SECRET: &str = "sk-plaintext-secret-777";
const API_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", "admin-key")];

fn issued() -> Reply {
    Reply::json(201, &format!(r#"{{"key_id":"key-1","secret":"{SECRET}"}}"#))
}

#[tokio::test]
async fn create_prints_plaintext_once_to_stdout_only() {
    let script = Script::start(|_| issued()).await;
    let home = Home::new("cli_keys_create");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["keys", "create", "--name", "n1", "--team-id", "t1"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stdout(&output).matches(SECRET).count(), 1);
    assert!(!stderr(&output).contains(SECRET));
    let seen = &script.seen()[0];
    assert_eq!(seen.method, "POST");
    assert!(seen.headers.contains_key("idempotency-key"));
    let body: serde_json::Value = serde_json::from_slice(&seen.body).unwrap();
    assert_eq!(body["scopes"], serde_json::json!(["inference"]));
    assert_eq!(body["team_id"], "t1");
}

#[tokio::test]
async fn update_conflict_exits_6_and_does_not_retry() {
    let script = Script::start(|seen| {
        if seen.method == "GET" {
            Reply::json(200, r#"{"id":"k1"}"#).with("etag", "\"3\"")
        } else {
            Reply::json(
                409,
                r#"{"error":{"code":"version_conflict","message":"stale"}}"#,
            )
        }
    })
    .await;
    let home = Home::new("cli_keys_update_conflict");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["keys", "update", "k1", "--name", "renamed"],
    )
    .await;
    assert_eq!(output.status.code(), Some(6), "{}", stderr(&output));
    let seen = script.seen();
    let patches: Vec<_> = seen.iter().filter(|s| s.method == "PATCH").collect();
    assert_eq!(patches.len(), 1);
    assert_eq!(patches[0].headers["if-match"], "\"3\"");
}

#[test]
fn import_uses_a_stable_idempotency_key_per_row() {
    let text = "name,team_id\na,t1\nb,t1\n";
    assert_eq!(row_key(text, 1).as_str(), row_key(text, 1).as_str());
    assert_ne!(row_key(text, 1).as_str(), row_key(text, 2).as_str());
    assert_ne!(
        row_key(text, 1).as_str(),
        row_key("name,team_id\nc,t1\n", 1).as_str()
    );
}

#[test]
fn rows_parse_from_csv_and_json() {
    let csv = parse_rows(
        std::path::Path::new("keys.csv"),
        "name,team_id,scopes\na,t1,inference;admin:read\n",
    )
    .unwrap();
    assert_eq!(
        csv[0]["scopes"],
        serde_json::json!(["inference", "admin:read"])
    );
    let json = parse_rows(
        std::path::Path::new("keys.json"),
        r#"[{"name":"a","team_id":"t"}]"#,
    )
    .unwrap();
    assert_eq!(json[0]["name"], "a");
    assert!(parse_rows(std::path::Path::new("keys.json"), r#"{"name":"a"}"#).is_err());
    let body = create_body("t", "n", &[], &["m".to_owned()]);
    assert_eq!(body["scopes"], serde_json::json!(["inference"]));
    assert_eq!(body["allowed_models"], serde_json::json!(["m"]));
}

#[tokio::test]
async fn import_reports_every_failed_row_and_exits_nonzero_without_plaintext() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let script = Script::start(move |_| {
        if counter.fetch_add(1, Ordering::SeqCst) == 1 {
            Reply::json(
                422,
                r#"{"error":{"code":"validation_failed","message":"bad row"}}"#,
            )
        } else {
            issued()
        }
    })
    .await;
    let home = Home::new("cli_keys_import_failures");
    let file = home.root.join("keys.csv");
    std::fs::write(&file, "name,team_id\na,t1\nb,t1\nc,t1\n").unwrap();
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["keys", "import", file.to_str().unwrap()],
    )
    .await;
    assert_eq!(output.status.code(), Some(1));
    let report: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    let statuses: Vec<&str> = report
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses, ["created", "failed", "created"]);
    assert!(!stdout(&output).contains(SECRET) && !stderr(&output).contains(SECRET));
    assert_eq!(script.seen().len(), 3);
}

#[tokio::test]
async fn import_rerun_treats_already_issued_rows_as_done() {
    let script = Script::start(|_| {
        Reply::json(
            409,
            r#"{"error":{"code":"secret_already_issued","message":"issued"}}"#,
        )
    })
    .await;
    let home = Home::new("cli_keys_import_rerun");
    let file = home.root.join("keys.json");
    std::fs::write(&file, r#"[{"name":"a","team_id":"t1"}]"#).unwrap();
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["keys", "import", file.to_str().unwrap()],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("already_created"));
}

#[tokio::test]
async fn block_and_unblock_post_to_their_routes() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_keys_block");
    for action in ["block", "unblock"] {
        let output = run_cli(
            &home,
            script.url().as_str(),
            API_KEY,
            None,
            &["keys", action, "k1"],
        )
        .await;
        assert!(output.status.success(), "{}", stderr(&output));
    }
    let targets: Vec<String> = script.seen().iter().map(|s| s.target.clone()).collect();
    assert_eq!(
        targets,
        ["/admin/v1/keys/k1/block", "/admin/v1/keys/k1/unblock"]
    );
}

#[tokio::test]
async fn http_command_rejects_paths_outside_the_management_prefixes() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_http_prefix");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["http", "GET", "/v1/models"],
    )
    .await;
    assert_eq!(output.status.code(), Some(2));
    assert!(script.seen().is_empty());
    let ok = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["http", "GET", "/admin/v1/me"],
    )
    .await;
    assert!(ok.status.success());
    assert!(!stdout(&ok).contains("admin-key") && !stderr(&ok).contains("admin-key"));
}

#[tokio::test]
async fn http_data_from_stdin_is_sent_verbatim() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_http_stdin");
    let output = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        Some(r#"{"a":  1}"#),
        &["http", "POST", "/admin/v1/things", "--data", "-"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let body: serde_json::Value = serde_json::from_slice(&script.seen()[0].body).unwrap();
    assert_eq!(body, serde_json::json!({"a": 1}));
}

#[tokio::test]
async fn credential_plaintext_only_via_stdin_or_file() {
    let script = Script::start(|_| Reply::json(201, r#"{"id":"c1"}"#)).await;
    let home = Home::new("cli_credentials_stdin");
    let refused = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        None,
        &["credentials", "create"],
    )
    .await;
    assert_eq!(refused.status.code(), Some(2));
    assert!(script.seen().is_empty());
    let ok = run_cli(
        &home,
        script.url().as_str(),
        API_KEY,
        Some(r#"{"name":"c","kind":"api_key","payload":{"api_key":"upstream-secret"}}"#),
        &["credentials", "create", "--from-stdin"],
    )
    .await;
    assert!(ok.status.success(), "{}", stderr(&ok));
    assert!(!stdout(&ok).contains("upstream-secret") && !stderr(&ok).contains("upstream-secret"));
}
