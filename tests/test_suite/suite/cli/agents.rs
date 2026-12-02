use std::os::unix::fs::PermissionsExt as _;

use litellm_cli::cmd::agents::integration_key_name;
use litellm_cli::store::{CredentialStore, FileStore};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const KEY: &str = "sk-integration-key-999";
const API_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", "admin-key")];

/// A real executable that prints what it was started with, standing in for the agent binary.
fn fake_agent(home: &Home, name: &str, exit_code: i32) -> String {
    let bin = home.root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let path = bin.join(name);
    std::fs::write(
        &path,
        format!(
            "#!/bin/sh\nprintf 'BASE=%s\\nTOKEN=%s\\nKEYVAR=%s\\n' \"$ANTHROPIC_BASE_URL\" \"$ANTHROPIC_AUTH_TOKEN\" \"$LITELLM_API_KEY\"\nfor a in \"$@\"; do printf 'ARG=%s\\n' \"$a\"; done\nexit {exit_code}\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    format!("{}:{}", bin.display(), std::env::var("PATH").unwrap_or_default())
}

#[tokio::test]
async fn injected_env_has_base_url_and_token_but_args_do_not() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_env");
    FileStore::new(&home.config_dir())
        .save_key("default", &integration_key_name("claude"), &SecretValue::new(KEY))
        .unwrap();
    let path = fake_agent(&home, "claude", 3);
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["claude", "--", "--print", "hello"],
    )
    .await;
    let text = stdout(&output);
    assert!(text.contains(&format!("BASE={}", script.url().as_str().trim_end_matches('/'))));
    assert!(text.contains(&format!("TOKEN={KEY}")));
    let args: Vec<&str> = text.lines().filter(|l| l.starts_with("ARG=")).collect();
    assert_eq!(args, ["ARG=--print", "ARG=hello"]);
    assert!(!args.iter().any(|a| a.contains(KEY)));
    assert_eq!(output.status.code(), Some(3), "the child's status is propagated: {}", stderr(&output));
}

#[tokio::test]
async fn reuses_the_integration_key_instead_of_creating_a_new_one_each_run() {
    let script = Script::start(|seen| {
        if seen.method == "POST" {
            Reply::json(201, &format!(r#"{{"key_id":"k1","secret":"{KEY}"}}"#))
        } else if seen.target.starts_with("/admin/v1/me") {
            Reply::json(200, r#"{"teams":["t1"]}"#)
        } else {
            Reply::json(200, r#"{"items":[],"next_cursor":null}"#)
        }
    })
    .await;
    let home = Home::new("cli_agents_reuse");
    let path = fake_agent(&home, "claude", 0);
    let env = [("LITELLM_API_KEY", "admin-key"), ("PATH", path.as_str())];
    for _ in 0..2 {
        let output = run_cli(&home, script.url().as_str(), &env, None, &["claude"]).await;
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(stdout(&output).contains(&format!("TOKEN={KEY}")));
    }
    let creates = script.seen().iter().filter(|s| s.method == "POST").count();
    assert_eq!(creates, 1, "the second run uses the key saved by the first");
    let body = script.seen().iter().find(|s| s.method == "POST").unwrap().body.clone();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(body["name"].as_str().unwrap().starts_with("integration:claude:"));
    assert_eq!(body["scopes"], serde_json::json!(["inference"]));
    let _ = API_KEY;
}

#[tokio::test]
async fn an_existing_key_without_a_local_copy_is_rotated_not_duplicated() {
    let name = integration_key_name("claude");
    let listing = format!(r#"{{"items":[{{"id":"k9","name":"{name}"}}],"next_cursor":null}}"#);
    let script = Script::start(move |seen| {
        if seen.method == "POST" {
            Reply::json(201, &format!(r#"{{"key_id":"k9","secret":"{KEY}"}}"#))
        } else {
            Reply::json(200, &listing)
        }
    })
    .await;
    let home = Home::new("cli_agents_rotate");
    let path = fake_agent(&home, "claude", 0);
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["claude"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let posts: Vec<String> = script.seen().iter().filter(|s| s.method == "POST").map(|s| s.target.clone()).collect();
    assert_eq!(posts, ["/admin/v1/keys/k9/rotate"]);
}
