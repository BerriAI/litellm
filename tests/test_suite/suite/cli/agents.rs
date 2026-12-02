use std::os::unix::fs::PermissionsExt as _;

use litellm_cli::cmd::agents::integration_key_name;
use litellm_cli::store::{CredentialStore, FileStore, SavedKey};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const KEY: &str = "sk-integration-key-999";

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
    format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    )
}

#[tokio::test]
async fn injected_env_has_base_url_and_token_but_args_do_not() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_env");
    FileStore::new(&home.config_dir())
        .save_key(
            "default",
            &integration_key_name("claude"),
            &SavedKey {
                secret: SecretValue::new(KEY),
                expires_at: None,
            },
        )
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
    assert!(text.contains(&format!(
        "BASE={}",
        script.url().as_str().trim_end_matches('/')
    )));
    assert!(text.contains(&format!("TOKEN={KEY}")));
    let args: Vec<&str> = text.lines().filter(|l| l.starts_with("ARG=")).collect();
    assert_eq!(args, ["ARG=--print", "ARG=hello"]);
    assert!(!args.iter().any(|a| a.contains(KEY)));
    assert_eq!(
        output.status.code(),
        Some(3),
        "the child's status is propagated: {}",
        stderr(&output)
    );
}

#[tokio::test]
async fn reuses_the_integration_key_instead_of_creating_a_new_one_each_run() {
    let script = Script::start(|seen| {
        if seen.method == "POST" {
            Reply::json(201, &format!(r#"{{"key_id":"k1","secret":"{KEY}","expires_at":"2099-01-01T00:00:00Z","scopes":["inference"],"replaced_key_ids":[]}}"#))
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
    let posts: Vec<_> = script
        .seen()
        .into_iter()
        .filter(|s| s.method == "POST")
        .collect();
    assert_eq!(
        posts.len(),
        1,
        "the second run uses the key saved by the first"
    );
    assert_eq!(posts[0].target, "/admin/v1/me/cli-keys");
    let body: serde_json::Value = serde_json::from_slice(&posts[0].body).unwrap();
    assert_eq!(body["team_id"], "t1");
    assert!(
        body["name"]
            .as_str()
            .unwrap()
            .starts_with("integration:claude:")
    );
    // Integration keys are never made through the generic key route (that makes `manual` keys).
    assert!(script.seen().iter().all(|s| s.target != "/admin/v1/keys"));
}

#[tokio::test]
async fn a_saved_key_near_expiry_is_issued_again_through_the_cli_key_route() {
    let script = Script::start(|seen| {
        if seen.method == "POST" {
            Reply::json(201, &format!(r#"{{"key_id":"k2","secret":"{KEY}","expires_at":"2099-01-01T00:00:00Z","scopes":["inference"],"replaced_key_ids":["k1"]}}"#))
        } else {
            Reply::json(200, r#"{"teams":["t1"]}"#)
        }
    })
    .await;
    let home = Home::new("cli_agents_reissue");
    FileStore::new(&home.config_dir())
        .save_key(
            "default",
            &integration_key_name("claude"),
            &SavedKey {
                secret: SecretValue::new("sk-old"),
                expires_at: Some(1),
            },
        )
        .unwrap();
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
    assert!(stdout(&output).contains(&format!("TOKEN={KEY}")));
    let posts: Vec<String> = script
        .seen()
        .iter()
        .filter(|s| s.method == "POST")
        .map(|s| s.target.clone())
        .collect();
    assert_eq!(posts, ["/admin/v1/me/cli-keys"]);
}
