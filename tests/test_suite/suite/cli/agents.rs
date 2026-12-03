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

fn save_integration_key(home: &Home) {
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
}

#[tokio::test]
async fn exit_status_of_the_child_is_propagated() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_exit_status");
    save_integration_key(&home);
    for code in [0, 1, 7, 42] {
        let path = fake_agent(&home, "claude", code);
        let output = run_cli(
            &home,
            script.url().as_str(),
            &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
            None,
            &["claude"],
        )
        .await;
        assert_eq!(output.status.code(), Some(code), "{}", stderr(&output));
    }
    // A child that dies of a signal has no exit code; the launcher then fails with 1.
    let path = fake_agent(&home, "claude", 0);
    std::fs::write(
        home.root.join("bin").join("claude"),
        "#!/bin/sh\nkill -KILL $$\n",
    )
    .unwrap();
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["claude"],
    )
    .await;
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
}

/// Every path under `root`, relative to it, except `ignore`.
fn tree(root: &std::path::Path, ignore: &str) -> Vec<String> {
    fn walk(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
        let Ok(rows) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in rows.filter_map(Result::ok) {
            let path = entry.path();
            out.push(path.strip_prefix(root).unwrap().display().to_string());
            if path.is_dir() {
                walk(root, &path, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.retain(|p| p != ignore);
    out.sort();
    out
}

#[tokio::test]
async fn temporary_entries_are_cleaned_on_child_exit_and_on_signal() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_cleanup");
    save_integration_key(&home);
    let path = fake_agent(&home, "claude", 0);
    let before = tree(&home.root, "agent.pid");

    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["claude"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        tree(&home.root, "agent.pid"),
        before,
        "a run that ends normally leaves nothing behind"
    );

    // The launcher is stopped by SIGTERM while the agent runs.
    let pid_file = home.root.join("agent.pid");
    std::fs::write(
        home.root.join("bin").join("claude"),
        format!(
            "#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n",
            pid_file.display()
        ),
    )
    .unwrap();
    let mut launcher = tokio::process::Command::new(super::cli_binary())
        .env_clear()
        .env("PATH", &path)
        .env("HOME", home.home())
        .env("LITELLM_CONFIG_DIR", home.config_dir())
        .env("LITELLM_API_KEY", "admin-key")
        .args([
            "--base-url",
            script.url().as_str(),
            "--output",
            "json",
            "claude",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let agent_pid = loop {
        if let Some(pid) = std::fs::read_to_string(&pid_file)
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
        {
            break pid;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the agent never started"
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    };
    let signal = |pid: u32| {
        std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .unwrap()
    };
    assert!(signal(launcher.id().unwrap()).success());
    tokio::time::timeout(std::time::Duration::from_secs(10), launcher.wait())
        .await
        .expect("the launcher ended after SIGTERM")
        .unwrap();
    // Only the agent this test started is stopped.
    signal(agent_pid);
    assert_eq!(
        tree(&home.root, "agent.pid"),
        before,
        "a run that is stopped by a signal leaves nothing behind"
    );
}
