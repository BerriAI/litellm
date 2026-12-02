use std::time::{Duration, Instant};

use super::{Home, cli_binary};
use crate::client::fixture::{Reply, Script};

const ORIGINAL: &str = "{\n  \"theme\": \"dark\",\n  \"env\": {\"MINE\": \"1\"}\n}\n";

fn gateway() -> Reply {
    Reply::json(200, r#"{"items":[],"next_cursor":null}"#)
}

async fn gateway_script() -> Script {
    Script::start(|seen| {
        if seen.method == "POST" {
            Reply::json(201, r#"{"key_id":"k1","secret":"sk-up-key"}"#)
        } else if seen.target.starts_with("/admin/v1/me") {
            Reply::json(200, r#"{"teams":["t1"]}"#)
        } else {
            gateway()
        }
    })
    .await
}

fn up_command(home: &Home, url: &str, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(cli_binary());
    command
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.home())
        .env("LITELLM_CONFIG_DIR", home.config_dir())
        .env("LITELLM_API_KEY", "admin-key")
        .args(["--base-url", url, "--output", "json"])
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    command
}

fn settings_path(home: &Home) -> std::path::PathBuf {
    home.home().join(".claude/settings.json")
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn configured(home: &Home) -> bool {
    std::fs::read_to_string(settings_path(home)).is_ok_and(|t| t.contains("ANTHROPIC_BASE_URL"))
}

fn signal(pid: u32, name: &str) {
    let status = std::process::Command::new("kill")
        .args([&format!("-{name}"), &pid.to_string()])
        .status()
        .unwrap();
    assert!(status.success());
}

fn prepare(case: &str) -> Home {
    let home = Home::new(case);
    std::fs::create_dir_all(settings_path(&home).parent().unwrap()).unwrap();
    std::fs::write(settings_path(&home), ORIGINAL).unwrap();
    home
}

#[tokio::test]
async fn up_restores_settings_on_sigterm_and_sigint() {
    let script = gateway_script().await;
    for (case, name) in [("cli_up_sigterm", "TERM"), ("cli_up_sigint", "INT")] {
        let home = prepare(case);
        let mut child = up_command(&home, script.url().as_str(), &["up"])
            .spawn()
            .unwrap();
        wait_until("up to configure", || configured(&home)).await;
        signal(child.id().unwrap(), name);
        let status = child.wait().await.unwrap();
        assert!(status.success(), "{name}: {status:?}");
        assert_eq!(
            std::fs::read_to_string(settings_path(&home)).unwrap(),
            ORIGINAL,
            "{name}"
        );
        assert!(!home.config_dir().join("up.lock").exists());
    }
}

#[tokio::test]
async fn second_up_is_refused_while_first_is_alive_and_down_refuses_a_live_up() {
    let script = gateway_script().await;
    let home = prepare("cli_up_second");
    let mut first = up_command(&home, script.url().as_str(), &["up"])
        .spawn()
        .unwrap();
    wait_until("up to configure", || configured(&home)).await;
    let second = up_command(&home, script.url().as_str(), &["up"])
        .output()
        .await
        .unwrap();
    assert_eq!(second.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&second.stderr).contains("already running"));
    let down = up_command(&home, script.url().as_str(), &["down"])
        .output()
        .await
        .unwrap();
    assert_eq!(down.status.code(), Some(2));
    assert!(
        configured(&home),
        "down must not touch the files of a live up"
    );
    signal(first.id().unwrap(), "TERM");
    first.wait().await.unwrap();
}

#[tokio::test]
async fn down_recovers_after_sigkill_leaves_residue_and_keeps_later_user_edits() {
    let script = gateway_script().await;
    let home = prepare("cli_up_sigkill");
    let mut child = up_command(&home, script.url().as_str(), &["up"])
        .spawn()
        .unwrap();
    wait_until("up to configure", || configured(&home)).await;
    signal(child.id().unwrap(), "KILL");
    child.wait().await.unwrap();
    assert!(
        home.config_dir().join("up.lock").exists(),
        "a killed up leaves its lock"
    );
    let again = up_command(&home, script.url().as_str(), &["up"])
        .output()
        .await
        .unwrap();
    assert_eq!(again.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&again.stderr).contains("litellm down"));
    // The user adds a key of their own while the residue is there.
    let edited = std::fs::read_to_string(settings_path(&home))
        .unwrap()
        .replace("\"theme\"", "\"added\": true, \"theme\"");
    std::fs::write(settings_path(&home), edited).unwrap();
    let down = up_command(&home, script.url().as_str(), &["down"])
        .output()
        .await
        .unwrap();
    assert!(
        down.status.success(),
        "{}",
        String::from_utf8_lossy(&down.stderr)
    );
    let after = std::fs::read_to_string(settings_path(&home)).unwrap();
    assert!(!after.contains("ANTHROPIC_BASE_URL") && !after.contains("sk-up-key"));
    assert!(after.contains("\"added\": true") || after.contains("\"added\":true"));
    assert!(after.contains("MINE"));
    assert!(!home.config_dir().join("up.lock").exists());
}
