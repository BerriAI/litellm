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

    // The launcher is stopped by SIGTERM while the agent runs; the agent gets it too.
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
    assert!(
        !std::process::Command::new("kill")
            .args(["-0", &agent_pid.to_string()])
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap()
            .success(),
        "the launcher passed the SIGTERM on, so the agent is gone too"
    );
    assert_eq!(
        tree(&home.root, "agent.pid"),
        before,
        "a run that is stopped by a signal leaves nothing behind"
    );
}

const MODELS: &str = r#"{"object":"list","data":[
  {"id":"gpt-fast","object":"model","x_litellm":{"mode":"chat","max_input_tokens":128000,"max_output_tokens":4096,"supported_reasoning_efforts":["low","high"]}},
  {"id":"gpt-fast","object":"model"},
  {"id":"embed-small","object":"model","x_litellm":{"mode":"embedding"}}
]}"#;

fn save_key_of(home: &Home, agent: &str) {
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
}

/// A real executable with the given shell body, put first on the returned `PATH`.
fn script_agent(home: &Home, name: &str, body: &str) -> String {
    let bin = home.root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let path = bin.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    )
}

async fn gateway_listing(models: &'static str, status: u16) -> Script {
    Script::start(move |seen| {
        if seen.target == "/v1/models" {
            Reply::json(status, models)
        } else {
            Reply::json(200, "{}")
        }
    })
    .await
}

fn line<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("no `{prefix}` line in {text}"))
}

#[tokio::test]
async fn opencode_gets_the_openai_variables_and_an_inline_provider_without_the_key() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_opencode_env");
    save_key_of(&home, "opencode");
    let path = script_agent(
        &home,
        "opencode",
        "printf 'BASE=%s\\nKEY=%s\\nCONFIG=%s\\n' \"$OPENAI_BASE_URL\" \"$OPENAI_API_KEY\" \"$OPENCODE_CONFIG_CONTENT\"\nfor a in \"$@\"; do printf 'ARG=%s\\n' \"$a\"; done",
    );
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["opencode", "--", "run", "hello"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    let base = script.url().as_str().trim_end_matches('/').to_owned();
    assert_eq!(line(&text, "BASE="), format!("{base}/v1"));
    assert_eq!(line(&text, "KEY="), KEY);
    let config_text = line(&text, "CONFIG=");
    assert!(
        !config_text.contains(KEY),
        "the key never lands in the config text"
    );
    let config: serde_json::Value = serde_json::from_str(config_text).unwrap();
    let provider = &config["provider"]["litellm"];
    assert_eq!(provider["npm"], "@ai-sdk/openai-compatible");
    assert_eq!(provider["options"]["baseURL"], format!("{base}/v1"));
    assert_eq!(provider["options"]["apiKey"], "{env:OPENAI_API_KEY}");
    let fast = &provider["models"]["gpt-fast"];
    assert_eq!(fast["name"], "gpt-fast");
    assert_eq!(fast["limit"]["context"], 128000);
    assert_eq!(fast["limit"]["output"], 4096);
    assert_eq!(fast["reasoning"], true);
    assert_eq!(fast["reasoning_options"][0]["values"][1], "high");
    assert_eq!(fast["variants"]["low"]["reasoningEffort"], "low");
    assert!(
        provider["models"].get("embed-small").is_none(),
        "a model that is not chat capable is not offered"
    );
    let args: Vec<&str> = text.lines().filter(|l| l.starts_with("ARG=")).collect();
    assert_eq!(args, ["ARG=run", "ARG=hello"]);
}

#[tokio::test]
async fn opencode_keeps_a_config_the_caller_already_set() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_opencode_preset");
    save_key_of(&home, "opencode");
    let path = script_agent(
        &home,
        "opencode",
        "printf 'CONFIG=%s\\n' \"$OPENCODE_CONFIG_CONTENT\"",
    );
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("OPENCODE_CONFIG_CONTENT", "{\"mine\":true}"),
        ],
        None,
        &["opencode"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(line(&stdout(&output), "CONFIG="), "{\"mine\":true}");
    assert!(
        script.seen().iter().all(|s| s.target != "/v1/models"),
        "the caller's config means no model listing is requested"
    );
}

#[tokio::test]
async fn opencode_starts_without_a_model_list_when_the_gateway_refuses_the_listing() {
    let script = gateway_listing("{}", 403).await;
    let home = Home::new("cli_agents_opencode_refused");
    save_key_of(&home, "opencode");
    let path = script_agent(
        &home,
        "opencode",
        "printf 'KEY=%s\\nCONFIG=%s\\n' \"$OPENAI_API_KEY\" \"$OPENCODE_CONFIG_CONTENT\"",
    );
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["opencode"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert_eq!(line(&text, "KEY="), KEY);
    assert_eq!(line(&text, "CONFIG="), "");
    assert!(stderr(&output).contains("could not list the gateway models"));
}

fn pi_dir(home: &Home) -> std::path::PathBuf {
    home.root.join("pi-agent")
}

fn copy_models_json_body(home: &Home) -> String {
    format!(
        "cp '{dir}/models.json' '{during}'\nprintf 'KEYVAR=%s\\n' \"$LITELLM_PROXY_API_KEY\"\nfor a in \"$@\"; do printf 'ARG=%s\\n' \"$a\"; done",
        dir = pi_dir(home).display(),
        during = home.root.join("during.json").display()
    )
}

#[tokio::test]
async fn pi_models_json_references_the_key_by_variable_not_value() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_pi_models_json");
    save_key_of(&home, "pi");
    std::fs::create_dir_all(pi_dir(&home)).unwrap();
    std::fs::write(
        pi_dir(&home).join("models.json"),
        r#"{"theme":"dark","providers":{"other":{"baseUrl":"https://other.example.test"}}}"#,
    )
    .unwrap();
    let path = script_agent(&home, "pi", &copy_models_json_body(&home));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi", "--", "--print", "hi"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert_eq!(line(&text, "KEYVAR="), KEY);
    let args: Vec<&str> = text.lines().filter(|l| l.starts_with("ARG=")).collect();
    assert_eq!(
        args,
        [
            "ARG=--model",
            "ARG=litellm/gpt-fast",
            "ARG=--print",
            "ARG=hi"
        ],
        "the pin comes before the user's arguments so a user's --model wins"
    );
    let during_text = std::fs::read_to_string(home.root.join("during.json")).unwrap();
    assert!(
        !during_text.contains(KEY),
        "the key is never written to models.json"
    );
    let during: serde_json::Value = serde_json::from_str(&during_text).unwrap();
    assert_eq!(during["theme"], "dark");
    assert_eq!(
        during["providers"]["other"]["baseUrl"],
        "https://other.example.test"
    );
    let provider = &during["providers"]["litellm"];
    assert_eq!(provider["apiKey"], "$LITELLM_PROXY_API_KEY");
    assert_eq!(provider["api"], "openai-completions");
    assert_eq!(
        provider["baseUrl"],
        format!("{}/v1", script.url().as_str().trim_end_matches('/'))
    );
    let models = provider["models"].as_array().unwrap();
    assert_eq!(models.len(), 2, "each listed model once, chat or not");
    assert_eq!(models[0]["id"], "gpt-fast");
    assert_eq!(models[0]["contextWindow"], 128000);
    assert_eq!(models[0]["maxTokens"], 4096);
    assert_eq!(models[0]["reasoning"], true);
    assert_eq!(models[0]["thinkingLevelMap"]["low"], "low");
    assert!(models[0]["thinkingLevelMap"]["minimal"].is_null());
    assert!(models[0]["thinkingLevelMap"].get("xhigh").is_none());
}

#[tokio::test]
async fn pi_entry_is_taken_out_after_the_run_and_the_rest_of_the_file_stays() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_pi_restore");
    save_key_of(&home, "pi");
    std::fs::create_dir_all(pi_dir(&home)).unwrap();
    let original: serde_json::Value = serde_json::from_str(
        r#"{"theme":"dark","providers":{"other":{"baseUrl":"https://other.example.test"},"litellm":{"baseUrl":"https://mine.example.test"}}}"#,
    )
    .unwrap();
    std::fs::write(pi_dir(&home).join("models.json"), original.to_string()).unwrap();
    let path = script_agent(&home, "pi", &copy_models_json_body(&home));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(pi_dir(&home).join("models.json")).unwrap())
            .unwrap();
    assert_eq!(
        after, original,
        "a provider entry of the user's own comes back as it was"
    );
}

#[tokio::test]
async fn pi_models_json_made_by_the_run_is_removed_after_it() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_pi_created");
    save_key_of(&home, "pi");
    let path = script_agent(&home, "pi", &copy_models_json_body(&home));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(home.root.join("during.json").exists());
    assert!(
        !pi_dir(&home).join("models.json").exists(),
        "a file that held nothing but our entry is removed"
    );
}

#[tokio::test]
async fn pi_refuses_a_models_json_that_is_not_an_object_and_does_not_start() {
    let script = gateway_listing(MODELS, 200).await;
    let home = Home::new("cli_agents_pi_bad_file");
    save_key_of(&home, "pi");
    std::fs::create_dir_all(pi_dir(&home)).unwrap();
    std::fs::write(pi_dir(&home).join("models.json"), "[1, 2]").unwrap();
    let marker = home.root.join("started");
    let path = script_agent(&home, "pi", &format!("touch '{}'", marker.display()));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert_eq!(
        std::fs::read_to_string(pi_dir(&home).join("models.json")).unwrap(),
        "[1, 2]"
    );
    assert!(
        !marker.exists(),
        "pi is not started on a file we cannot edit"
    );
}

#[tokio::test]
async fn pi_does_not_start_when_the_key_has_no_models() {
    let script = gateway_listing(r#"{"object":"list","data":[]}"#, 200).await;
    let home = Home::new("cli_agents_pi_no_models");
    save_key_of(&home, "pi");
    let marker = home.root.join("started");
    let path = script_agent(&home, "pi", &format!("touch '{}'", marker.display()));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains("nothing to run"));
    assert!(!marker.exists());
    assert!(!pi_dir(&home).join("models.json").exists());
}

#[tokio::test]
async fn codex_gets_the_stop_hook_unless_its_config_declares_hooks() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_codex_hook");
    save_key_of(&home, "codex");
    let path = script_agent(
        &home,
        "codex",
        "for a in \"$@\"; do printf 'ARG=%s\\n' \"$a\"; done",
    );
    let env = [("LITELLM_API_KEY", "admin-key"), ("PATH", path.as_str())];
    let expected =
        "hooks.Stop=[{hooks=[{type=\"command\",command=\"litellm statusline --codex-hook\"}]}]";

    let output = run_cli(&home, script.url().as_str(), &env, None, &["codex"]).await;
    assert!(output.status.success(), "{}", stderr(&output));
    let args: Vec<String> = stdout(&output)
        .lines()
        .filter_map(|l| l.strip_prefix("ARG=").map(str::to_owned))
        .collect();
    let at = args.iter().position(|a| a == expected).expect("the hook");
    assert_eq!(args[at - 1], "-c");

    let config = home.home().join(".codex").join("config.toml");
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(&config, "[hooks]\n").unwrap();
    let output = run_cli(&home, script.url().as_str(), &env, None, &["codex"]).await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        !stdout(&output).contains("hooks.Stop"),
        "the user's own hooks are not replaced"
    );
    assert!(stderr(&output).contains("already declares hooks"));
}

#[tokio::test]
async fn sigterm_reaches_the_agent_and_the_launcher_waits_for_its_exit_status() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_agents_sigterm_forward");
    save_integration_key(&home);
    let pid_file = home.root.join("agent.pid");
    let marker = home.root.join("agent.got-term");
    let path = script_agent(
        &home,
        "claude",
        &format!(
            "trap 'sleep 1; echo term > \"{marker}\"; exit 9' TERM\necho $$ > '{pid}'\nwhile :; do sleep 0.1; done",
            marker = marker.display(),
            pid = pid_file.display()
        ),
    );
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
    while !pid_file.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "the agent never started"
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        std::process::Command::new("kill")
            .args(["-TERM", &launcher.id().unwrap().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(std::time::Duration::from_secs(15), launcher.wait())
        .await
        .expect("the launcher ended after SIGTERM")
        .unwrap();
    assert!(
        marker.exists(),
        "the agent handled the SIGTERM before the launcher ended"
    );
    assert_eq!(
        status.code(),
        Some(9),
        "the launcher ends with the agent's own exit status"
    );
}

const HOSTILE_MODELS: &str = r#"{"object":"list","data":[
  {"id":"{file:/etc/passwd}","object":"model"},
  {"id":"{env:HOME}","object":"model"},
  {"id":"x{env:HOME}","object":"model"},
  {"id":"ok/model-1.5:beta@x","object":"model","x_litellm":{"mode":"chat","supported_reasoning_efforts":["low","{env:HOME}"]}}
]}"#;

#[tokio::test]
async fn opencode_config_leaves_out_ids_that_opencode_would_substitute() {
    let script = gateway_listing(HOSTILE_MODELS, 200).await;
    let home = Home::new("cli_agents_opencode_hostile_ids");
    save_key_of(&home, "opencode");
    let path = script_agent(
        &home,
        "opencode",
        "printf 'CONFIG=%s\\n' \"$OPENCODE_CONFIG_CONTENT\"",
    );
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "admin-key"), ("PATH", &path)],
        None,
        &["opencode"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let config_text = line(&stdout(&output), "CONFIG=").to_owned();
    assert!(!config_text.contains("{file:"), "{config_text}");
    assert!(!config_text.contains("{env:HOME}"), "{config_text}");
    assert!(!config_text.contains("/etc/passwd"));
    let config: serde_json::Value = serde_json::from_str(&config_text).unwrap();
    let models = config["provider"]["litellm"]["models"].as_object().unwrap();
    assert_eq!(models.keys().collect::<Vec<_>>(), ["ok/model-1.5:beta@x"]);
    let efforts = &models["ok/model-1.5:beta@x"]["reasoning_options"][0]["values"];
    assert_eq!(efforts, &serde_json::json!(["low"]));
    let err = stderr(&output);
    assert!(err.contains("left 3 model(s) out"), "{err}");
    assert!(
        !err.contains("passwd") && !err.contains("{env:"),
        "the warning never quotes a value: {err}"
    );
}

#[tokio::test]
async fn pi_models_json_leaves_out_ids_that_are_not_plain_tokens() {
    let script = gateway_listing(HOSTILE_MODELS, 200).await;
    let home = Home::new("cli_agents_pi_hostile_ids");
    save_key_of(&home, "pi");
    std::fs::create_dir_all(pi_dir(&home)).unwrap();
    let path = script_agent(&home, "pi", &copy_models_json_body(&home));
    std::fs::write(pi_dir(&home).join("models.json"), "{}").unwrap();
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let during = std::fs::read_to_string(home.root.join("during.json")).unwrap();
    assert!(
        !during.contains("{file:") && !during.contains("{env:"),
        "{during}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&during).unwrap();
    let models = parsed["providers"]["litellm"]["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["id"], "ok/model-1.5:beta@x");
}

#[tokio::test]
async fn pi_does_not_start_when_every_listed_id_is_left_out() {
    let script = gateway_listing(
        r#"{"object":"list","data":[{"id":"{env:HOME}","object":"model"}]}"#,
        200,
    )
    .await;
    let home = Home::new("cli_agents_pi_only_hostile");
    save_key_of(&home, "pi");
    let marker = home.root.join("started");
    let path = script_agent(&home, "pi", &format!("touch '{}'", marker.display()));
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", "admin-key"),
            ("PATH", &path),
            ("PI_CODING_AGENT_DIR", pi_dir(&home).to_str().unwrap()),
        ],
        None,
        &["pi"],
    )
    .await;
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(!marker.exists());
}
