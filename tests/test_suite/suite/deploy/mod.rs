use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use litellm_test_suite::live::{evaluate, mode, skip_log};
use litellm_test_suite::workspace_root;
use rand::RngCore;

mod compose;
mod crypto;
mod docker;
mod helm;
mod helm_render;
mod homebrew;
mod release;
mod terraform_modules;

pub(crate) const NETWORK_VAR: &str = "LITELLM_TEST_NETWORK";

pub(crate) fn repo_path(rel: &str) -> PathBuf {
    workspace_root().join(rel)
}

pub(crate) fn read_text(rel: &str) -> String {
    std::fs::read_to_string(repo_path(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

pub(crate) fn read_yaml(rel: &str) -> serde_yaml::Value {
    let mut value: serde_yaml::Value =
        serde_yaml::from_str(&read_text(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
    value
        .apply_merge()
        .unwrap_or_else(|e| panic!("{rel}: merge keys: {e}"));
    value
}

pub(crate) fn read_json(rel: &str) -> serde_json::Value {
    litellm_test_suite::read_json(&repo_path(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

pub(crate) fn file_names(rel_dir: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(repo_path(rel_dir))
        .unwrap_or_else(|e| panic!("{rel_dir}: {e}"))
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

pub(crate) fn on_path(program: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|dir| Path::new(&dir).join(program).is_file())
    })
}

pub(crate) fn require_live(test: &str, tools: &[&str], network: bool) -> bool {
    let mut missing: Vec<&str> = tools
        .iter()
        .copied()
        .filter(|tool| !on_path(tool))
        .collect();
    if network && std::env::var(NETWORK_VAR).as_deref() != Ok("1") {
        missing.push(NETWORK_VAR);
    }
    evaluate(mode().unwrap(), test, &missing, skip_log().unwrap()).unwrap()
}

pub(crate) fn parse_duration_seconds(text: &str) -> u64 {
    let (digits, unit) = text.split_at(text.len() - 1);
    let number: u64 = digits
        .parse()
        .unwrap_or_else(|e| panic!("duration `{text}`: {e}"));
    match unit {
        "s" => number,
        "m" => number * 60,
        "h" => number * 3600,
        other => panic!("duration `{text}`: unsupported unit `{other}`"),
    }
}

pub(crate) fn worst_case_shutdown_seconds(
    shutdown_grace: u64,
    close_timeout: u64,
    drain_timeout: Option<u64>,
) -> u64 {
    drain_timeout.unwrap_or(0) + 2 * shutdown_grace + 5 + close_timeout + 5
}

pub(crate) fn check_config_env() -> Vec<(&'static str, String)> {
    let mut kek = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut kek);
    vec![
        (
            "LITELLM_PG_URL",
            "postgres://litellm@127.0.0.1:5432/litellm".to_owned(),
        ),
        (
            "LITELLM_PG_LISTEN_URL",
            "postgres://litellm@127.0.0.1:5432/litellm".to_owned(),
        ),
        ("LITELLM_REDIS_URL", "redis://127.0.0.1:6379".to_owned()),
        ("LITELLM_KEK_K1", STANDARD.encode(kek)),
        ("LITELLM_MASTER_KEY", hex::encode([7u8; 24])),
        ("LITELLM_DRAIN_TOKEN", hex::encode([9u8; 12])),
    ]
}

pub(crate) fn check_config_passes(case: &str, bootstrap_toml: &str) {
    let dir = litellm_test_suite::dist_dir(case).unwrap();
    let path = dir.join("litellm.toml");
    std::fs::write(&path, bootstrap_toml).unwrap();
    let env = check_config_env();
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let out =
        litellm_test_suite::server::run(&["check-config", path.to_str().unwrap()], &env).unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

pub(crate) fn at<'a>(value: &'a serde_yaml::Value, path: &str) -> &'a serde_yaml::Value {
    path.split('.').fold(value, |current, key| &current[key])
}
