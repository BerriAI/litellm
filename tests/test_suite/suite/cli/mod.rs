mod admin;
mod agents;
mod autoroute;
mod chat;
mod configure;
mod credentials;
mod debug;
mod exit_codes;
mod keys;
mod login;
mod login_e2e;
mod models;
mod output;
mod redaction;
mod statusline;
mod surface;
mod tenancy;
mod updown;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Output;

use litellm_cli::store::EnvSource;

/// An environment given as a fixed table.
pub(crate) struct FixedEnv(pub BTreeMap<String, String>);

impl FixedEnv {
    pub fn of(pairs: &[(&str, &str)]) -> FixedEnv {
        FixedEnv(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        )
    }
}

impl EnvSource for FixedEnv {
    fn var(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
}

/// The built `litellm` binary next to the test binary (`cargo build --profile release-fast -p
/// litellm-cli` builds it).
pub(crate) fn cli_binary() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let binary = exe
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .join("litellm");
    assert!(
        binary.exists(),
        "{} is missing; run `cargo build --profile release-fast -p litellm-cli`",
        binary.display()
    );
    binary
}

/// A scratch home with an unborn config directory (the CLI creates it at 0700).
pub(crate) struct Home {
    pub root: PathBuf,
}

impl Home {
    pub fn new(case: &str) -> Home {
        Home {
            root: litellm_test_suite::dist_dir(case).unwrap(),
        }
    }

    pub fn config_dir(&self) -> PathBuf {
        self.root.join("cfg")
    }

    pub fn home(&self) -> PathBuf {
        self.root.join("home")
    }
}

/// Runs the binary with exactly this environment plus the given extras.
pub(crate) async fn run_cli(
    home: &Home,
    base_url: &str,
    extra_env: &[(&str, &str)],
    stdin: Option<&str>,
    args: &[&str],
) -> Output {
    use tokio::io::AsyncWriteExt as _;
    let mut command = tokio::process::Command::new(cli_binary());
    command
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.home())
        .env("LITELLM_CONFIG_DIR", home.config_dir())
        .args(["--base-url", base_url, "--output", "json"])
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().unwrap();
    let mut input = child.stdin.take().unwrap();
    if let Some(text) = stdin {
        input.write_all(text.as_bytes()).await.unwrap();
    }
    drop(input);
    child.wait_with_output().await.unwrap()
}

pub(crate) fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

pub(crate) fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}
