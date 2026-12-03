//! Helpers that several inline test modules share.

/// LiteLLM's AWS credential chain reads the process environment, so a test that
/// needs it reruns itself in a child process whose only AWS settings are `env`, with no profile
/// file and no metadata server. True in that child, where the test runs. Elsewhere it asserts the
/// child passed and is false.
pub(crate) fn in_a_process_with_aws_env(env: &[(&str, &str)]) -> bool {
    const CHILD: &str = "LITELLM_AUTH_GCP_AWS_ENV_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let test = std::thread::current()
        .name()
        .expect("libtest names a test's thread after the test")
        .to_owned();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", &test, "--nocapture"])
        .env(CHILD, "1");
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("AWS_") {
            child.env_remove(name);
        }
    }
    let output = child
        .envs([
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("AWS_CONFIG_FILE", "/nonexistent"),
            ("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent"),
        ])
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    false
}
