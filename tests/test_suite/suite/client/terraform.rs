//! The Terraform provider (`clients/terraform-provider-litellm`): static checks that need no Go, the
//! Go unit tests, and the acceptance tests against a real gateway (plan P11 Tasks 28 to 31, OD-7).

use std::path::Path;
use std::process::{Command, Output, Stdio};

use litellm_test_suite::dist_dir;
use serde_json::{Value, json};
use serial_test::serial;

use crate::deploy::{read_text, repo_path, require_live};
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use crate::server::{Fixture, STARTUP};

const PROVIDER_DIR: &str = "clients/terraform-provider-litellm";

fn provider_go_files() -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "go") {
                out.push(path.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = Vec::new();
    walk(&repo_path(PROVIDER_DIR), &mut out);
    out.sort();
    out
}

#[test]
fn go_mod_pins_exact_stable_versions_and_no_replace() {
    let go_mod = read_text(&format!("{PROVIDER_DIR}/go.mod"));
    let requires: Vec<&str> = go_mod
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("github.com/") && !l.contains("// indirect"))
        .collect();
    assert_eq!(
        requires.len(),
        3,
        "the direct requirements are the framework, plugin-go and plugin-testing: {requires:?}"
    );
    for line in &requires {
        let version = line.split_whitespace().nth(1).unwrap();
        let parts: Vec<&str> = version.trim_start_matches('v').split('.').collect();
        assert!(
            parts.len() == 3 && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())),
            "`{line}` is not an exact stable version (no pre-release, no pseudo-version)"
        );
    }
    assert!(
        !go_mod.contains("replace "),
        "go.mod must not replace modules"
    );
}

#[test]
fn provider_reads_one_environment_variable_and_cannot_skip_verification() {
    let mut getenv_files = Vec::new();
    for file in provider_go_files() {
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(
            !text.contains("InsecureSkipVerify"),
            "{file} disables certificate verification"
        );
        if file.ends_with("_test.go") {
            continue;
        }
        if text.contains("os.Getenv(") {
            getenv_files.push((file, text.matches("os.Getenv(").count()));
        }
    }
    assert_eq!(getenv_files.len(), 1, "{getenv_files:?}");
    assert!(
        getenv_files[0].0.ends_with("internal/provider/provider.go") && getenv_files[0].1 == 1,
        "the one environment read is the api_key fallback: {getenv_files:?}"
    );
    let provider = read_text(&format!("{PROVIDER_DIR}/internal/provider/provider.go"));
    assert!(
        provider.contains("os.Getenv(APIKeyVariable)") && provider.contains("\"LITELLM_API_KEY\"")
    );
}

#[test]
fn provider_never_logs_or_prints() {
    for file in provider_go_files() {
        if file.ends_with("_test.go") || file.ends_with("/main.go") {
            continue;
        }
        let text = std::fs::read_to_string(&file).unwrap();
        for forbidden in ["fmt.Print", "log.Print", "tflog.", "println("] {
            assert!(!text.contains(forbidden), "{file} uses {forbidden}");
        }
    }
}

fn go(args: &[&str], env: &[(&str, &str)], tmp: Option<&Path>) -> Output {
    let mut command = Command::new("go");
    command
        .args(args)
        .current_dir(repo_path(PROVIDER_DIR))
        .envs(env.iter().copied())
        .stdin(Stdio::null());
    if let Some(tmp) = tmp {
        command.env("TMPDIR", tmp);
    }
    command.output().unwrap()
}

fn assert_success(what: &str, out: &Output) {
    assert!(
        out.status.success(),
        "{what} failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn go_unit_tests_pass() {
    // The module download needs the network; without Go this skips and is registered as P11-G5.
    if !require_live("client::terraform::go_unit_tests_pass", &["go"], true) {
        return;
    }
    assert_success("go vet", &go(&["vet", "./..."], &[], None));
    assert_success("go test", &go(&["test", "-count=1", "./..."], &[], None));
}

async fn master(
    server: &litellm_test_suite::server::ServerProcess,
    method: &str,
    path: &str,
    extra: &[(&str, &str)],
    body: &Value,
) -> (u16, Value) {
    let auth = format!("Bearer {MASTER}");
    let mut headers = vec![
        ("Authorization", auth.as_str()),
        ("Content-Type", "application/json"),
    ];
    headers.extend_from_slice(extra);
    let (status, text) = http(server, method, path, &headers, &body.to_string()).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn acceptance_against_a_real_gateway() {
    let test = "client::terraform::acceptance_against_a_real_gateway";
    if !require_live(test, &["go", "terraform"], true) {
        return;
    }
    let case = "client_terraform_acceptance";
    let fx = Fixture::new(case);
    let config = with_master_key(&fx);
    let server = fx.spawn(case, &config, &["--role", "all"]);
    server.wait_ready(STARTUP).await.unwrap();

    let (status, body) = master(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &[],
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let (status, org) = master(
        &server,
        "POST",
        "/admin/v1/organizations",
        &[],
        &json!({"name": "tf-acc-root"}),
    )
    .await;
    assert_eq!(status, 201, "{org}");
    let (status, team) = master(
        &server,
        "POST",
        "/admin/v1/teams",
        &[],
        &json!({"name": "tf-acc-root", "org_id": org["id"]}),
    )
    .await;
    assert_eq!(status, 201, "{team}");
    let (status, account) = master(
        &server,
        "POST",
        "/admin/v1/service-accounts",
        &[],
        &json!({"name": "tf-acc", "role": "platform_admin", "team_id": team["id"]}),
    )
    .await;
    assert_eq!(status, 201, "{account}");
    let (status, key) = master(
        &server,
        "POST",
        "/admin/v1/keys",
        &[("Idempotency-Key", "terraform-acceptance-key")],
        &json!({
            "team_id": team["id"],
            "owner": {"service_account_id": account["id"]},
            "name": "tf-acc",
            "scopes": ["admin:read", "admin:write"],
        }),
    )
    .await;
    assert_eq!(status, 201, "{key}");
    let secret = key["secret"]
        .as_str()
        .expect("the key is issued with its secret");

    let work = dist_dir("client_terraform_acceptance_go").unwrap();
    let base_url = server.base_url();
    let out = go(
        &[
            "test",
            "-count=1",
            "-timeout",
            "30m",
            "./internal/acceptance/...",
        ],
        &[
            ("TF_ACC", "1"),
            ("LITELLM_TF_ACC_BASE_URL", base_url.as_str()),
            ("LITELLM_TF_ACC_API_KEY", secret),
        ],
        Some(&work),
    );
    assert_success("the acceptance tests", &out);
}

#[test]
fn acceptance_against_a_containerized_gateway() {
    let test = "client::terraform::acceptance_against_a_containerized_gateway";
    if !require_live(test, &["go", "terraform", "docker"], true) {
        return;
    }
    // Live case (P11-G4): the gateway container image of the distroless task is not built here, so
    // there is nothing to start. A run that reaches this point has the tools and must fail, not pass.
    panic!(
        "{test} is not implemented: it needs the container image and a compose or testcontainers start (P11-G4)"
    );
}
