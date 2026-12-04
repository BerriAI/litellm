//! No command prints a credential, except `auth print-token`, which prints the access token and
//! nothing else.

use litellm_cli::oauth::now_seconds;
use litellm_cli::store::{CredentialStore as _, FileStore, StoredCredentials};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const ACCESS: &str = "at-redaction-aaaa1111";
const REFRESH: &str = "rt-redaction-bbbb2222";
const ENV_KEY: &str = "sk-redaction-env-cccc3333";
const STDIN_KEY: &str = "sk-redaction-stdin-dddd4444";

fn login(home: &Home) {
    FileStore::new(&home.config_dir())
        .save(
            "default",
            &StoredCredentials {
                client_id: "cid-1".into(),
                access_token: SecretValue::new(ACCESS),
                refresh_token: Some(SecretValue::new(REFRESH)),
                expires_at: now_seconds() + 3600,
                subject: "u1".into(),
            },
        )
        .unwrap();
}

fn no_secret_in(output: &std::process::Output, what: &str) {
    for text in [stdout(output), stderr(output)] {
        for secret in [ACCESS, REFRESH, ENV_KEY, STDIN_KEY] {
            assert!(
                !text.contains(secret),
                "{what} printed a credential: {text}"
            );
        }
    }
}

fn answers(seen: &crate::client::fixture::Seen) -> Reply {
    if seen.target.starts_with("/admin/v1/keys") {
        Reply::json(200, r#"{"items":[],"next_cursor":null}"#)
    } else {
        Reply::json(200, r#"{"user_id":"u1"}"#)
    }
}

#[tokio::test]
async fn secrets_never_reach_output_except_print_token() {
    let script = Script::start(answers).await;
    let home = Home::new("cli_redaction_commands");
    login(&home);
    let base = script.url();
    for args in [
        vec!["whoami"],
        vec!["keys", "list"],
        vec!["http", "GET", "/admin/v1/me"],
        vec!["config", "get", "base_url"],
        vec!["config", "get", "default_model"],
    ] {
        let output = run_cli(&home, base.as_str(), &[], None, &args).await;
        no_secret_in(&output, &args.join(" "));
    }
    let used: Vec<String> = script
        .seen()
        .iter()
        .filter_map(|s| s.headers.get("authorization").cloned())
        .collect();
    assert!(
        !used.is_empty() && used.iter().all(|h| h == &format!("Bearer {ACCESS}")),
        "the stored login was what the commands sent: {used:?}"
    );

    let env_key = run_cli(
        &home,
        base.as_str(),
        &[("LITELLM_API_KEY", ENV_KEY)],
        None,
        &["whoami"],
    )
    .await;
    no_secret_in(&env_key, "whoami with LITELLM_API_KEY");
    let stdin_key = run_cli(
        &home,
        base.as_str(),
        &[],
        Some(&format!("{STDIN_KEY}\n")),
        &["--api-key-stdin", "whoami"],
    )
    .await;
    no_secret_in(&stdin_key, "whoami with --api-key-stdin");

    let printed = run_cli(&home, base.as_str(), &[], None, &["auth", "print-token"]).await;
    assert!(printed.status.success(), "{}", stderr(&printed));
    assert_eq!(stdout(&printed), format!("{ACCESS}\n"));
    assert!(!stderr(&printed).contains(ACCESS) && !stderr(&printed).contains(REFRESH));

    // The gateway has no login contract here, so the logout cannot revoke; its message must not
    // carry the tokens either.
    let logout = run_cli(&home, base.as_str(), &[], None, &["logout"]).await;
    no_secret_in(&logout, "logout");
}

#[tokio::test]
async fn failing_requests_never_echo_the_credential() {
    for (status, body) in [
        (
            401,
            r#"{"error":{"code":"unauthenticated","message":"nope"}}"#,
        ),
        (403, r#"{"error":{"code":"forbidden","message":"no"}}"#),
        (500, "internal"),
    ] {
        let script = Script::start(move |_| Reply::json(status, body)).await;
        let home = Home::new(&format!("cli_redaction_failure_{status}"));
        login(&home);
        let output = run_cli(&home, script.url().as_str(), &[], None, &["whoami"]).await;
        assert!(!output.status.success(), "{status} is an error");
        no_secret_in(&output, &format!("whoami answered {status}"));
    }
}
