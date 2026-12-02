use std::os::unix::fs::PermissionsExt as _;

use litellm_cli::store::{CredentialStore, FileStore, StoreError, StoredCredentials};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stdout};
use crate::client::fixture::{Reply, Script};

fn creds() -> StoredCredentials {
    StoredCredentials {
        client_id: "cid".into(),
        access_token: SecretValue::new("access-secret-1"),
        refresh_token: Some(SecretValue::new("refresh-secret-1")),
        expires_at: 4_000_000_000,
        subject: "u1".into(),
    }
}

fn mode(path: &std::path::Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn file_store_creates_0600_and_refuses_wider_mode() {
    let home = Home::new("cli_file_store_modes");
    let store = FileStore::new(&home.config_dir());
    store.save("default", &creds()).unwrap();
    assert_eq!(mode(store.path()), 0o600);
    assert_eq!(mode(&home.config_dir()), 0o700);
    assert_eq!(store.load("default").unwrap().unwrap().subject, "u1");

    std::fs::set_permissions(store.path(), std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(matches!(
        store.load("default"),
        Err(StoreError::InsecurePermissions { mode: 0o644, .. })
    ));
    // The refusal does not repair the mode.
    assert_eq!(mode(store.path()), 0o644);
}

#[test]
fn directory_is_0700_and_a_wider_directory_is_refused() {
    let home = Home::new("cli_dir_mode");
    let store = FileStore::new(&home.config_dir());
    store.save("default", &creds()).unwrap();
    std::fs::set_permissions(home.config_dir(), std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(store.load("default"), Err(StoreError::InsecurePermissions { .. })));
}

#[test]
fn read_only_home_reports_actionable_error_without_panic() {
    let home = Home::new("cli_read_only_home");
    let store = FileStore::new(&home.config_dir());
    store.save("default", &creds()).unwrap();
    std::fs::set_permissions(home.config_dir(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let error = store.save("other", &creds()).unwrap_err();
    assert!(matches!(error, StoreError::Unwritable { .. }), "{error}");
    assert!(error.to_string().contains("LITELLM_CONFIG_DIR"));
}

#[tokio::test]
async fn env_api_key_never_touches_disk() {
    let script = Script::start(|_| Reply::json(200, r#"{"caller":"key","teams":[],"orgs":[],"grants":[],"permissions":[],"features":{},"roles":[]}"#)).await;
    let home = Home::new("cli_env_key_no_disk");
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", "env-key-secret")],
        None,
        &["whoami"],
    )
    .await;
    assert!(output.status.success(), "{}", super::stderr(&output));
    assert_eq!(script.seen()[0].headers["authorization"], "Bearer env-key-secret");
    assert!(!home.config_dir().join("credentials.toml").exists());
    assert!(!stdout(&output).contains("env-key-secret"));
}

#[tokio::test]
async fn stdin_api_key_is_used_and_not_stored() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let home = Home::new("cli_stdin_key");
    let output = run_cli(&home, script.url().as_str(), &[], Some("stdin-key-secret\n"), &["--api-key-stdin", "whoami"]).await;
    assert!(output.status.success(), "{}", super::stderr(&output));
    assert_eq!(script.seen()[0].headers["authorization"], "Bearer stdin-key-secret");
    assert!(!home.config_dir().join("credentials.toml").exists());
}

#[tokio::test]
async fn set_rejects_secret_keys_and_get_never_prints_credentials() {
    let home = Home::new("cli_config_set");
    let store = FileStore::new(&home.config_dir());
    store.save("default", &creds()).unwrap();
    let url = "http://127.0.0.1:1";
    let set = run_cli(&home, url, &[], None, &["config", "set", "access_token", "x"]).await;
    assert_eq!(set.status.code(), Some(1));
    let remote = run_cli(&home, url, &[], None, &["config", "set", "base_url", "http://example.test"]).await;
    assert_ne!(remote.status.code(), Some(0));
    let ok = run_cli(&home, url, &[], None, &["config", "set", "default_model", "m1"]).await;
    assert!(ok.status.success(), "{}", super::stderr(&ok));
    let get = run_cli(&home, url, &[], None, &["config", "get"]).await;
    let text = stdout(&get);
    assert!(text.contains("m1"));
    assert!(!text.contains("access-secret-1") && !text.contains("refresh-secret-1"));
}
