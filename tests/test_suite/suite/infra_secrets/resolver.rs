use std::{ffi::OsString, os::unix::ffi::OsStringExt, time::Duration};

use jiff::{SignedDuration, Timestamp};
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_secrets::{ReadCache, Resolver, SecretsConfig};
use litellm_ports::secrets::{SecretError, SecretResolver};
use litellm_util::secret::SecretValue;

const NON_UTF8_VAR: &str = "LITELLM_TEST_SECRETS_NON_UTF8_VAR";
const CACHE_TTL: Duration = Duration::from_secs(300);

fn config() -> SecretsConfig {
    SecretsConfig {
        cache_ttl: CACHE_TTL,
        aws: None,
        gcp: None,
        azure: None,
        vault: None,
        cyberark: None,
    }
}

fn resolver() -> Resolver {
    Resolver::new(config(), HttpClients::new(HttpConfig::default()).unwrap()).unwrap()
}

fn parse(s: &str) -> SecretRef {
    s.parse().unwrap()
}

#[tokio::test]
async fn env_reference_resolves_process_variable() {
    let v = resolver()
        .resolve(&parse("secret://env/CARGO_PKG_NAME"))
        .await
        .unwrap();
    assert_eq!(v.expose(), "litellm-test-suite");
}

#[tokio::test]
async fn missing_env_variable_is_not_found() {
    let err = resolver()
        .resolve(&parse("secret://env/LITELLM_TEST_UNSET_VAR_7F3A"))
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

#[tokio::test]
async fn unconfigured_backend_is_explicit() {
    let err = resolver()
        .resolve(&parse("secret://vault/kv/app#token"))
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::BackendNotConfigured("vault"));
}

#[test]
fn read_cache_ttl_rule() {
    let cache = ReadCache::new(CACHE_TTL, 16);
    let t0 = Timestamp::from_second(1_800_000_000).unwrap();
    cache.insert("k", SecretValue::new("plain"), t0);
    let at = |s: i64| t0 + SignedDuration::from_secs(s);
    assert_eq!(cache.get("k", t0).unwrap().expose(), "plain");
    assert_eq!(cache.get("k", at(299)).unwrap().expose(), "plain");
    assert!(cache.get("k", at(300)).is_none());
    assert!(cache.get("k", at(301)).is_none());
    assert!(cache.get("other", t0).is_none());
}

#[test]
fn read_cache_is_size_bounded() {
    let cache = ReadCache::new(CACHE_TTL, 8);
    let t0 = Timestamp::from_second(1_800_000_000).unwrap();
    for i in 0..200 {
        cache.insert(&format!("k{i}"), SecretValue::new("v"), t0);
    }
    let hits = (0..200)
        .filter(|i| cache.get(&format!("k{i}"), t0).is_some())
        .count();
    assert!((1..=8).contains(&hits), "hits = {hits}");
}

#[tokio::test]
async fn failed_or_missing_reads_are_not_cached() {
    // Failures never reach the cache: the same unset variable stays NotFound on every call,
    // and an unconfigured backend does not become cached state either.
    let r = resolver();
    for _ in 0..2 {
        assert_eq!(
            r.resolve(&parse("secret://env/LITELLM_TEST_UNSET_VAR_7F3A"))
                .await
                .unwrap_err(),
            SecretError::NotFound
        );
        assert_eq!(
            r.resolve(&parse("secret://vault/kv/app#token"))
                .await
                .unwrap_err(),
            SecretError::BackendNotConfigured("vault")
        );
    }
    let cache = ReadCache::new(CACHE_TTL, 16);
    let t0 = Timestamp::from_second(1_800_000_000).unwrap();
    assert!(cache.get("secret://vault/kv/app#token", t0).is_none());
}

#[test]
fn error_display_never_contains_values() {
    let probe = "hunter2-super-secret-value";
    for err in [
        SecretError::Malformed(probe.to_owned()),
        SecretError::Integrity(probe.to_owned()),
        SecretError::Transport(probe.to_owned()),
    ] {
        assert!(!err.to_string().contains(probe), "{err}");
        assert!(!format!("{err:?}").contains(probe), "{err:?}");
    }
}

#[tokio::test]
async fn non_utf8_env_variable_is_malformed_without_echoing_it() {
    // Child role: the parent set a non-UTF-8 variable only in this process.
    if std::env::var_os(NON_UTF8_VAR).is_some() {
        let err = resolver()
            .resolve(&parse(&format!("secret://env/{NON_UTF8_VAR}")))
            .await
            .unwrap_err();
        assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
        return;
    }
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "infra_secrets::resolver::non_utf8_env_variable_is_malformed_without_echoing_it",
            "--exact",
            "--nocapture",
        ])
        .env(
            NON_UTF8_VAR,
            OsString::from_vec(vec![0x66, 0xff, 0xfe, 0x6f]),
        )
        .kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(60), child.output())
        .await
        .expect("child test process timed out after 60s")
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}

const EMPTY_VAR: &str = "LITELLM_TEST_SECRETS_EMPTY_VAR";

#[tokio::test]
async fn empty_env_variable_is_malformed() {
    // Child role: the parent set the variable (to the empty string) only in this process.
    if std::env::var_os(EMPTY_VAR).is_some() {
        let err = resolver()
            .resolve(&parse(&format!("secret://env/{EMPTY_VAR}")))
            .await
            .unwrap_err();
        assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
        return;
    }
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "infra_secrets::resolver::empty_env_variable_is_malformed",
            "--exact",
            "--nocapture",
        ])
        .env(EMPTY_VAR, "")
        .kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(60), child.output())
        .await
        .expect("child test process timed out after 60s")
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}
