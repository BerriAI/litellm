//! HashiCorp Vault KV v2 and CyberArk Conjur backends (Task 17).
//!
//! Non-live tests exchange real HTTP with a loopback server (the `live_cloud` fixture) that
//! answers with the response shapes documented by each vendor:
//! - Vault KV v2 read secret version:
//!   https://developer.hashicorp.com/vault/api-docs/secret/kv/kv-v2#read-secret-version
//! - Vault AppRole login:
//!   https://developer.hashicorp.com/vault/api-docs/auth/approle#login-with-approle-method
//! - Vault TLS certificate login:
//!   https://developer.hashicorp.com/vault/api-docs/auth/cert#login-with-tls-certificate-method
//! - Vault namespaces header: https://developer.hashicorp.com/vault/docs/enterprise/namespaces
//! - Conjur authenticate:
//!   https://docs.conjur.org/Latest/en/Content/Developer/Conjur_API_Authenticate.htm
//! - Conjur retrieve a secret:
//!   https://docs.conjur.org/Latest/en/Content/Developer/Conjur_API_Retrieve_Secret.htm
//!
//! The mutual-TLS handshake of Vault certificate login is exercised only against a live
//! server: the loopback fixture is plain HTTP and proves the login request shape. Live tests
//! are gated by `live::require` (D2, D31); their assertions never print secret values.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::{ClientIdentity, UrlPolicy};
use litellm_infra_secrets::backends::Transport;
use litellm_infra_secrets::backends::cyberark::CyberArk;
use litellm_infra_secrets::backends::vault::{Vault, VaultCredentials};
use litellm_infra_secrets::{
    BackendOverrides, CyberArkConfig, Resolver, SecretsConfig, VaultAuth, VaultConfig,
};
use litellm_ports::secrets::{SecretError, SecretResolver};
use litellm_test_suite::http_fixture::generate_identity;
use litellm_test_suite::{dist_dir, live};
use litellm_util::secret::SecretValue;
use url::Url;

use super::live_cloud::{Canned, Recorded, Server, canned, header, http_clients, loopback_policy};

/// `CARGO_PKG_NAME` is set for every test process; it stands in for a credential that a
/// `secret://env/<VAR>` reference resolves.
const CRED_VAR: &str = "CARGO_PKG_NAME";
const CRED: &str = env!("CARGO_PKG_NAME");
/// A set variable whose value is not the credential the fixtures accept.
const WRONG_CRED_VAR: &str = "CARGO_PKG_VERSION";
const LOGIN_TOKEN: &str = "hvs.CAESIJlU9JMYEhOs-login";
const BODY_MARKER: &str = "BODY-MARKER-must-not-leak";

fn parse(s: &str) -> SecretRef {
    s.parse().unwrap()
}

fn env_ref() -> SecretRef {
    parse(&format!("secret://env/{CRED_VAR}"))
}

fn transport() -> Transport {
    Transport::new(http_clients(), loopback_policy())
}

fn random_suffix() -> String {
    ulid::Ulid::new().to_string().to_ascii_lowercase()
}

fn no_secrets() -> SecretsConfig {
    SecretsConfig {
        cache_ttl: Duration::from_secs(300),
        aws: None,
        gcp: None,
        azure: None,
        vault: None,
        cyberark: None,
    }
}

fn loopback_overrides() -> BackendOverrides {
    BackendOverrides {
        policy: loopback_policy(),
        ..BackendOverrides::default()
    }
}

fn assert_no_leak(err: &SecretError, server: &Server) {
    let port = server.url().port().unwrap().to_string();
    for text in [err.to_string(), format!("{err:?}")] {
        for needle in ["127.0.0.1", port.as_str(), CRED, LOGIN_TOKEN, BODY_MARKER] {
            assert!(!text.contains(needle), "error leaks {needle}: {text}");
        }
    }
}

// ---- Vault ----

const KV2_BODY: &str = r#"{"request_id":"c1d2e3f4-0000-0000-0000-000000000001","lease_id":"","renewable":false,"lease_duration":0,"data":{"data":{"password":"s3cr3t-pw","port":5432},"metadata":{"created_time":"2018-03-22T02:24:06.945319214Z","custom_metadata":null,"deletion_time":"","destroyed":false,"version":2}},"wrap_info":null,"warnings":null,"auth":null}"#;

fn login_body(lease: u64) -> String {
    format!(
        r#"{{"request_id":"d1","lease_id":"","renewable":false,"lease_duration":0,"data":null,"wrap_info":null,"warnings":null,"auth":{{"client_token":"{LOGIN_TOKEN}","accessor":"8609694a-cdbc-db9b-d345-e782dbb562ed","policies":["default"],"token_policies":["default"],"metadata":{{"role_name":"r"}},"lease_duration":{lease},"renewable":true}}}}"#
    )
}

/// A Vault answering logins with `lease` seconds of validity and KV v2 reads for a token that
/// is either the static test credential or the login token.
fn vault_server(lease: u64) -> impl Fn(&Recorded) -> Canned + Send + Sync + 'static {
    move |rec| {
        if rec.method == "POST" && rec.path_and_query.ends_with("/login") {
            return canned(200, &login_body(lease));
        }
        let token = rec
            .headers
            .get("x-vault-token")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        if token != LOGIN_TOKEN && token != CRED {
            return canned(403, r#"{"errors":["permission denied"]}"#);
        }
        match rec.path_and_query.as_str() {
            "/v1/secret/data/app/db" => canned(200, KV2_BODY),
            "/v1/secret/data/app/forbidden" => canned(
                403,
                &format!(r#"{{"errors":["permission denied {BODY_MARKER}"]}}"#),
            ),
            "/v1/secret/data/app/boom" => canned(500, BODY_MARKER),
            _ => canned(404, r#"{"errors":[]}"#),
        }
    }
}

fn vault_cfg(server: &Server, namespace: Option<&str>, auth: VaultAuth) -> VaultConfig {
    VaultConfig {
        addr: server.url(),
        namespace: namespace.map(str::to_owned),
        auth,
    }
}

fn vault_token(server: &Server, namespace: Option<&str>) -> Vault {
    let auth = VaultAuth::Token { token: env_ref() };
    Vault::new(&vault_cfg(server, namespace, auth)).unwrap()
}

fn vault_approle(server: &Server, namespace: Option<&str>) -> Vault {
    let auth = VaultAuth::AppRole {
        role_id: "role-1".to_owned(),
        secret_id: env_ref(),
        mount: "approle".to_owned(),
    };
    Vault::new(&vault_cfg(server, namespace, auth)).unwrap()
}

async fn vault_password(vault: &Vault) -> Result<SecretValue, SecretError> {
    vault
        .read(&transport(), "secret", "app/db", "password")
        .await
}

fn cert_vault(server: &Server, dir_name: &str, role: Option<&str>, mount: &str) -> Vault {
    let dir = dist_dir(dir_name).unwrap();
    let (cert, key) = generate_identity(&dir, "vault-client").unwrap();
    let identity = ClientIdentity::from_pem(&cert, &SecretValue::new(key)).unwrap();
    Vault::with_credentials(
        server.url(),
        None,
        VaultCredentials::Cert {
            identity: Arc::new(identity),
            role: role.map(str::to_owned),
            mount: mount.to_owned(),
        },
    )
    .unwrap()
}

#[tokio::test]
async fn vault_token_auth_reads_kv2_field_with_headers() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_token(&server, Some("team-a/dev"));
    assert!(vault_password(&vault).await.unwrap().expose() == "s3cr3t-pw");
    let hit = server.only_hit();
    assert_eq!(hit.method, "GET");
    assert_eq!(hit.path_and_query, "/v1/secret/data/app/db");
    assert_eq!(header(&hit, "x-vault-token"), CRED);
    assert_eq!(header(&hit, "x-vault-namespace"), "team-a/dev");
}

#[tokio::test]
async fn vault_without_namespace_sends_no_namespace_header() {
    let server = Server::start(vault_server(3600)).await;
    vault_password(&vault_token(&server, None)).await.unwrap();
    assert!(server.only_hit().headers.get("x-vault-namespace").is_none());
}

#[tokio::test]
async fn vault_approle_logs_in_then_reads() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_approle(&server, Some("ns1"));
    assert!(vault_password(&vault).await.unwrap().expose() == "s3cr3t-pw");
    let hits = server.hits();
    assert_eq!(hits.len(), 2);
    let login = &hits[0];
    assert_eq!(login.method, "POST");
    assert_eq!(login.path_and_query, "/v1/auth/approle/login");
    assert_eq!(header(login, "x-vault-namespace"), "ns1");
    assert!(login.headers.get("x-vault-token").is_none());
    let body: serde_json::Value = serde_json::from_slice(&login.body).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"role_id": "role-1", "secret_id": CRED})
    );
    let read = &hits[1];
    assert_eq!(read.path_and_query, "/v1/secret/data/app/db");
    assert_eq!(header(read, "x-vault-token"), LOGIN_TOKEN);
    assert_eq!(header(read, "x-vault-namespace"), "ns1");
}

#[tokio::test]
async fn vault_approle_session_is_reused_while_the_lease_is_fresh() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_approle(&server, None);
    vault_password(&vault).await.unwrap();
    vault_password(&vault).await.unwrap();
    // One login, two reads.
    assert_eq!(server.hits().len(), 3);
}

#[tokio::test]
async fn vault_approle_logs_in_again_when_the_lease_needs_refresh() {
    // A 1 s lease is inside the 60 s refresh window of `needs_refresh` from the start.
    let server = Server::start(vault_server(1)).await;
    let vault = vault_approle(&server, None);
    vault_password(&vault).await.unwrap();
    vault_password(&vault).await.unwrap();
    let logins = server
        .hits()
        .iter()
        .filter(|h| h.path_and_query == "/v1/auth/approle/login")
        .count();
    assert_eq!(logins, 2);
    assert_eq!(server.hits().len(), 4);
}

#[tokio::test]
async fn vault_zero_lease_login_token_never_needs_refresh() {
    let server = Server::start(vault_server(0)).await;
    let vault = vault_approle(&server, None);
    vault_password(&vault).await.unwrap();
    vault_password(&vault).await.unwrap();
    assert_eq!(server.hits().len(), 3);
}

#[tokio::test]
async fn vault_cert_login_posts_to_the_cert_mount() {
    let server = Server::start(vault_server(3600)).await;
    let vault = cert_vault(&server, "infra_secrets_vault_cert", Some("web"), "cert");
    assert!(vault_password(&vault).await.unwrap().expose() == "s3cr3t-pw");
    let hits = server.hits();
    assert_eq!(hits[0].method, "POST");
    assert_eq!(hits[0].path_and_query, "/v1/auth/cert/login");
    let body: serde_json::Value = serde_json::from_slice(&hits[0].body).unwrap();
    assert_eq!(body, serde_json::json!({"name": "web"}));
    assert_eq!(header(&hits[1], "x-vault-token"), LOGIN_TOKEN);
}

#[tokio::test]
async fn vault_cert_login_without_role_sends_an_empty_object() {
    let server = Server::start(vault_server(3600)).await;
    let vault = cert_vault(&server, "infra_secrets_vault_cert_norole", None, "mtls");
    vault_password(&vault).await.unwrap();
    let login = &server.hits()[0];
    assert_eq!(login.path_and_query, "/v1/auth/mtls/login");
    assert_eq!(login.body.as_ref(), b"{}");
}

#[tokio::test]
async fn vault_missing_path_and_field_are_not_found() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_token(&server, None);
    let t = transport();
    assert_eq!(
        vault
            .read(&t, "secret", "app/nothing", "password")
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
    assert_eq!(
        vault
            .read(&t, "secret", "app/db", "absent")
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
}

#[tokio::test]
async fn vault_field_that_is_not_a_string_is_malformed() {
    let server = Server::start(vault_server(3600)).await;
    let err = vault_token(&server, None)
        .read(&transport(), "secret", "app/db", "port")
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
}

#[tokio::test]
async fn vault_forbidden_is_denied_and_server_failure_is_transport() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_token(&server, None);
    let t = transport();
    let denied = vault
        .read(&t, "secret", "app/forbidden", "password")
        .await
        .unwrap_err();
    assert_eq!(denied, SecretError::Denied);
    assert_no_leak(&denied, &server);
    let boom = vault
        .read(&t, "secret", "app/boom", "password")
        .await
        .unwrap_err();
    assert!(matches!(boom, SecretError::Transport(_)), "{boom:?}");
    assert_no_leak(&boom, &server);
}

#[tokio::test]
async fn vault_rejected_login_is_denied_without_a_read() {
    let server = Server::start(|rec| {
        assert!(rec.path_and_query.ends_with("/login"));
        canned(400, r#"{"errors":["invalid role or secret ID"]}"#)
    })
    .await;
    let err = vault_password(&vault_approle(&server, None))
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    assert_eq!(server.hits().len(), 1);
}

#[tokio::test]
async fn vault_login_server_failure_is_transport() {
    let server = Server::start(|_| canned(503, BODY_MARKER)).await;
    let err = vault_password(&vault_approle(&server, None))
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
    assert_no_leak(&err, &server);
    assert_eq!(server.hits().len(), 1);
}

/// Logins hand out `tok-1`, `tok-2`, ...; reads accept only tokens from `accepted` on.
fn rotating_vault(accepted: usize) -> impl Fn(&Recorded) -> Canned + Send + Sync + 'static {
    let logins = AtomicUsize::new(0);
    move |rec| {
        if rec.method == "POST" {
            let n = logins.fetch_add(1, Ordering::SeqCst) + 1;
            return canned(
                200,
                &login_body(3600).replace(LOGIN_TOKEN, &format!("tok-{n}")),
            );
        }
        let token = rec
            .headers
            .get("x-vault-token")
            .and_then(|v| v.to_str().ok());
        if token.is_some_and(|t| t >= format!("tok-{accepted}").as_str()) {
            canned(200, KV2_BODY)
        } else {
            canned(403, r#"{"errors":["permission denied"]}"#)
        }
    }
}

#[tokio::test]
async fn vault_approle_forbidden_read_logs_in_again_once_and_retries() {
    let server = Server::start(rotating_vault(2)).await;
    let vault = vault_approle(&server, None);
    assert!(vault_password(&vault).await.unwrap().expose() == "s3cr3t-pw");
    let hits = server.hits();
    let shape: Vec<&str> = hits.iter().map(|h| h.method.as_str()).collect();
    assert_eq!(shape, ["POST", "GET", "POST", "GET"]);
    assert_eq!(header(&hits[1], "x-vault-token"), "tok-1");
    assert_eq!(header(&hits[3], "x-vault-token"), "tok-2");
    // The new session is kept: the next read neither logs in nor is refused.
    vault_password(&vault).await.unwrap();
    assert_eq!(server.hits().len(), 5);
}

#[tokio::test]
async fn vault_approle_second_forbidden_is_denied() {
    let server = Server::start(rotating_vault(99)).await;
    let err = vault_password(&vault_approle(&server, None))
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    assert_eq!(server.hits().len(), 4);
}

#[tokio::test]
async fn vault_static_token_forbidden_is_denied_without_a_retry() {
    let server = Server::start(rotating_vault(99)).await;
    let err = vault_password(&vault_token(&server, None))
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    assert_eq!(server.hits().len(), 1);
}

#[tokio::test]
async fn vault_failed_refresh_serves_the_token_that_has_not_expired() {
    // A 30 s lease is unexpired but inside the 60 s refresh window; the second login fails.
    let logins = AtomicUsize::new(0);
    let inner = vault_server(30);
    let server = Server::start(move |rec| {
        if rec.method == "POST" && logins.fetch_add(1, Ordering::SeqCst) > 0 {
            return canned(500, BODY_MARKER);
        }
        inner(rec)
    })
    .await;
    let vault = vault_approle(&server, None);
    vault_password(&vault).await.unwrap();
    assert!(vault_password(&vault).await.unwrap().expose() == "s3cr3t-pw");
    let hits = server.hits();
    let shape: Vec<&str> = hits.iter().map(|h| h.method.as_str()).collect();
    assert_eq!(shape, ["POST", "GET", "POST", "GET"]);
    assert_eq!(header(&hits[3], "x-vault-token"), LOGIN_TOKEN);
}

#[tokio::test]
async fn vault_rejects_unsafe_path_segments_before_any_request() {
    let server = Server::start(vault_server(3600)).await;
    let vault = vault_token(&server, None);
    for (mount, path) in [("secret", "app/../db"), ("secret", "app//db"), ("..", "db")] {
        let err = vault
            .read(&transport(), mount, path, "password")
            .await
            .unwrap_err();
        assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
    }
    assert!(server.hits().is_empty());
}

#[tokio::test]
async fn vault_public_only_policy_refuses_a_loopback_address() {
    let server = Server::start(vault_server(3600)).await;
    let public = Transport::new(http_clients(), UrlPolicy::public_only());
    let err = vault_token(&server, None)
        .read(&public, "secret", "app/db", "password")
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
    assert_no_leak(&err, &server);
    assert!(server.hits().is_empty());
}

#[test]
fn vault_credential_references_must_be_env() {
    let addr = Url::parse("https://vault.example.com:8200/").unwrap();
    let with_auth = |auth| VaultConfig {
        addr: addr.clone(),
        namespace: None,
        auth,
    };
    for auth in [
        VaultAuth::Token {
            token: parse("secret://aws-sm/vault-token"),
        },
        VaultAuth::AppRole {
            role_id: "r".to_owned(),
            secret_id: parse("secret://vault/secret/a#b"),
            mount: "approle".to_owned(),
        },
    ] {
        assert!(matches!(
            Vault::new(&with_auth(auth)),
            Err(SecretError::Malformed(_))
        ));
    }
    // A missing environment variable fails at construction, not at the first read.
    let missing = Vault::new(&with_auth(VaultAuth::Token {
        token: parse("secret://env/LITELLM_TEST_VAULT_UNSET_VARIABLE_T17"),
    }));
    assert!(matches!(missing, Err(SecretError::NotFound)));
}

#[test]
fn vault_cert_without_a_readable_certificate_is_malformed() {
    let cfg = VaultConfig {
        addr: Url::parse("https://vault.example.com:8200/").unwrap(),
        namespace: None,
        auth: VaultAuth::Cert {
            cert_pem_path: "dist/test_suite/no-such-client.crt".into(),
            key: env_ref(),
            role: None,
            mount: "cert".to_owned(),
        },
    };
    assert!(matches!(Vault::new(&cfg), Err(SecretError::Malformed(_))));
}

#[test]
fn vault_namespace_must_be_a_valid_header_value() {
    let err = Vault::with_credentials(
        Url::parse("https://vault.example.com:8200/").unwrap(),
        Some("bad\nnamespace"),
        VaultCredentials::Token(SecretValue::new("t")),
    );
    assert!(matches!(err, Err(SecretError::Malformed(_))));
}

#[tokio::test]
async fn resolver_reads_vault_references_and_caches_them() {
    let server = Server::start(vault_server(3600)).await;
    let mut cfg = no_secrets();
    cfg.vault = Some(vault_cfg(
        &server,
        None,
        VaultAuth::Token { token: env_ref() },
    ));
    let resolver = Resolver::with_overrides(cfg, http_clients(), loopback_overrides()).unwrap();
    let r = parse("secret://vault/secret/app/db#password");
    assert!(resolver.resolve(&r).await.unwrap().expose() == "s3cr3t-pw");
    assert!(resolver.resolve(&r).await.unwrap().expose() == "s3cr3t-pw");
    assert_eq!(server.hits().len(), 1);
}

#[tokio::test]
async fn resolver_without_vault_or_cyberark_config_reports_not_configured() {
    let resolver = Resolver::new(no_secrets(), http_clients()).unwrap();
    assert_eq!(
        resolver
            .resolve(&parse("secret://vault/secret/a#b"))
            .await
            .unwrap_err(),
        SecretError::BackendNotConfigured("vault")
    );
    assert_eq!(
        resolver
            .resolve(&parse("secret://cyberark/acct/variable/x"))
            .await
            .unwrap_err(),
        SecretError::BackendNotConfigured("cyberark")
    );
}

// ---- CyberArk Conjur ----

const CONJUR_TOKEN: &str = r#"{"protected":"eyJhbGciOiJjb25qdXIub3JnL3Nsb3NpbG8vdjIiLCJraWQiOiI5MzNlYmM5YzNmN2Y3N2U1In0=","payload":"eyJzdWIiOiJob3N0L2FwcCIsImlhdCI6MTUxMDc1MzI1OX0=","signature":"mFxNdlJVwWlQLjtQHPzTqjzCdn7gpxl4Pk_AAu5BT5DxcdWtuNLx5ugK"}"#;
const SECRET_VALUE: &str = "conjur-s3cret";

fn conjur_auth_header() -> String {
    format!("Token token=\"{}\"", STANDARD.encode(CONJUR_TOKEN))
}

fn conjur_cfg(server: &Server, api_key_var: &str) -> CyberArkConfig {
    CyberArkConfig {
        url: server.url(),
        account: "myorg".to_owned(),
        login: "host/app".to_owned(),
        api_key: parse(&format!("secret://env/{api_key_var}")),
    }
}

fn conjur(server: &Server) -> CyberArk {
    CyberArk::new(&conjur_cfg(server, CRED_VAR)).unwrap()
}

fn is_authenticate(rec: &Recorded) -> bool {
    rec.method == "POST" && rec.path_and_query.ends_with("/authenticate")
}

/// A Conjur that accepts the test API key and serves two variables.
fn conjur_server() -> impl Fn(&Recorded) -> Canned + Send + Sync + 'static {
    |rec| {
        if is_authenticate(rec) {
            return if rec.body.as_ref() == CRED.as_bytes() {
                canned(200, CONJUR_TOKEN)
            } else {
                canned(401, "")
            };
        }
        let authorization = rec
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok());
        if authorization != Some(conjur_auth_header().as_str()) {
            return canned(401, "");
        }
        match rec.path_and_query.as_str() {
            "/secrets/myorg/variable/prod%2Fdb%20pass" | "/secrets/myorg/variable/plain" => {
                canned(200, SECRET_VALUE)
            }
            "/secrets/myorg/variable/boom" => canned(500, BODY_MARKER),
            _ => canned(
                404,
                r#"{"error":{"code":"not_found","message":"Variable not found"}}"#,
            ),
        }
    }
}

#[tokio::test]
async fn conjur_authenticates_then_reads_with_the_token_header() {
    let server = Server::start(conjur_server()).await;
    let value = conjur(&server)
        .read(&transport(), "myorg", "variable", "prod/db pass")
        .await
        .unwrap();
    assert!(value.expose() == SECRET_VALUE);
    let hits = server.hits();
    assert_eq!(hits.len(), 2);
    // The login and the id contain `/`: each is one percent-encoded path segment.
    assert_eq!(hits[0].method, "POST");
    assert_eq!(
        hits[0].path_and_query,
        "/authn/myorg/host%2Fapp/authenticate"
    );
    assert_eq!(hits[0].body.as_ref(), CRED.as_bytes());
    assert_eq!(hits[1].method, "GET");
    assert_eq!(
        hits[1].path_and_query,
        "/secrets/myorg/variable/prod%2Fdb%20pass"
    );
    assert_eq!(header(&hits[1], "authorization"), conjur_auth_header());
}

#[tokio::test]
async fn conjur_token_is_cached_across_reads() {
    let server = Server::start(conjur_server()).await;
    let conjur = conjur(&server);
    let t = transport();
    conjur.read(&t, "myorg", "variable", "plain").await.unwrap();
    conjur
        .read(&t, "myorg", "variable", "prod/db pass")
        .await
        .unwrap();
    let authenticates = server.hits().iter().filter(|h| is_authenticate(h)).count();
    assert_eq!(authenticates, 1);
    assert_eq!(server.hits().len(), 3);
}

#[tokio::test]
async fn conjur_unauthorized_read_authenticates_again_once_and_retries() {
    let gets = AtomicUsize::new(0);
    let inner = conjur_server();
    let server = Server::start(move |rec| {
        // The first secrets GET is rejected as if the cached token had been revoked.
        if rec.method == "GET" && gets.fetch_add(1, Ordering::SeqCst) == 0 {
            return canned(401, "");
        }
        inner(rec)
    })
    .await;
    let value = conjur(&server)
        .read(&transport(), "myorg", "variable", "plain")
        .await
        .unwrap();
    assert!(value.expose() == SECRET_VALUE);
    let hits = server.hits();
    let shape: Vec<&str> = hits.iter().map(|h| h.method.as_str()).collect();
    assert_eq!(shape, ["POST", "GET", "POST", "GET"]);
}

#[tokio::test]
async fn conjur_second_unauthorized_is_denied() {
    let inner = conjur_server();
    let server = Server::start(move |rec| {
        if rec.method == "GET" {
            canned(401, "")
        } else {
            inner(rec)
        }
    })
    .await;
    let err = conjur(&server)
        .read(&transport(), "myorg", "variable", "plain")
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    // authenticate, GET, authenticate, GET: one retry only.
    assert_eq!(server.hits().len(), 4);
}

#[tokio::test]
async fn conjur_missing_variable_is_not_found_and_failure_is_transport() {
    let server = Server::start(conjur_server()).await;
    let conjur = conjur(&server);
    let t = transport();
    assert_eq!(
        conjur
            .read(&t, "myorg", "variable", "absent")
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
    let boom = conjur
        .read(&t, "myorg", "variable", "boom")
        .await
        .unwrap_err();
    assert!(matches!(boom, SecretError::Transport(_)), "{boom:?}");
    assert_no_leak(&boom, &server);
}

#[tokio::test]
async fn conjur_concurrent_reads_share_one_failed_login() {
    let server = Server::start(|rec| {
        assert!(is_authenticate(rec));
        canned(500, BODY_MARKER)
    })
    .await;
    let conjur = conjur(&server);
    let t = transport();
    let results = futures_util::future::join_all(
        (0..8).map(|_| conjur.read(&t, "myorg", "variable", "plain")),
    )
    .await;
    for result in &results {
        let err = result.as_ref().unwrap_err();
        assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
        assert_no_leak(err, &server);
    }
    // One login attempt for the whole failure window, its error shared by every waiter.
    assert_eq!(server.hits().len(), 1);
    // A caller arriving afterwards tries again.
    conjur
        .read(&t, "myorg", "variable", "plain")
        .await
        .unwrap_err();
    assert_eq!(server.hits().len(), 2);
}

#[tokio::test]
async fn conjur_bad_api_key_is_denied_without_a_read() {
    let server = Server::start(conjur_server()).await;
    let err = CyberArk::new(&conjur_cfg(&server, WRONG_CRED_VAR))
        .unwrap()
        .read(&transport(), "myorg", "variable", "plain")
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    assert_eq!(server.hits().len(), 1);
    assert_no_leak(&err, &server);
}

#[tokio::test]
async fn conjur_public_only_policy_refuses_a_loopback_address() {
    let server = Server::start(conjur_server()).await;
    let public = Transport::new(http_clients(), UrlPolicy::public_only());
    let err = conjur(&server)
        .read(&public, "myorg", "variable", "plain")
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
    assert_no_leak(&err, &server);
    assert!(server.hits().is_empty());
}

#[tokio::test]
async fn conjur_rejects_other_accounts_and_unsafe_names_before_any_request() {
    let server = Server::start(conjur_server()).await;
    let conjur = conjur(&server);
    for (account, kind, id) in [
        ("other", "variable", "plain"),
        ("myorg", "..", "plain"),
        ("myorg", "variable", ".."),
    ] {
        let err = conjur
            .read(&transport(), account, kind, id)
            .await
            .unwrap_err();
        assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
    }
    assert!(server.hits().is_empty());
}

#[test]
fn conjur_api_key_reference_must_be_env() {
    let cfg = CyberArkConfig {
        url: Url::parse("https://conjur.example.com/").unwrap(),
        account: "myorg".to_owned(),
        login: "host/app".to_owned(),
        api_key: parse("secret://vault/secret/a#b"),
    };
    assert!(matches!(
        CyberArk::new(&cfg),
        Err(SecretError::Malformed(_))
    ));
    let missing = CyberArkConfig {
        api_key: parse("secret://env/LITELLM_TEST_CYBERARK_UNSET_VARIABLE_T17"),
        ..cfg
    };
    assert!(matches!(
        CyberArk::new(&missing),
        Err(SecretError::NotFound)
    ));
}

#[tokio::test]
async fn resolver_reads_cyberark_references() {
    let server = Server::start(conjur_server()).await;
    let mut cfg = no_secrets();
    cfg.cyberark = Some(conjur_cfg(&server, CRED_VAR));
    let resolver = Resolver::with_overrides(cfg, http_clients(), loopback_overrides()).unwrap();
    let value = resolver
        .resolve(&parse("secret://cyberark/myorg/variable/plain"))
        .await
        .unwrap();
    assert!(value.expose() == SECRET_VALUE);
}

// ---- live (real Vault / OpenBao and Conjur; gated by `live::require`) ----

type LiveEnv = BTreeMap<String, String>;

fn live_vault_resolver(addr: &str, auth: VaultAuth) -> Resolver {
    let mut cfg = no_secrets();
    cfg.vault = Some(VaultConfig {
        addr: Url::parse(addr).unwrap(),
        namespace: None,
        auth,
    });
    // A dev-mode server on this machine is on loopback; everything else stays public-only.
    Resolver::with_overrides(cfg, http_clients(), loopback_overrides()).unwrap()
}

fn live_vault_token(addr: &str) -> Resolver {
    live_vault_resolver(
        addr,
        VaultAuth::Token {
            token: parse("secret://env/LITELLM_TEST_VAULT_TOKEN"),
        },
    )
}

const VAULT_BASE: [&str; 5] = [
    "LITELLM_TEST_VAULT_ADDR",
    "LITELLM_TEST_VAULT_TOKEN",
    "LITELLM_TEST_VAULT_MOUNT",
    "LITELLM_TEST_VAULT_PATH",
    "LITELLM_TEST_VAULT_FIELD",
];

fn vault_ref(env: &LiveEnv, path: &str, field: &str) -> SecretRef {
    parse(&format!(
        "secret://vault/{}/{path}#{field}",
        env["LITELLM_TEST_VAULT_MOUNT"]
    ))
}

#[tokio::test]
async fn vault_token_auth_reads_kv2_field() {
    let mut vars = VAULT_BASE.to_vec();
    vars.push("LITELLM_TEST_VAULT_EXPECTED");
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::vault_token_auth_reads_kv2_field",
        &vars,
    )
    .unwrap() else {
        return;
    };
    let r = vault_ref(
        &env,
        &env["LITELLM_TEST_VAULT_PATH"],
        &env["LITELLM_TEST_VAULT_FIELD"],
    );
    let value = live_vault_token(&env["LITELLM_TEST_VAULT_ADDR"])
        .resolve(&r)
        .await
        .unwrap();
    assert!(value.expose() == env["LITELLM_TEST_VAULT_EXPECTED"]);
}

#[tokio::test]
async fn vault_approle_auth_reads_kv2_field() {
    let mut vars = VAULT_BASE.to_vec();
    vars.extend([
        "LITELLM_TEST_VAULT_EXPECTED",
        "LITELLM_TEST_VAULT_ROLE_ID",
        "LITELLM_TEST_VAULT_SECRET_ID",
    ]);
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::vault_approle_auth_reads_kv2_field",
        &vars,
    )
    .unwrap() else {
        return;
    };
    let resolver = live_vault_resolver(
        &env["LITELLM_TEST_VAULT_ADDR"],
        VaultAuth::AppRole {
            role_id: env["LITELLM_TEST_VAULT_ROLE_ID"].clone(),
            secret_id: parse("secret://env/LITELLM_TEST_VAULT_SECRET_ID"),
            mount: "approle".to_owned(),
        },
    );
    let r = vault_ref(
        &env,
        &env["LITELLM_TEST_VAULT_PATH"],
        &env["LITELLM_TEST_VAULT_FIELD"],
    );
    let value = resolver.resolve(&r).await.unwrap();
    assert!(value.expose() == env["LITELLM_TEST_VAULT_EXPECTED"]);
}

#[tokio::test]
async fn vault_missing_path_is_not_found() {
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::vault_missing_path_is_not_found",
        &VAULT_BASE,
    )
    .unwrap() else {
        return;
    };
    let r = vault_ref(
        &env,
        &format!("ltmissing{}", random_suffix()),
        &env["LITELLM_TEST_VAULT_FIELD"],
    );
    let err = live_vault_token(&env["LITELLM_TEST_VAULT_ADDR"])
        .resolve(&r)
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

#[tokio::test]
async fn vault_missing_field_is_not_found() {
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::vault_missing_field_is_not_found",
        &VAULT_BASE,
    )
    .unwrap() else {
        return;
    };
    let r = vault_ref(
        &env,
        &env["LITELLM_TEST_VAULT_PATH"],
        &format!("ltmissing{}", random_suffix()),
    );
    let err = live_vault_token(&env["LITELLM_TEST_VAULT_ADDR"])
        .resolve(&r)
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

const CYBERARK_BASE: [&str; 4] = [
    "LITELLM_TEST_CYBERARK_URL",
    "LITELLM_TEST_CYBERARK_ACCOUNT",
    "LITELLM_TEST_CYBERARK_LOGIN",
    "LITELLM_TEST_CYBERARK_API_KEY",
];

fn live_cyberark(env: &LiveEnv, api_key: &str) -> Resolver {
    let mut cfg = no_secrets();
    cfg.cyberark = Some(CyberArkConfig {
        url: Url::parse(&env["LITELLM_TEST_CYBERARK_URL"]).unwrap(),
        account: env["LITELLM_TEST_CYBERARK_ACCOUNT"].clone(),
        login: env["LITELLM_TEST_CYBERARK_LOGIN"].clone(),
        api_key: parse(api_key),
    });
    Resolver::new(cfg, http_clients()).unwrap()
}

fn cyberark_ref(env: &LiveEnv, id: &str) -> SecretRef {
    parse(&format!(
        "secret://cyberark/{}/variable/{id}",
        env["LITELLM_TEST_CYBERARK_ACCOUNT"]
    ))
}

#[tokio::test]
async fn cyberark_reads_variable() {
    let mut vars = CYBERARK_BASE.to_vec();
    vars.extend([
        "LITELLM_TEST_CYBERARK_VARIABLE_ID",
        "LITELLM_TEST_CYBERARK_EXPECTED",
    ]);
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::cyberark_reads_variable",
        &vars,
    )
    .unwrap() else {
        return;
    };
    let r = cyberark_ref(&env, &env["LITELLM_TEST_CYBERARK_VARIABLE_ID"]);
    let value = live_cyberark(&env, "secret://env/LITELLM_TEST_CYBERARK_API_KEY")
        .resolve(&r)
        .await
        .unwrap();
    assert!(value.expose() == env["LITELLM_TEST_CYBERARK_EXPECTED"]);
}

#[tokio::test]
async fn cyberark_missing_variable_is_not_found() {
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::cyberark_missing_variable_is_not_found",
        &CYBERARK_BASE,
    )
    .unwrap() else {
        return;
    };
    let r = cyberark_ref(&env, &format!("ltmissing{}", random_suffix()));
    let err = live_cyberark(&env, "secret://env/LITELLM_TEST_CYBERARK_API_KEY")
        .resolve(&r)
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

#[tokio::test]
async fn cyberark_bad_api_key_is_denied() {
    let mut vars = CYBERARK_BASE.to_vec();
    vars.push("LITELLM_TEST_CYBERARK_VARIABLE_ID");
    let Some(env) = live::require(
        "infra_secrets::live_vault_cyberark::cyberark_bad_api_key_is_denied",
        &vars,
    )
    .unwrap() else {
        return;
    };
    let r = cyberark_ref(&env, &env["LITELLM_TEST_CYBERARK_VARIABLE_ID"]);
    // `WRONG_CRED_VAR` is set but is not the login's API key.
    let err = live_cyberark(&env, &format!("secret://env/{WRONG_CRED_VAR}"))
        .resolve(&r)
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
}
