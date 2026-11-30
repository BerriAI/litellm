//! Token providers of plan P5 Task 14: client credentials, Databricks M2M, IBM IAM, GDCH and workload identity. The
//! replies of the loopback server claim nothing about any provider's bytes, the cases check the
//! requests this repository builds and how it keeps and refreshes the tokens (live cases skip,
//! E-LIVE-1).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use bytes::Bytes;
use jiff::Timestamp;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::client_credentials::{
    ClientCredentialsAuth, DatabricksM2mAuth, GigaChatAuth,
};
use litellm_infra_cloud_auth::gdch::GdchAuth;
use litellm_infra_cloud_auth::ibm_iam::{IBM_IAM_ENDPOINT, IbmIamAuth};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_cloud_auth::workload_identity::{FederationTarget, WorkloadIdentityAuth};
use litellm_infra_http::{Egress, UrlPolicy};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use p256::ecdsa::signature::Verifier;
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use p256::pkcs8::EncodePrivateKey;
use url::Url;

use crate::infra_providers::wire::{http as clients, loopback};

const SECRET: &str = "sk-token-secret-0123456789abcdef";
const BODY_MARKER: &str = "BODYMARKER-9f8e7d6c";

fn public() -> TokenEgress {
    TokenEgress::new(clients(), UrlPolicy::public_only(), Egress::Direct)
}

fn local() -> TokenEgress {
    TokenEgress::new(clients(), loopback(), Egress::Direct)
}

fn form(request: &http::Request<Bytes>) -> BTreeMap<String, String> {
    url::form_urlencoded::parse(request.body())
        .into_owned()
        .collect()
}

fn header<'a>(request: &'a http::Request<Bytes>, name: &str) -> Option<&'a str> {
    request.headers().get(name).and_then(|v| v.to_str().ok())
}

fn token_reply(token: &str, expires_in: u64) -> Reply {
    Reply::json(
        200,
        &serde_json::json!({ "access_token": token, "expires_in": expires_in }),
    )
}

async fn credentials_against(server: &RecordingServer) -> ClientCredentialsAuth {
    let endpoint = Url::parse(&format!("{}/token", server.base_url())).unwrap();
    ClientCredentialsAuth::new(
        local(),
        endpoint,
        "client-1".to_owned(),
        SecretValue::new(SECRET),
        None,
    )
    .unwrap()
}

#[test]
fn client_credentials_request_is_built_with_declared_fields() {
    let auth = ClientCredentialsAuth::new(
        public(),
        Url::parse("https://login.acme.test/oauth/token").unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
        Some("read write".to_owned()),
    )
    .unwrap();
    let request = auth.request().unwrap();
    assert_eq!(request.method(), http::Method::POST);
    assert_eq!(request.uri(), "https://login.acme.test/oauth/token");
    assert_eq!(
        header(&request, "content-type"),
        Some("application/x-www-form-urlencoded")
    );
    assert_eq!(
        form(&request),
        BTreeMap::from([
            ("grant_type".to_owned(), "client_credentials".to_owned()),
            ("client_id".to_owned(), "client-1".to_owned()),
            ("client_secret".to_owned(), SECRET.to_owned()),
            ("scope".to_owned(), "read write".to_owned()),
        ])
    );
    assert!(request.headers().get("authorization").is_none());
}

#[test]
fn token_endpoint_goes_through_url_policy_and_refuses_private_targets() {
    for endpoint in [
        "https://127.0.0.1/token",
        "https://10.1.2.3/token",
        "https://[::1]/token",
        "https://metadata.google.internal/token",
        "http://login.acme.test/token",
        "ftp://login.acme.test/token",
        "https://user:pw@login.acme.test/token",
    ] {
        let built = ClientCredentialsAuth::new(
            public(),
            Url::parse(endpoint).unwrap(),
            "c".to_owned(),
            SecretValue::new(SECRET),
            None,
        );
        assert!(built.is_err(), "{endpoint} must be refused");
    }
    let host = Url::parse("https://10.1.2.3").unwrap();
    assert!(
        DatabricksM2mAuth::new(public(), &host, "c".to_owned(), SecretValue::new(SECRET)).is_err()
    );
}

#[tokio::test]
async fn a_private_target_is_refused_at_connect_even_when_the_name_resolves_there() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("t", 3600));
    let by_name = server.base_url().replace("127.0.0.1", "localhost");
    let endpoint = Url::parse(&format!("{by_name}/token")).unwrap();
    let denied = TokenEgress::new(
        clients(),
        UrlPolicy::with_allowed(vec!["10.0.0.0/8".parse().unwrap()]),
        Egress::Direct,
    );
    let auth = ClientCredentialsAuth::new(
        denied,
        endpoint,
        "c".to_owned(),
        SecretValue::new(SECRET),
        None,
    )
    .unwrap();
    assert!(auth.token().await.is_err());
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn token_providers_debug_and_errors_carry_no_secret() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        400,
        &serde_json::json!({ "error": BODY_MARKER, "echo": SECRET }),
    ));
    let auth = credentials_against(&server).await;
    let error = auth.token().await.unwrap_err();
    let shown = format!("{error} {error:?} {auth:?}");
    for leaked in [SECRET, BODY_MARKER, "127.0.0.1", "/token", "client_secret"] {
        assert!(!shown.contains(leaked), "{leaked} leaked: {shown}");
    }
    assert!(matches!(error, CloudAuthError::Token(_)));

    let databricks = DatabricksM2mAuth::new(
        public(),
        &Url::parse("https://adb.acme.test").unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
    )
    .unwrap();
    let ibm = IbmIamAuth::new(public(), SecretValue::new(SECRET));
    let shown = format!("{databricks:?} {ibm:?}");
    assert!(!shown.contains(SECRET));
}

#[tokio::test]
async fn concurrent_refresh_is_single_flight() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("token-one", 3600));
    let auth = Arc::new(credentials_against(&server).await);
    let calls: Vec<_> = (0..8)
        .map(|_| {
            let auth = Arc::clone(&auth);
            tokio::spawn(async move { auth.token().await })
        })
        .collect();
    for call in calls {
        assert_eq!(call.await.unwrap().unwrap().expose(), "token-one");
    }
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn token_is_refreshed_inside_the_window_and_not_before() {
    let long = RecordingServer::start().await.unwrap();
    long.queue(token_reply("long", 3600));
    let auth = credentials_against(&long).await;
    auth.token().await.unwrap();
    auth.token().await.unwrap();
    assert_eq!(long.requests().len(), 1);

    let short = RecordingServer::start().await.unwrap();
    short.queue(token_reply("first", 30));
    short.queue(token_reply("second", 3600));
    let auth = credentials_against(&short).await;
    assert_eq!(auth.token().await.unwrap().expose(), "first");
    assert_eq!(auth.token().await.unwrap().expose(), "second");
    assert_eq!(short.requests().len(), 2);
}

#[tokio::test]
async fn failed_refresh_with_a_still_valid_cached_token_serves_the_cache() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("cached", 50));
    server.queue(Reply::json(500, &serde_json::json!({})));
    let auth = credentials_against(&server).await;
    assert_eq!(auth.token().await.unwrap().expose(), "cached");
    assert_eq!(auth.token().await.unwrap().expose(), "cached");
    assert_eq!(server.requests().len(), 2);
}

#[tokio::test]
async fn expired_token_is_never_served() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("short-lived", 1));
    server.queue(Reply::json(500, &serde_json::json!({})));
    let auth = credentials_against(&server).await;
    assert_eq!(auth.token().await.unwrap().expose(), "short-lived");
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert!(auth.token().await.is_err());
}

#[tokio::test]
async fn a_response_without_a_usable_token_is_an_error() {
    for reply in [
        Reply::json(200, &serde_json::json!({ "access_token": "" })),
        Reply::json(200, &serde_json::json!({ "other": 1 })),
        Reply::bytes("application/json", b"not json"),
        Reply::json(302, &serde_json::json!({})),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply);
        assert!(credentials_against(&server).await.token().await.is_err());
    }
}

#[test]
fn ibm_iam_endpoint_is_fixed_not_tenant_controlled() {
    let request = IbmIamAuth::new(public(), SecretValue::new(SECRET))
        .request()
        .unwrap();
    assert_eq!(request.uri(), IBM_IAM_ENDPOINT);
    assert_eq!(
        form(&request),
        BTreeMap::from([
            (
                "grant_type".to_owned(),
                "urn:ibm:params:oauth:grant-type:apikey".to_owned()
            ),
            ("apikey".to_owned(), SECRET.to_owned()),
        ])
    );
}

#[test]
fn databricks_request_uses_the_workspace_host_with_basic_client_auth() {
    let auth = DatabricksM2mAuth::new(
        public(),
        &Url::parse("https://adb.acme.test/ignored/path?x=1").unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
    )
    .unwrap();
    let request = auth.request().unwrap();
    assert_eq!(request.uri(), "https://adb.acme.test/oidc/v1/token");
    let expected = format!("Basic {}", STANDARD.encode(format!("client-1:{SECRET}")));
    assert_eq!(header(&request, "authorization"), Some(expected.as_str()));
    assert_eq!(
        form(&request),
        BTreeMap::from([
            ("grant_type".to_owned(), "client_credentials".to_owned()),
            ("scope".to_owned(), "all-apis".to_owned()),
        ])
    );
}

fn test_key() -> SigningKey {
    SigningKey::from_bytes(&[7u8; 32].into()).unwrap()
}

fn service_account(key: &SigningKey, token_uri: &str) -> SecretValue {
    let pem = key.to_pkcs8_pem(Default::default()).unwrap();
    SecretValue::new(
        serde_json::json!({
            "format_version": "1",
            "project": "proj",
            "name": "svc",
            "private_key_id": "kid-1",
            "private_key": pem.as_str(),
            "token_uri": token_uri,
        })
        .to_string(),
    )
}

#[test]
fn gdch_assertion_is_an_es256_jwt_the_public_key_verifies() {
    let key = test_key();
    let auth = GdchAuth::new(
        public(),
        &service_account(&key, "https://token.acme.test/authenticate"),
        "https://api.acme.test".to_owned(),
    )
    .unwrap();
    let now: Timestamp = "2026-11-10T00:00:00Z".parse().unwrap();
    let request = auth.request(now).unwrap();
    assert_eq!(request.uri(), "https://token.acme.test/authenticate");
    let fields = form(&request);
    assert_eq!(
        fields["grant_type"],
        "urn:ietf:params:oauth:grant-type:token-exchange"
    );
    assert_eq!(fields["audience"], "https://api.acme.test");
    assert_eq!(
        fields["subject_token_type"],
        "urn:k8s:params:oauth:token-type:serviceaccount"
    );

    let jwt = &fields["subject_token"];
    let parts: Vec<&str> = jwt.split('.').collect();
    assert_eq!(parts.len(), 3);
    let decode = |part: &str| -> serde_json::Value {
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
    };
    let header = decode(parts[0]);
    assert_eq!(header["alg"], "ES256");
    assert_eq!(header["kid"], "kid-1");
    let claims = decode(parts[1]);
    assert_eq!(claims["iss"], "system:serviceaccount:proj:svc");
    assert_eq!(claims["sub"], claims["iss"]);
    assert_eq!(claims["aud"], "https://token.acme.test/authenticate");
    assert_eq!(claims["iat"], now.as_second());
    assert_eq!(claims["exp"], now.as_second() + 3600);
    let signature = Signature::from_slice(&URL_SAFE_NO_PAD.decode(parts[2]).unwrap()).unwrap();
    VerifyingKey::from(&key)
        .verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &signature)
        .unwrap();
}

#[test]
fn gdch_refuses_a_malformed_account_without_echoing_it() {
    let key = test_key();
    let good = service_account(&key, "https://token.acme.test/authenticate");
    let broken_key = good.expose().replace("BEGIN PRIVATE KEY", "BEGIN BROKEN");
    for account in [
        SecretValue::new(format!("{{\"private_key\": \"{BODY_MARKER}\"")),
        SecretValue::new(broken_key),
        service_account(&key, "https://127.0.0.1/authenticate"),
    ] {
        let error = GdchAuth::new(public(), &account, "aud".to_owned()).unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(BODY_MARKER) && !shown.contains("PRIVATE KEY"));
    }
    assert!(GdchAuth::new(public(), &good, String::new()).is_err());
}

#[tokio::test]
async fn a_failure_status_is_an_error_even_with_a_token_shaped_body() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        500,
        &serde_json::json!({ "access_token": "looks-valid", "expires_in": 3600 }),
    ));
    assert!(credentials_against(&server).await.token().await.is_err());
}

#[test]
fn gdch_refuses_a_service_account_file_that_names_a_ca_cert_path() {
    let key = test_key();
    let mut account: serde_json::Value = serde_json::from_str(
        service_account(&key, "https://token.acme.test/authenticate").expose(),
    )
    .unwrap();
    assert!(
        GdchAuth::new(
            public(),
            &SecretValue::new(account.to_string()),
            "aud".to_owned()
        )
        .is_ok()
    );
    account["ca_cert_path"] = serde_json::json!("/etc/gdch/ca.pem");
    let error = GdchAuth::new(
        public(),
        &SecretValue::new(account.to_string()),
        "aud".to_owned(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("ca_cert_path"), "{error}");
}

fn identity_file(name: &str, content: &str) -> std::path::PathBuf {
    let dir = std::path::absolute("dist/test_workload_identity").unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

fn anthropic_target(workspace_id: Option<&str>) -> FederationTarget {
    FederationTarget::Anthropic {
        federation_rule_id: "fdrl_1".to_owned(),
        organization_id: "org-uuid-1".to_owned(),
        service_account_id: "svac_1".to_owned(),
        workspace_id: workspace_id.map(str::to_owned),
    }
}

fn openai_target() -> FederationTarget {
    FederationTarget::Openai {
        identity_provider_id: "idp_1".to_owned(),
        service_account_id: "sa_1".to_owned(),
    }
}

fn json_body(request: &http::Request<Bytes>) -> serde_json::Value {
    serde_json::from_slice(request.body()).unwrap()
}

#[tokio::test]
async fn anthropic_exchange_posts_the_jwt_bearer_grant_as_json_to_the_fixed_endpoint() {
    let path = identity_file("anthropic_exchange.jwt", "header.claims.sig\n");
    let auth =
        WorkloadIdentityAuth::new(public(), anthropic_target(Some("wrkspc_1")), path).unwrap();
    let request = auth.request().await.unwrap();
    assert_eq!(request.method(), http::Method::POST);
    assert_eq!(request.uri(), "https://api.anthropic.com/v1/oauth/token");
    assert_eq!(header(&request, "content-type"), Some("application/json"));
    assert!(request.headers().get("authorization").is_none());
    assert_eq!(
        json_body(&request),
        serde_json::json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": "header.claims.sig",
            "federation_rule_id": "fdrl_1",
            "organization_id": "org-uuid-1",
            "service_account_id": "svac_1",
            "workspace_id": "wrkspc_1",
        })
    );

    let path = identity_file("anthropic_no_workspace.jwt", "a.b.c");
    let auth = WorkloadIdentityAuth::new(public(), anthropic_target(None), path).unwrap();
    let body = json_body(&auth.request().await.unwrap());
    assert!(body.get("workspace_id").is_none(), "{body}");
}

#[tokio::test]
async fn openai_exchange_posts_the_token_exchange_grant_as_json_to_the_fixed_endpoint() {
    let path = identity_file("openai_exchange.jwt", "  header.claims.sig  \n");
    let auth = WorkloadIdentityAuth::new(public(), openai_target(), path).unwrap();
    let request = auth.request().await.unwrap();
    assert_eq!(request.method(), http::Method::POST);
    assert_eq!(request.uri(), "https://auth.openai.com/oauth/token");
    assert_eq!(header(&request, "content-type"), Some("application/json"));
    assert_eq!(
        json_body(&request),
        serde_json::json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "subject_token": "header.claims.sig",
            "identity_provider_id": "idp_1",
            "service_account_id": "sa_1",
        })
    );
}

#[tokio::test]
async fn workload_identity_reads_the_token_file_on_every_exchange() {
    let path = identity_file("rotating.jwt", "first.jwt.value");
    let auth = WorkloadIdentityAuth::new(public(), openai_target(), path.clone()).unwrap();
    let first = json_body(&auth.request().await.unwrap());
    assert_eq!(first["subject_token"], "first.jwt.value");
    std::fs::write(&path, "second.jwt.value").unwrap();
    let second = json_body(&auth.request().await.unwrap());
    assert_eq!(second["subject_token"], "second.jwt.value");
}

#[tokio::test]
async fn workload_identity_fails_closed_without_a_usable_token_file() {
    let missing = std::path::absolute("dist/test_workload_identity/never_written.jwt").unwrap();
    if let Err(err) = std::fs::remove_file(&missing) {
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }
    let oversized = "x".repeat(33 * 1024);
    let cases = [
        missing,
        identity_file("empty.jwt", ""),
        identity_file("blank.jwt", " \n\t"),
        identity_file("oversized.jwt", &oversized),
    ];
    for path in cases {
        let auth = WorkloadIdentityAuth::new(public(), openai_target(), path.clone()).unwrap();
        let error = auth.request().await.unwrap_err();
        assert!(matches!(error, CloudAuthError::Token(_)));
        assert!(!format!("{error} {error:?}").contains(path.to_str().unwrap()));
        assert!(auth.token().await.is_err());
    }
}

#[test]
fn workload_identity_refuses_an_incomplete_target_or_a_relative_token_file() {
    let absolute = std::path::absolute("dist/test_workload_identity/shape.jwt").unwrap();
    assert!(
        WorkloadIdentityAuth::new(
            public(),
            openai_target(),
            std::path::PathBuf::from("relative/token")
        )
        .is_err()
    );
    let incomplete = [
        FederationTarget::Openai {
            identity_provider_id: " ".to_owned(),
            service_account_id: "sa_1".to_owned(),
        },
        FederationTarget::Openai {
            identity_provider_id: "idp_1".to_owned(),
            service_account_id: String::new(),
        },
        FederationTarget::Anthropic {
            federation_rule_id: String::new(),
            organization_id: "o".to_owned(),
            service_account_id: "s".to_owned(),
            workspace_id: None,
        },
        FederationTarget::Anthropic {
            federation_rule_id: "f".to_owned(),
            organization_id: String::new(),
            service_account_id: "s".to_owned(),
            workspace_id: None,
        },
        FederationTarget::Anthropic {
            federation_rule_id: "f".to_owned(),
            organization_id: "o".to_owned(),
            service_account_id: String::new(),
            workspace_id: None,
        },
    ];
    for target in incomplete {
        assert!(WorkloadIdentityAuth::new(public(), target, absolute.clone()).is_err());
    }
}

#[tokio::test]
async fn workload_identity_debug_carries_no_jwt() {
    let jwt = "eyJhbGciOiJSUzI1NiJ9.JWTMARKER.sig";
    let path = identity_file("secret.jwt", jwt);
    let auth = WorkloadIdentityAuth::new(public(), anthropic_target(None), path).unwrap();
    assert!(!format!("{auth:?}").contains("JWTMARKER"));
}

#[tokio::test]
async fn a_gdch_identity_is_shared_per_account_and_audience_so_its_token_is_fetched_once() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("gdch-token", 3600));
    let account = service_account(&test_key(), &format!("{}/authenticate", server.base_url()));
    let identities = CloudIdentities::new();
    let egress = local();
    let first = identities
        .gdch(&egress, &account, "https://api.acme.test")
        .unwrap();
    let again = identities
        .gdch(&egress, &account, "https://api.acme.test")
        .unwrap();
    let other_audience = identities
        .gdch(&egress, &account, "https://other.acme.test")
        .unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    assert!(!Arc::ptr_eq(&first, &other_audience));
    assert_eq!(first.token().await.unwrap().expose(), "gdch-token");
    assert_eq!(again.token().await.unwrap().expose(), "gdch-token");
    assert_eq!(server.requests().len(), 1);
    assert!(
        identities
            .gdch(&egress, &SecretValue::new("{}"), "https://api.acme.test")
            .is_err()
    );
}

#[test]
fn a_databricks_token_serves_only_the_workspace_it_is_minted_for() {
    let host = Url::parse("https://adb-1.acme.test").unwrap();
    let auth = CloudIdentities::new()
        .databricks_m2m(&public(), &host, "client-1", &SecretValue::new(SECRET))
        .unwrap();
    for (base, serves) in [
        ("https://adb-1.acme.test/serving-endpoints", true),
        ("https://adb-1.acme.test:443/serving-endpoints/", true),
        ("https://adb-2.acme.test/serving-endpoints", false),
        ("http://adb-1.acme.test/serving-endpoints", false),
        ("https://adb-1.acme.test:8443/serving-endpoints", false),
        ("https://adb-1.acme.test.evil.test/serving-endpoints", false),
    ] {
        assert_eq!(auth.serves(&Url::parse(base).unwrap()), serves, "{base}");
    }
}

#[tokio::test]
async fn an_oauth_client_identity_is_shared_per_endpoint_client_secret_and_scope() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(token_reply("client-token", 3600));
    let endpoint = Url::parse(&format!("{}/oauth/token", server.base_url())).unwrap();
    let identities = CloudIdentities::new();
    let egress = local();
    let secret = SecretValue::new(SECRET);
    let make = |client: &str, secret: &SecretValue, scope: Option<&str>| {
        identities
            .client_credentials(&egress, &endpoint, client, secret, scope)
            .unwrap()
    };
    let first = make("client-1", &secret, Some("read"));
    let again = make("client-1", &secret, Some("read"));
    assert!(Arc::ptr_eq(&first, &again));
    assert!(!Arc::ptr_eq(
        &first,
        &make("client-2", &secret, Some("read"))
    ));
    assert!(!Arc::ptr_eq(&first, &make("client-1", &secret, None)));
    assert!(!Arc::ptr_eq(
        &first,
        &make("client-1", &SecretValue::new("another"), Some("read"))
    ));
    assert_eq!(first.token().await.unwrap().expose(), "client-token");
    assert_eq!(again.token().await.unwrap().expose(), "client-token");
    assert_eq!(server.requests().len(), 1);
}

fn gigachat_against(server: &RecordingServer, scope: Option<&str>) -> GigaChatAuth {
    GigaChatAuth::new(
        local(),
        Url::parse(&format!("{}/api/v2/oauth", server.base_url())).unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
        scope.map(str::to_owned),
    )
    .unwrap()
}

fn is_uuid(value: &str) -> bool {
    let groups: Vec<&str> = value.split('-').collect();
    groups.iter().map(|group| group.len()).eq([8, 4, 4, 4, 12])
        && value.chars().all(|c| c == '-' || c.is_ascii_hexdigit())
}

#[test]
fn gigachat_request_uses_basic_client_auth_a_fresh_rquid_and_only_the_scope() {
    let auth = GigaChatAuth::new(
        public(),
        Url::parse("https://ngw.acme.test:9443/api/v2/oauth").unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
        None,
    )
    .unwrap();
    let request = auth.request().unwrap();
    assert_eq!(
        request.uri().to_string(),
        "https://ngw.acme.test:9443/api/v2/oauth"
    );
    let basic = STANDARD.encode(format!("client-1:{SECRET}"));
    assert_eq!(
        header(&request, "authorization"),
        Some(format!("Basic {basic}").as_str())
    );
    assert_eq!(
        header(&request, "content-type"),
        Some("application/x-www-form-urlencoded")
    );
    assert_eq!(
        form(&request),
        BTreeMap::from([("scope".to_owned(), "GIGACHAT_API_PERS".to_owned())])
    );
    let first = header(&request, "rquid").unwrap().to_owned();
    assert!(is_uuid(&first), "{first}");
    let second = auth.request().unwrap();
    assert_ne!(header(&second, "rquid").unwrap(), first);

    let corp = GigaChatAuth::new(
        public(),
        Url::parse("https://ngw.acme.test/api/v2/oauth").unwrap(),
        "client-1".to_owned(),
        SecretValue::new(SECRET),
        Some("GIGACHAT_API_CORP".to_owned()),
    )
    .unwrap();
    assert_eq!(
        form(&corp.request().unwrap())
            .get("scope")
            .map(String::as_str),
        Some("GIGACHAT_API_CORP")
    );
    assert!(!format!("{auth:?}").contains(SECRET));
}

#[tokio::test]
async fn gigachat_token_is_kept_until_the_millisecond_expiry_the_answer_names() {
    let now_ms = Timestamp::now().as_millisecond();
    for (case, body) in [
        (
            "access_token",
            serde_json::json!({"access_token": "t1", "expires_at": now_ms + 3_600_000}),
        ),
        (
            "tok",
            serde_json::json!({"tok": "t1", "exp": now_ms + 3_600_000}),
        ),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(200, &body));
        let auth = gigachat_against(&server, None);
        assert_eq!(auth.token().await.unwrap().expose(), "t1", "{case}");
        assert_eq!(auth.token().await.unwrap().expose(), "t1", "{case}");
        assert_eq!(server.requests().len(), 1, "{case}");
        assert!(header_of(&server, "rquid").is_some_and(|id| is_uuid(&id)));
    }

    let short = RecordingServer::start().await.unwrap();
    short.queue(Reply::json(
        200,
        &serde_json::json!({"access_token": "first", "expires_at": now_ms + 30_000}),
    ));
    short.queue(Reply::json(
        200,
        &serde_json::json!({"access_token": "second", "expires_at": now_ms + 3_600_000}),
    ));
    let auth = gigachat_against(&short, None);
    assert_eq!(auth.token().await.unwrap().expose(), "first");
    assert_eq!(auth.token().await.unwrap().expose(), "second");
    assert_eq!(short.requests().len(), 2);
}

fn header_of(server: &RecordingServer, name: &str) -> Option<String> {
    server.requests()[0].header(name).map(str::to_owned)
}

#[tokio::test]
async fn gigachat_refuses_an_expired_or_unusable_token_answer() {
    let now_ms = Timestamp::now().as_millisecond();
    for body in [
        serde_json::json!({"access_token": "t", "expires_at": now_ms - 1000}),
        serde_json::json!({"access_token": "", "expires_at": now_ms + 3_600_000}),
        serde_json::json!({"expires_at": now_ms + 3_600_000}),
        serde_json::json!({"access_token": "t", "expires_at": "soon"}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(200, &body));
        let error = gigachat_against(&server, None).token().await.unwrap_err();
        assert!(matches!(error, CloudAuthError::Token(_)), "{body}");
        assert!(!error.to_string().contains("expires_at"));
    }
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        401,
        &serde_json::json!({"access_token": "t", "expires_at": now_ms + 3_600_000}),
    ));
    assert!(gigachat_against(&server, None).token().await.is_err());
}

#[test]
fn a_gigachat_identity_is_shared_per_endpoint_client_secret_scope_and_trust_roots() {
    let endpoint = Url::parse("https://ngw.acme.test:9443/api/v2/oauth").unwrap();
    let identities = CloudIdentities::new();
    let egress = public();
    let secret = SecretValue::new(SECRET);
    let make = |client: &str, scope: Option<&str>, ca_pem: Option<&str>| {
        identities
            .gigachat(&egress, &endpoint, client, &secret, scope, ca_pem)
            .unwrap()
    };
    let first = make("client-1", Some("read"), Some("root-a"));
    assert!(Arc::ptr_eq(
        &first,
        &make("client-1", Some("read"), Some("root-a"))
    ));
    assert!(!Arc::ptr_eq(
        &first,
        &make("client-2", Some("read"), Some("root-a"))
    ));
    assert!(!Arc::ptr_eq(
        &first,
        &make("client-1", None, Some("root-a"))
    ));
    assert!(!Arc::ptr_eq(
        &first,
        &make("client-1", Some("read"), Some("root-b"))
    ));
    assert!(!Arc::ptr_eq(&first, &make("client-1", Some("read"), None)));
}
