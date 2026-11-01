//! Cloud secret backends (Task 16).
//!
//! Non-live tests exchange real HTTP with a loopback server through `infra-http`; the server
//! answers with the response shapes documented by each vendor:
//! - AWS Secrets Manager `GetSecretValue`:
//!   https://docs.aws.amazon.com/secretsmanager/latest/apireference/API_GetSecretValue.html
//! - AWS KMS `Decrypt`: https://docs.aws.amazon.com/kms/latest/APIReference/API_Decrypt.html
//! - GCP Secret Manager `versions.access`:
//!   https://cloud.google.com/secret-manager/docs/reference/rest/v1/projects.secrets.versions/access
//! - GCP KMS `decrypt`:
//!   https://cloud.google.com/kms/docs/reference/rest/v1/projects.locations.keyRings.cryptoKeys/decrypt
//! - Azure Key Vault `Get Secret`:
//!   https://learn.microsoft.com/en-us/rest/api/keyvault/secrets/get-secret/get-secret
//!
//! Live tests call the real services and are gated by `live::require` (D2, D31). Their
//! assertions never print secret values.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::HeaderMap;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_secrets::backends::{Transport, aws_kms, aws_sm, azure_kv, gcp_kms, gcp_sm};
use litellm_infra_secrets::{
    AwsSecretsConfig, AzureSecretsConfig, BackendOverrides, GcpSecretsConfig, Resolver,
    SecretsConfig,
};
use litellm_ports::secrets::{SecretError, SecretResolver};
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;
use url::Url;

use crate::infra_cloud_auth::{suite_auth, suite_time};

const REGION: &str = "us-east-1";
/// RFC 3720 B.4 check value: CRC-32C("123456789") = 0xE3069283.
const RFC3720_INPUT: &str = "123456789";
const RFC3720_INPUT_B64: &str = "MTIzNDU2Nzg5";
const RFC3720_CRC: &str = "3808858755";

// ---- loopback server answering with documented response shapes ----

#[derive(Clone)]
pub(super) struct Recorded {
    pub(super) method: String,
    pub(super) path_and_query: String,
    pub(super) headers: HeaderMap,
    pub(super) body: Bytes,
}

pub(super) struct Canned {
    status: u16,
    body: String,
}

pub(super) fn canned(status: u16, body: &str) -> Canned {
    Canned {
        status,
        body: body.to_owned(),
    }
}

type Responder = Box<dyn Fn(&Recorded) -> Canned + Send + Sync>;

struct Shared {
    hits: Mutex<Vec<Recorded>>,
    responder: Responder,
}

pub(super) struct Server {
    port: u16,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handle(State(shared): State<Arc<Shared>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let body = axum::body::to_bytes(body, 1 << 20).await.unwrap();
    let recorded = Recorded {
        method: parts.method.to_string(),
        path_and_query: parts
            .uri
            .path_and_query()
            .map(ToString::to_string)
            .unwrap_or_default(),
        headers: parts.headers,
        body,
    };
    let answer = (shared.responder)(&recorded);
    shared
        .hits
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(recorded);
    Response::builder()
        .status(answer.status)
        .header("content-type", "application/json")
        .body(Body::from(answer.body))
        .unwrap()
}

impl Server {
    pub(super) async fn start(
        responder: impl Fn(&Recorded) -> Canned + Send + Sync + 'static,
    ) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let shared = Arc::new(Shared {
            hits: Mutex::new(Vec::new()),
            responder: Box::new(responder),
        });
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("secrets fixture stopped: {err}");
            }
        });
        Self { port, shared, task }
    }

    pub(super) fn url(&self) -> Url {
        Url::parse(&format!("http://127.0.0.1:{}/", self.port)).unwrap()
    }

    pub(super) fn hits(&self) -> Vec<Recorded> {
        self.shared
            .hits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(super) fn only_hit(&self) -> Recorded {
        let hits = self.hits();
        assert_eq!(hits.len(), 1);
        hits[0].clone()
    }
}

pub(super) fn loopback_policy() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

pub(super) fn http_clients() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

fn transport() -> Transport {
    Transport::new(http_clients(), loopback_policy())
}

pub(super) fn header(rec: &Recorded, name: &str) -> String {
    rec.headers
        .get(name)
        .unwrap_or_else(|| panic!("missing header {name}"))
        .to_str()
        .unwrap()
        .to_owned()
}

fn b64(s: &str) -> String {
    STANDARD.encode(s)
}

fn token() -> SecretValue {
    SecretValue::new("ya29.fixture-token")
}

// ---- AWS Secrets Manager ----

const AWS_SM_STRING: &str = r#"{"ARN":"arn:aws:secretsmanager:us-east-1:123456789012:secret:MyTestSecret-a1b2c3","CreatedDate":1.523477145713E9,"Name":"MyTestSecret","SecretString":"{\"username\":\"app\",\"password\":\"p@ss\",\"port\":5432}","VersionId":"EXAMPLE1-90ab-cdef-fedc-ba987EXAMPLE","VersionStages":["AWSCURRENT"]}"#;
const AWS_SM_NOT_FOUND: &str = r#"{"__type":"ResourceNotFoundException","Message":"Secrets Manager can't find the specified secret."}"#;
const AWS_SM_DENIED: &str = r#"{"__type":"AccessDeniedException","Message":"User: arn:aws:iam::123456789012:user/x is not authorized to perform: secretsmanager:GetSecretValue"}"#;

fn aws_sm_plain(value: &str) -> String {
    format!(
        r#"{{"Name":"n","SecretString":{}}}"#,
        serde_json::json!(value)
    )
}

async fn aws_sm_read(
    server: &Server,
    json_key: Option<&str>,
    stage: Option<&str>,
) -> Result<SecretValue, SecretError> {
    let auth = suite_auth(REGION, None);
    aws_sm::read(
        &transport(),
        &auth,
        &server.url(),
        REGION,
        "prod/db",
        json_key,
        stage,
    )
    .await
}

#[tokio::test]
async fn aws_sm_request_is_signed_for_secretsmanager() {
    let auth = suite_auth(REGION, None);
    let endpoint = aws_sm::default_endpoint(REGION).unwrap();
    assert_eq!(
        endpoint.as_str(),
        "https://secretsmanager.us-east-1.amazonaws.com/"
    );
    let req = aws_sm::build_request(&auth, &endpoint, REGION, "my/secret", None, suite_time())
        .await
        .unwrap();
    assert_eq!(req.method(), http::Method::POST);
    assert_eq!(
        req.headers()["x-amz-target"],
        "secretsmanager.GetSecretValue"
    );
    assert_eq!(req.headers()["content-type"], "application/x-amz-json-1.1");
    let authorization = req.headers()["authorization"].to_str().unwrap();
    assert!(
        authorization
            .contains("Credential=AKIDEXAMPLE/20150830/us-east-1/secretsmanager/aws4_request"),
        "{authorization}"
    );
    assert!(authorization.contains("x-amz-target"), "{authorization}");
    let body: serde_json::Value = serde_json::from_slice(req.body()).unwrap();
    assert_eq!(body, serde_json::json!({"SecretId": "my/secret"}));

    let staged = aws_sm::build_request(
        &auth,
        &endpoint,
        REGION,
        "my/secret",
        Some("AWSPREVIOUS"),
        suite_time(),
    )
    .await
    .unwrap();
    let body: serde_json::Value = serde_json::from_slice(staged.body()).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"SecretId": "my/secret", "VersionStage": "AWSPREVIOUS"})
    );
}

#[test]
fn aws_default_endpoints_follow_the_partition() {
    assert_eq!(
        aws_kms::default_endpoint("eu-west-1").unwrap().as_str(),
        "https://kms.eu-west-1.amazonaws.com/"
    );
    assert_eq!(
        aws_sm::default_endpoint("cn-north-1").unwrap().as_str(),
        "https://secretsmanager.cn-north-1.amazonaws.com.cn/"
    );
}

#[tokio::test]
async fn aws_sm_reads_secret_string_over_a_real_exchange() {
    let server = Server::start(|_| canned(200, AWS_SM_STRING)).await;
    let value = aws_sm_read(&server, None, Some("AWSCURRENT"))
        .await
        .unwrap();
    assert!(value.expose().contains("\"username\":\"app\""));
    let hit = server.only_hit();
    assert_eq!(hit.method, "POST");
    assert_eq!(
        header(&hit, "x-amz-target"),
        "secretsmanager.GetSecretValue"
    );
    assert!(header(&hit, "authorization").contains("/us-east-1/secretsmanager/aws4_request"));
    let body: serde_json::Value = serde_json::from_slice(&hit.body).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"SecretId": "prod/db", "VersionStage": "AWSCURRENT"})
    );
}

#[tokio::test]
async fn aws_sm_json_key_extracts_string_members_only() {
    let server = Server::start(|_| canned(200, AWS_SM_STRING)).await;
    let value = aws_sm_read(&server, Some("password"), None).await.unwrap();
    assert!(value.expose() == "p@ss");
    // `port` is a JSON number, not a string.
    assert!(matches!(
        aws_sm_read(&server, Some("port"), None).await,
        Err(SecretError::Malformed(_))
    ));
    assert_eq!(
        aws_sm_read(&server, Some("absent"), None)
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
}

#[tokio::test]
async fn aws_sm_secret_string_that_is_not_json_is_malformed_with_json_key() {
    let server = Server::start(|_| canned(200, &aws_sm_plain("not json"))).await;
    assert!(matches!(
        aws_sm_read(&server, Some("k"), None).await,
        Err(SecretError::Malformed(_))
    ));
    // Without a json key the raw string is the value.
    assert!(aws_sm_read(&server, None, None).await.unwrap().expose() == "not json");
}

#[tokio::test]
async fn aws_sm_secret_binary_is_base64_decoded_to_utf8() {
    let body = format!(
        r#"{{"Name":"n","SecretBinary":"{}"}}"#,
        b64("binary-secret")
    );
    let server = Server::start(move |_| canned(200, &body)).await;
    assert!(aws_sm_read(&server, None, None).await.unwrap().expose() == "binary-secret");

    let not_utf8 = format!(
        r#"{{"Name":"n","SecretBinary":"{}"}}"#,
        STANDARD.encode([0x66, 0xff, 0xfe])
    );
    let server = Server::start(move |_| canned(200, &not_utf8)).await;
    assert!(matches!(
        aws_sm_read(&server, None, None).await,
        Err(SecretError::Malformed(_))
    ));
}

#[tokio::test]
async fn aws_sm_neither_string_nor_binary_is_malformed() {
    let server = Server::start(|_| canned(200, r#"{"Name":"n","VersionId":"v"}"#)).await;
    assert!(matches!(
        aws_sm_read(&server, None, None).await,
        Err(SecretError::Malformed(_))
    ));
}

#[tokio::test]
async fn aws_sm_error_types_map_to_not_found_and_denied() {
    let server = Server::start(|_| canned(400, AWS_SM_NOT_FOUND)).await;
    assert_eq!(
        aws_sm_read(&server, None, None).await.unwrap_err(),
        SecretError::NotFound
    );
    let server = Server::start(|_| canned(400, AWS_SM_DENIED)).await;
    assert_eq!(
        aws_sm_read(&server, None, None).await.unwrap_err(),
        SecretError::Denied
    );
    let server = Server::start(|_| canned(500, r#"{"__type":"InternalServiceError"}"#)).await;
    assert!(matches!(
        aws_sm_read(&server, None, None).await,
        Err(SecretError::Transport(_))
    ));
}

// ---- AWS KMS ----

#[tokio::test]
async fn aws_kms_decrypts_over_a_real_exchange() {
    let reply = format!(
        r#"{{"EncryptionAlgorithm":"SYMMETRIC_DEFAULT","KeyId":"arn:aws:kms:us-west-2:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab","Plaintext":"{}"}}"#,
        b64("kms-plain")
    );
    let server = Server::start(move |_| canned(200, &reply)).await;
    let auth = suite_auth(REGION, None);
    let value = aws_kms::read(&transport(), &auth, &server.url(), REGION, "Q0lQSEVS")
        .await
        .unwrap();
    assert!(value.expose() == "kms-plain");
    let hit = server.only_hit();
    assert_eq!(header(&hit, "x-amz-target"), "TrentService.Decrypt");
    assert!(header(&hit, "authorization").contains("/us-east-1/kms/aws4_request"));
    let body: serde_json::Value = serde_json::from_slice(&hit.body).unwrap();
    assert_eq!(body, serde_json::json!({"CiphertextBlob": "Q0lQSEVS"}));
}

#[tokio::test]
async fn aws_kms_errors_map_to_fixed_classes() {
    let auth = suite_auth(REGION, None);
    let denied = Server::start(|_| {
        canned(
            400,
            r#"{"__type":"AccessDeniedException","message":"not authorized to perform kms:Decrypt"}"#,
        )
    })
    .await;
    let err = aws_kms::read(&transport(), &auth, &denied.url(), REGION, "Q0lQSEVS")
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::Denied);
    let bad = Server::start(|_| {
        canned(
            400,
            r#"{"__type":"InvalidCiphertextException","message":"x"}"#,
        )
    })
    .await;
    let err = aws_kms::read(&transport(), &auth, &bad.url(), REGION, "Q0lQSEVS")
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Malformed(_)), "{err:?}");
}

// ---- GCP Secret Manager ----

fn gcp_sm_body(data_b64: &str, crc: Option<&str>) -> String {
    let crc = crc.map_or(String::new(), |c| format!(r#","dataCrc32c":"{c}""#));
    format!(
        r#"{{"name":"projects/123/secrets/s/versions/1","payload":{{"data":"{data_b64}"{crc}}}}}"#
    )
}

#[test]
fn gcp_crc_is_verified_with_the_rfc3720_vector() {
    let ok = gcp_sm_body(RFC3720_INPUT_B64, Some(RFC3720_CRC));
    let value = gcp_sm::decode_access_response(ok.as_bytes()).unwrap();
    assert!(value.expose() == RFC3720_INPUT);

    let bad = gcp_sm_body(RFC3720_INPUT_B64, Some("3808858754"));
    assert!(matches!(
        gcp_sm::decode_access_response(bad.as_bytes()),
        Err(SecretError::Integrity(_))
    ));

    let none = gcp_sm_body(RFC3720_INPUT_B64, None);
    let value = gcp_sm::decode_access_response(none.as_bytes()).unwrap();
    assert!(value.expose() == RFC3720_INPUT);

    // The documented JSON shape of the exact vector from the plan.
    let plan = r#"{"name":"projects/p/secrets/s/versions/1","payload":{"data":"MTIzNDU2Nzg5","dataCrc32c":"3808858755"}}"#;
    assert!(
        gcp_sm::decode_access_response(plan.as_bytes())
            .unwrap()
            .expose()
            == RFC3720_INPUT
    );
}

#[test]
fn gcp_sm_unreadable_crc_or_payload_fails_closed() {
    let bad_crc = gcp_sm_body(RFC3720_INPUT_B64, Some("not-a-number"));
    assert!(matches!(
        gcp_sm::decode_access_response(bad_crc.as_bytes()),
        Err(SecretError::Integrity(_))
    ));
    assert!(matches!(
        gcp_sm::decode_access_response(br#"{"name":"x"}"#),
        Err(SecretError::Malformed(_))
    ));
    assert!(matches!(
        gcp_sm::decode_access_response(b"<html>"),
        Err(SecretError::Malformed(_))
    ));
}

#[tokio::test]
async fn gcp_sm_reads_over_a_real_exchange_with_bearer_auth() {
    let reply = gcp_sm_body(RFC3720_INPUT_B64, Some(RFC3720_CRC));
    let server = Server::start(move |_| canned(200, &reply)).await;
    let value = gcp_sm::read(&transport(), &server.url(), &token(), "p1", "s1", None)
        .await
        .unwrap();
    assert!(value.expose() == RFC3720_INPUT);
    let hit = server.only_hit();
    assert_eq!(hit.method, "GET");
    assert_eq!(
        hit.path_and_query,
        "/v1/projects/p1/secrets/s1/versions/latest:access"
    );
    assert_eq!(header(&hit, "authorization"), "Bearer ya29.fixture-token");

    let versioned = gcp_sm::read(&transport(), &server.url(), &token(), "p1", "s1", Some("7"))
        .await
        .unwrap();
    assert!(versioned.expose() == RFC3720_INPUT);
    assert_eq!(
        server.hits()[1].path_and_query,
        "/v1/projects/p1/secrets/s1/versions/7:access"
    );
}

#[tokio::test]
async fn gcp_sm_crc_mismatch_over_the_wire_is_integrity() {
    let reply = gcp_sm_body(RFC3720_INPUT_B64, Some("3808858754"));
    let server = Server::start(move |_| canned(200, &reply)).await;
    assert!(matches!(
        gcp_sm::read(&transport(), &server.url(), &token(), "p1", "s1", None).await,
        Err(SecretError::Integrity(_))
    ));
}

#[tokio::test]
async fn gcp_sm_status_codes_map_to_not_found_and_denied() {
    let server = Server::start(|_| {
        canned(
            404,
            r#"{"error":{"code":404,"message":"Secret [projects/1/secrets/s] not found or has no versions.","status":"NOT_FOUND"}}"#,
        )
    })
    .await;
    assert_eq!(
        gcp_sm::read(&transport(), &server.url(), &token(), "p1", "s1", None)
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
    let server = Server::start(|_| {
        canned(
            403,
            r#"{"error":{"code":403,"message":"Permission 'secretmanager.versions.access' denied","status":"PERMISSION_DENIED"}}"#,
        )
    })
    .await;
    assert_eq!(
        gcp_sm::read(&transport(), &server.url(), &token(), "p1", "s1", None)
            .await
            .unwrap_err(),
        SecretError::Denied
    );
}

#[test]
fn gcp_and_azure_reject_path_traversal_before_any_request() {
    let endpoint = Url::parse("http://127.0.0.1:9/").unwrap();
    for bad in ["..", ".", "", "a\u{7f}b"] {
        assert!(
            matches!(
                gcp_sm::request(&endpoint, bad, "s", None, &token()),
                Err(SecretError::Malformed(_))
            ),
            "project {bad:?}"
        );
        assert!(
            matches!(
                gcp_sm::request(&endpoint, "p", "s", Some(bad), &token()),
                Err(SecretError::Malformed(_))
            ),
            "version {bad:?}"
        );
        assert!(
            matches!(
                azure_kv::request(&endpoint, bad, None, &token()),
                Err(SecretError::Malformed(_))
            ),
            "name {bad:?}"
        );
    }
    assert!(matches!(
        gcp_kms::request(
            &endpoint,
            "projects/p/locations/../keyRings/r/cryptoKeys/k",
            "Q0lQSEVS",
            &token()
        ),
        Err(SecretError::Malformed(_))
    ));
    for vault in ["", "a.b", "evil.example.com/x", "a_b", "-"] {
        assert!(
            matches!(
                azure_kv::vault_endpoint(vault),
                Err(SecretError::Malformed(_))
            ),
            "vault {vault:?}"
        );
    }
    assert_eq!(
        azure_kv::vault_endpoint("my-vault").unwrap().as_str(),
        "https://my-vault.vault.azure.net/"
    );
}

// ---- GCP KMS ----

#[tokio::test]
async fn gcp_kms_decrypts_over_a_real_exchange() {
    let reply = format!(
        r#"{{"plaintext":"{RFC3720_INPUT_B64}","plaintextCrc32c":"{RFC3720_CRC}","usedPrimary":true,"protectionLevel":"SOFTWARE"}}"#
    );
    let server = Server::start(move |_| canned(200, &reply)).await;
    let key = "projects/p/locations/global/keyRings/r/cryptoKeys/k";
    let value = gcp_kms::read(&transport(), &server.url(), &token(), key, "Q0lQSEVS")
        .await
        .unwrap();
    assert!(value.expose() == RFC3720_INPUT);
    let hit = server.only_hit();
    assert_eq!(hit.method, "POST");
    assert_eq!(
        hit.path_and_query,
        "/v1/projects/p/locations/global/keyRings/r/cryptoKeys/k:decrypt"
    );
    assert_eq!(header(&hit, "authorization"), "Bearer ya29.fixture-token");
    let body: serde_json::Value = serde_json::from_slice(&hit.body).unwrap();
    assert_eq!(body, serde_json::json!({"ciphertext": "Q0lQSEVS"}));
}

#[tokio::test]
async fn gcp_kms_plaintext_crc_mismatch_is_integrity() {
    let reply = format!(r#"{{"plaintext":"{RFC3720_INPUT_B64}","plaintextCrc32c":"1"}}"#);
    let server = Server::start(move |_| canned(200, &reply)).await;
    let key = "projects/p/locations/global/keyRings/r/cryptoKeys/k";
    assert!(matches!(
        gcp_kms::read(&transport(), &server.url(), &token(), key, "Q0lQSEVS").await,
        Err(SecretError::Integrity(_))
    ));
}

// ---- Azure Key Vault ----

#[tokio::test]
async fn azure_kv_reads_over_a_real_exchange_with_bearer_auth() {
    let reply = r#"{"value":"s3cret","id":"https://myvault.vault.azure.net/secrets/mysecret/7c2204c6093c4d859bc5b9eff8f29050","attributes":{"enabled":true,"created":1493938410,"updated":1493938410,"recoveryLevel":"Recoverable+Purgeable"}}"#;
    let server = Server::start(move |_| canned(200, reply)).await;
    let value = azure_kv::read(&transport(), &server.url(), &token(), "mysecret", None)
        .await
        .unwrap();
    assert!(value.expose() == "s3cret");
    let hit = server.only_hit();
    assert_eq!(hit.method, "GET");
    assert_eq!(hit.path_and_query, "/secrets/mysecret?api-version=7.4");
    assert_eq!(header(&hit, "authorization"), "Bearer ya29.fixture-token");

    azure_kv::read(
        &transport(),
        &server.url(),
        &token(),
        "mysecret",
        Some("abc123"),
    )
    .await
    .unwrap();
    assert_eq!(
        server.hits()[1].path_and_query,
        "/secrets/mysecret/abc123?api-version=7.4"
    );
}

#[tokio::test]
async fn azure_kv_status_codes_map_to_not_found_and_denied() {
    let server = Server::start(|_| {
        canned(
            404,
            r#"{"error":{"code":"SecretNotFound","message":"A secret with (name/id) x was not found in this key vault."}}"#,
        )
    })
    .await;
    assert_eq!(
        azure_kv::read(&transport(), &server.url(), &token(), "x", None)
            .await
            .unwrap_err(),
        SecretError::NotFound
    );
    let server = Server::start(|_| {
        canned(
            403,
            r#"{"error":{"code":"Forbidden","message":"The user, group or application does not have secrets get permission"}}"#,
        )
    })
    .await;
    assert_eq!(
        azure_kv::read(&transport(), &server.url(), &token(), "x", None)
            .await
            .unwrap_err(),
        SecretError::Denied
    );
    let server = Server::start(|_| canned(200, r#"{"id":"x"}"#)).await;
    assert!(matches!(
        azure_kv::read(&transport(), &server.url(), &token(), "x", None).await,
        Err(SecretError::Malformed(_))
    ));
}

#[tokio::test]
async fn azure_endpoint_override_applies_only_to_its_own_vault() {
    let server = Server::start(|_| canned(200, r#"{"value":"v"}"#)).await;
    let overrides = std::collections::BTreeMap::from([("vaulta".to_owned(), server.url())]);
    let a = azure_kv::base_url(&overrides, "vaulta").unwrap();
    assert_eq!(a, server.url());
    let b = azure_kv::base_url(&overrides, "vaultb").unwrap();
    assert_eq!(b.as_str(), "https://vaultb.vault.azure.net/");
    // The unrelated vault is never routed to the overridden server.
    azure_kv::read(&transport(), &a, &token(), "n", None)
        .await
        .unwrap();
    assert_eq!(server.hits().len(), 1);
    // Under the public-only policy the loopback override is refused before connecting.
    let fixture = HttpFixture::start(None).await.unwrap();
    let overrides = std::collections::BTreeMap::from([(
        "vaulta".to_owned(),
        Url::parse(&format!("http://127.0.0.1:{}/", fixture.port())).unwrap(),
    )]);
    let strict = Transport::new(http_clients(), UrlPolicy::public_only());
    let base = azure_kv::base_url(&overrides, "vaulta").unwrap();
    let err = azure_kv::read(&strict, &base, &token(), "n", None)
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
    assert_eq!(fixture.connections(), 0);
}

// ---- policy ----

#[tokio::test]
async fn public_only_policy_refuses_loopback_endpoints_before_connecting() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let endpoint = Url::parse(&format!("http://127.0.0.1:{}/", fixture.port())).unwrap();
    let strict = Transport::new(http_clients(), UrlPolicy::public_only());
    let auth = suite_auth(REGION, None);
    let err = aws_sm::read(&strict, &auth, &endpoint, REGION, "id", None, None)
        .await
        .unwrap_err();
    let SecretError::Transport(detail) = &err else {
        panic!("expected Transport, got {err:?}");
    };
    assert!(detail.contains("aws-sm"), "{detail}");
    assert!(!detail.contains("127.0.0.1"), "{detail}");
    assert!(!format!("{err} {err:?}").contains("127.0.0.1"));
    let err = gcp_sm::read(&strict, &endpoint, &token(), "p", "s", None)
        .await
        .unwrap_err();
    assert!(matches!(err, SecretError::Transport(_)), "{err:?}");
    assert_eq!(
        fixture.connections(),
        0,
        "no connection may reach the listener"
    );
}

#[tokio::test]
async fn errors_never_echo_the_request_url_or_response_body() {
    let leak = "TOP-SECRET-BODY-MARKER";
    let body = format!(r#"{{"__type":"InternalServiceError","Message":"{leak}"}}"#);
    let server = Server::start(move |_| canned(500, &body)).await;
    let err = aws_sm_read(&server, None, None).await.unwrap_err();
    let shown = format!("{err} {err:?}");
    assert!(
        !shown.contains(leak) && !shown.contains("127.0.0.1"),
        "{shown}"
    );
    let SecretError::Transport(detail) = &err else {
        panic!("expected Transport, got {err:?}");
    };
    assert!(
        !detail.contains(leak) && !detail.contains("127.0.0.1"),
        "{detail}"
    );
}

// ---- resolver ----

fn secrets_config(aws: bool) -> SecretsConfig {
    SecretsConfig {
        cache_ttl: Duration::from_secs(300),
        aws: aws.then(|| AwsSecretsConfig {
            region: REGION.to_owned(),
            role_arn: None,
            external_id: None,
        }),
        gcp: None,
        azure: None,
        vault: None,
        cyberark: None,
    }
}

fn aws_resolver(server: &Server) -> Resolver {
    Resolver::with_overrides(
        secrets_config(true),
        http_clients(),
        BackendOverrides {
            policy: loopback_policy(),
            aws_sm_endpoint: Some(server.url()),
            aws_kms_endpoint: Some(server.url()),
            aws_auth: Some(Arc::new(suite_auth(REGION, None))),
            ..BackendOverrides::default()
        },
    )
    .unwrap()
}

fn parse(s: &str) -> SecretRef {
    s.parse().unwrap()
}

#[tokio::test]
async fn resolver_cache_hit_skips_the_backend() {
    let server = Server::start(|_| canned(200, AWS_SM_STRING)).await;
    let resolver = aws_resolver(&server);
    let r = parse("secret://aws-sm/prod/db#password");
    let first = resolver.resolve(&r).await.unwrap();
    let second = resolver.resolve(&r).await.unwrap();
    assert!(first.expose() == "p@ss" && second.expose() == "p@ss");
    assert_eq!(
        server.hits().len(),
        1,
        "second resolve must be served from the cache"
    );
    // A different reference is a different cache key.
    resolver
        .resolve(&parse("secret://aws-sm/prod/db#username"))
        .await
        .unwrap();
    assert_eq!(server.hits().len(), 2);
}

#[tokio::test]
async fn resolver_does_not_cache_failures() {
    let server = Server::start(|_| canned(400, AWS_SM_NOT_FOUND)).await;
    let resolver = aws_resolver(&server);
    let r = parse("secret://aws-sm/missing");
    for _ in 0..2 {
        assert_eq!(
            resolver.resolve(&r).await.unwrap_err(),
            SecretError::NotFound
        );
    }
    assert_eq!(server.hits().len(), 2);
}

#[tokio::test]
async fn resolver_routes_aws_kms_through_the_same_signer() {
    let reply = format!(r#"{{"Plaintext":"{}"}}"#, b64("kms-plain"));
    let server = Server::start(move |_| canned(200, &reply)).await;
    let resolver = aws_resolver(&server);
    let value = resolver
        .resolve(&parse("secret://aws-kms/Q0lQSEVS"))
        .await
        .unwrap();
    assert!(value.expose() == "kms-plain");
    assert_eq!(
        header(&server.only_hit(), "x-amz-target"),
        "TrentService.Decrypt"
    );
}

#[tokio::test]
async fn unconfigured_cloud_backends_are_explicit() {
    let resolver = Resolver::new(secrets_config(false), http_clients()).unwrap();
    for (reference, name) in [
        ("secret://aws-sm/x", "aws-sm"),
        ("secret://aws-kms/Q0lQSEVS", "aws-kms"),
        ("secret://gcp-sm/projects/p/secrets/s", "gcp-sm"),
        (
            "secret://gcp-kms/projects/p/locations/l/keyRings/r/cryptoKeys/k#Q0lQSEVS",
            "gcp-kms",
        ),
        ("secret://azure-kv/vault/name", "azure-kv"),
    ] {
        assert_eq!(
            resolver.resolve(&parse(reference)).await.unwrap_err(),
            SecretError::BackendNotConfigured(name)
        );
    }
}

#[test]
fn invalid_cloud_configuration_is_rejected_at_construction() {
    let mut cfg = secrets_config(true);
    cfg.aws = Some(AwsSecretsConfig {
        region: "Not A Region!".to_owned(),
        role_arn: None,
        external_id: None,
    });
    assert!(matches!(
        Resolver::new(cfg, http_clients()),
        Err(SecretError::Malformed(_))
    ));

    // Azure: a service principal needs all three fields.
    let mut cfg = secrets_config(false);
    cfg.azure = Some(AzureSecretsConfig {
        tenant_id: Some("tenant".to_owned()),
        client_id: None,
        client_secret: None,
    });
    assert!(matches!(
        Resolver::new(cfg, http_clients()),
        Err(SecretError::Malformed(_))
    ));

    // Credential references may only be `secret://env/<VAR>`.
    let mut cfg = secrets_config(false);
    cfg.gcp = Some(GcpSecretsConfig {
        service_account_json: Some(parse("secret://gcp-sm/projects/p/secrets/sa")),
    });
    assert!(matches!(
        Resolver::new(cfg, http_clients()),
        Err(SecretError::Malformed(_))
    ));
}

// ---- live (real cloud calls; gated by `live::require`) ----

fn live_resolver(cfg: SecretsConfig, overrides: BackendOverrides) -> Resolver {
    Resolver::with_overrides(cfg, http_clients(), overrides).unwrap()
}

fn live_aws(region: &str) -> Resolver {
    let mut cfg = secrets_config(true);
    cfg.aws = Some(AwsSecretsConfig {
        region: region.to_owned(),
        role_arn: None,
        external_id: None,
    });
    live_resolver(cfg, BackendOverrides::default())
}

/// Production wiring: the service account JSON comes from `secret://env/<VAR>`.
fn live_gcp() -> Resolver {
    let mut cfg = secrets_config(false);
    cfg.gcp = Some(GcpSecretsConfig {
        service_account_json: Some(parse("secret://env/LITELLM_TEST_GCP_SA_JSON")),
    });
    Resolver::new(cfg, http_clients()).unwrap()
}

/// Production wiring: the client secret comes from `secret://env/<VAR>`.
fn live_azure(env: &std::collections::BTreeMap<String, String>) -> Resolver {
    let mut cfg = secrets_config(false);
    cfg.azure = Some(AzureSecretsConfig {
        tenant_id: Some(env["LITELLM_TEST_AZURE_TENANT_ID"].clone()),
        client_id: Some(env["LITELLM_TEST_AZURE_CLIENT_ID"].clone()),
        client_secret: Some(parse("secret://env/LITELLM_TEST_AZURE_CLIENT_SECRET")),
    });
    Resolver::new(cfg, http_clients()).unwrap()
}

fn random_suffix() -> String {
    ulid::Ulid::new().to_string().to_ascii_lowercase()
}

#[tokio::test]
async fn aws_sm_reads_configured_secret() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::aws_sm_reads_configured_secret",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_AWS_SM_SECRET_ID",
            "LITELLM_TEST_AWS_SM_EXPECTED",
        ],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://aws-sm/{}",
        env["LITELLM_TEST_AWS_SM_SECRET_ID"]
    ));
    let value = live_aws(&env["LITELLM_TEST_AWS_REGION"])
        .resolve(&r)
        .await
        .unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_AWS_SM_EXPECTED"],
        "value mismatch"
    );
}

#[tokio::test]
async fn aws_sm_json_key_extraction() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::aws_sm_json_key_extraction",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_AWS_SM_JSON_SECRET_ID",
            "LITELLM_TEST_AWS_SM_JSON_KEY",
            "LITELLM_TEST_AWS_SM_JSON_EXPECTED",
        ],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://aws-sm/{}#{}",
        env["LITELLM_TEST_AWS_SM_JSON_SECRET_ID"], env["LITELLM_TEST_AWS_SM_JSON_KEY"]
    ));
    let value = live_aws(&env["LITELLM_TEST_AWS_REGION"])
        .resolve(&r)
        .await
        .unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_AWS_SM_JSON_EXPECTED"],
        "value mismatch"
    );
}

#[tokio::test]
async fn aws_sm_missing_secret_is_not_found() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::aws_sm_missing_secret_is_not_found",
        &["LITELLM_TEST_AWS_REGION"],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://aws-sm/litellm-test-missing-{}",
        random_suffix()
    ));
    let err = live_aws(&env["LITELLM_TEST_AWS_REGION"])
        .resolve(&r)
        .await
        .unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

#[tokio::test]
async fn aws_kms_decrypts() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::aws_kms_decrypts",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_AWS_KMS_CIPHERTEXT_B64",
            "LITELLM_TEST_AWS_KMS_EXPECTED",
        ],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://aws-kms/{}",
        env["LITELLM_TEST_AWS_KMS_CIPHERTEXT_B64"]
    ));
    let value = live_aws(&env["LITELLM_TEST_AWS_REGION"])
        .resolve(&r)
        .await
        .unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_AWS_KMS_EXPECTED"],
        "value mismatch"
    );
}

#[tokio::test]
async fn gcp_sm_reads_and_verifies_crc() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::gcp_sm_reads_and_verifies_crc",
        &[
            "LITELLM_TEST_GCP_SM_SECRET",
            "LITELLM_TEST_GCP_SM_EXPECTED",
            "LITELLM_TEST_GCP_SA_JSON",
        ],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://gcp-sm/{}",
        env["LITELLM_TEST_GCP_SM_SECRET"]
    ));
    let value = live_gcp().resolve(&r).await.unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_GCP_SM_EXPECTED"],
        "value mismatch"
    );
}

#[tokio::test]
async fn gcp_sm_missing_is_not_found() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::gcp_sm_missing_is_not_found",
        &["LITELLM_TEST_GCP_SM_SECRET", "LITELLM_TEST_GCP_SA_JSON"],
    )
    .unwrap() else {
        return;
    };
    let resource = &env["LITELLM_TEST_GCP_SM_SECRET"];
    let project = resource
        .strip_prefix("projects/")
        .and_then(|rest| rest.split('/').next())
        .unwrap();
    let r = parse(&format!(
        "secret://gcp-sm/projects/{project}/secrets/litellm-test-missing-{}",
        random_suffix()
    ));
    let err = live_gcp().resolve(&r).await.unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}

#[tokio::test]
async fn gcp_kms_decrypts() {
    let Some(env) = live::require(
        "infra_secrets::live_cloud::gcp_kms_decrypts",
        &[
            "LITELLM_TEST_GCP_KMS_KEY",
            "LITELLM_TEST_GCP_KMS_CIPHERTEXT_B64",
            "LITELLM_TEST_GCP_KMS_EXPECTED",
            "LITELLM_TEST_GCP_SA_JSON",
        ],
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://gcp-kms/{}#{}",
        env["LITELLM_TEST_GCP_KMS_KEY"], env["LITELLM_TEST_GCP_KMS_CIPHERTEXT_B64"]
    ));
    let value = live_gcp().resolve(&r).await.unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_GCP_KMS_EXPECTED"],
        "value mismatch"
    );
}

const AZURE_LIVE_VARS: [&str; 3] = [
    "LITELLM_TEST_AZURE_TENANT_ID",
    "LITELLM_TEST_AZURE_CLIENT_ID",
    "LITELLM_TEST_AZURE_CLIENT_SECRET",
];

#[tokio::test]
async fn azure_kv_reads() {
    let mut vars = AZURE_LIVE_VARS.to_vec();
    vars.extend([
        "LITELLM_TEST_AZURE_KV_VAULT",
        "LITELLM_TEST_AZURE_KV_SECRET",
        "LITELLM_TEST_AZURE_KV_EXPECTED",
    ]);
    let Some(env) = live::require("infra_secrets::live_cloud::azure_kv_reads", &vars).unwrap()
    else {
        return;
    };
    let r = parse(&format!(
        "secret://azure-kv/{}/{}",
        env["LITELLM_TEST_AZURE_KV_VAULT"], env["LITELLM_TEST_AZURE_KV_SECRET"]
    ));
    let value = live_azure(&env).resolve(&r).await.unwrap();
    assert!(
        value.expose() == env["LITELLM_TEST_AZURE_KV_EXPECTED"],
        "value mismatch"
    );
}

#[tokio::test]
async fn azure_kv_missing_is_not_found() {
    let mut vars = AZURE_LIVE_VARS.to_vec();
    vars.push("LITELLM_TEST_AZURE_KV_VAULT");
    let Some(env) = live::require(
        "infra_secrets::live_cloud::azure_kv_missing_is_not_found",
        &vars,
    )
    .unwrap() else {
        return;
    };
    let r = parse(&format!(
        "secret://azure-kv/{}/ltmissing{}",
        env["LITELLM_TEST_AZURE_KV_VAULT"],
        random_suffix()
    ));
    let err = live_azure(&env).resolve(&r).await.unwrap_err();
    assert_eq!(err, SecretError::NotFound);
}
