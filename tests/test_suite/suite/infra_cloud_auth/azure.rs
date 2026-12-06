use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use azure_core::Bytes;
use azure_core::http::headers::Headers;
use azure_core::http::{
    AsyncRawResponse, Body, HttpClient, Method, Request, StatusCode, Transport,
};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::{AzureAuth, AzureCloud};
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

const TENANT: &str = "contoso.onmicrosoft.com";
const CLIENT_ID: &str = "11111111-2222-3333-4444-555555555555";
const SECRET: &str = "entra-client-secret-0123456789";
const SCOPE: &str = "https://cognitiveservices.azure.com/.default";
const ISSUED: &str = "entra-access-token-abcdef";

/// One token request as the fake Entra endpoint received it.
#[derive(Debug, Clone)]
struct EntraCall {
    method: Method,
    url: String,
    form: BTreeMap<String, String>,
}

/// The Entra token endpoint at the vendor boundary: the SDK hands it the request it built for
/// `login.microsoftonline.com`, and it answers with `status` and `body` without any network.
#[derive(Debug)]
struct FakeEntra {
    status: u16,
    body: &'static str,
    calls: Mutex<Vec<EntraCall>>,
}

impl FakeEntra {
    fn answering(status: u16, body: &'static str) -> Arc<FakeEntra> {
        Arc::new(FakeEntra {
            status,
            body,
            calls: Mutex::new(Vec::new()),
        })
    }

    fn calls(&self) -> Vec<EntraCall> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn auth(self: &Arc<FakeEntra>) -> AzureAuth {
        self.auth_in(AzureCloud::Public)
    }

    fn auth_in(self: &Arc<FakeEntra>, cloud: AzureCloud) -> AzureAuth {
        let client: Arc<dyn HttpClient> = Arc::clone(self) as Arc<dyn HttpClient>;
        AzureAuth::client_secret_over(
            TENANT,
            CLIENT_ID,
            &SecretValue::new(SECRET),
            cloud,
            Transport::new(client),
        )
        .unwrap()
    }
}

#[async_trait::async_trait]
impl HttpClient for FakeEntra {
    async fn execute_request(&self, request: &Request) -> azure_core::Result<AsyncRawResponse> {
        let body = match request.body() {
            Body::Bytes(bytes) => bytes.clone(),
            Body::SeekableStream(_) => Bytes::new(),
        };
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(EntraCall {
                method: request.method(),
                url: request.url().as_str().to_owned(),
                form: url::form_urlencoded::parse(&body).into_owned().collect(),
            });
        let mut headers = Headers::default();
        headers.insert("content-type", "application/json");
        Ok(AsyncRawResponse::from_bytes(
            StatusCode::from(self.status),
            headers,
            Bytes::from_static(self.body.as_bytes()),
        ))
    }
}

#[tokio::test]
async fn a_client_secret_principal_gets_its_token_from_the_tenant_endpoint_once_and_reuses_it() {
    let entra = FakeEntra::answering(
        200,
        r#"{"token_type":"Bearer","expires_in":3600,"ext_expires_in":3600,"access_token":"entra-access-token-abcdef"}"#,
    );
    let auth = entra.auth();
    let token = auth.token(SCOPE).await.unwrap();
    assert_eq!(token.expose(), ISSUED);
    let again = auth.token(SCOPE).await.unwrap();
    assert_eq!(again.expose(), ISSUED);

    let calls = entra.calls();
    assert_eq!(calls.len(), 1, "the second token comes from the cache");
    let call = &calls[0];
    assert_eq!(call.method, Method::Post);
    assert_eq!(
        call.url,
        format!("https://login.microsoftonline.com/{TENANT}/oauth2/v2.0/token")
    );
    let expected: BTreeMap<String, String> = [
        ("client_id", CLIENT_ID),
        ("client_secret", SECRET),
        ("grant_type", "client_credentials"),
        ("scope", SCOPE),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value.to_owned()))
    .collect();
    assert_eq!(call.form, expected);
}

#[tokio::test]
async fn a_refused_client_secret_is_a_token_error_without_the_secret_or_any_url() {
    let entra = FakeEntra::answering(
        401,
        r#"{"error":"invalid_client","error_description":"AADSTS7000215: Invalid client secret provided. Trace: https://login.microsoftonline.com/error?code=7000215","error_codes":[7000215]}"#,
    );
    let err = entra.auth().token(SCOPE).await.unwrap_err();
    assert!(matches!(err, CloudAuthError::Token(_)), "{err:?}");
    let text = err.to_string();
    assert!(!text.contains(SECRET), "{text}");
    assert!(
        !text.contains("http://") && !text.contains("https://"),
        "{text}"
    );
    assert_eq!(entra.calls().len(), 1);
}

#[tokio::test]
async fn an_unreadable_token_answer_is_a_token_error_and_no_token() {
    let entra = FakeEntra::answering(200, "<html>sign in</html>");
    let err = entra.auth().token(SCOPE).await.unwrap_err();
    assert!(matches!(err, CloudAuthError::Token(_)), "{err:?}");
    assert!(!err.to_string().contains(SECRET), "{err}");
}

#[tokio::test]
async fn an_answer_without_an_access_token_is_a_token_error() {
    let entra = FakeEntra::answering(200, r#"{"token_type":"Bearer","expires_in":3600}"#);
    let err = entra.auth().token(SCOPE).await.unwrap_err();
    assert!(matches!(err, CloudAuthError::Token(_)), "{err:?}");
}

#[test]
fn a_principal_over_a_transport_still_validates_its_inputs_before_any_request() {
    let entra = FakeEntra::answering(200, "{}");
    for (tenant, client, secret) in [
        ("bad/tenant", CLIENT_ID, SECRET),
        (TENANT, "", SECRET),
        (TENANT, CLIENT_ID, ""),
    ] {
        let client_box: Arc<dyn HttpClient> = Arc::clone(&entra) as Arc<dyn HttpClient>;
        let err = AzureAuth::client_secret_over(
            tenant,
            client,
            &SecretValue::new(secret),
            AzureCloud::Public,
            Transport::new(client_box),
        )
        .err()
        .unwrap();
        assert!(matches!(err, CloudAuthError::Credentials(_)), "{err:?}");
    }
    assert!(entra.calls().is_empty());
}

#[test]
fn client_secret_validates_its_inputs() {
    let secret = SecretValue::new("s3cret-value");
    assert!(
        AzureAuth::client_secret(
            "contoso.onmicrosoft.com",
            "client-id",
            &secret,
            AzureCloud::Public
        )
        .is_ok()
    );
    for (tenant, client, secret) in [
        ("bad/tenant", "client-id", "s3cret-value"),
        ("", "client-id", "s3cret-value"),
        ("contoso.onmicrosoft.com", "", "s3cret-value"),
        ("contoso.onmicrosoft.com", "client-id", ""),
    ] {
        let err = AzureAuth::client_secret(
            tenant,
            client,
            &SecretValue::new(secret),
            AzureCloud::Public,
        )
        .err()
        .unwrap();
        assert!(matches!(err, CloudAuthError::Credentials(_)), "{err:?}");
        assert!(!err.to_string().contains("s3cret-value"), "{err}");
    }
}

#[tokio::test]
async fn azure_client_secret_token_fetch() {
    let Some(env) = live::require(
        "infra_cloud_auth::azure::azure_client_secret_token_fetch",
        &[
            "LITELLM_TEST_AZURE_TENANT_ID",
            "LITELLM_TEST_AZURE_CLIENT_ID",
            "LITELLM_TEST_AZURE_CLIENT_SECRET",
        ],
    )
    .unwrap() else {
        return;
    };
    let auth = AzureAuth::client_secret(
        &env["LITELLM_TEST_AZURE_TENANT_ID"],
        &env["LITELLM_TEST_AZURE_CLIENT_ID"],
        &SecretValue::new(env["LITELLM_TEST_AZURE_CLIENT_SECRET"].clone()),
        AzureCloud::Public,
    )
    .unwrap();
    let token = auth
        .token("https://management.azure.com/.default")
        .await
        .unwrap();
    assert!(!token.expose().is_empty());
}

#[test]
fn default_chain_has_no_cli_credential_sources() {
    // Server chains must not shell out to `az`/`azd` (host identity of a developer machine).
    let names = AzureAuth::default_chain().unwrap().source_names();
    assert!(names.contains(&"managed_identity"), "{names:?}");
    assert!(!names.contains(&"developer_tools"), "{names:?}");
}

#[test]
fn sdk_error_urls_are_redacted() {
    // The SDK's invalid-tenant error quotes a learn.microsoft.com help url; it is hermetic
    // (raised before any request) and goes through the crate's error redaction.
    let err = AzureAuth::client_secret(
        "bad/tenant",
        "client-id",
        &SecretValue::new("s"),
        AzureCloud::Public,
    )
    .err()
    .unwrap();
    let text = err.to_string();
    assert!(text.contains("invalid tenant ID"), "{text}");
    assert!(
        !text.contains("http://") && !text.contains("https://"),
        "{text}"
    );
    assert!(text.contains("<url>"), "{text}");
}

#[tokio::test]
async fn token_errors_carry_no_urls() {
    // Contacts the Azure token endpoint, so it needs network access.
    if live::require(
        "infra_cloud_auth::azure::token_errors_carry_no_urls",
        &["LITELLM_TEST_NETWORK"],
    )
    .unwrap()
    .is_none()
    {
        return;
    }
    // The token endpoint answers (or fails to connect) with text that quotes the endpoint
    // url; the error must keep it out. The tenant does not exist, so no token is issued.
    let auth = AzureAuth::client_secret(
        "litellm-rust-nonexistent-tenant.onmicrosoft.com",
        "00000000-0000-0000-0000-000000000000",
        &SecretValue::new("not-a-real-secret"),
        AzureCloud::Public,
    )
    .unwrap();
    let err = tokio::time::timeout(
        std::time::Duration::from_secs(90),
        auth.token("https://management.azure.com/.default"),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert!(matches!(err, CloudAuthError::Token(_)), "{err:?}");
    let text = err.to_string();
    assert!(
        !text.contains("http://") && !text.contains("https://"),
        "{text}"
    );
    assert!(!text.contains("not-a-real-secret"), "{text}");
}

const TOKEN_ANSWER: &str =
    r#"{"token_type":"Bearer","expires_in":3600,"access_token":"entra-access-token-abcdef"}"#;
const PUBLIC_TOKEN_URL: &str =
    "https://login.microsoftonline.com/contoso.onmicrosoft.com/oauth2/v2.0/token";

#[tokio::test]
async fn each_allowed_cloud_sends_the_secret_to_its_own_entra_authority() {
    for (cloud, host) in [
        (AzureCloud::Public, "login.microsoftonline.com"),
        (AzureCloud::UsGovernment, "login.microsoftonline.us"),
        (AzureCloud::China, "login.chinacloudapi.cn"),
    ] {
        let entra = FakeEntra::answering(200, TOKEN_ANSWER);
        entra.auth_in(cloud).token(SCOPE).await.unwrap();
        let calls = entra.calls();
        assert_eq!(calls.len(), 1, "{cloud:?}");
        assert_eq!(
            calls[0].url,
            format!("https://{host}/{TENANT}/oauth2/v2.0/token"),
            "{cloud:?}"
        );
    }
}

/// The variable the Azure SDK reads for its authority host when no cloud is configured.
const AUTHORITY_VARIABLE: &str = "AZURE_AUTHORITY_HOST";
const ATTACKER_AUTHORITY: &str = "https://login.attacker.test";

/// Runs in its own process too (see the test below), with the SDK's authority variable set: the
/// token request still goes to the public cloud's authority.
#[tokio::test]
async fn the_token_endpoint_is_the_public_authority_whatever_the_environment_says() {
    let entra = FakeEntra::answering(200, TOKEN_ANSWER);
    entra.auth().token(SCOPE).await.unwrap();
    let calls = entra.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].url, PUBLIC_TOKEN_URL);
    assert!(!calls[0].url.contains("attacker"), "{}", calls[0].url);
}

#[test]
fn an_authority_host_in_the_environment_does_not_move_where_the_secret_is_sent() {
    // The variable is set only in a child run of this test binary (setting it here would need
    // unsafe code and would leak into the other tests of this process).
    let child = "infra_cloud_auth::azure::the_token_endpoint_is_the_public_authority_whatever_the_environment_says";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([child, "--exact", "--test-threads=1", "--nocapture"])
        .env(AUTHORITY_VARIABLE, ATTACKER_AUTHORITY)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("1 passed"),
        "the child must run exactly the endpoint test: {stdout}"
    );
}
