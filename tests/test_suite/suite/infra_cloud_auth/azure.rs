use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use azure_core::Bytes;
use azure_core::http::headers::Headers;
use azure_core::http::{
    AsyncRawResponse, Body, HttpClient, Method, Request, StatusCode, Transport,
};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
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
        let client: Arc<dyn HttpClient> = Arc::clone(self) as Arc<dyn HttpClient>;
        AzureAuth::client_secret_over(
            TENANT,
            CLIENT_ID,
            &SecretValue::new(SECRET),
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
    assert!(AzureAuth::client_secret("contoso.onmicrosoft.com", "client-id", &secret).is_ok());
    for (tenant, client, secret) in [
        ("bad/tenant", "client-id", "s3cret-value"),
        ("", "client-id", "s3cret-value"),
        ("contoso.onmicrosoft.com", "", "s3cret-value"),
        ("contoso.onmicrosoft.com", "client-id", ""),
    ] {
        let err = AzureAuth::client_secret(tenant, client, &SecretValue::new(secret))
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
    let err = AzureAuth::client_secret("bad/tenant", "client-id", &SecretValue::new("s"))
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
