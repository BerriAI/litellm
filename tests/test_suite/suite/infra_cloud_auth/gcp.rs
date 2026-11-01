use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

const SCOPES: &[&str] = &["https://www.googleapis.com/auth/cloud-platform"];

fn invalid(json: &str) -> CloudAuthError {
    GcpAuth::from_service_account_json(&SecretValue::new(json), SCOPES)
        .err()
        .unwrap()
}

#[test]
fn gcp_service_account_json_requires_fields() {
    let missing_key = r#"{"type":"service_account","client_email":"sa@p.iam.gserviceaccount.com"}"#;
    let missing_email = r#"{"type":"service_account","private_key":"-----BEGIN PRIVATE KEY-----"}"#;
    let empty_key = r#"{"client_email":"sa@p.iam.gserviceaccount.com","private_key":""}"#;
    for json in [missing_key, missing_email, empty_key, "not json", "[]"] {
        assert!(
            matches!(invalid(json), CloudAuthError::InvalidServiceAccount(_)),
            "{json}"
        );
    }
}

#[test]
fn token_uri_must_be_a_google_https_endpoint() {
    // The SDK posts the signed assertion to `token_uri`: it must not leave googleapis.com.
    for uri in [
        "https://evil.example/token",
        "http://oauth2.googleapis.com/token",
        "https://oauth2.googleapis.com.evil.example/token",
        "https://evil.example/x.googleapis.com",
        "https://user@evil.example#.googleapis.com",
        "https://.googleapis.com/token",
    ] {
        let json = format!(
            r#"{{"client_email":"sa@p.iam.gserviceaccount.com","private_key":"k","token_uri":"{uri}"}}"#
        );
        assert!(
            matches!(invalid(&json), CloudAuthError::InvalidServiceAccount(m) if m.contains("token_uri")),
            "{uri}"
        );
    }
}

#[test]
fn malformed_private_key_is_rejected_without_echoing_it() {
    let json = r#"{"client_email":"sa@p.iam.gserviceaccount.com","private_key":"NOT-A-PEM-KEY-MATERIAL","token_uri":"https://oauth2.googleapis.com/token"}"#;
    let err = invalid(json);
    assert!(
        matches!(err, CloudAuthError::InvalidServiceAccount(_)),
        "{err:?}"
    );
    assert!(!err.to_string().contains("NOT-A-PEM-KEY-MATERIAL"), "{err}");
}

#[tokio::test]
async fn gcp_service_account_token_fetch() {
    let Some(env) = live::require(
        "infra_cloud_auth::gcp::gcp_service_account_token_fetch",
        &["LITELLM_TEST_GCP_SA_JSON_PATH"],
    )
    .unwrap() else {
        return;
    };
    let json = std::fs::read_to_string(&env["LITELLM_TEST_GCP_SA_JSON_PATH"]).unwrap();
    let auth = GcpAuth::from_service_account_json(&SecretValue::new(json), SCOPES).unwrap();
    let token = auth.token().await.unwrap();
    assert!(!token.expose().is_empty());
}

#[tokio::test]
async fn application_default_never_falls_back_to_the_gcloud_cli() {
    // Only GOOGLE_APPLICATION_CREDENTIALS and the metadata server are consulted. With neither
    // available the error is `Credentials`; the gcloud-CLI provider (a child process) is not
    // part of the chain, which is what `gcp_auth::provider()` would add.
    if std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS").is_some() {
        return;
    }
    let auth = GcpAuth::application_default(SCOPES).unwrap();
    let err = tokio::time::timeout(std::time::Duration::from_secs(90), auth.token())
        .await
        .unwrap()
        .unwrap_err();
    assert!(matches!(err, CloudAuthError::Credentials(_)), "{err:?}");
    assert!(!err.to_string().to_lowercase().contains("gcloud"), "{err}");
}
