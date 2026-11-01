use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::azure::AzureAuth;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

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
