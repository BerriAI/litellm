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
