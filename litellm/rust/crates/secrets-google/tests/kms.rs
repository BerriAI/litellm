use std::sync::Arc;

use base64::{Engine, engine::general_purpose::STANDARD};
use google_cloud_kms_v1::client::KeyManagementService;
use litellm_secrets_google::{Error, GoogleKms, load_google_kms};
use rstest::rstest;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, path},
};

#[rstest]
#[tokio::test]
async fn google_kms_decrypts_using_the_configured_resource() {
    let server = MockServer::start().await;
    let resource = "projects/project/locations/global/keyRings/ring/cryptoKeys/key";
    Mock::given(path(format!("/v1/{resource}:decrypt")))
        .and(body_json(
            serde_json::json!({"ciphertext":STANDARD.encode("encrypted")}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(serde_json::json!({"plaintext":STANDARD.encode(" value\n")})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let client = KeyManagementService::builder()
        .with_endpoint(server.uri())
        .with_credentials(google_cloud_auth::credentials::anonymous::Builder::new().build())
        .with_retry_policy(google_cloud_gax::retry_policy::NeverRetry)
        .build()
        .await
        .unwrap();
    let manager = GoogleKms::new(client, resource.into());
    assert_eq!(
        manager.decrypt(b"encrypted".to_vec()).await.unwrap(),
        b" value\n"
    );
}

#[rstest]
#[case::unset(None)]
#[case::disabled(Some(false))]
#[tokio::test]
async fn disabled_google_kms_loader_does_not_read_environment_configuration(
    #[case] enabled: Option<bool>,
) {
    assert!(
        load_google_kms(
            enabled,
            None,
            Arc::new(|name: &str| panic!("disabled Google KMS read {name}")),
        )
        .await
        .unwrap()
        .is_none()
    );
}

#[rstest]
#[case::from_the_environment(None, Some("projects/p/key"))]
#[case::from_the_settings(Some("projects/p/key"), None)]
#[tokio::test]
async fn enabled_google_kms_loader_accepts_application_default_credentials(
    #[case] setting: Option<&str>,
    #[case] variable: Option<&'static str>,
) {
    let environment = Arc::new(move |name: &str| {
        variable
            .filter(|_| name == "GOOGLE_KMS_RESOURCE_NAME")
            .map(str::to_owned)
    });

    assert!(
        load_google_kms(Some(true), setting.map(str::to_owned), environment)
            .await
            .unwrap()
            .is_some()
    );
}

#[rstest]
#[tokio::test]
async fn enabled_google_kms_loader_requires_a_resource_name() {
    assert!(matches!(
        load_google_kms(Some(true), None, Arc::new(|_: &str| None)).await,
        Err(Error::MissingEnvironment("GOOGLE_KMS_RESOURCE_NAME"))
    ));
}
