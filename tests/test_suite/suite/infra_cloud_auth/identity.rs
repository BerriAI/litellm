use std::sync::Arc;

use bytes::Bytes;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::aws::AwsAuthConfig;
use litellm_infra_cloud_auth::azure::AzureCloud;
use litellm_infra_http::{HttpClients, HttpConfig, PoolKey, TlsProfile, UrlPolicy};
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

use super::{SUITE_ACCESS_KEY, SUITE_SECRET_KEY, suite_time};

const PUBLIC: AzureCloud = AzureCloud::Public;

fn keys(access_key: &str, secret: &str) -> AwsAuthConfig {
    AwsAuthConfig {
        region: "us-east-1".to_owned(),
        static_keys: Some((access_key.to_owned(), SecretValue::new(secret), None)),
        role_arn: None,
        external_id: None,
    }
}

fn host_chain() -> AwsAuthConfig {
    AwsAuthConfig {
        static_keys: None,
        ..keys(SUITE_ACCESS_KEY, SUITE_SECRET_KEY)
    }
}

async fn credential_of(auth: &litellm_infra_cloud_auth::aws::AwsAuth) -> String {
    let mut req = http::Request::get("https://example.amazonaws.com/")
        .body(Bytes::new())
        .unwrap();
    auth.sign(&mut req, "service", "us-east-1", suite_time())
        .await
        .unwrap();
    let header = req.headers()["authorization"].to_str().unwrap();
    header
        .split("Credential=")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .unwrap()
        .to_owned()
}

#[test]
fn an_organizations_aws_credential_without_keys_never_gets_the_host_identity() {
    let identities = CloudIdentities::new();
    for config in [
        host_chain(),
        AwsAuthConfig {
            role_arn: Some("arn:aws:iam::123456789012:role/tenant".to_owned()),
            ..host_chain()
        },
    ] {
        let err = identities.aws(true, config).err().unwrap();
        assert!(matches!(err, CloudAuthError::Credentials(_)), "{err:?}");
    }
}

#[test]
fn a_platform_credential_may_use_the_host_chain_and_an_organization_its_own_keys() {
    let identities = CloudIdentities::new();
    assert!(identities.aws(false, host_chain()).is_ok());
    assert!(
        identities
            .aws(true, keys(SUITE_ACCESS_KEY, SUITE_SECRET_KEY))
            .is_ok()
    );
}

#[tokio::test]
async fn one_credential_keeps_one_identity_and_changed_keys_get_their_own() {
    let identities = CloudIdentities::new();
    let first = identities
        .aws(true, keys("AKIDTENANTONE", SUITE_SECRET_KEY))
        .unwrap();
    let again = identities
        .aws(true, keys("AKIDTENANTONE", SUITE_SECRET_KEY))
        .unwrap();
    assert!(Arc::ptr_eq(&first, &again));

    let other_access_key = identities
        .aws(true, keys("AKIDTENANTTWO", SUITE_SECRET_KEY))
        .unwrap();
    assert!(!Arc::ptr_eq(&first, &other_access_key));
    assert_eq!(credential_of(&first).await, "AKIDTENANTONE");
    assert_eq!(credential_of(&other_access_key).await, "AKIDTENANTTWO");

    let rotated_secret = identities
        .aws(true, keys("AKIDTENANTONE", "rotated-secret"))
        .unwrap();
    assert!(!Arc::ptr_eq(&first, &rotated_secret));
}

#[test]
fn role_external_id_session_token_and_region_each_define_the_identity() {
    let identities = CloudIdentities::new();
    let base = keys(SUITE_ACCESS_KEY, SUITE_SECRET_KEY);
    let with_role = AwsAuthConfig {
        role_arn: Some("arn:aws:iam::123456789012:role/a".to_owned()),
        ..base.clone()
    };
    let variants = [
        base.clone(),
        with_role.clone(),
        AwsAuthConfig {
            role_arn: Some("arn:aws:iam::123456789012:role/b".to_owned()),
            ..base.clone()
        },
        AwsAuthConfig {
            external_id: Some("ext-1".to_owned()),
            ..with_role.clone()
        },
        AwsAuthConfig {
            external_id: Some("ext-2".to_owned()),
            ..with_role
        },
        AwsAuthConfig {
            static_keys: Some((
                SUITE_ACCESS_KEY.to_owned(),
                SecretValue::new(SUITE_SECRET_KEY),
                Some(SecretValue::new("token-a")),
            )),
            ..base.clone()
        },
        AwsAuthConfig {
            region: "eu-west-1".to_owned(),
            ..base
        },
    ];
    let built: Vec<_> = variants
        .into_iter()
        .map(|config| identities.aws(false, config).unwrap())
        .collect();
    for (i, left) in built.iter().enumerate() {
        for right in &built[i + 1..] {
            assert!(!Arc::ptr_eq(left, right));
        }
    }
}

#[test]
fn an_invalid_aws_configuration_is_an_error_and_is_not_remembered() {
    let identities = CloudIdentities::new();
    let bad = AwsAuthConfig {
        region: String::new(),
        ..keys(SUITE_ACCESS_KEY, SUITE_SECRET_KEY)
    };
    for _ in 0..2 {
        assert!(matches!(
            identities.aws(false, bad.clone()),
            Err(CloudAuthError::Credentials(_))
        ));
    }
}

#[test]
fn an_azure_service_principal_is_shared_until_any_part_of_it_changes() {
    let identities = CloudIdentities::new();
    let secret = SecretValue::new("s3cret-value");
    let tenant = "contoso.onmicrosoft.com";
    let first = identities
        .azure_client_secret(tenant, "client-1", &secret, PUBLIC)
        .unwrap();
    let again = identities
        .azure_client_secret(tenant, "client-1", &secret, PUBLIC)
        .unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    let other_client = identities
        .azure_client_secret(tenant, "client-2", &secret, PUBLIC)
        .unwrap();
    let other_tenant = identities
        .azure_client_secret("fabrikam.onmicrosoft.com", "client-1", &secret, PUBLIC)
        .unwrap();
    let rotated = identities
        .azure_client_secret(tenant, "client-1", &SecretValue::new("rotated"), PUBLIC)
        .unwrap();
    let other_cloud = identities
        .azure_client_secret(tenant, "client-1", &secret, AzureCloud::UsGovernment)
        .unwrap();
    for other in [&other_client, &other_tenant, &rotated, &other_cloud] {
        assert!(!Arc::ptr_eq(&first, other));
    }
}

#[test]
fn an_invalid_azure_principal_is_an_error_without_the_secret() {
    let identities = CloudIdentities::new();
    let err = identities
        .azure_client_secret(
            "bad/tenant",
            "client-1",
            &SecretValue::new("s3cret-value"),
            PUBLIC,
        )
        .err()
        .unwrap();
    assert!(matches!(err, CloudAuthError::Credentials(_)), "{err:?}");
    assert!(!err.to_string().contains("s3cret-value"), "{err}");
}

#[tokio::test]
async fn an_assumed_role_identity_signs_sts_get_caller_identity() {
    let Some(env) = live::require(
        "infra_cloud_auth::identity::an_assumed_role_identity_signs_sts_get_caller_identity",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_AWS_ACCESS_KEY_ID",
            "LITELLM_TEST_AWS_SECRET_ACCESS_KEY",
            "LITELLM_TEST_AWS_ROLE_ARN",
        ],
    )
    .unwrap() else {
        return;
    };
    let region = &env["LITELLM_TEST_AWS_REGION"];
    let auth = CloudIdentities::new()
        .aws(
            true,
            AwsAuthConfig {
                region: region.clone(),
                static_keys: Some((
                    env["LITELLM_TEST_AWS_ACCESS_KEY_ID"].clone(),
                    SecretValue::new(env["LITELLM_TEST_AWS_SECRET_ACCESS_KEY"].clone()),
                    None,
                )),
                role_arn: Some(env["LITELLM_TEST_AWS_ROLE_ARN"].clone()),
                external_id: None,
            },
        )
        .unwrap();
    let host = format!("sts.{region}.amazonaws.com");
    let mut req = http::Request::post(format!("https://{host}/"))
        .header(
            "content-type",
            "application/x-www-form-urlencoded; charset=utf-8",
        )
        .body(Bytes::from_static(
            b"Action=GetCallerIdentity&Version=2011-06-15",
        ))
        .unwrap();
    auth.sign(&mut req, "sts", region, std::time::SystemTime::now())
        .await
        .unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let client = clients
        .client(
            PoolKey {
                purpose: "cloud-identity-test".to_owned(),
                origin: format!("https://{host}:443"),
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::public_only(),
        )
        .unwrap();
    let resp = client.send(req).await.unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
    let body = resp.bytes_limited(64 * 1024).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains(":assumed-role/"));
}

#[tokio::test]
async fn an_azure_principal_identity_fetches_a_cognitive_services_token() {
    let Some(env) = live::require(
        "infra_cloud_auth::identity::an_azure_principal_identity_fetches_a_cognitive_services_token",
        &[
            "LITELLM_TEST_AZURE_TENANT_ID",
            "LITELLM_TEST_AZURE_CLIENT_ID",
            "LITELLM_TEST_AZURE_CLIENT_SECRET",
        ],
    )
    .unwrap() else {
        return;
    };
    let auth = CloudIdentities::new()
        .azure_client_secret(
            &env["LITELLM_TEST_AZURE_TENANT_ID"],
            &env["LITELLM_TEST_AZURE_CLIENT_ID"],
            &SecretValue::new(env["LITELLM_TEST_AZURE_CLIENT_SECRET"].clone()),
            PUBLIC,
        )
        .unwrap();
    let token = auth
        .token("https://cognitiveservices.azure.com/.default")
        .await
        .unwrap();
    assert!(!token.expose().is_empty());
}
