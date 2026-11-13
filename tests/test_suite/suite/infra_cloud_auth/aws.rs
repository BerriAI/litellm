use bytes::Bytes;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig, encode_s3_key};
use litellm_infra_http::{HttpClients, HttpConfig, PoolKey, TlsProfile, UrlPolicy};
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;

use super::{SUITE_ACCESS_KEY, SUITE_SECRET_KEY, suite_auth, suite_time};

#[tokio::test]
async fn sigv4_matches_aws_test_suite_get_vanilla() {
    // Vector: AWS Signature V4 test suite, `get-vanilla`
    // (https://docs.aws.amazon.com/general/latest/gr/signature-v4-test-suite.html).
    let auth = suite_auth("us-east-1", None);
    let mut req = http::Request::get("https://example.amazonaws.com/")
        .body(Bytes::new())
        .unwrap();
    auth.sign(&mut req, "service", "us-east-1", suite_time())
        .await
        .unwrap();
    let header = |name: &str| {
        req.headers()
            .get(name)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(
        header("authorization"),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
         SignedHeaders=host;x-amz-date, \
         Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
    );
    assert_eq!(header("x-amz-date"), "20150830T123600Z");
}

#[tokio::test]
async fn session_token_is_signed_and_sent_as_header() {
    let auth = suite_auth("us-east-1", Some("TOKEN-EXAMPLE"));
    let mut req = http::Request::get("https://example.amazonaws.com/")
        .body(Bytes::new())
        .unwrap();
    auth.sign(&mut req, "service", "us-east-1", suite_time())
        .await
        .unwrap();
    assert_eq!(
        req.headers().get("x-amz-security-token").unwrap(),
        "TOKEN-EXAMPLE"
    );
    let authorization = req.headers()["authorization"].to_str().unwrap();
    assert!(
        authorization.contains("x-amz-security-token"),
        "{authorization}"
    );
}

fn config(region: &str, access_key: &str) -> AwsAuthConfig {
    AwsAuthConfig {
        region: region.to_owned(),
        static_keys: Some((
            access_key.to_owned(),
            SecretValue::new(SUITE_SECRET_KEY),
            None,
        )),
        role_arn: None,
        external_id: None,
    }
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(matches!(
        AwsAuth::new(config("", SUITE_ACCESS_KEY)),
        Err(CloudAuthError::Credentials(_))
    ));
    assert!(matches!(
        AwsAuth::new(config("us-east-1", "")),
        Err(CloudAuthError::Credentials(_))
    ));
    let external_id_without_role = AwsAuthConfig {
        external_id: Some("ext".to_owned()),
        ..config("us-east-1", SUITE_ACCESS_KEY)
    };
    assert!(matches!(
        AwsAuth::new(external_id_without_role),
        Err(CloudAuthError::Credentials(_))
    ));
}

#[test]
fn debug_output_hides_credentials() {
    let auth = suite_auth("us-east-1", Some("TOKEN-EXAMPLE"));
    let shown = format!("{auth:?}");
    assert!(!shown.contains(SUITE_SECRET_KEY), "{shown}");
    assert!(!shown.contains("TOKEN-EXAMPLE"), "{shown}");
}

#[tokio::test]
async fn unsignable_request_fails_without_echoing_the_url() {
    let auth = suite_auth("us-east-1", None);
    let mut req = http::Request::get("/relative-only?secret=1")
        .body(Bytes::new())
        .unwrap();
    let err = auth
        .sign(&mut req, "service", "us-east-1", suite_time())
        .await
        .unwrap_err();
    assert!(matches!(err, CloudAuthError::Sign(_)), "{err:?}");
    assert!(!err.to_string().contains("secret=1"), "{err}");
}

#[tokio::test]
async fn aws_default_chain_signs_sts_get_caller_identity() {
    let Some(env) = live::require(
        "infra_cloud_auth::aws::aws_default_chain_signs_sts_get_caller_identity",
        &["LITELLM_TEST_AWS_REGION"],
    )
    .unwrap() else {
        return;
    };
    let region = &env["LITELLM_TEST_AWS_REGION"];
    let auth = AwsAuth::new(AwsAuthConfig {
        region: region.clone(),
        static_keys: None,
        role_arn: None,
        external_id: None,
    })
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
                purpose: "cloud-auth-test".to_owned(),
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
    assert!(String::from_utf8_lossy(&body).contains("<Arn>"));
}

#[test]
fn region_is_validated() {
    for region in [
        "us-east-1",
        "eu-central-1",
        "cn-north-1",
        "us-gov-west-1",
        "a",
    ] {
        assert!(
            AwsAuth::new(config(region, SUITE_ACCESS_KEY)).is_ok(),
            "{region}"
        );
    }
    let too_long = "a".repeat(33);
    for region in [
        "us-east-1.evil.com",
        "../x",
        "US-EAST-1",
        "",
        too_long.as_str(),
        "us east",
        "us-east-1\n",
        "us_east_1",
    ] {
        let err = AwsAuth::new(config(region, SUITE_ACCESS_KEY))
            .err()
            .unwrap();
        assert!(matches!(err, CloudAuthError::Credentials(_)), "{region:?}");
        if !region.is_empty() {
            assert!(!err.to_string().contains(region.trim()), "{err}");
        }
    }
}

#[test]
fn s3_key_is_encoded_once_per_segment_and_keeps_its_slashes() {
    assert_eq!(
        encode_s3_key("exports/litellm/date=2026-11-08/a b+c:d~e.parquet"),
        "exports/litellm/date%3D2026-11-08/a%20b%2Bc%3Ad~e.parquet"
    );
    assert_eq!(encode_s3_key("100%/x"), "100%25/x");
    assert_eq!(encode_s3_key(""), "");
}
