use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use litellm_infra_cloud_auth::rds::{RdsTokenIssuer, generate_auth_token};
use litellm_test_suite::live;
use sqlx::Connection;
use sqlx::postgres::{PgConnectOptions, PgConnection, PgSslMode};

use super::{suite_auth, suite_time};

#[tokio::test]
async fn rds_token_is_presigned_url_for_rds_db() {
    let auth = suite_auth("us-east-1", None);
    let token = generate_auth_token(
        &auth,
        "db.example.rds.amazonaws.com",
        5432,
        "user",
        "us-east-1",
        suite_time(),
    )
    .await
    .unwrap();
    let token = token.expose();
    assert!(
        token.starts_with(
            "db.example.rds.amazonaws.com:5432/?Action=connect&DBUser=user&X-Amz-Algorithm=AWS4-HMAC-SHA256"
        ),
        "{token}"
    );
    assert!(token.contains("X-Amz-Expires=900"), "{token}");
    assert!(token.contains("%2Frds-db%2Faws4_request"), "{token}");
    assert!(token.contains("X-Amz-Date=20150830T123600Z"), "{token}");
    assert!(token.contains("&X-Amz-Signature="), "{token}");
    assert!(!token.starts_with("https://"), "{token}");
}

#[tokio::test]
async fn rds_token_percent_encodes_the_user() {
    let auth = suite_auth("us-east-1", None);
    let token = generate_auth_token(&auth, "h.example", 5432, "a b&c", "us-east-1", suite_time())
        .await
        .unwrap();
    assert!(
        token
            .expose()
            .starts_with("h.example:5432/?Action=connect&DBUser=a%20b%26c&"),
        "{}",
        token.expose()
    );
}

#[tokio::test]
async fn rds_token_is_deterministic_for_a_fixed_time() {
    let auth = suite_auth("us-east-1", None);
    let make = || generate_auth_token(&auth, "h.example", 5432, "u", "us-east-1", suite_time());
    assert_eq!(make().await.unwrap(), make().await.unwrap());
}

#[tokio::test]
async fn rds_iam_token_authenticates() {
    let Some(env) = live::require(
        "infra_cloud_auth::rds::rds_iam_token_authenticates",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_RDS_HOST",
            "LITELLM_TEST_RDS_PORT",
            "LITELLM_TEST_RDS_USER",
            "LITELLM_TEST_RDS_DB",
        ],
    )
    .unwrap() else {
        return;
    };
    let region = &env["LITELLM_TEST_AWS_REGION"];
    let host = &env["LITELLM_TEST_RDS_HOST"];
    let port: u16 = env["LITELLM_TEST_RDS_PORT"].parse().unwrap();
    let user = &env["LITELLM_TEST_RDS_USER"];
    let auth = AwsAuth::new(AwsAuthConfig {
        region: region.clone(),
        static_keys: None,
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    let token = generate_auth_token(
        &auth,
        host,
        port,
        user,
        region,
        std::time::SystemTime::now(),
    )
    .await
    .unwrap();
    let options = PgConnectOptions::new()
        .host(host)
        .port(port)
        .username(user)
        .password(token.expose())
        .database(&env["LITELLM_TEST_RDS_DB"])
        .ssl_mode(PgSslMode::Require);
    let mut conn = PgConnection::connect_with(&options).await.unwrap();
    conn.ping().await.unwrap();
}

/// [用户裁定 2026-12-06：ruling 92] The issuer the pools take their tokens from signs at the
/// present instant and reports the end of the 900 second validity; a bad region or host is
/// refused before anything is signed.
#[tokio::test]
async fn rds_token_issuer_signs_now_and_reports_the_fifteen_minute_expiry() {
    let auth = Arc::new(suite_auth("us-east-1", None));
    let issuer = RdsTokenIssuer::new(Arc::clone(&auth), "us-east-1").unwrap();
    let before = SystemTime::now();
    let (token, expires_at) = issuer
        .issue("db.example.rds.amazonaws.com", 5432, "user")
        .await
        .unwrap();
    let after = SystemTime::now();
    assert!(
        token
            .expose()
            .starts_with("db.example.rds.amazonaws.com:5432/?Action=connect&DBUser=user&"),
        "{}",
        token.expose()
    );
    assert!(token.expose().contains("X-Amz-Expires=900"));
    let validity = Duration::from_secs(900);
    assert!(expires_at >= before + validity && expires_at <= after + validity);
    assert!(RdsTokenIssuer::new(Arc::clone(&auth), "US_EAST_1").is_err());
    assert!(issuer.issue("", 5432, "user").await.is_err());
    assert!(issuer.issue("db.example", 5432, "").await.is_err());
}
