//! Provider OAuth access tokens on Redis (plan P5 Task 16) under the case prefix.

use std::time::Duration;

use litellm_domain::ids::CredentialId;
use litellm_infra_redis::{KeySpace, RedisOauthTokens};
use litellm_ports::credentials::OauthTokenStore;
use litellm_test_suite::redis::TestRedis;
use ulid::Ulid;

use super::limiter::connect;

async fn store(t: &TestRedis) -> RedisOauthTokens {
    RedisOauthTokens::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn credential() -> CredentialId {
    CredentialId::new(Ulid::new())
}

#[tokio::test]
async fn a_token_is_returned_with_the_lifetime_it_has_left() {
    let t = TestRedis::new("p5_oauth_tokens_ttl").unwrap();
    let tokens = store(&t).await;
    let id = credential();

    assert_eq!(tokens.get(id, 1).await.unwrap(), None);
    tokens
        .put(id, 1, b"sealed-bytes", Duration::from_secs(90))
        .await
        .unwrap();

    let stored = tokens.get(id, 1).await.unwrap().unwrap();
    assert_eq!(stored.sealed, b"sealed-bytes");
    assert!(
        stored.ttl_left > Duration::from_secs(80) && stored.ttl_left <= Duration::from_secs(90)
    );
}

#[tokio::test]
async fn versions_and_credentials_are_separate_entries() {
    let t = TestRedis::new("p5_oauth_tokens_scope").unwrap();
    let tokens = store(&t).await;
    let (a, b) = (credential(), credential());
    tokens
        .put(a, 1, b"a1", Duration::from_secs(60))
        .await
        .unwrap();
    tokens
        .put(a, 2, b"a2", Duration::from_secs(60))
        .await
        .unwrap();
    tokens
        .put(b, 1, b"b1", Duration::from_secs(60))
        .await
        .unwrap();

    tokens.delete(a, 1).await.unwrap();

    assert_eq!(tokens.get(a, 1).await.unwrap(), None);
    assert_eq!(tokens.get(a, 2).await.unwrap().unwrap().sealed, b"a2");
    assert_eq!(tokens.get(b, 1).await.unwrap().unwrap().sealed, b"b1");
}

#[tokio::test]
async fn a_token_expires_with_its_lifetime() {
    let t = TestRedis::new("p5_oauth_tokens_expiry").unwrap();
    let tokens = store(&t).await;
    let id = credential();
    tokens
        .put(id, 1, b"short", Duration::from_millis(200))
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(400)).await;

    assert_eq!(tokens.get(id, 1).await.unwrap(), None);
}

#[tokio::test]
async fn tokens_live_under_the_credential_hash_tag() {
    let t = TestRedis::new("p5_oauth_tokens_key").unwrap();
    let tokens = store(&t).await;
    let id = credential();
    tokens
        .put(id, 7, b"x", Duration::from_secs(60))
        .await
        .unwrap();
    let mut connection = t.connection().await.unwrap();

    let keys: Vec<String> = ::redis::cmd("KEYS")
        .arg(format!("{}oauth:*", t.prefix()))
        .query_async(&mut connection)
        .await
        .unwrap();

    assert_eq!(
        keys,
        vec![format!("{}oauth:{{credential:{id}}}:7", t.prefix())]
    );
}
