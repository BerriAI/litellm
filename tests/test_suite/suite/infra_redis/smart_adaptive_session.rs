//! The context of an adaptive router session on Redis (design §8.24.4): per profile and
//! organization, the key holds the digest of the session and never its text, and the value is
//! whatever sealed bytes the caller stored.

use std::time::Duration;

use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_infra_redis::{KeySpace, RedisAdaptiveSessions};
use litellm_ports::smart_state::AdaptiveSessions;
use litellm_test_suite::redis::TestRedis;
use redis::AsyncCommands;
use ulid::Ulid;

use super::limiter::connect;

const TTL: Duration = Duration::from_secs(60);

async fn store(t: &TestRedis) -> RedisAdaptiveSessions {
    RedisAdaptiveSessions::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn profile() -> RouterProfileId {
    RouterProfileId::new(Ulid::new())
}

#[tokio::test]
async fn sealed_bytes_are_read_back_unchanged_and_replaced_by_the_next_write() {
    let t = TestRedis::new("smart_ads_roundtrip").unwrap();
    let store = store(&t).await;
    let (profile, org) = (profile(), OrgId::new(Ulid::new()));
    let bytes = vec![0u8, 255, 7, 0, 13];

    assert_eq!(store.get(profile, org, "s1").await.unwrap(), None);
    store.set(profile, org, "s1", &bytes, TTL).await.unwrap();
    assert_eq!(store.get(profile, org, "s1").await.unwrap(), Some(bytes));

    store.set(profile, org, "s1", b"next", TTL).await.unwrap();
    assert_eq!(
        store.get(profile, org, "s1").await.unwrap(),
        Some(b"next".to_vec())
    );
}

#[tokio::test]
async fn the_same_session_id_in_two_organizations_or_profiles_never_shares_a_context() {
    let t = TestRedis::new("smart_ads_isolation").unwrap();
    let store = store(&t).await;
    let (p, other_profile) = (profile(), profile());
    let (a, b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));

    store.set(p, a, "shared", b"mine", TTL).await.unwrap();

    assert_eq!(
        store.get(p, a, "shared").await.unwrap(),
        Some(b"mine".to_vec())
    );
    assert_eq!(store.get(p, b, "shared").await.unwrap(), None);
    assert_eq!(store.get(other_profile, a, "shared").await.unwrap(), None);
}

#[tokio::test]
async fn the_key_holds_no_session_text_and_the_context_expires_after_its_lifetime() {
    let t = TestRedis::new("smart_ads_key").unwrap();
    let store = store(&t).await;
    let (profile, org) = (profile(), OrgId::new(Ulid::new()));
    store
        .set(
            profile,
            org,
            "visible-session-text",
            b"x",
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    let mut connection = t.connection().await.unwrap();
    let keys: Vec<String> = connection
        .keys(format!("{}ads:*", t.prefix()))
        .await
        .unwrap();
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert!(!keys[0].contains("visible-session-text"), "{}", keys[0]);
    assert!(keys[0].contains(&org.to_string()), "{}", keys[0]);
    assert!(keys[0].contains(&profile.to_string()), "{}", keys[0]);
    let left: i64 = connection.pttl(&keys[0]).await.unwrap();
    assert!(0 < left && left <= 5_000, "{left}");
}
