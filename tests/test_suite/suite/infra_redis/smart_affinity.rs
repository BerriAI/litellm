//! Session affinity of the smart routers on Redis (design §8.24.1): per router and organization,
//! a read refreshes the lifetime, and the value is a group id and a tier label only.

use std::time::Duration;

use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_infra_redis::{KeySpace, RedisSmartAffinity};
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity};
use litellm_test_suite::redis::TestRedis;
use redis::AsyncCommands;
use ulid::Ulid;

use super::limiter::connect;

const TTL: Duration = Duration::from_secs(60);

async fn store(t: &TestRedis) -> RedisSmartAffinity {
    RedisSmartAffinity::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn entry(tier: Option<&str>) -> AffinityEntry {
    AffinityEntry {
        target: ModelGroupId::new(Ulid::new()),
        tier: tier.map(str::to_owned),
    }
}

#[tokio::test]
async fn a_pin_is_read_back_with_its_tier() {
    let t = TestRedis::new("smart_affinity_roundtrip").unwrap();
    let store = store(&t).await;
    let router = ModelGroupId::new(Ulid::new());
    let org = OrgId::new(Ulid::new());
    let pinned = entry(Some("COMPLEX"));

    assert_eq!(store.get(router, org, "s1", TTL).await.unwrap(), None);
    store.set(router, org, "s1", &pinned, TTL).await.unwrap();

    assert_eq!(
        store.get(router, org, "s1", TTL).await.unwrap(),
        Some(pinned)
    );
    let untiered = entry(None);
    store.set(router, org, "s2", &untiered, TTL).await.unwrap();
    assert_eq!(
        store.get(router, org, "s2", TTL).await.unwrap(),
        Some(untiered)
    );
}

#[tokio::test]
async fn the_same_session_id_in_two_organizations_never_shares_a_pin() {
    let t = TestRedis::new("smart_affinity_orgs").unwrap();
    let store = store(&t).await;
    let router = ModelGroupId::new(Ulid::new());
    let (a, b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let pinned = entry(Some("SIMPLE"));

    store
        .set(router, a, "shared-session", &pinned, TTL)
        .await
        .unwrap();

    assert_eq!(
        store.get(router, a, "shared-session", TTL).await.unwrap(),
        Some(pinned)
    );
    assert_eq!(
        store.get(router, b, "shared-session", TTL).await.unwrap(),
        None
    );
    let other_router = ModelGroupId::new(Ulid::new());
    assert_eq!(
        store
            .get(other_router, a, "shared-session", TTL)
            .await
            .unwrap(),
        None
    );
}

#[tokio::test]
async fn a_read_refreshes_the_lifetime_and_a_missing_pin_creates_nothing() {
    let t = TestRedis::new("smart_affinity_refresh").unwrap();
    let store = store(&t).await;
    let router = ModelGroupId::new(Ulid::new());
    let org = OrgId::new(Ulid::new());
    store
        .set(router, org, "s", &entry(None), Duration::from_secs(5))
        .await
        .unwrap();
    let mut connection = t.connection().await.unwrap();
    let keys: Vec<String> = connection
        .keys(format!("{}saff:*", t.prefix()))
        .await
        .unwrap();
    assert_eq!(keys.len(), 1, "{keys:?}");
    let before: i64 = connection.pttl(&keys[0]).await.unwrap();
    assert!(before <= 5_000, "{before}");

    store
        .get(router, org, "s", Duration::from_secs(600))
        .await
        .unwrap();

    let after: i64 = connection.pttl(&keys[0]).await.unwrap();
    assert!(after > 100_000, "{after}");
    assert_eq!(
        store
            .get(router, org, "never-set", Duration::from_secs(600))
            .await
            .unwrap(),
        None
    );
    let all: Vec<String> = connection
        .keys(format!("{}saff:*", t.prefix()))
        .await
        .unwrap();
    assert_eq!(all.len(), 1, "{all:?}");
}

#[tokio::test]
async fn the_key_and_the_value_hold_no_session_text_and_no_message_content() {
    let t = TestRedis::new("smart_affinity_content").unwrap();
    let store = store(&t).await;
    let router = ModelGroupId::new(Ulid::new());
    let org = OrgId::new(Ulid::new());
    let pinned = entry(Some("MEDIUM"));
    store
        .set(router, org, "visible-session-text", &pinned, TTL)
        .await
        .unwrap();
    let mut connection = t.connection().await.unwrap();
    let keys: Vec<String> = connection
        .keys(format!("{}saff:*", t.prefix()))
        .await
        .unwrap();
    assert_eq!(keys.len(), 1);
    assert!(!keys[0].contains("visible-session-text"), "{}", keys[0]);
    assert!(keys[0].contains(&org.to_string()), "{}", keys[0]);
    let value: String = connection.get(&keys[0]).await.unwrap();
    assert_eq!(value, format!("{}|MEDIUM", pinned.target));
}
