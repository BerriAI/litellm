//! The replay body of a shadow-sampled request on Redis (design §8.24.7): sealed bytes read back
//! unchanged, never shared between organizations, expiring on their own.

use std::time::Duration;

use litellm_domain::ids::{OrgId, RequestId};
use litellm_infra_redis::{KeySpace, RedisShadowStage};
use litellm_ports::smart_state::ShadowStage;
use litellm_test_suite::redis::TestRedis;
use redis::AsyncCommands;
use ulid::Ulid;

use super::limiter::connect;

async fn store(t: &TestRedis) -> RedisShadowStage {
    RedisShadowStage::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn request() -> RequestId {
    RequestId::from_ulid(Ulid::new())
}

#[tokio::test]
async fn sealed_bytes_are_read_back_unchanged() {
    let t = TestRedis::new("shadow_stage_roundtrip").unwrap();
    let store = store(&t).await;
    let (org, id) = (OrgId::new(Ulid::new()), request());
    let bytes = vec![0u8, 255, 7, 0, 13];
    assert_eq!(store.get(org, id).await.unwrap(), None);
    store
        .set(org, id, &bytes, Duration::from_secs(60))
        .await
        .unwrap();
    assert_eq!(store.get(org, id).await.unwrap(), Some(bytes));
}

#[tokio::test]
async fn the_same_request_id_in_another_organization_reads_nothing() {
    let t = TestRedis::new("shadow_stage_isolation").unwrap();
    let store = store(&t).await;
    let (a, b, id) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()), request());
    store
        .set(a, id, b"mine", Duration::from_secs(60))
        .await
        .unwrap();
    assert_eq!(store.get(a, id).await.unwrap(), Some(b"mine".to_vec()));
    assert_eq!(store.get(b, id).await.unwrap(), None);
}

#[tokio::test]
async fn the_body_expires_after_its_lifetime_and_the_key_names_only_ids() {
    let t = TestRedis::new("shadow_stage_ttl").unwrap();
    let store = store(&t).await;
    let (org, id) = (OrgId::new(Ulid::new()), request());
    store
        .set(org, id, b"x", Duration::from_secs(5))
        .await
        .unwrap();
    let mut connection = t.connection().await.unwrap();
    let keys: Vec<String> = connection
        .keys(format!("{}shs:*", t.prefix()))
        .await
        .unwrap();
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert!(keys[0].contains(&org.to_string()), "{}", keys[0]);
    assert!(keys[0].contains(&id.to_string()), "{}", keys[0]);
    let left: i64 = connection.pttl(&keys[0]).await.unwrap();
    assert!(0 < left && left <= 5_000, "{left}");
}
