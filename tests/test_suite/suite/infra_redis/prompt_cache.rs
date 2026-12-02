//! `PromptCacheStore` on real Redis (design §8.3 affinity slot): an observation is readable by the
//! scope that wrote it and by no other team, organization or deployment, it is kept for the
//! retention period, and a store that is down answers with an error and never panics.

use litellm_domain::cache::prefix::{CacheObservation, OBSERVATION_RETENTION};
use litellm_domain::ids::{DeploymentId, OrgId, TeamId};
use litellm_infra_redis::prompt_cache::RedisPromptCache;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisMode};
use litellm_ports::prompt_cache::{ObservationScope, PromptCacheError, PromptCacheStore};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use redis::AsyncCommands;
use ulid::Ulid;

use super::limiter::connect;

fn scope() -> ObservationScope {
    ObservationScope {
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        deployment: DeploymentId::new(Ulid::new()),
    }
}

fn observation(fingerprint: &str, tokens: u64) -> CacheObservation {
    CacheObservation {
        fingerprint: fingerprint.to_owned(),
        cached_tokens: tokens,
        observed_at_ms: 1_000,
        expires_at_ms: 301_000,
    }
}

async fn store(t: &TestRedis) -> RedisPromptCache {
    RedisPromptCache::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn an_observation_is_read_back_by_its_own_scope_in_lookup_order() {
    let t = TestRedis::new("prompt_cache_roundtrip").unwrap();
    let store = store(&t).await;
    let scope = scope();
    store
        .record(&scope, &observation("fp-a", 1000))
        .await
        .unwrap();
    store
        .record(&scope, &observation("fp-c", 300))
        .await
        .unwrap();
    let wanted = ["fp-a".to_owned(), "fp-b".to_owned(), "fp-c".to_owned()];
    let found = store.read(&scope, &wanted).await.unwrap();
    assert_eq!(
        found,
        vec![
            Some(observation("fp-a", 1000)),
            None,
            Some(observation("fp-c", 300)),
        ]
    );
    assert!(store.read(&scope, &[]).await.unwrap().is_empty());
}

#[tokio::test]
async fn another_team_organization_or_deployment_never_reads_the_observation() {
    let t = TestRedis::new("prompt_cache_isolation").unwrap();
    let store = store(&t).await;
    let owner = scope();
    store
        .record(&owner, &observation("fp", 1000))
        .await
        .unwrap();
    let wanted = ["fp".to_owned()];
    for other in [
        ObservationScope {
            team: TeamId::new(Ulid::new()),
            ..owner
        },
        ObservationScope {
            org: OrgId::new(Ulid::new()),
            ..owner
        },
        ObservationScope {
            deployment: DeploymentId::new(Ulid::new()),
            ..owner
        },
    ] {
        assert_eq!(store.read(&other, &wanted).await.unwrap(), vec![None]);
    }
    assert_eq!(
        store.read(&owner, &wanted).await.unwrap(),
        vec![Some(observation("fp", 1000))]
    );
}

#[tokio::test]
async fn the_key_carries_the_team_and_no_prompt_text() {
    let t = TestRedis::new("prompt_cache_key").unwrap();
    let store = store(&t).await;
    let scope = scope();
    store
        .record(&scope, &observation("fp", 1000))
        .await
        .unwrap();
    let mut conn = t.connection().await.unwrap();
    let keys: Vec<String> = conn.keys(format!("{}pcp:*", t.prefix())).await.unwrap();
    assert_eq!(keys.len(), 1);
    assert!(keys[0].contains(&format!("{{deployment:{}}}", scope.deployment)));
    assert!(keys[0].contains(&format!("org:{}", scope.org)));
    assert!(keys[0].contains(&format!("team:{}", scope.team)));
    let pttl: i64 = conn.pttl(&keys[0]).await.unwrap();
    let retention = i64::try_from(OBSERVATION_RETENTION.as_millis()).unwrap();
    assert!(pttl > retention - 5_000 && pttl <= retention, "{pttl}");
}

#[tokio::test]
async fn a_stored_record_of_another_fingerprint_or_that_does_not_parse_is_no_observation() {
    let t = TestRedis::new("prompt_cache_corrupt").unwrap();
    let store = store(&t).await;
    let scope = scope();
    store
        .record(&scope, &observation("fp", 1000))
        .await
        .unwrap();
    let mut conn = t.connection().await.unwrap();
    let keys: Vec<String> = conn.keys(format!("{}pcp:*", t.prefix())).await.unwrap();
    let wanted = ["fp".to_owned()];

    let wrong = serde_json::to_string(&observation("someone-else", 1000)).unwrap();
    let _: () = conn.set(&keys[0], wrong).await.unwrap();
    assert_eq!(store.read(&scope, &wanted).await.unwrap(), vec![None]);

    let _: () = conn.set(&keys[0], "not json").await.unwrap();
    assert_eq!(store.read(&scope, &wanted).await.unwrap(), vec![None]);
}

#[tokio::test]
async fn a_store_that_is_down_answers_with_an_error() {
    let cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new("redis://127.0.0.1:1".to_owned()),
    });
    let store = RedisPromptCache::new(RedisClient::connect_lazy(cfg), KeySpace::new("down:"));
    let scope = scope();
    assert_eq!(
        store.record(&scope, &observation("fp", 1)).await,
        Err(PromptCacheError::Unavailable)
    );
    assert_eq!(
        store.read(&scope, &["fp".to_owned()]).await,
        Err(PromptCacheError::Unavailable)
    );
}
