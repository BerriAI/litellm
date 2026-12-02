//! Cache administration (plan P10 Task 23; design §8.23.26) over a real Redis (`lgwtest:`
//! prefix), PostgreSQL for the audit and the idempotency ledger.

use std::num::NonZeroU32;

use bytes::Bytes;
use litellm_app::UlidGen;
use litellm_app::admin::cache::{CacheAdminService, parse_cache_key};
use litellm_app::admin::failure::AdminFailure;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{TeamId, UserId};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_redis::{KeySpace, RedisCache, RedisCacheAdmin, RedisClient};
use litellm_ports::cache::{CacheEntry, CacheKey, CacheStore};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::redis::TestRedis;
use ulid::Ulid;

use crate::app::keys::{Fx, fixture};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

type Service = CacheAdminService<RedisCacheAdmin, PgIdempotencyRepo, PgAuditSink, UlidGen>;

struct Rig {
    fx: Fx,
    redis: TestRedis,
    client: RedisClient,
    store: RedisCache,
    service: Service,
}

async fn rig(case: &str) -> Rig {
    let fx = fixture(case).await;
    let redis = TestRedis::new(case).unwrap();
    let client = connect(&redis).await;
    let keys = || KeySpace::new(redis.prefix());
    let service = CacheAdminService::new(
        RedisCacheAdmin::new(client.clone(), keys()),
        PgIdempotencyRepo::new(&fx.h.pools),
        PgAuditSink::new(&fx.h.pools),
        UlidGen,
    );
    let store = RedisCache::new(client.clone(), keys());
    Rig {
        fx,
        redis,
        client,
        store,
        service,
    }
}

fn platform(user: UserId, role: Role) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: user.to_string(),
    }
}

fn key(team: TeamId, seed: u8) -> CacheKey {
    CacheKey {
        team,
        digest: [seed; 32],
    }
}

async fn put(rig: &Rig, k: &CacheKey) {
    rig.store
        .put(
            k,
            CacheEntry {
                payload: Bytes::from_static(b"sealed"),
                stored_at_ms: 1,
                ttl_s: NonZeroU32::new(600).unwrap(),
            },
        )
        .await
        .unwrap();
}

async fn present(rig: &Rig, k: &CacheKey) -> bool {
    rig.store.get(k).await.unwrap().is_some()
}

fn command_count(info: &str, command: &str) -> u64 {
    info.lines()
        .find_map(|line| line.strip_prefix(&format!("cmdstat_{command}:calls=")))
        .and_then(|rest| rest.split(',').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn flush_retires_one_namespace_and_leaves_others_readable() {
    bounded(async {
        let rig = rig("cache_flush_one").await;
        let other_team = TeamId::new(Ulid::new());
        let mine: Vec<CacheKey> = (1..=3).map(|n| key(rig.fx.team, n)).collect();
        let theirs = key(other_team, 9);
        for k in mine.iter().chain([&theirs]) {
            put(&rig, k).await;
        }
        let (reply, replayed) = rig
            .service
            .flush(&rig.fx.h.root, rig.fx.team, Some("flush-1"))
            .await
            .unwrap();
        assert!(!replayed);
        assert_eq!(reply.removed, 3);
        for k in &mine {
            assert!(!present(&rig, k).await);
        }
        assert!(
            present(&rig, &theirs).await,
            "another namespace stays readable"
        );
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'cache.namespace_flushed'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1);
        let again = rig
            .service
            .flush(&rig.fx.h.root, rig.fx.team, Some("flush-1"))
            .await
            .unwrap();
        assert!(
            again.1 && again.0.removed == 3,
            "a retry replays the answer"
        );
        let other_body = rig
            .service
            .flush(&rig.fx.h.root, other_team, Some("flush-1"))
            .await;
        assert_eq!(other_body.unwrap_err(), AdminFailure::IdempotencyMismatch);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn flush_never_issues_flushall_or_keys_commands() {
    bounded(async {
        let rig = rig("cache_flush_commands").await;
        put(&rig, &key(rig.fx.team, 1)).await;
        let before = rig.client.info("commandstats").await.unwrap();
        rig.service
            .flush(&rig.fx.h.root, rig.fx.team, Some("flush-cmds"))
            .await
            .unwrap();
        let after = rig.client.info("commandstats").await.unwrap();
        for forbidden in ["flushall", "flushdb", "keys"] {
            assert_eq!(
                command_count(&before, forbidden),
                command_count(&after, forbidden),
                "{forbidden} was issued"
            );
        }
        let _ = &rig.redis;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn info_exposes_only_the_fixed_field_subset() {
    bounded(async {
        let rig = rig("cache_info").await;
        let info = rig.service.info(&rig.fx.h.root).await.unwrap();
        assert!(info.used_memory_bytes > 0);
        let latency = rig.service.ping(&rig.fx.h.root).await.unwrap();
        assert!(latency < 5_000_000);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ping_reports_unavailable_when_redis_is_down() {
    bounded(async {
        let rig = rig("cache_ping_down").await;
        let dead = RedisClient::connect_lazy(litellm_infra_redis::RedisConfig::new(
            litellm_infra_redis::RedisMode::Single {
                url: litellm_util::secret::SecretValue::new("redis://127.0.0.1:1"),
            },
        ));
        let service = CacheAdminService::new(
            RedisCacheAdmin::new(dead, KeySpace::new("lgwtest:down:")),
            PgIdempotencyRepo::new(&rig.fx.h.pools),
            PgAuditSink::new(&rig.fx.h.pools),
            UlidGen,
        );
        assert_eq!(
            service.ping(&rig.fx.h.root).await.unwrap_err(),
            AdminFailure::Persistence
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_platform_admin_writes_and_platform_viewer_reads() {
    bounded(async {
        let rig = rig("cache_roles").await;
        let viewer_user = rig
            .fx
            .h
            .user("pv@example.test", Some(Role::PlatformViewer))
            .await;
        let viewer = platform(viewer_user, Role::PlatformViewer);
        rig.service.info(&viewer).await.unwrap();
        assert_eq!(
            rig.service
                .flush(&viewer, rig.fx.team, Some("v-1"))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            rig.service
                .delete_key(&viewer, key(rig.fx.team, 1))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        for denied in [&rig.fx.admin, &rig.fx.member] {
            assert_eq!(
                rig.service.info(denied).await.unwrap_err(),
                AdminFailure::Forbidden
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn flush_requires_an_idempotency_key_and_delete_removes_one_entry() {
    bounded(async {
        let rig = rig("cache_idem_delete").await;
        assert_eq!(
            rig.service
                .flush(&rig.fx.h.root, rig.fx.team, None)
                .await
                .unwrap_err(),
            AdminFailure::IdempotencyKeyRequired
        );
        let (a, b) = (key(rig.fx.team, 1), key(rig.fx.team, 2));
        put(&rig, &a).await;
        put(&rig, &b).await;
        rig.service.delete_key(&rig.fx.h.root, a).await.unwrap();
        assert!(!present(&rig, &a).await && present(&rig, &b).await);
    })
    .await;
}

#[test]
fn cache_key_text_names_a_team_and_a_32_byte_digest() {
    let team = TeamId::new(Ulid::new());
    let text = format!("{team}:{}", "ab".repeat(32));
    assert_eq!(parse_cache_key(&text).unwrap(), key(team, 0xab));
    for bad in [
        "nothing",
        &format!("{team}:zz"),
        &format!("{team}:abcd"),
        "x:00",
    ] {
        assert!(parse_cache_key(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn flush_clears_the_exact_object_and_semantic_layers_of_one_team() {
    use std::sync::Arc;

    use litellm_app::admin::cache::{LayeredCacheAdmin, SemanticFlush};
    use litellm_infra_cache_object::{ObjectLimits, S3CacheStore, S3Config};
    use litellm_infra_cache_semantic::{FlushScan, RedisSemanticStore};
    use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
    use litellm_ports::cache_admin::TeamFlush;
    use litellm_ports::semantic_cache::{EntryId, Namespace, SemanticEntry, SemanticStore};
    use litellm_test_suite::fake_s3::{Auth, FakeS3, egress_to};
    use litellm_util::secret::SecretValue;

    bounded(async {
        let case = "cache_flush_layers";
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let client = connect(&redis).await;
        let keys = || KeySpace::new(redis.prefix());
        let exact = RedisCache::new(client.clone(), keys());

        let server = FakeS3::start(Auth::None).await.unwrap();
        let endpoint = server.endpoint();
        let object = Arc::new(S3CacheStore::new(
            S3Config {
                endpoint: endpoint.clone(),
                region: "eu-west-1".to_owned(),
                bucket: "flush-bucket".to_owned(),
            },
            Arc::new(
                AwsAuth::new(AwsAuthConfig {
                    region: "eu-west-1".to_owned(),
                    static_keys: Some(("AKIDFLUSH".to_owned(), SecretValue::new("secret"), None)),
                    role_arn: None,
                    external_id: None,
                })
                .unwrap(),
            ),
            egress_to(&endpoint).unwrap(),
            crate::app::router::fixture::FixedClock::at_ms(10),
            ObjectLimits {
                max_object_bytes: 1 << 20,
                flush_page_size: 2,
                flush_max_pages: 10,
                flush_concurrency: 2,
            },
        ));
        let semantic = Arc::new(RedisSemanticStore::new(
            client.clone(),
            keys(),
            1000,
            FlushScan {
                count: 2,
                steps_per_call: 1,
            },
        ));
        let layers: Vec<Arc<dyn TeamFlush>> = vec![
            Arc::clone(&object) as Arc<dyn TeamFlush>,
            Arc::new(SemanticFlush(
                Arc::clone(&semantic) as Arc<dyn SemanticStore>
            )),
        ];
        let service = CacheAdminService::new(
            LayeredCacheAdmin::new(RedisCacheAdmin::new(client.clone(), keys()), layers),
            PgIdempotencyRepo::new(&fx.h.pools),
            PgAuditSink::new(&fx.h.pools),
            UlidGen,
        );

        let mine = fx.team;
        let theirs = TeamId::new(Ulid::new());
        let entry = |ttl_s| CacheEntry {
            payload: Bytes::from_static(b"sealed"),
            stored_at_ms: 1,
            ttl_s: NonZeroU32::new(ttl_s).unwrap(),
        };
        let vector = |id: u8| SemanticEntry {
            id: EntryId([id; 16]),
            vector: vec![1.0, 0.0],
            payload: Bytes::from_static(b"sealed"),
            ttl: NonZeroU32::new(600).unwrap(),
        };
        let ns = |team, seed| Namespace {
            team,
            digest: [seed; 32],
        };
        for team in [mine, theirs] {
            exact.put(&key(team, 1), entry(600)).await.unwrap();
            object.put(&key(team, 1), entry(600)).await.unwrap();
            semantic.put(&ns(team, 1), vector(1)).await.unwrap();
        }
        object.put(&key(mine, 2), entry(600)).await.unwrap();
        object.put(&key(mine, 3), entry(600)).await.unwrap();
        semantic.put(&ns(mine, 2), vector(2)).await.unwrap();

        let (reply, _) = service
            .flush(&fx.h.root, mine, Some("flush-layers"))
            .await
            .unwrap();
        assert_eq!(
            reply.removed,
            1 + 3 + 2,
            "one exact key, three objects, two vectors"
        );

        let near = [1.0, 0.0];
        assert_eq!(exact.get(&key(mine, 1)).await.unwrap(), None);
        for seed in 1..=3 {
            assert_eq!(object.get(&key(mine, seed)).await.unwrap(), None);
        }
        for seed in 1..=2 {
            assert!(
                semantic
                    .search(&ns(mine, seed), &near, 5, 0.0)
                    .await
                    .unwrap()
                    .is_empty()
            );
        }
        assert!(exact.get(&key(theirs, 1)).await.unwrap().is_some());
        assert!(object.get(&key(theirs, 1)).await.unwrap().is_some());
        assert_eq!(
            semantic
                .search(&ns(theirs, 1), &near, 5, 0.0)
                .await
                .unwrap()
                .len(),
            1
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delete_key_reaches_the_configured_object_l2_as_well_as_redis() {
    use std::sync::Arc;

    use litellm_app::admin::cache::LayeredCacheAdmin;
    use litellm_infra_cache_object::{ObjectLimits, S3CacheStore, S3Config};
    use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
    use litellm_ports::cache_admin::KeyDelete;
    use litellm_test_suite::fake_s3::{Auth, FakeS3, egress_to};
    use litellm_util::secret::SecretValue;

    bounded(async {
        let case = "cache_delete_key_object";
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let client = connect(&redis).await;
        let keys = || KeySpace::new(redis.prefix());
        let server = FakeS3::start(Auth::None).await.unwrap();
        let endpoint = server.endpoint();
        let object = Arc::new(S3CacheStore::new(
            S3Config {
                endpoint: endpoint.clone(),
                region: "eu-west-1".to_owned(),
                bucket: "delete-bucket".to_owned(),
            },
            Arc::new(
                AwsAuth::new(AwsAuthConfig {
                    region: "eu-west-1".to_owned(),
                    static_keys: Some(("AKIDDELETE".to_owned(), SecretValue::new("secret"), None)),
                    role_arn: None,
                    external_id: None,
                })
                .unwrap(),
            ),
            egress_to(&endpoint).unwrap(),
            crate::app::router::fixture::FixedClock::at_ms(10),
            ObjectLimits {
                max_object_bytes: 1 << 20,
                flush_page_size: 10,
                flush_max_pages: 10,
                flush_concurrency: 2,
            },
        ));
        let service = CacheAdminService::new(
            LayeredCacheAdmin::new(RedisCacheAdmin::new(client.clone(), keys()), Vec::new())
                .with_key_delete(Arc::clone(&object) as Arc<dyn KeyDelete>),
            PgIdempotencyRepo::new(&fx.h.pools),
            PgAuditSink::new(&fx.h.pools),
            UlidGen,
        );
        let (gone, kept) = (key(fx.team, 1), key(fx.team, 2));
        let entry = CacheEntry {
            payload: Bytes::from_static(b"sealed"),
            stored_at_ms: 10,
            ttl_s: NonZeroU32::new(600).unwrap(),
        };
        object.put(&gone, entry.clone()).await.unwrap();
        object.put(&kept, entry).await.unwrap();
        assert!(object.get(&gone).await.unwrap().is_some());

        service.delete_key(&fx.h.root, gone).await.unwrap();
        assert_eq!(
            object.get(&gone).await.unwrap(),
            None,
            "a deleted key no longer hits on the object L2"
        );
        assert!(
            object.get(&kept).await.unwrap().is_some(),
            "other keys stay"
        );
    })
    .await;
}
