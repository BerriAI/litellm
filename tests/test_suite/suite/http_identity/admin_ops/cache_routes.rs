//! `/admin/v1/cache/*` over the real authentication chain and a real Redis (appendix A.2 g38):
//! the legacy `/cache/ping`, `/cache/redis/info`, `/cache/delete` and `/cache/flushall` as the
//! platform administrator's routes, with the refusals the design names (role, key shape,
//! idempotency).

use std::num::NonZeroU32;

use bytes::Bytes;
use http::{Method, StatusCode};
use litellm_domain::ids::TeamId;
use litellm_infra_redis::{KeySpace, RedisCache};
use litellm_ports::cache::{CacheEntry, CacheKey, CacheStore};
use serde_json::json;
use ulid::Ulid;

use super::ready;
use crate::http_identity::admin_identity::{AdminRig, code};
use crate::http_identity::body_json;

fn key(team: TeamId, seed: u8) -> CacheKey {
    CacheKey {
        team,
        digest: [seed; 32],
    }
}

fn name(key: &CacheKey) -> String {
    format!("{}:{}", key.team, hex::encode(key.digest))
}

fn store(rig: &AdminRig) -> RedisCache {
    RedisCache::new(
        rig.base.client.clone(),
        KeySpace::new(rig.base.redis.prefix()),
    )
}

async fn put(store: &RedisCache, key: &CacheKey) {
    store
        .put(
            key,
            CacheEntry {
                payload: Bytes::from_static(b"sealed"),
                stored_at_ms: 1,
                ttl_s: NonZeroU32::new(600).unwrap(),
            },
        )
        .await
        .unwrap();
}

async fn present(store: &RedisCache, key: &CacheKey) -> bool {
    store.get(key).await.unwrap().is_some()
}

#[tokio::test]
async fn cache_ping_and_info_answer_a_platform_administrator_and_refuse_everyone_else() {
    let rig = AdminRig::new("ops_cache_reads").await;
    ready(&rig).await;
    let store = store(&rig);
    put(&store, &key(rig.base.team, 1)).await;

    let admin = rig.admin_browser().await;
    let ping = admin.get("/admin/v1/cache/ping").send(&rig.app).await;
    assert_eq!(ping.status(), StatusCode::OK);
    let ping = body_json(ping).await;
    assert_eq!(ping["status"], json!("ok"));
    assert!(ping["latency_us"].is_u64(), "{ping}");

    let info = admin.get("/admin/v1/cache/info").send(&rig.app).await;
    assert_eq!(info.status(), StatusCode::OK);
    let info = body_json(info).await;
    let mut fields: Vec<&str> = info
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    fields.sort_unstable();
    assert_eq!(
        fields,
        [
            "keyspace_hits",
            "keyspace_keys",
            "keyspace_misses",
            "used_memory_bytes"
        ],
        "the statistics are a fixed subset"
    );
    assert!(info["keyspace_keys"].as_u64().unwrap() >= 1, "{info}");

    let org_admin = rig.browser_with("cache-oa@example.test", None, true).await;
    for path in ["/admin/v1/cache/ping", "/admin/v1/cache/info"] {
        let denied = org_admin.get(path).send(&rig.app).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{path}");
    }
    let anonymous = crate::http_identity::Req::get("/admin/v1/cache/ping")
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn cache_key_delete_removes_exactly_the_named_entry() {
    let rig = AdminRig::new("ops_cache_delete").await;
    ready(&rig).await;
    let store = store(&rig);
    let target = key(rig.base.team, 7);
    let sibling = key(rig.base.team, 8);
    let foreign = key(TeamId::new(Ulid::new()), 7);
    for k in [&target, &sibling, &foreign] {
        put(&store, k).await;
    }

    let admin = rig.admin_browser().await;
    let delete = |cache_key: String| {
        admin
            .write(Method::POST, "/admin/v1/cache/keys:delete")
            .json(&json!({"cache_key": cache_key}))
    };
    for bad in [
        "no-colon".to_owned(),
        format!("not-a-team:{}", "ab".repeat(32)),
        format!("{}:zz", rig.base.team),
        format!("{}:{}", rig.base.team, "ab".repeat(31)),
    ] {
        let refused = delete(bad.clone()).send(&rig.app).await;
        assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY, "{bad}");
    }
    let unknown_field = admin
        .write(Method::POST, "/admin/v1/cache/keys:delete")
        .json(&json!({"cache_key": name(&target), "all": true}))
        .send(&rig.app)
        .await;
    assert!(unknown_field.status().is_client_error());
    assert!(
        present(&store, &target).await,
        "a refused request removed nothing"
    );

    let org_admin = rig.browser_with("cache-oa2@example.test", None, true).await;
    let denied = org_admin
        .write(Method::POST, "/admin/v1/cache/keys:delete")
        .json(&json!({"cache_key": name(&target)}))
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    assert!(present(&store, &target).await);

    let deleted = delete(name(&target)).send(&rig.app).await;
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert!(!present(&store, &target).await);
    assert!(present(&store, &sibling).await, "another digest stays");
    assert!(
        present(&store, &foreign).await,
        "the same digest of another team stays"
    );
}

#[tokio::test]
async fn cache_flush_retires_one_namespace_and_replays_under_the_same_idempotency_key() {
    let rig = AdminRig::new("ops_cache_flush_all").await;
    ready(&rig).await;
    let store = store(&rig);
    let mine = [key(rig.base.team, 1), key(rig.base.team, 2)];
    let other_team = TeamId::new(Ulid::new());
    let theirs = key(other_team, 3);
    for k in mine.iter().chain([&theirs]) {
        put(&store, k).await;
    }

    let admin = rig.admin_browser().await;
    let flush = |namespace: String, idem: &str| {
        admin
            .write(Method::POST, "/admin/v1/cache/flush")
            .header("idempotency-key", idem)
            .json(&json!({"namespace": namespace}))
    };
    let bad = flush("not-a-team".to_owned(), "flush-bad")
        .send(&rig.app)
        .await;
    assert!(bad.status().is_client_error());

    let first = flush(rig.base.team.to_string(), "flush-routes-1")
        .send(&rig.app)
        .await;
    assert_eq!(first.status(), StatusCode::OK);
    let first = body_json(first).await;
    assert_eq!(first["removed"], json!(2));
    assert_eq!(first["replayed"], json!(false));
    for k in &mine {
        assert!(!present(&store, k).await);
    }
    assert!(present(&store, &theirs).await, "another namespace stays");

    let replay = flush(rig.base.team.to_string(), "flush-routes-1")
        .send(&rig.app)
        .await;
    assert_eq!(replay.status(), StatusCode::OK);
    let replay = body_json(replay).await;
    assert_eq!(replay["removed"], json!(2));
    assert_eq!(replay["replayed"], json!(true));

    let mismatch = flush(other_team.to_string(), "flush-routes-1")
        .send(&rig.app)
        .await;
    assert!(mismatch.status().is_client_error());
    assert_eq!(code(&body_json(mismatch).await), "idempotency_mismatch");
    assert!(
        present(&store, &theirs).await,
        "a mismatched key flushes nothing"
    );
}
