//! Affinity and the injectable random draw (plan Task 16; design §8.3).

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_domain::router::affinity::{AffinityKey, AffinityMode};
use litellm_domain::router::policy::AffinityPolicy;
use litellm_ports::health::HealthStore;

use super::fixture::{World, ask, routing};
use crate::support::bounded;

fn session_affinity() -> AffinityPolicy {
    AffinityPolicy {
        mode: AffinityMode::Session,
        ttl_s: NonZeroU32::new(60).unwrap(),
        prefix_messages: NonZeroUsize::MIN,
    }
}

fn session(id: &str) -> Option<AffinityKey> {
    Some(AffinityKey::Session(id.to_owned()))
}

#[tokio::test]
async fn same_session_same_deployment() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 0, 1];
        let g = w.group("gpt", routing(|r| r.affinity = Some(session_affinity())));
        let first = w.deployment(g, "openai");
        let second = w.deployment(g, "openai");
        let fx = w.start("router_affinity_session").await;

        let mut request = ask(g);
        request.affinity = session("s1");
        let opening = fx.route(&request).await.unwrap();
        let again = fx.route(&request).await.unwrap();
        request.affinity = session("s2");
        let other = fx.route(&request).await.unwrap();

        assert_eq!(
            (opening.deployment.id, opening.affinity_hit),
            (first, false)
        );
        assert_eq!((again.deployment.id, again.affinity_hit), (first, true));
        assert_eq!((other.deployment.id, other.affinity_hit), (second, false));
    })
    .await;
}

#[tokio::test]
async fn affinity_target_cooling_updates_mapping() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", routing(|r| r.affinity = Some(session_affinity())));
        let first = w.deployment(g, "openai");
        let second = w.deployment(g, "openai");
        let fx = w.start("router_affinity_cooling").await;
        let mut request = ask(g);
        request.affinity = session("s1");
        assert_eq!(fx.route(&request).await.unwrap().deployment.id, first);

        fx.cool(first, 30_000).await;
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        let moved = fx.route(&request).await.unwrap();

        assert_eq!((moved.deployment.id, moved.affinity_hit), (second, false));
        let key = request.affinity.as_ref().unwrap();
        assert_eq!(fx.store.affinity_get(key, g).await.unwrap(), Some(second));
    })
    .await;
}

#[tokio::test]
async fn weighted_random_draw_is_injectable() {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 1, 2, 3];
        let g = w.group("gpt", Default::default());
        let heavy = w.deployment_with(g, "openai", |row| row.weight = 3);
        let light = w.deployment_with(g, "openai", |row| row.weight = 1);
        let fx = w.start("router_draws").await;

        let mut request = ask(g);
        request.affinity = session("ignored");
        let mut picks = Vec::new();
        for _ in 0..4 {
            picks.push(fx.route(&request).await.unwrap().deployment.id);
        }

        assert_eq!(picks, vec![heavy, heavy, heavy, light]);
        assert_eq!(fx.store.affinity_reads.load(Ordering::SeqCst), 0);
    })
    .await;
}

#[tokio::test]
async fn affinity_store_errors_do_not_fail_routing() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", routing(|r| r.affinity = Some(session_affinity())));
        let only = w.deployment(g, "openai");
        let fx = w.start("router_affinity_errors").await;
        fx.store.fail_affinity_get.store(true, Ordering::SeqCst);
        fx.store.fail_affinity_set.store(true, Ordering::SeqCst);

        let mut request = ask(g);
        request.affinity = session("s1");
        let decision = fx.route(&request).await.unwrap();

        assert_eq!(
            (decision.deployment.id, decision.affinity_hit),
            (only, false)
        );
        assert_eq!(fx.store.affinity_reads.load(Ordering::SeqCst), 1);
    })
    .await;
}

#[test]
fn the_os_random_source_draws_fresh_values() {
    use litellm_app::OsRandom;
    use litellm_ports::clock::RandomDraw;

    let draws: std::collections::BTreeSet<u64> = (0..8).map(|_| OsRandom.draw()).collect();

    assert!(draws.len() > 1);
}

#[tokio::test]
async fn an_affinity_hit_refreshes_the_mapping_ttl() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", routing(|r| r.affinity = Some(session_affinity())));
        w.deployment(g, "openai");
        let fx = w.start("router_affinity_refresh").await;
        let mut request = ask(g);
        request.affinity = session("s1");
        fx.route(&request).await.unwrap();
        let mapping = format!(
            "{}aff:{{group:{g}}}:{}",
            fx.redis.prefix(),
            litellm_ports::health::affinity_digest_hex(request.affinity.as_ref().unwrap())
        );
        let mut conn = fx.redis.connection().await.unwrap();
        redis::cmd("PEXPIRE")
            .arg(&mapping)
            .arg(5_000)
            .query_async::<()>(&mut conn)
            .await
            .unwrap();

        let hit = fx.route(&request).await.unwrap();

        assert!(hit.affinity_hit);
        let left: i64 = redis::cmd("PTTL")
            .arg(&mapping)
            .query_async(&mut conn)
            .await
            .unwrap();
        assert!(left > 30_000, "{left}");
    })
    .await;
}
