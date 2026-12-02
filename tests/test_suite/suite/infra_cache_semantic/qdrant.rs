use std::sync::Arc;

use axum::http::Method;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_infra_cache_semantic::{QdrantConfig, QdrantSemanticStore};
use litellm_ports::semantic_cache::{EntryId, SemanticError, SemanticStore};
use litellm_test_suite::fake_qdrant::{API_KEY, FakeQdrant};
use litellm_test_suite::fake_s3::egress_to;
use litellm_util::secret::SecretValue;

use super::{entry, namespace, team};
use crate::app::router::fixture::FixedClock;
use crate::support::{bounded, capture_logs};

const COLLECTION: &str = "semantic_test";
const NOW_MS: i64 = 1_800_000_000_000;

fn store_for(
    server: &FakeQdrant,
    key: Option<&str>,
    clock: Arc<FixedClock>,
) -> QdrantSemanticStore {
    let endpoint = server.endpoint();
    QdrantSemanticStore::new(
        QdrantConfig {
            endpoint: endpoint.clone(),
            collection: COLLECTION.to_owned(),
            api_key: key.map(SecretValue::new),
        },
        egress_to(&endpoint).unwrap(),
        clock,
    )
}

#[tokio::test]
async fn qdrant_creates_the_collection_and_ranks_within_the_namespace() {
    bounded(async {
        let server = FakeQdrant::start(true).await.unwrap();
        let store = store_for(&server, Some(API_KEY), FixedClock::at_ms(NOW_MS));
        let ns = namespace(team(), 1);
        store
            .put(&ns, entry(1, &[1.0, 0.0, 0.0], b"exact", 60))
            .await
            .unwrap();
        store
            .put(&ns, entry(2, &[0.9, 0.436, 0.0], b"near", 60))
            .await
            .unwrap();
        store
            .put(&ns, entry(3, &[0.0, 1.0, 0.0], b"far", 60))
            .await
            .unwrap();
        assert_eq!(server.dimensions(COLLECTION), Some(3));

        let hits = store.search(&ns, &[1.0, 0.0, 0.0], 10, 0.5).await.unwrap();
        let payloads: Vec<&[u8]> = hits.iter().map(|hit| hit.payload.as_ref()).collect();
        assert_eq!(payloads, [b"exact".as_ref(), b"near".as_ref()]);
        assert_eq!(hits[0].id, EntryId([1; 16]));
        assert_eq!(
            store
                .search(&ns, &[1.0, 0.0, 0.0], 1, -1.0)
                .await
                .unwrap()
                .len(),
            1
        );
        let creations = server
            .received()
            .iter()
            .filter(|r| r.method == Method::PUT && r.path == format!("/collections/{COLLECTION}"))
            .count();
        assert_eq!(creations, 1, "the collection is created once");
    })
    .await;
}

#[tokio::test]
async fn qdrant_namespaces_and_teams_never_meet() {
    bounded(async {
        let server = FakeQdrant::start(false).await.unwrap();
        let store = store_for(&server, None, FixedClock::at_ms(NOW_MS));
        let (team_a, team_b) = (team(), team());
        store
            .put(&namespace(team_a, 1), entry(1, &[1.0, 0.0], b"a", 60))
            .await
            .unwrap();
        for other in [namespace(team_b, 1), namespace(team_a, 2)] {
            assert!(
                store
                    .search(&other, &[1.0, 0.0], 10, -1.0)
                    .await
                    .unwrap()
                    .is_empty()
            );
        }
        let stored = server.payloads(COLLECTION);
        assert_eq!(stored.len(), 1);
        let ns = stored[0]["ns"].as_str().unwrap();
        assert!(
            ns.starts_with(&team_a.to_string()) && ns.ends_with(&"01".repeat(32)),
            "{ns}"
        );
        assert_eq!(
            STANDARD.decode(stored[0]["p"].as_str().unwrap()).unwrap(),
            b"a"
        );
    })
    .await;
}

#[tokio::test]
async fn qdrant_expired_points_are_not_returned_and_are_removed_on_put() {
    bounded(async {
        let server = FakeQdrant::start(false).await.unwrap();
        let clock = FixedClock::at_ms(NOW_MS);
        let store = store_for(&server, None, clock.clone());
        let ns = namespace(team(), 1);
        store
            .put(&ns, entry(1, &[1.0, 0.0], b"short", 10))
            .await
            .unwrap();
        clock.set_ms(NOW_MS + 11_000);
        assert!(
            store
                .search(&ns, &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
        store
            .put(&ns, entry(2, &[1.0, 0.0], b"long", 60))
            .await
            .unwrap();
        assert_eq!(
            server.payloads(COLLECTION).len(),
            1,
            "the expired point is deleted"
        );
        let hits = store.search(&ns, &[1.0, 0.0], 10, -1.0).await.unwrap();
        assert_eq!(hits.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn qdrant_delete_removes_one_point_of_the_namespace() {
    bounded(async {
        let server = FakeQdrant::start(false).await.unwrap();
        let store = store_for(&server, None, FixedClock::at_ms(NOW_MS));
        let (a, b) = (namespace(team(), 1), namespace(team(), 1));
        store
            .put(&a, entry(1, &[1.0, 0.0], b"a", 60))
            .await
            .unwrap();
        store
            .put(&b, entry(1, &[1.0, 0.0], b"b", 60))
            .await
            .unwrap();
        store.delete(&a, EntryId([1; 16])).await.unwrap();
        assert_eq!(server.payloads(COLLECTION).len(), 1);
        assert!(
            store
                .search(&a, &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            store.search(&b, &[1.0, 0.0], 10, -1.0).await.unwrap().len(),
            1
        );
    })
    .await;
}

#[tokio::test]
async fn qdrant_errors_are_classified_and_the_key_never_leaks() {
    bounded(async {
        let server = FakeQdrant::start(true).await.unwrap();
        let (logs, _guard) = capture_logs();
        let ns = namespace(team(), 1);
        let good = store_for(&server, Some(API_KEY), FixedClock::at_ms(NOW_MS));
        good.put(&ns, entry(1, &[1.0, 0.0], b"x", 60))
            .await
            .unwrap();
        for sent in server.received() {
            assert_eq!(sent.headers["api-key"], API_KEY);
        }
        let wrong = store_for(&server, Some("another-key"), FixedClock::at_ms(NOW_MS));
        let refused = wrong.search(&ns, &[1.0, 0.0], 3, 0.0).await.unwrap_err();
        assert!(matches!(refused, SemanticError::Backend(_)), "{refused:?}");

        for (status, expected) in [
            (503, SemanticError::Unavailable),
            (429, SemanticError::Unavailable),
        ] {
            server.answer_status(Some(status));
            assert_eq!(
                good.search(&ns, &[1.0, 0.0], 3, 0.0).await.unwrap_err(),
                expected
            );
        }
        server.answer_status(Some(400));
        assert!(matches!(
            good.search(&ns, &[1.0, 0.0], 3, 0.0).await.unwrap_err(),
            SemanticError::Backend(_)
        ));
        server.answer_status(None);
        let wrong_size = good
            .search(&ns, &[1.0, 0.0, 0.0], 3, 0.0)
            .await
            .unwrap_err();
        assert!(
            matches!(wrong_size, SemanticError::Backend(_)),
            "{wrong_size:?}"
        );
        let text = format!("{}{good:?}{wrong:?}", logs.text());
        for secret in [API_KEY, "another-key"] {
            assert!(!text.contains(secret), "{secret} leaked");
        }
        drop(server);
        assert_eq!(
            good.search(&ns, &[1.0, 0.0], 3, 0.0).await.unwrap_err(),
            SemanticError::Unavailable,
            "an unreachable server is unavailable"
        );
    })
    .await;
}

#[tokio::test]
async fn qdrant_team_flush_removes_the_points_of_that_team_only() {
    bounded(async {
        let server = FakeQdrant::start(false).await.unwrap();
        let store = store_for(&server, None, FixedClock::at_ms(NOW_MS));
        let (mine, theirs) = (team(), team());
        for seed in 1..=3 {
            store
                .put(&namespace(mine, seed), entry(seed, &[1.0, 0.0], b"m", 60))
                .await
                .unwrap();
        }
        store
            .put(&namespace(theirs, 1), entry(9, &[1.0, 0.0], b"t", 60))
            .await
            .unwrap();
        assert_eq!(server.payloads(COLLECTION).len(), 4);

        assert_eq!(store.flush_team(mine).await, Ok(3));
        let left = server.payloads(COLLECTION);
        assert_eq!(left.len(), 1);
        assert_eq!(left[0]["team"], theirs.to_string());
        assert!(
            store
                .search(&namespace(mine, 1), &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(store.flush_team(mine).await, Ok(0));

        server.answer_status(Some(503));
        assert_eq!(
            store.flush_team(theirs).await,
            Err(SemanticError::Unavailable)
        );
        server.answer_status(None);
        assert_eq!(
            server.payloads(COLLECTION).len(),
            1,
            "a failed flush removed nothing"
        );
    })
    .await;
}

#[tokio::test]
async fn qdrant_team_flush_of_a_collection_that_does_not_exist_removes_nothing() {
    bounded(async {
        let server = FakeQdrant::start(false).await.unwrap();
        let store = store_for(&server, None, FixedClock::at_ms(NOW_MS));
        assert_eq!(store.flush_team(team()).await, Ok(0));
    })
    .await;
}
