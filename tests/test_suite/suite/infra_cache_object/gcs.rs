use std::sync::Arc;

use litellm_infra_cache_object::{GcsCacheStore, GcsConfig};
use litellm_ports::cache::{CacheError, CacheStore};
use litellm_test_suite::fake_gcs::{self, FakeObjectStore, egress_to};

use super::{StaticToken, clock_at, entry, key, remaining_ttl_and_expiry, team};
use crate::infra_cache::store_contract;
use crate::support::{bounded, capture_logs};

const BUCKET: &str = "gcs-cache";

fn store_for(
    server: &FakeObjectStore,
    token: Result<&'static str, &'static str>,
    clock: Arc<crate::app::router::fixture::FixedClock>,
) -> GcsCacheStore {
    let endpoint = server.endpoint();
    GcsCacheStore::new(
        GcsConfig {
            endpoint: endpoint.clone(),
            bucket: BUCKET.to_owned(),
        },
        Arc::new(StaticToken(token)),
        egress_to(&endpoint).unwrap(),
        clock,
        super::limits(1 << 20),
    )
}

#[tokio::test]
async fn gcs_store_honours_the_cache_store_contract() {
    bounded(async {
        let server = fake_gcs::start().await.unwrap();
        store_contract(&store_for(&server, Ok(fake_gcs::TOKEN), clock_at(10_000))).await;
    })
    .await;
}

#[tokio::test]
async fn gcs_remaining_ttl_expiry_and_object_name() {
    bounded(async {
        let server = fake_gcs::start().await.unwrap();
        let clock = clock_at(0);
        let store = store_for(&server, Ok(fake_gcs::TOKEN), clock.clone());
        let team = team();
        store.put(&key(team, 0xcd), entry(b"x", 60)).await.unwrap();
        assert_eq!(
            server.paths(),
            vec![format!("/{BUCKET}/cache/{team}/{}", "cd".repeat(32))]
        );
        let sent = server.received().into_iter().next().unwrap();
        assert_eq!(sent.headers["x-goog-meta-stored-at-ms"], "1700000123456");
        assert_eq!(sent.headers["x-goog-meta-ttl-s"], "60");
        store.delete(&key(team, 0xcd)).await.unwrap();
        remaining_ttl_and_expiry(&store, &clock, || server.paths()).await;
    })
    .await;
}

#[tokio::test]
async fn gcs_requests_use_their_credential_chain() {
    bounded(async {
        let server = fake_gcs::start().await.unwrap();
        let k = key(team(), 1);
        let good = store_for(&server, Ok(fake_gcs::TOKEN), clock_at(0));
        good.put(&k, entry(b"x", 60)).await.unwrap();
        for received in server.received() {
            assert_eq!(
                received.headers["authorization"],
                format!("Bearer {}", fake_gcs::TOKEN).as_str()
            );
        }
        let wrong = store_for(&server, Ok("not-the-token"), clock_at(0));
        assert_eq!(
            wrong.get(&k).await,
            Err(CacheError::Backend(
                "the object store refused the credentials".to_owned()
            ))
        );
        let before = server.received().len();
        let (logs, _guard) = capture_logs();
        let none = store_for(&server, Err("no credentials found"), clock_at(0));
        let error = none.get(&k).await.unwrap_err();
        assert!(matches!(error, CacheError::Backend(_)));
        assert_eq!(
            server.received().len(),
            before,
            "nothing is sent without a token"
        );
        let text = format!("{}{error:?}{none:?}", logs.text());
        for secret in [fake_gcs::TOKEN, "not-the-token"] {
            assert!(!text.contains(secret), "{secret} leaked");
        }
    })
    .await;
}

#[tokio::test]
async fn gcs_team_flush_walks_listing_pages_and_removes_only_that_team() {
    bounded(async {
        let server = fake_gcs::start().await.unwrap();
        let store = store_for(&server, Ok(fake_gcs::TOKEN), clock_at(0));
        super::team_flush_contract(
            &store,
            || server.paths(),
            |status| match status {
                Some(code) => server.answer_status(code),
                None => server.answer_ok(),
            },
        )
        .await;
        let lists: Vec<_> = server
            .received()
            .into_iter()
            .filter(|r| r.method == axum::http::Method::GET && r.uri.contains("prefix="))
            .collect();
        assert!(lists.len() >= 3);
        for list in lists {
            assert_eq!(
                list.headers["authorization"],
                format!("Bearer {}", fake_gcs::TOKEN).as_str()
            );
        }
    })
    .await;
}
