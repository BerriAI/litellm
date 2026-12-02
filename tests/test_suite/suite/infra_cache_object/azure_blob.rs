use std::sync::Arc;

use litellm_infra_cache_object::{AzureBlobCacheStore, AzureBlobConfig};
use litellm_ports::cache::{CacheError, CacheStore};
use litellm_test_suite::fake_azure_blob::{self, FakeObjectStore, egress_to};

use super::{StaticToken, clock_at, entry, key, remaining_ttl_and_expiry, team};
use crate::infra_cache::store_contract;
use crate::support::bounded;

const CONTAINER: &str = "azure-cache";

fn store_for(
    server: &FakeObjectStore,
    token: Result<&'static str, &'static str>,
    clock: Arc<crate::app::router::fixture::FixedClock>,
) -> AzureBlobCacheStore {
    let endpoint = server.endpoint();
    AzureBlobCacheStore::new(
        AzureBlobConfig {
            endpoint: endpoint.clone(),
            container: CONTAINER.to_owned(),
        },
        Arc::new(StaticToken(token)),
        egress_to(&endpoint).unwrap(),
        clock,
        super::limits(1 << 20),
    )
}

#[tokio::test]
async fn azure_blob_store_honours_the_cache_store_contract() {
    bounded(async {
        let server = fake_azure_blob::start().await.unwrap();
        store_contract(&store_for(
            &server,
            Ok(fake_azure_blob::TOKEN),
            clock_at(10_000),
        ))
        .await;
    })
    .await;
}

#[tokio::test]
async fn azure_blob_request_shape_ttl_and_expiry() {
    bounded(async {
        let server = fake_azure_blob::start().await.unwrap();
        let clock = clock_at(0);
        let store = store_for(&server, Ok(fake_azure_blob::TOKEN), clock.clone());
        let team = team();
        store.put(&key(team, 0xef), entry(b"x", 60)).await.unwrap();
        assert_eq!(
            server.paths(),
            vec![format!("/{CONTAINER}/cache/{team}/{}", "ef".repeat(32))]
        );
        let sent = server.received().into_iter().next().unwrap();
        assert_eq!(sent.headers["x-ms-blob-type"], "BlockBlob");
        assert!(sent.headers.contains_key("x-ms-version"));
        assert_eq!(sent.headers["x-ms-meta-storedatms"], "1700000123456");
        assert_eq!(sent.headers["x-ms-meta-ttls"], "60");
        store.delete(&key(team, 0xef)).await.unwrap();
        remaining_ttl_and_expiry(&store, &clock, || server.paths()).await;
    })
    .await;
}

#[tokio::test]
async fn azure_blob_requests_use_their_credential_chain() {
    bounded(async {
        let server = fake_azure_blob::start().await.unwrap();
        let k = key(team(), 2);
        store_for(&server, Ok(fake_azure_blob::TOKEN), clock_at(0))
            .put(&k, entry(b"x", 60))
            .await
            .unwrap();
        let wrong = store_for(&server, Ok("not-the-token"), clock_at(0));
        assert_eq!(
            wrong.get(&k).await,
            Err(CacheError::Backend(
                "the object store refused the credentials".to_owned()
            ))
        );
        let before = server.received().len();
        let none = store_for(&server, Err("no credentials found"), clock_at(0));
        assert!(matches!(none.get(&k).await, Err(CacheError::Backend(_))));
        assert_eq!(server.received().len(), before);
    })
    .await;
}

#[tokio::test]
async fn azure_blob_team_flush_walks_listing_pages_and_removes_only_that_team() {
    bounded(async {
        let server = fake_azure_blob::start().await.unwrap();
        let store = store_for(&server, Ok(fake_azure_blob::TOKEN), clock_at(0));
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
            .filter(|r| r.uri.contains("comp=list"))
            .collect();
        assert!(lists.len() >= 3);
        for list in lists {
            assert!(list.uri.contains("restype=container"));
            assert!(list.headers.contains_key("x-ms-version"));
        }
    })
    .await;
}
