use std::sync::Arc;
use std::time::Duration;

use litellm_app::secrets::PlaintextCache;
use litellm_domain::ids::CredentialId;
use ulid::Ulid;
use zeroize::Zeroizing;

fn plaintext(s: &str) -> Arc<Zeroizing<Vec<u8>>> {
    Arc::new(Zeroizing::new(s.as_bytes().to_vec()))
}

#[tokio::test]
async fn plaintext_cache_is_keyed_by_version_and_evicts() {
    let cache = PlaintextCache::new(Duration::from_secs(300), 10_000);
    let id = CredentialId::new(Ulid::new());
    let id2 = CredentialId::new(Ulid::new());

    cache.insert(id, 1, plaintext("v1-secret")).await;
    assert_eq!(
        cache.get(id, 1).await.unwrap().as_slice(),
        b"v1-secret".as_slice()
    );
    assert!(cache.get(id, 2).await.is_none());

    cache.insert(id, 2, plaintext("v2-secret")).await;
    cache.insert(id2, 1, plaintext("other-secret")).await;
    cache.evict_credential(id).await;

    assert!(cache.get(id, 1).await.is_none());
    assert!(cache.get(id, 2).await.is_none());
    assert_eq!(
        cache.get(id2, 1).await.unwrap().as_slice(),
        b"other-secret".as_slice()
    );
}

#[tokio::test]
async fn plaintext_cache_expires_after_ttl() {
    let cache = PlaintextCache::new(Duration::from_millis(200), 10_000);
    let id = CredentialId::new(Ulid::new());
    cache.insert(id, 1, plaintext("short-lived")).await;
    assert!(cache.get(id, 1).await.is_some());
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(cache.get(id, 1).await.is_none());
}
