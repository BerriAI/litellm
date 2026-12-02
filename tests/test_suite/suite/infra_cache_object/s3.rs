use std::sync::Arc;

use litellm_infra_cache_object::{S3CacheStore, S3Config};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_ports::cache::{CacheError, CacheStore};
use litellm_ports::cache_admin::TeamFlush;
use litellm_test_suite::fake_s3::{Auth, FakeS3, egress_to};
use litellm_test_suite::sigv4::SigV4Credentials;
use litellm_util::secret::SecretValue;

use super::{clock_at, entry, is_backend_error, key, remaining_ttl_and_expiry, team};
use crate::app::router::fixture::FixedClock;
use crate::infra_cache::store_contract;
use crate::support::{bounded, capture_logs};

const BUCKET: &str = "cache-bucket";
const REGION: &str = "eu-west-1";
const ACCESS: &str = "AKIDCACHETEST";
const SECRET: &str = "cache-secret-key-value";

fn credentials(secret: &str) -> SigV4Credentials {
    SigV4Credentials {
        access_key: ACCESS.to_owned(),
        secret_key: secret.to_owned(),
        region: REGION.to_owned(),
        service: "s3".to_owned(),
    }
}

fn store_with(
    server: &FakeS3,
    secret: &str,
    clock: Arc<FixedClock>,
    max_object_bytes: usize,
) -> S3CacheStore {
    let auth = AwsAuth::new(AwsAuthConfig {
        region: REGION.to_owned(),
        static_keys: Some((ACCESS.to_owned(), SecretValue::new(secret), None)),
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    let endpoint = server.endpoint();
    S3CacheStore::new(
        S3Config {
            endpoint: endpoint.clone(),
            region: REGION.to_owned(),
            bucket: BUCKET.to_owned(),
        },
        Arc::new(auth),
        egress_to(&endpoint).unwrap(),
        clock,
        super::limits(max_object_bytes),
    )
}

async fn signed_server() -> FakeS3 {
    FakeS3::start(Auth::SigV4(credentials(SECRET)))
        .await
        .unwrap()
}

#[tokio::test]
async fn s3_store_honours_the_cache_store_contract() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(10_000), 1 << 20);
        store_contract(&store).await;
    })
    .await;
}

#[tokio::test]
async fn object_cache_get_returns_the_remaining_ttl() {
    bounded(async {
        let server = signed_server().await;
        let clock = clock_at(0);
        let store = store_with(&server, SECRET, clock.clone(), 1 << 20);
        remaining_ttl_and_expiry(&store, &clock, || server.paths()).await;
        assert!(
            server
                .received()
                .iter()
                .any(|r| r.method == axum::http::Method::DELETE),
            "the expired object is deleted with a DELETE"
        );
    })
    .await;
}

#[tokio::test]
async fn object_key_contains_only_team_id_and_hex_digest() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        let team = team();
        let k = key(team, 0xab);
        store.put(&k, entry(b"x", 60)).await.unwrap();
        let expected = format!("/{BUCKET}/cache/{team}/{}", "ab".repeat(32));
        assert_eq!(server.paths(), vec![expected]);
        let meta = server.received().into_iter().next().unwrap().headers;
        assert_eq!(meta["x-amz-meta-stored-at-ms"], "1700000123456");
        assert_eq!(meta["x-amz-meta-ttl-s"], "60");
    })
    .await;
}

#[tokio::test]
async fn payload_over_the_size_cap_is_not_stored() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 8);
        let k = key(team(), 1);
        store.put(&k, entry(b"12345678", 60)).await.unwrap();
        let over = store.put(&key(team(), 2), entry(b"123456789", 60)).await;
        assert!(over.as_ref().is_err_and(is_backend_error), "{over:?}");
        assert_eq!(
            server.paths().len(),
            1,
            "only the entry within the cap is stored"
        );
        assert_eq!(
            server.received().len(),
            1,
            "no request is made for the oversized one"
        );
    })
    .await;
}

#[tokio::test]
async fn backend_error_is_a_cache_error_and_never_a_panic() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        let k = key(team(), 5);
        for (status, unavailable) in [
            (500, true),
            (503, true),
            (429, true),
            (400, false),
            (403, false),
        ] {
            server.answer_status(status);
            let got = store.get(&k).await;
            let put = store.put(&k, entry(b"x", 60)).await;
            let delete = store.delete(&k).await;
            for result in [got.map(drop), put, delete] {
                let error = result.unwrap_err();
                assert_eq!(
                    error == CacheError::Unavailable,
                    unavailable,
                    "{status}: {error:?}"
                );
            }
        }
        server.answer_ok();
        drop(server);
        let refused = store.get(&k).await.unwrap_err();
        assert_eq!(
            refused,
            CacheError::Unavailable,
            "an unreachable store is unavailable"
        );
    })
    .await;
}

#[tokio::test]
async fn corrupt_metadata_is_a_corrupt_entry() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        let k = key(team(), 6);
        let path = format!("/{BUCKET}/cache/{}/{}", k.team, k.digest_hex());
        server.plant(&path, b"x", &[("x-amz-meta-ttl-s", "60")]);
        assert_eq!(store.get(&k).await, Err(CacheError::Corrupt));
        server.plant(
            &path,
            b"x",
            &[("x-amz-meta-stored-at-ms", "1"), ("x-amz-meta-ttl-s", "0")],
        );
        assert_eq!(store.get(&k).await, Err(CacheError::Corrupt));
    })
    .await;
}

#[tokio::test]
async fn bucket_and_host_come_from_bootstrap_config_only() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        for seed in 0..4 {
            let k = key(team(), seed);
            store.put(&k, entry(b"x", 60)).await.unwrap();
            store.get(&k).await.unwrap();
        }
        let host = server.endpoint().authority().to_owned();
        for received in server.received() {
            assert_eq!(received.headers["host"], host.as_str());
            assert!(
                received.uri.starts_with(&format!("/{BUCKET}/cache/")),
                "{}",
                received.uri
            );
        }
    })
    .await;
}

#[tokio::test]
async fn credentials_and_signatures_never_appear_in_logs_or_debug() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, "wrong-secret-material", clock_at(0), 1 << 20);
        let (logs, _guard) = capture_logs();
        let k = key(team(), 7);
        let refused = store.put(&k, entry(b"x", 60)).await.unwrap_err();
        let signature = server
            .received()
            .into_iter()
            .next()
            .and_then(|r| r.headers.get("authorization").cloned())
            .map(|v| v.to_str().unwrap().to_owned())
            .unwrap();
        let signature = signature.rsplit("Signature=").next().unwrap().to_owned();
        let text = format!("{}{refused}{refused:?}{store:?}", logs.text());
        for secret in ["wrong-secret-material", SECRET, signature.as_str()] {
            assert!(!text.contains(secret), "{secret} leaked");
        }
    })
    .await;
}

#[tokio::test]
async fn delete_removes_the_object() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        let k = key(team(), 8);
        store.put(&k, entry(b"x", 60)).await.unwrap();
        assert_eq!(server.paths().len(), 1);
        store.delete(&k).await.unwrap();
        assert!(server.paths().is_empty());
        store.delete(&k).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn s3_requests_are_signed_with_sigv4_using_the_credential_chain() {
    bounded(async {
        let server = signed_server().await;
        let good = store_with(&server, SECRET, clock_at(0), 1 << 20);
        let k = key(team(), 9);
        good.put(&k, entry(b"x", 60)).await.unwrap();
        assert!(good.get(&k).await.unwrap().is_some());
        for received in server.received() {
            let authorization = received.headers["authorization"].to_str().unwrap();
            assert!(
                authorization.starts_with("AWS4-HMAC-SHA256 "),
                "{authorization}"
            );
            assert!(received.headers.contains_key("x-amz-content-sha256"));
        }
        let wrong = store_with(&server, "another-secret", clock_at(0), 1 << 20);
        let refused = wrong.get(&k).await.unwrap_err();
        assert_eq!(
            refused,
            CacheError::Backend("the object store refused the credentials".to_owned())
        );
    })
    .await;
}

#[tokio::test]
async fn s3_team_flush_walks_listing_pages_and_removes_only_that_team() {
    bounded(async {
        let server = signed_server().await;
        let store = store_with(&server, SECRET, clock_at(0), 1 << 20);
        super::team_flush_contract(
            &store,
            || server.paths(),
            |status| match status {
                Some(code) => server.answer_status(code),
                None => server.answer_ok(),
            },
        )
        .await;
        let lists = server
            .received()
            .iter()
            .filter(|r| r.uri.contains("list-type=2"))
            .count();
        assert!(
            lists >= 3,
            "five objects in pages of two take three listings, saw {lists}"
        );
        for received in server
            .received()
            .iter()
            .filter(|r| r.uri.contains("list-type=2"))
        {
            assert!(
                received.headers["authorization"]
                    .to_str()
                    .unwrap()
                    .starts_with("AWS4-HMAC-SHA256 ")
            );
            // `cache/<team id>/`: the team id is a 26 character ULID, query encoded after the slash
            let prefix = received
                .uri
                .split("prefix=")
                .nth(1)
                .unwrap()
                .split('&')
                .next()
                .unwrap();
            assert!(
                prefix.starts_with("cache%2F")
                    && prefix.ends_with("%2F")
                    && prefix.len() == "cache%2F".len() + 26 + "%2F".len(),
                "{}",
                received.uri
            );
        }
    })
    .await;
}

#[tokio::test]
async fn s3_team_flush_stops_at_its_page_bound_with_an_error_to_repeat() {
    bounded(async {
        let server = signed_server().await;
        let mut bounded_limits = super::limits(1 << 20);
        bounded_limits.flush_max_pages = 1;
        let auth = AwsAuth::new(AwsAuthConfig {
            region: REGION.to_owned(),
            static_keys: Some((ACCESS.to_owned(), SecretValue::new(SECRET), None)),
            role_arn: None,
            external_id: None,
        })
        .unwrap();
        let endpoint = server.endpoint();
        let store = S3CacheStore::new(
            S3Config {
                endpoint: endpoint.clone(),
                region: REGION.to_owned(),
                bucket: BUCKET.to_owned(),
            },
            Arc::new(auth),
            egress_to(&endpoint).unwrap(),
            clock_at(0),
            bounded_limits,
        );
        let team = team();
        for seed in 1..=5 {
            store.put(&key(team, seed), entry(b"x", 60)).await.unwrap();
        }
        let first = store.flush_team(team).await.unwrap_err();
        assert!(is_backend_error(&first), "{first:?}");
        assert_eq!(server.paths().len(), 3, "the first page of two went");
    })
    .await;
}
