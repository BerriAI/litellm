use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::cache::{Fetched, TokenCache, needs_refresh};

fn at(secs: i64) -> Timestamp {
    Timestamp::from_second(1_800_000_000 + secs).unwrap()
}

#[test]
fn refresh_window_rule() {
    // (lifetime_s, remaining_s, expected): window = max(60s, 10% of lifetime).
    let table = [
        (3600, 361, false),
        (3600, 360, false),
        (3600, 359, true),
        (300, 61, false),
        (300, 59, true),
        (3600, 0, true),
        (3600, -5, true),
    ];
    for (lifetime, remaining, expected) in table {
        let issued = at(0);
        let expires = at(lifetime);
        let now = expires - SignedDuration::from_secs(remaining);
        assert_eq!(
            needs_refresh(expires, issued, now),
            expected,
            "lifetime {lifetime}s remaining {remaining}s"
        );
    }
}

fn fetched(value: u32, expires: Option<Timestamp>) -> Result<Fetched<u32>, CloudAuthError> {
    Ok(Fetched {
        value,
        issued_at: Timestamp::now(),
        expires_at: expires,
    })
}

fn in_one_hour() -> Option<Timestamp> {
    Some(Timestamp::now() + SignedDuration::from_secs(3600))
}

#[tokio::test]
async fn concurrent_callers_share_one_refresh() {
    let cache = Arc::new(TokenCache::<u32>::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let cache = Arc::clone(&cache);
        let calls = Arc::clone(&calls);
        tasks.push(tokio::spawn(async move {
            cache
                .get_or_refresh(|| async {
                    calls.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    fetched(7, in_one_hour())
                })
                .await
        }));
    }
    for task in tasks {
        assert_eq!(task.await.unwrap().unwrap(), 7);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn fresh_value_is_served_without_refresh_and_stale_value_is_refreshed() {
    let cache = TokenCache::<u32>::new();
    let calls = AtomicUsize::new(0);
    let fetch = |value: u32, expires: Option<Timestamp>| {
        calls.fetch_add(1, Ordering::SeqCst);
        async move { fetched(value, expires) }
    };
    assert_eq!(
        cache
            .get_or_refresh(|| fetch(1, in_one_hour()))
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        cache
            .get_or_refresh(|| fetch(2, in_one_hour()))
            .await
            .unwrap(),
        1
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // A value that expires inside the refresh window is replaced on the next call.
    let stale = TokenCache::<u32>::new();
    let soon = Some(Timestamp::now() + SignedDuration::from_secs(30));
    assert_eq!(stale.get_or_refresh(|| fetch(10, soon)).await.unwrap(), 10);
    assert_eq!(
        stale
            .get_or_refresh(|| fetch(11, in_one_hour()))
            .await
            .unwrap(),
        11
    );
}

#[tokio::test]
async fn value_without_expiry_is_never_refreshed() {
    let cache = TokenCache::<u32>::new();
    assert_eq!(
        cache
            .get_or_refresh(|| async { fetched(1, None) })
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        cache
            .get_or_refresh(|| async { fetched(2, None) })
            .await
            .unwrap(),
        1
    );
}

#[tokio::test]
async fn failed_refresh_is_not_cached() {
    let cache = TokenCache::<u32>::new();
    let err = cache
        .get_or_refresh(|| async { Err(CloudAuthError::Token("boom".to_owned())) })
        .await
        .unwrap_err();
    assert_eq!(err, CloudAuthError::Token("boom".to_owned()));
    assert_eq!(
        cache
            .get_or_refresh(|| async { fetched(5, in_one_hour()) })
            .await
            .unwrap(),
        5
    );
}

#[tokio::test]
async fn concurrent_callers_share_one_failed_refresh() {
    let cache = Arc::new(TokenCache::<u32>::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let cache = Arc::clone(&cache);
        let calls = Arc::clone(&calls);
        tasks.push(tokio::spawn(async move {
            cache
                .get_or_refresh(|| async {
                    calls.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    Err(CloudAuthError::Token("boom".to_owned()))
                })
                .await
        }));
    }
    for task in tasks {
        assert_eq!(
            task.await.unwrap().unwrap_err(),
            CloudAuthError::Token("boom".to_owned())
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // Nothing was cached: the next caller refreshes again.
    assert_eq!(
        cache
            .get_or_refresh(|| async { fetched(9, in_one_hour()) })
            .await
            .unwrap(),
        9
    );
}

#[tokio::test]
async fn failed_refresh_serves_a_credential_that_is_still_valid() {
    let cache = TokenCache::<u32>::new();
    // Expires in 30s: inside the refresh window but not yet expired.
    let soon = Some(Timestamp::now() + SignedDuration::from_secs(30));
    cache
        .get_or_refresh(|| async { fetched(1, soon) })
        .await
        .unwrap();
    let served = cache
        .get_or_refresh(|| async { Err(CloudAuthError::Token("boom".to_owned())) })
        .await;
    assert_eq!(served.unwrap(), 1);

    // Already expired: the refresh error is returned.
    let expired = TokenCache::<u32>::new();
    let past = Some(Timestamp::now() - SignedDuration::from_secs(5));
    expired
        .get_or_refresh(|| async { fetched(2, past) })
        .await
        .unwrap();
    let err = expired
        .get_or_refresh(|| async { Err(CloudAuthError::Token("boom".to_owned())) })
        .await
        .unwrap_err();
    assert_eq!(err, CloudAuthError::Token("boom".to_owned()));
}
