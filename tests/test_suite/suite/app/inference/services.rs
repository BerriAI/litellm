//! The pieces the server assembles around the pipeline (plan Task 26): the longest a request
//! spends before its dispatch, and the bound on a cache lookup.

use std::time::{Duration, Instant};

use litellm_app::cache::{CacheDecision, MissReason};
use litellm_app::inference::{pre_dispatch_bound, within_lookup_timeout};

#[test]
fn the_pre_dispatch_bound_is_one_lookup_and_two_statements() {
    let millis = Duration::from_millis;
    assert_eq!(
        pre_dispatch_bound(millis(200), millis(2_000)),
        millis(4_200)
    );
    assert_eq!(
        pre_dispatch_bound(Duration::ZERO, millis(1_000)),
        millis(2_000)
    );
    assert_eq!(pre_dispatch_bound(millis(300), Duration::ZERO), millis(300));
    assert_eq!(
        pre_dispatch_bound(Duration::MAX, Duration::MAX),
        Duration::MAX,
        "an absurd configuration saturates instead of overflowing"
    );
}

#[tokio::test]
async fn a_cache_lookup_that_outlasts_its_bound_is_a_miss() {
    let started = Instant::now();
    let slow = within_lookup_timeout(Duration::from_millis(50), async {
        tokio::time::sleep(Duration::from_secs(30)).await;
        CacheDecision::Miss(MissReason::NotFound)
    })
    .await;
    assert!(
        matches!(slow, CacheDecision::Miss(MissReason::StoreUnavailable)),
        "{slow:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(5));

    let fast = within_lookup_timeout(Duration::from_secs(30), async {
        CacheDecision::Miss(MissReason::NotFound)
    })
    .await;
    assert!(
        matches!(fast, CacheDecision::Miss(MissReason::NotFound)),
        "{fast:?}"
    );
}
