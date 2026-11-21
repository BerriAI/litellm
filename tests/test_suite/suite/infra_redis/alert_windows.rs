//! The alert window counters on Redis (plan Task 66, design §8.22.1): key shapes, what a minute
//! keeps and when it expires.

use std::time::Duration;

use litellm_infra_redis::{KeySpace, RedisAlertWindows};
use litellm_ports::alerting::{AlertWindows, WindowKind};
use litellm_test_suite::redis::TestRedis;

use super::limiter::connect;

async fn windows(case: &str) -> (RedisAlertWindows, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let windows = RedisAlertWindows::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    (windows, redis)
}

#[tokio::test]
async fn a_minute_keeps_the_count_the_largest_value_and_the_first_sample() {
    let (windows, _redis) = windows("alert_windows_cell").await;
    windows
        .incr(WindowKind::Slow, "dep", 100, 2, 800, Some("first"))
        .await
        .unwrap();
    windows
        .incr(WindowKind::Slow, "dep", 100, 1, 500, Some("second"))
        .await
        .unwrap();
    windows
        .incr(WindowKind::Slow, "dep", 101, 4, 900, None)
        .await
        .unwrap();
    let cells = windows
        .read(WindowKind::Slow, "dep", 99, 102)
        .await
        .unwrap();
    assert_eq!(cells.len(), 2);
    assert_eq!(cells[0].0, 100);
    assert_eq!(cells[0].1.count, 3);
    assert_eq!(cells[0].1.max, 800);
    assert_eq!(cells[0].1.first.as_deref(), Some("first"));
    assert_eq!(cells[1].0, 101);
    assert_eq!(cells[1].1.count, 4);
    assert_eq!(cells[1].1.first, None);
}

#[tokio::test]
async fn kinds_and_subjects_do_not_share_cells() {
    let (windows, _redis) = windows("alert_windows_kinds").await;
    windows
        .incr(WindowKind::Err5xx, "dep", 5, 3, 3, None)
        .await
        .unwrap();
    windows
        .incr(WindowKind::RegionErr, "dep", 5, 7, 7, None)
        .await
        .unwrap();
    windows
        .incr(WindowKind::Err5xx, "other", 5, 1, 1, None)
        .await
        .unwrap();
    let read = |kind, subject| {
        let windows = &windows;
        async move { windows.read(kind, subject, 5, 5).await.unwrap() }
    };
    assert_eq!(read(WindowKind::Err5xx, "dep").await[0].1.count, 3);
    assert_eq!(read(WindowKind::RegionErr, "dep").await[0].1.count, 7);
    assert_eq!(read(WindowKind::Err5xx, "other").await[0].1.count, 1);
    assert!(read(WindowKind::Slow, "dep").await.is_empty());
}

#[tokio::test]
async fn cells_expire_after_fifteen_minutes() {
    let (windows, redis) = windows("alert_windows_ttl").await;
    windows
        .incr(WindowKind::Err5xx, "dep", 9, 1, 1, None)
        .await
        .unwrap();
    let key = windows.key(WindowKind::Err5xx, "dep", 9);
    let mut conn = redis.connection().await.unwrap();
    let ttl_ms: i64 = redis::cmd("PTTL")
        .arg(&key)
        .query_async(&mut conn)
        .await
        .unwrap();
    let limit = i64::try_from(Duration::from_secs(15 * 60).as_millis()).unwrap();
    assert!(
        ttl_ms > limit - 30_000 && ttl_ms <= limit,
        "ttl {ttl_ms} ms"
    );
}
