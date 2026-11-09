//! The wake-up of the readers of a background Response (design §8.18.4.1): only the highest
//! persisted `seq` travels, on `{prefix}bg:{response_id}` of the case's own `lgwtest:` prefix.

use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::ids::ResponseId;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisEventWake, RedisMode};
use litellm_ports::responses::EventWake;
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use super::limiter::connect;

fn response() -> ResponseId {
    ResponseId::from_ulid(Ulid::new())
}

async fn wake_of(t: &TestRedis) -> RedisEventWake {
    RedisEventWake::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn a_published_max_seq_reaches_the_subscriber_of_that_response_only() {
    let t = TestRedis::new("bg_wake_roundtrip").unwrap();
    let wake = wake_of(&t).await;
    let (mine, other) = (response(), response());
    let mut stream = wake.subscribe(&mine).await;
    wake.publish(&other, 99).await;
    wake.publish(&mine, 7).await;
    wake.publish(&mine, 12).await;
    let first = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap();
    let second = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap();
    assert_eq!((first, second), (Some(7), Some(12)));
    assert!(
        tokio::time::timeout(Duration::from_millis(300), stream.next())
            .await
            .is_err(),
        "nothing else was announced for this response"
    );
}

#[tokio::test]
async fn the_channel_is_the_background_key_of_the_response() {
    let t = TestRedis::new("bg_wake_channel").unwrap();
    let id = response();
    let channel = KeySpace::new(t.prefix()).background(&id.to_string());
    assert_eq!(channel, format!("{}bg:{{{id}}}", t.prefix()));
}

#[tokio::test]
async fn an_unreachable_redis_gives_an_empty_stream_and_a_silent_publish() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    });
    cfg.connect_timeout = Duration::from_millis(300);
    let t = TestRedis::new("bg_wake_down").unwrap();
    cfg.key_prefix = t.prefix().to_owned();
    let wake = RedisEventWake::new(RedisClient::connect_lazy(cfg), KeySpace::new(t.prefix()));
    let id = response();
    wake.publish(&id, 1).await;
    let mut stream = wake.subscribe(&id).await;
    assert_eq!(stream.next().await, None);
}
