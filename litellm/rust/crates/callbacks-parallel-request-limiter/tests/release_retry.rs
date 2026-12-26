use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use litellm_callbacks::Abort;
use litellm_callbacks_parallel_request_limiter::{
    Descriptor, Engine, LimiterState, ParallelRequestLimiter, PreCallFacts, Settings,
    SlotAcquisition,
};
use litellm_circuit_breaker::{State, Transition};
use litellm_redis_client::{
    CallEvent, Credentials, FailureKind, Namespace, Operation, Outcome, RedisClient, RedisConfig,
    RedisEvents, Standalone, Target, Timeouts, commands,
};
use litellm_redis_store::{
    Remote, RequestRedis,
    rate_limits::{RateLimits, Scope},
};
use litellm_redis_testing::{RedisServer, TcpProxy, eventually};
use rstest::{fixture, rstest};
use serde_json::json;
use tokio::runtime::Handle;

const NO_ANSWER_AFTER: Duration = Duration::from_millis(200);
const AN_ANSWER_UNDER_ANY_LOAD: Duration = Duration::from_secs(30);

fn gauge_key(key: &str) -> String {
    format!("{{api_key:{key}}}:max_parallel_requests")
}

#[derive(Default)]
struct ScriptCalls(Mutex<Vec<Outcome>>);

impl ScriptCalls {
    fn count(&self, outcome: Outcome) -> usize {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter(|seen| **seen == outcome)
            .count()
    }
}

impl RedisEvents for ScriptCalls {
    fn call(&self, event: &CallEvent) {
        if event.operation == Operation::Script {
            self.0.lock().unwrap().push(event.outcome);
        }
    }

    fn breaker(&self, _: &Transition<State>) {}
}

struct Worker {
    limiter: ParallelRequestLimiter,
    client: RedisClient,
    proxy: TcpProxy,
    script_calls: Arc<ScriptCalls>,
}

impl Worker {
    async fn on(redis: &RedisServer, response: Duration) -> Self {
        let proxy = TcpProxy::start(redis.port()).await.unwrap();
        let script_calls = Arc::new(ScriptCalls::default());
        let client = RedisClient::new(RedisConfig {
            target: Target::Standalone(Standalone {
                host: "127.0.0.1".to_owned(),
                port: proxy.port(),
                tls: None,
                db: 0,
            }),
            credentials: Credentials::NONE,
            namespace: Namespace::default(),
            timeouts: Timeouts::new(response, None),
            breaker: None,
            events: Some(script_calls.clone()),
            health_check: None,
            keepalive: true,
        })
        .unwrap();
        let store = Arc::new(RateLimits::new(
            Some(Remote {
                client: client.clone(),
                default_ttl: Duration::from_secs(60),
            }),
            None,
        ));
        let engine = Engine::new(
            store,
            Settings {
                window_size: 60,
                tpm_reservation_enabled: true,
            },
            Arc::new(|| 1_700_000_000.5),
        )
        .with_release_retry_interval(Duration::from_millis(50));
        Self {
            limiter: ParallelRequestLimiter::new(engine),
            client,
            proxy,
            script_calls,
        }
    }

    async fn refusal(&self, state: &LimiterState, key: &str, limit: i64) -> Option<Abort> {
        let descriptors: Vec<Descriptor> = serde_json::from_value(json!([{
            "key": "api_key",
            "value": key,
            "rate_limit": {"max_parallel_requests": limit},
        }]))
        .unwrap();
        self.limiter
            .pre_call(
                state,
                PreCallFacts {
                    call_id: Some("call".into()),
                    descriptors,
                    requested_model: Some("gpt".into()),
                    ..PreCallFacts::default()
                },
                None,
            )
            .await
    }

    async fn release(&self, state: &LimiterState, on_the_post_call_batch: bool) {
        if on_the_post_call_batch {
            let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
            self.limiter
                .release_for_settlement(state, None, Some(&request))
                .await;
            request.flush_post().await;
        } else {
            self.limiter.release_on_disconnect(state).await;
        }
    }

    async fn release_a_slot_of(&self, key: &str) {
        self.limiter
            .engine()
            .release_slots(&SlotAcquisition {
                slot_id: "slot".to_owned(),
                gauges: vec![Scope {
                    descriptor: "api_key".to_owned(),
                    value: key.to_owned(),
                }],
            })
            .await;
    }

    async fn get_no_answer_on_the_open_connection(&self) {
        self.client
            .send(commands::get::<String>("warm"))
            .await
            .unwrap();
        self.proxy.blackhole_open_connections();
    }
}

#[fixture]
async fn redis() -> RedisServer {
    RedisServer::start().await.unwrap()
}

async fn slots(redis: &RedisServer, key: &str) -> usize {
    redis
        .cli(&["ZCARD", &gauge_key(key)])
        .await
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

async fn until_redis_holds_no_slot(redis: &RedisServer, key: &str) {
    eventually(async || (slots(redis, key).await == 0).then_some(())).await;
}

async fn reject_releases_of(redis: &RedisServer, key: &str) {
    let gauge = gauge_key(key);
    redis.cli(&["SET", &gauge, "text"]).await.unwrap();
    assert_eq!(redis.cli(&["TYPE", &gauge]).await.unwrap().trim(), "string");
}

#[rstest]
#[case::sent_at_once(false)]
#[case::on_the_post_call_batch(true)]
#[tokio::test]
async fn a_release_redis_did_not_get_frees_the_slot_in_redis_later(
    #[future(awt)] redis: RedisServer,
    #[case] on_the_post_call_batch: bool,
) {
    let worker = Worker::on(&redis, NO_ANSWER_AFTER).await;
    let state = LimiterState::default();
    assert_eq!(worker.refusal(&state, "k", 1).await, None);
    assert_eq!(slots(&redis, "k").await, 1);
    worker.get_no_answer_on_the_open_connection().await;

    worker.release(&state, on_the_post_call_batch).await;

    until_redis_holds_no_slot(&redis, "k").await;
    assert_eq!(worker.refusal(&LimiterState::default(), "k", 1).await, None);
}

#[rstest]
#[tokio::test]
async fn a_release_that_fails_after_the_list_emptied_is_sent_again(
    #[future(awt)] redis: RedisServer,
) {
    let worker = Worker::on(&redis, NO_ANSWER_AFTER).await;
    let first = LimiterState::default();
    assert_eq!(worker.refusal(&first, "k", 1).await, None);
    worker.get_no_answer_on_the_open_connection().await;
    worker.release(&first, false).await;
    until_redis_holds_no_slot(&redis, "k").await;
    let second = LimiterState::default();
    assert_eq!(worker.refusal(&second, "k", 1).await, None);
    worker.get_no_answer_on_the_open_connection().await;

    worker.release(&second, false).await;

    until_redis_holds_no_slot(&redis, "k").await;
}

#[rstest]
#[tokio::test]
async fn a_release_redis_accepted_is_not_sent_again(#[future(awt)] redis: RedisServer) {
    let worker = Worker::on(&redis, AN_ANSWER_UNDER_ANY_LOAD).await;
    reject_releases_of(&redis, "rejected").await;
    let accepted = LimiterState::default();
    assert_eq!(worker.refusal(&accepted, "k", 1).await, None);
    worker.release(&accepted, false).await;
    assert_eq!(slots(&redis, "k").await, 0);

    worker.release_a_slot_of("rejected").await;

    let rejected = Outcome::Failed(FailureKind::Server);
    eventually(async || (worker.script_calls.count(rejected) >= 3).then_some(())).await;
    assert_eq!(
        worker.script_calls.count(Outcome::Succeeded),
        2,
        "the acquire and the release that Redis accepted, each once"
    );
}

#[rstest]
#[tokio::test]
async fn a_release_redis_rejects_does_not_hold_back_the_releases_behind_it(
    #[future(awt)] redis: RedisServer,
) {
    let worker = Worker::on(&redis, NO_ANSWER_AFTER).await;
    reject_releases_of(&redis, "rejected").await;
    worker.release_a_slot_of("rejected").await;
    let state = LimiterState::default();
    assert_eq!(worker.refusal(&state, "k", 1).await, None);
    worker.get_no_answer_on_the_open_connection().await;

    worker.release(&state, false).await;

    until_redis_holds_no_slot(&redis, "k").await;
}
