mod support;

use std::{sync::Arc, time::Duration};

use litellm_redis_client::commands;
use litellm_redis_client::{Operation, RedisClient, Ttl};
use litellm_redis_store::Send as RedisSend;
use litellm_redis_store::{
    Number, RequestRedis,
    router_cooldowns::RouterCooldowns,
    spend_counters::{LostSeed, RESET_FENCE_TTL, Reading, SpendCounter, SpendCounters},
};
use litellm_redis_testing::{RedisDeployment, Topology};
use rstest::rstest;
use support::{COOLDOWN_POLICY, connect, connect_observed, remote, within};
use tokio::runtime::Handle;

const TTL: Duration = Duration::from_secs(60);
const COMMITTED_TTL: Duration = Duration::from_secs(300);
const LONG_DEADLINE: Duration = Duration::from_secs(60);

const READS: [(&str, Number); 4] = [
    ("7.25", Number::Float(7.25)),
    ("3", Number::Int(3)),
    ("0.0", Number::Float(0.0)),
    ("1e-05", Number::Float(1e-05)),
];

const SETS: [(Number, &str); 4] = [
    (Number::Float(0.0), "0.0"),
    (Number::Int(12), "12"),
    (Number::Float(1e-05), "1e-05"),
    (Number::Float(0.30000000000000004), "0.30000000000000004"),
];

const SET_MAXES: [(Number, &str); 3] = [
    (Number::Float(2.5), "2.5"),
    (Number::Int(100), "100"),
    (Number::Float(1e-05), "1e-05"),
];

fn team(id: &str) -> SpendCounter {
    SpendCounter::Team {
        team_id: id.to_owned(),
        window: None,
    }
}

fn committed(counter: SpendCounter) -> SpendCounter {
    SpendCounter::Committed(Box::new(counter))
}

fn store(client: Option<RedisClient>) -> Arc<SpendCounters> {
    Arc::new(SpendCounters::new(client.map(remote)))
}

/// Mirrored by `tests/unit/redis/stores/test_spend_counters.py`, which checks the same keys and
/// bytes against Python's own key builders and `RedisCache` codec.
#[rstest]
#[case::redis(Reading::Redis(Some(Number::Int(3))), "redis", Some(Number::Int(3)))]
#[case::redis_miss(Reading::Redis(None), "redis", None)]
#[case::memory(
    Reading::Memory(Some(Number::Float(2.5))),
    "memory",
    Some(Number::Float(2.5))
)]
fn a_reading_names_where_it_was_answered(
    #[case] reading: Reading,
    #[case] source: &str,
    #[case] value: Option<Number>,
) {
    assert_eq!(<&str>::from(reading), source);
    assert_eq!(reading.value(), value);
}

#[rstest]
#[case(
    SpendCounter::Key {
        token: "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b".to_owned(),
        window: None,
    },
    "spend:key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b"
)]
#[case(
    SpendCounter::Key {
        token: "88dc28d0".to_owned(),
        window: Some("30d".to_owned()),
    },
    "spend:key:88dc28d0:window:30d"
)]
#[case(
    SpendCounter::Team {
        team_id: "team-a".to_owned(),
        window: None,
    },
    "spend:team:team-a"
)]
#[case(
    SpendCounter::Team {
        team_id: "team-a".to_owned(),
        window: Some("1h".to_owned()),
    },
    "spend:team:team-a:window:1h"
)]
#[case(
    SpendCounter::TeamMember {
        user_id: "user:with:colons".to_owned(),
        team_id: "team-a".to_owned(),
    },
    "spend:team_member:user:with:colons:team-a"
)]
#[case(SpendCounter::User("user@example.com".to_owned()), "spend:user:user@example.com")]
#[case(
    SpendCounter::UserWindow {
        user_id: "user:window:1h".to_owned(),
        window: "1mo".to_owned(),
    },
    "spend:user_window:user:window:1h:1mo"
)]
#[case(SpendCounter::EndUser("customer é 1".to_owned()), "spend:end_user:customer é 1")]
#[case(SpendCounter::Org("org-1".to_owned()), "spend:org:org-1")]
#[case(SpendCounter::Tag("prod:eu".to_owned()), "spend:tag:prod:eu")]
#[case(SpendCounter::Project("proj-1".to_owned()), "spend:project:proj-1")]
#[case(
    SpendCounter::ModelAccessGroup("gpt-group".to_owned()),
    "spend:model_access_group:gpt-group"
)]
#[case(SpendCounter::ShadowEval("job-7".to_owned()), "spend:shadow_eval:job-7")]
#[case::committed_key(
    committed(SpendCounter::Key {
        token: "88dc28d0".to_owned(),
        window: None,
    }),
    "spend:committed:key:88dc28d0"
)]
#[case::committed_team(committed(team("team-a")), "spend:committed:team:team-a")]
#[case::committed_user(
    committed(SpendCounter::User("user@example.com".to_owned())),
    "spend:committed:user:user@example.com"
)]
#[case::committed_org(
    committed(SpendCounter::Org("org-1".to_owned())),
    "spend:committed:org:org-1"
)]
#[case::committed_end_user(
    committed(SpendCounter::EndUser("customer é 1".to_owned())),
    "spend:committed:end_user:customer é 1"
)]
fn every_counter_formats_and_parses_back_to_mains_key(
    #[case] counter: SpendCounter,
    #[case] key: &str,
) {
    assert_eq!(counter.key(), key);
    assert_eq!(SpendCounter::parse(key).unwrap(), counter, "{key}");
}

#[rstest]
#[case("spend_db_floor:spend:key:abc")]
#[case("virtual_key_spend:abc:gpt:1d")]
#[case("spend:unknown:abc")]
#[case("spend:team_member:no-team")]
#[case::user_window_without_duration("spend:user_window:no-duration")]
#[case::user_window_without_user("spend:user_window::1h")]
#[case::committed_user_window("spend:committed:user_window:u:1h")]
#[case("spend:")]
#[case::committed_window("spend:committed:key:abc:window:1d")]
#[case::committed_tag("spend:committed:tag:prod")]
#[case::committed_team_member("spend:committed:team_member:user:team-a")]
#[case::committed_twice("spend:committed:committed:key:abc")]
#[case::committed_nothing("spend:committed:")]
fn keys_outside_the_spend_counter_keyspace_are_refused(#[case] key: &str) {
    assert!(SpendCounter::parse(key).is_err(), "{key}");
}

#[rstest]
#[tokio::test]
async fn reads_values_python_wrote_and_a_clean_miss_is_a_redis_answer(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let counters = (0..READS.len())
        .map(|index| team(&format!("t{index}")))
        .collect::<Vec<_>>();
    for ((bytes, _), counter) in READS.iter().zip(&counters) {
        raw.send(commands::set(&counter.key(), *bytes, TTL))
            .await
            .unwrap();
    }
    let expected = READS
        .iter()
        .map(|(_, spend)| Some(*spend))
        .collect::<Vec<_>>();

    for (counter, value) in counters.iter().zip(&expected) {
        assert_eq!(store.read(counter).await.unwrap(), Reading::Redis(*value));
    }
    assert_eq!(
        store
            .read_many(RedisSend::Now, &counters)
            .unwrap()
            .await
            .unwrap(),
        Some(expected)
    );
    assert_eq!(
        store.read(&team("absent")).await.unwrap(),
        Reading::Redis(None)
    );
}

#[rstest]
#[tokio::test]
async fn resets_and_repairs_write_mains_bytes_with_the_redis_ttl(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let counter = team("t");

    for (spend, bytes) in SETS {
        store.set(&counter, spend, None).await.unwrap();
        assert_eq!(
            raw.send(commands::get::<String>(&counter.key()))
                .await
                .unwrap(),
            Some(bytes.to_owned())
        );
    }
    let unreset = team("unreset");
    for (spend, bytes) in SET_MAXES {
        raw.send(commands::del(&[&unreset.key()])).await.unwrap();
        let repaired = store.set_max(&unreset, spend).await.unwrap();
        assert_eq!(
            raw.send(commands::get::<String>(&unreset.key()))
                .await
                .unwrap(),
            Some(bytes.to_owned())
        );
        assert_eq!(repaired, Some(Number::Float(spend.as_f64())));
    }
    store
        .set(&counter, Number::Int(5), Some(Duration::from_secs(30)))
        .await
        .unwrap();
    let Ttl::Expires(remaining) = raw.send(commands::ttl(&counter.key())).await.unwrap() else {
        panic!("a reset counter has no TTL");
    };
    assert!(within(remaining, 30), "{remaining:?}");
}

#[rstest]
#[tokio::test]
async fn set_max_only_ever_raises_a_counter(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let counter = SpendCounter::Key {
        token: "hashed".to_owned(),
        window: None,
    };
    store.increment(&counter, Number::Float(9.5)).await.unwrap();

    let lower = store.set_max(&counter, Number::Float(4.0)).await.unwrap();
    let higher = store.set_max(&counter, Number::Float(12.0)).await.unwrap();

    assert_eq!(lower, Some(Number::Float(9.5)));
    assert_eq!(higher, Some(Number::Float(12.0)));
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("12.0".to_owned())
    );
    let Ttl::Expires(remaining) = raw.send(commands::ttl(&counter.key())).await.unwrap() else {
        panic!("a repaired counter has no TTL");
    };
    assert!(within(remaining, 60), "{remaining:?}");
    assert_eq!(
        store.get_local(&counter).unwrap(),
        Some(Number::Float(12.0))
    );
}

/// A pod on a release before the escaped member key counts a member under the unescaped key, so
/// during a rolling upgrade both pods must add to that one Redis counter.
#[rstest]
#[case::colon("idp:group")]
#[case::percent("a%3Ab")]
#[tokio::test]
async fn a_team_member_counter_is_shared_with_pods_that_write_the_unescaped_key(
    #[case] team_id: &str,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let member = SpendCounter::TeamMember {
        user_id: "u".to_owned(),
        team_id: team_id.to_owned(),
    };
    let older_pods_key = format!("spend:team_member:u:{team_id}");
    raw.send(commands::set(&older_pods_key, "2.0", TTL))
        .await
        .unwrap();

    assert_eq!(
        store.read(&member).await.unwrap(),
        Reading::Redis(Some(Number::Float(2.0)))
    );
    assert_eq!(
        store.increment(&member, Number::Float(0.5)).await.unwrap(),
        Number::Float(2.5)
    );
    assert_eq!(
        raw.send(commands::get::<String>(&older_pods_key))
            .await
            .unwrap(),
        Some("2.5".to_owned())
    );
    assert_eq!(
        raw.send(commands::get::<String>(&member.key()))
            .await
            .unwrap(),
        None
    );
    assert_eq!(store.get_local(&member).unwrap(), Some(Number::Float(2.5)));
}

#[rstest]
#[tokio::test]
async fn increments_refresh_the_ttl_and_mirror_the_shared_total_into_memory(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let (client, trips) = connect_observed(&deployment);
    let other_pod = store(Some(connect(&deployment)));
    let store = store(Some(client));
    let [first, second] = [team("a"), team("b")];
    other_pod
        .increment(&first, Number::Float(1.25))
        .await
        .unwrap();
    raw.send(commands::expire(&first.key(), Duration::from_secs(5)))
        .await
        .unwrap();

    let totals = store
        .increment_many(&[
            (first.clone(), Number::Float(0.5)),
            (second.clone(), Number::Int(2)),
        ])
        .await
        .unwrap();

    assert_eq!(totals, [Number::Float(1.75), Number::Float(2.0)]);
    assert_eq!(trips.seen(), [Operation::Pipeline { ops: 2 }]);
    let Ttl::Expires(remaining) = raw.send(commands::ttl(&first.key())).await.unwrap() else {
        panic!("an incremented counter has no TTL");
    };
    assert!(within(remaining, 60), "{remaining:?}");
    assert_eq!(
        raw.send(commands::get::<String>(&first.key()))
            .await
            .unwrap(),
        Some("1.75".to_owned())
    );
    assert_eq!(store.get_local(&first).unwrap(), Some(Number::Float(1.75)));
    assert_eq!(store.get_local(&second).unwrap(), Some(Number::Float(2.0)));
}

#[rstest]
#[tokio::test]
async fn a_post_call_increment_from_a_thread_without_a_runtime_lands_in_redis_and_memory(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let counter = team("t");

    let declared = std::thread::spawn({
        let (store, request, counter) = (Arc::clone(&store), request.clone(), counter.clone());
        move || store.increment_many_post_call(&request, &[(counter, Number::Float(3.5))])
    })
    .join()
    .expect("a Python thread has no Tokio context, and declaring there must not panic");
    request.flush_post().await;

    assert!(declared);
    let mirrored =
        litellm_redis_testing::eventually(async || store.get_local(&counter).unwrap()).await;
    assert_eq!(mirrored, Number::Float(3.5));
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("3.5".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn post_call_increments_wait_for_the_post_batch_then_land_in_memory(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let (client, trips) = connect_observed(&deployment);
    let store = store(Some(client));
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let counter = team("t");

    assert!(store.increment_many_post_call(&request, &[(counter.clone(), Number::Float(3.5))]));
    request.flush_pre().await;

    assert_eq!(store.get_local(&counter).unwrap(), None);
    assert!(trips.seen().is_empty());
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        None
    );

    request.flush_post().await;

    let increment = match topology {
        Topology::Standalone => Operation::Pipeline { ops: 1 },
        Topology::Cluster => Operation::Command("INCRBYFLOAT"),
    };
    assert_eq!(trips.seen(), [increment]);
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("3.5".to_owned())
    );
    assert_eq!(store.get_local(&counter).unwrap(), Some(Number::Float(3.5)));
}

#[rstest]
#[tokio::test]
async fn the_budget_read_rides_the_same_pre_call_pipeline_as_the_cooldown_read(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let (client, trips) = connect_observed(&deployment);
    let cooldowns = std::sync::Arc::new(RouterCooldowns::new(
        Some(remote(client.clone())),
        COOLDOWN_POLICY,
    ));
    let spend = store(Some(client));
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let counters = [
        SpendCounter::Key {
            token: "hashed".to_owned(),
            window: None,
        },
        team("t"),
    ];
    raw.send(commands::set(&counters[0].key(), "4.5", TTL))
        .await
        .unwrap();

    let active = cooldowns
        .active(RedisSend::PreCall(&request), &["dep-a".to_owned()])
        .unwrap();
    let budget = spend
        .read_many(RedisSend::PreCall(&request), &counters)
        .unwrap();
    request.flush_pre().await;

    let expected = match topology {
        Topology::Standalone => vec![Operation::Pipeline { ops: 2 }],
        Topology::Cluster => vec![Operation::Command("MGET"); 2],
    };
    assert_eq!(trips.seen(), expected);
    assert_eq!(active.await.unwrap(), vec![]);
    assert_eq!(
        budget.await.unwrap(),
        Some(vec![Some(Number::Float(4.5)), None])
    );
    assert_eq!(trips.seen().len(), expected.len());
}

#[rstest]
#[tokio::test]
async fn a_seed_lets_the_first_pod_win_and_others_answer_with_its_value(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let first = store(Some(connect(&deployment)));
    let second = store(Some(connect(&deployment)));
    let counter = SpendCounter::Org("org".to_owned());

    let won = first
        .seed(&counter, Number::Float(10.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    let lost = second
        .seed(&counter, Number::Float(99.0), LostSeed::Increment)
        .await
        .unwrap();

    assert_eq!([won, lost], [Number::Float(10.0), Number::Float(10.0)]);
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("10.0".to_owned())
    );
    let Ttl::Expires(remaining) = raw.send(commands::ttl(&counter.key())).await.unwrap() else {
        panic!("a seeded counter has no TTL");
    };
    assert!(within(remaining, 60), "{remaining:?}");
    assert_eq!(
        second.get_local(&counter).unwrap(),
        Some(Number::Float(10.0))
    );
}

#[rstest]
#[tokio::test]
async fn delete_drops_memory_and_redis_and_refresh_ttl_reports_whether_redis_held_it(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let counters = [team("a"), team("b")];
    for counter in &counters {
        store.increment(counter, Number::Int(1)).await.unwrap();
    }
    raw.send(commands::expire(&counters[0].key(), Duration::from_secs(5)))
        .await
        .unwrap();

    assert!(store.refresh_ttl(&counters[0]).await.unwrap());
    let Ttl::Expires(remaining) = raw.send(commands::ttl(&counters[0].key())).await.unwrap() else {
        panic!("a refreshed counter has no TTL");
    };
    assert!(within(remaining, 60), "{remaining:?}");

    store.delete(&counters).await.unwrap();

    for counter in &counters {
        assert_eq!(
            raw.send(commands::get::<String>(&counter.key()))
                .await
                .unwrap(),
            None
        );
        assert_eq!(store.get_local(counter).unwrap(), None);
    }
    assert!(!store.refresh_ttl(&counters[0]).await.unwrap());
}

// Python's read_spend_counter_cache_value: RedisCache.async_get_cache swallows a failed GET and
// returns None, an authoritative miss. Only the breaker guard's refusal raises into the fallback
// that reads this pod's memory
#[rstest]
#[tokio::test]
async fn a_failed_read_serves_the_local_counter_and_a_failed_increment_drops_the_counter() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let store = store(Some(connect(&deployment)));
    let [kept, failed] = [team("kept"), team("failed")];
    store.increment(&kept, Number::Float(2.0)).await.unwrap();
    store.increment(&failed, Number::Float(3.0)).await.unwrap();
    deployment.stop().await.unwrap();

    let read = store.read(&kept).await.unwrap();
    let increment = store.increment(&failed, Number::Float(1.0)).await;

    assert_eq!(read, Reading::Memory(Some(Number::Float(2.0))));
    assert!(increment.is_err());
    assert_eq!(store.get_local(&failed).unwrap(), None);
    assert_eq!(
        store
            .read_many(RedisSend::Now, &[kept])
            .unwrap()
            .await
            .unwrap(),
        None
    );
}

#[rstest]
#[tokio::test]
async fn a_read_with_an_open_breaker_serves_the_local_counter() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let breaker = litellm_circuit_breaker::Breaker::new(
        litellm_circuit_breaker::Config {
            failure_threshold: 1,
            recovery_timeout: Duration::from_secs(60),
            ..litellm_circuit_breaker::Config::default()
        },
        Box::new(|_| {}),
    );
    let store = store(Some(support::connect_guarded(&deployment, breaker)));
    let counter = team("t");
    store.increment(&counter, Number::Float(2.0)).await.unwrap();
    deployment.stop().await.unwrap();

    let failed = store.read(&counter).await.unwrap();
    let refused = store.read(&counter).await.unwrap();

    assert_eq!(failed, Reading::Memory(Some(Number::Float(2.0))));
    assert_eq!(refused, Reading::Memory(Some(Number::Float(2.0))));
}

// increment_in_memory calls async_increment_cache(local_only=True), which hands InMemoryCache no
// TTL, so the entry takes InMemoryCache's own default rather than spend_counter_cache's 60 s
#[test]
fn a_local_increment_outlives_the_default_in_memory_ttl() {
    let seconds = Arc::new(std::sync::atomic::AtomicU64::new(1_000));
    let now = {
        let seconds = seconds.clone();
        Arc::new(move || Duration::from_secs(seconds.load(std::sync::atomic::Ordering::SeqCst)))
    };
    let store = SpendCounters::with_clock(None, now);
    let counter = team("t");

    store.increment_local(&counter, Number::Int(1)).unwrap();
    seconds.fetch_add(61, std::sync::atomic::Ordering::SeqCst);

    assert_eq!(store.get_local(&counter).unwrap(), Some(Number::Int(1)));
}

#[rstest]
#[tokio::test]
async fn a_failed_post_call_increment_drops_the_counter_from_memory() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let store = store(Some(connect(&deployment)));
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let counter = team("t");
    store.increment(&counter, Number::Float(1.0)).await.unwrap();
    assert!(store.increment_many_post_call(
        &request,
        &[
            (counter.clone(), Number::Float(1.0)),
            (committed(counter.clone()), Number::Float(1.0)),
        ],
    ));
    deployment.stop().await.unwrap();

    request.flush_post().await;

    assert_eq!(store.get_local(&counter).unwrap(), None);
    assert!(request.tracked_writes_settled());
}

#[rstest]
#[tokio::test]
async fn the_request_tracks_only_its_committed_spend_charges_until_they_land(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let store = store(Some(connect(&deployment)));
    let live_only = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let charged = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    assert!(store.increment_many_post_call(&live_only, &[(team("t"), Number::Float(1.0))]));
    assert!(store.increment_many_post_call(
        &charged,
        &[
            (team("t"), Number::Float(1.0)),
            (committed(team("t")), Number::Float(1.0)),
        ],
    ));
    let before_the_batch_went_out = charged.tracked_writes_settled();
    live_only.flush_post().await;
    charged.flush_post().await;

    assert!(!before_the_batch_went_out);
    assert!(!live_only.tracked_writes_settled());
    assert!(charged.tracked_writes_settled());
}

#[rstest]
#[tokio::test]
async fn the_request_sees_its_committed_charge_settle_when_the_deadline_sends_the_batch(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    let request = RequestRedis::new(Handle::current(), Duration::from_millis(50));
    let counter = committed(team("t"));
    store
        .seed(&counter, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert!(store.increment_many_post_call(&request, &[(counter.clone(), Number::Float(2.5))]));

    assert!(!request.tracked_writes_settled());
    litellm_redis_testing::eventually(async || request.tracked_writes_settled().then_some(()))
        .await;
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("2.5".to_owned())
    );
}

#[rstest]
#[case::committed_twin(committed, 300)]
#[case::enforcement_counter(std::convert::identity, 60)]
#[tokio::test]
async fn every_write_gives_a_committed_twin_the_committed_ttl_and_other_counters_the_redis_ttl(
    #[case] counter_of: fn(SpendCounter) -> SpendCounter,
    #[case] ttl_seconds: u64,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    store.set_committed_ttl(COMMITTED_TTL);
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let [
        incremented,
        pipelined,
        post_call,
        seeded,
        repaired,
        refreshed,
    ] = ["a", "b", "c", "d", "e", "f"].map(|id| counter_of(team(id)));
    raw.send(commands::set(
        &refreshed.key(),
        "1.0",
        Duration::from_secs(5),
    ))
    .await
    .unwrap();
    for charged in [&incremented, &pipelined, &post_call] {
        store
            .seed(charged, Number::Float(0.0), LostSeed::ReturnSeed)
            .await
            .unwrap();
        raw.send(commands::del(&[&charged.key()])).await.unwrap();
    }

    store
        .increment(&incremented, Number::Float(1.0))
        .await
        .unwrap();
    store
        .increment_many(&[(pipelined.clone(), Number::Float(1.0))])
        .await
        .unwrap();
    assert!(store.increment_many_post_call(&request, &[(post_call.clone(), Number::Float(1.0))]));
    request.flush_post().await;
    store
        .seed(&seeded, Number::Float(1.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    store.set_max(&repaired, Number::Float(1.0)).await.unwrap();
    assert!(store.refresh_ttl(&refreshed).await.unwrap());

    let remaining =
        async |counter: &SpendCounter| match raw.send(commands::ttl(&counter.key())).await.unwrap()
        {
            Ttl::Expires(remaining) => remaining,
            other => panic!("{} has no TTL: {other:?}", counter.key()),
        };
    assert!(within(remaining(&incremented).await, ttl_seconds));
    assert!(within(remaining(&pipelined).await, ttl_seconds));
    assert!(within(remaining(&post_call).await, ttl_seconds));
    assert!(within(remaining(&seeded).await, ttl_seconds));
    assert!(within(remaining(&repaired).await, ttl_seconds));
    assert!(within(remaining(&refreshed).await, ttl_seconds));
}

/// A worker that seeded a twin vouches for it, so its charges renew the twin.
#[rstest]
#[tokio::test]
async fn a_post_call_charge_moves_a_committed_twins_expiry_out_to_the_committed_ttl(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let store = store(Some(connect(&deployment)));
    store.set_committed_ttl(COMMITTED_TTL);
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
    let counter = committed(team("t"));
    store
        .seed(&counter, Number::Float(1.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    assert!(
        raw.send(commands::expire(&counter.key(), Duration::from_secs(5)))
            .await
            .unwrap()
    );

    assert!(store.increment_many_post_call(&request, &[(counter.clone(), Number::Float(1.0))]));
    request.flush_post().await;

    assert!(request.tracked_writes_settled());
    match raw.send(commands::ttl(&counter.key())).await.unwrap() {
        Ttl::Expires(remaining) => assert!(within(remaining, COMMITTED_TTL.as_secs())),
        other => panic!("{} has no TTL: {other:?}", counter.key()),
    }
}

#[tokio::test]
async fn without_redis_counters_live_in_memory() {
    let store = store(None);
    let counter = team("t");
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    let totals = store
        .increment_many(&[
            (counter.clone(), Number::Int(2)),
            (counter.clone(), Number::Float(0.5)),
        ])
        .await
        .unwrap();
    let seeded = store
        .seed(&counter, Number::Float(1.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    let raised = store.set_max(&counter, Number::Float(7.0)).await.unwrap();

    assert_eq!(totals, [Number::Int(2), Number::Float(2.5)]);
    assert_eq!(seeded, Number::Float(2.5));
    assert_eq!(raised, None);
    assert_eq!(
        store.read(&counter).await.unwrap(),
        Reading::Memory(Some(Number::Float(7.0)))
    );
    assert!(!store.increment_many_post_call(&request, &[(counter.clone(), Number::Int(1))]));
    assert!(
        store
            .read_many(RedisSend::PreCall(&request), &[counter])
            .is_none()
    );
}

// Python's RedisCache: async_increment(refresh_ttl=True), MGET for a batched read, async_set_max as
// a plain EVAL, SET EX NX for a seed pipelined with reads of its reset fence and committed twin, and
// one multi-key DEL per chunk
#[rstest]
#[tokio::test]
async fn spend_counters_send_the_commands_main_sends(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let store = store(Some(connect(&deployment)));
    let counters = [team("a"), team("b")];
    deployment
        .cli_on_every_node(&["CONFIG", "RESETSTAT"])
        .await
        .unwrap();

    store
        .increment(&counters[0], Number::Float(1.5))
        .await
        .unwrap();
    store
        .read_many(RedisSend::Now, &counters)
        .unwrap()
        .await
        .unwrap()
        .unwrap();
    store
        .set_max(&counters[0], Number::Float(9.0))
        .await
        .unwrap();
    store
        .seed(&counters[1], Number::Float(2.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    store.delete(&counters).await.unwrap();

    // commandstats also counts the GETs, SET and EXPIRE the set_max script runs inside Redis
    let calls = async |command| support::calls(&deployment, command).await;
    assert_eq!(calls("incrbyfloat").await, 1);
    assert_eq!(calls("expire").await, 2);
    assert_eq!(calls("eval").await, 1);
    assert_eq!(calls("evalsha").await, 0);
    assert_eq!(calls("set").await, 2);
    assert!(calls("mget").await > 0);
    assert_eq!(calls("get").await, 4);
    assert!(calls("del").await > 0);
}

/// A second pod read the counter before an admin reset it, and its repair lands after the reset.
#[rstest]
#[tokio::test]
async fn a_repair_carrying_the_spend_from_before_a_reset_leaves_the_reset_standing(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let other_pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();
    assert!(matches!(
        other_pod.read(&counter).await.unwrap(),
        Reading::Redis(Some(spend)) if spend.as_f64() == 20.0
    ));

    pod.set(&counter, Number::Float(0.0), None).await.unwrap();
    let repaired = other_pod
        .set_max(&counter, Number::Float(20.0))
        .await
        .unwrap();

    assert_eq!(repaired, Some(Number::Float(0.0)));
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("0.0".to_owned())
    );
    assert_eq!(
        other_pod.get_local(&counter).unwrap(),
        Some(Number::Float(0.0))
    );
}

/// The scheduled budget reset drops the counter instead of zeroing it, so the next read reseeds
/// from the row; a repair that read the row before the reset must not refill it past the spend the
/// reset left, or at all when the reset did not know it.
#[rstest]
#[case::known(Some(Number::Float(0.0)), Some(Number::Float(0.0)))]
#[case::unknown(None, None)]
#[tokio::test]
async fn a_repair_carrying_the_spend_from_before_a_reset_cannot_refill_a_dropped_counter(
    #[case] left: Option<Number>,
    #[case] stored: Option<Number>,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let other_pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();

    pod.delete_after_reset(&[(counter.clone(), left)])
        .await
        .unwrap();
    let repaired = other_pod
        .set_max(&counter, Number::Float(20.0))
        .await
        .unwrap();

    assert_eq!(repaired, stored);
    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap()
            .map(|total| total.parse::<f64>().unwrap()),
        stored.map(|stored| stored.as_f64())
    );
    assert_eq!(other_pod.get_local(&counter).unwrap(), stored);
}

/// A second pod read the customer's counter before an admin reset it to $5, and the counter was
/// then dropped by an eviction: the repair restoring the durable floor still lands up to $5.
#[rstest]
#[tokio::test]
async fn a_repair_inside_a_resets_fence_still_restores_the_spend_the_reset_left(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.set(&counter, Number::Float(5.0), None).await.unwrap();
    pod.delete(std::slice::from_ref(&counter)).await.unwrap();
    pod.increment(&counter, Number::Float(0.75)).await.unwrap();

    let repaired = pod.set_max(&counter, Number::Float(5.0)).await.unwrap();

    assert_eq!(repaired, Some(Number::Float(5.0)));
}

/// An admin set a user's spend to $0.95 of a $1 budget, which drops the counter: the next request
/// seeds it from the row, and its charge has to land on top of that seed.
#[rstest]
#[tokio::test]
async fn a_seed_right_after_a_reset_keeps_the_rows_spend_for_the_charges_that_follow(
    #[values(LostSeed::ReturnSeed, LostSeed::Increment)] lost: LostSeed,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(0.2)).await.unwrap();

    pod.delete_after_reset(&[(counter.clone(), Some(Number::Float(0.95)))])
        .await
        .unwrap();
    let seeded = pod.seed(&counter, Number::Float(0.95), lost).await.unwrap();
    let total = pod.increment(&counter, Number::Float(0.1)).await.unwrap();

    assert_eq!(seeded, Number::Float(0.95));
    assert!((total.as_f64() - 1.05).abs() < 1e-9, "{total:?}");
}

/// A seed that read the row before a reset lands after it, so it comes down to the spend the reset
/// left, while a counter no reset touched seeds as read.
#[rstest]
#[tokio::test]
async fn a_seed_inside_a_resets_fence_comes_down_to_the_spend_the_reset_left(
    #[values(LostSeed::ReturnSeed, LostSeed::Increment)] lost: LostSeed,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let [dropped, untouched] = [team("dropped"), team("untouched")];

    pod.delete_after_reset(&[(dropped.clone(), Some(Number::Float(0.0)))])
        .await
        .unwrap();
    let seeds = [
        pod.seed(&dropped, Number::Float(20.0), lost).await.unwrap(),
        pod.seed(&untouched, Number::Float(20.0), lost)
            .await
            .unwrap(),
    ];

    assert_eq!(seeds.map(|seed| seed.as_f64()), [0.0, 20.0]);
    for (counter, total) in [(&dropped, 0.0), (&untouched, 20.0)] {
        assert_eq!(
            raw.send(commands::get::<String>(&counter.key()))
                .await
                .unwrap()
                .map(|stored| stored.parse::<f64>().unwrap()),
            Some(total)
        );
    }
}

/// A counter expired while its charges still wait on a batched DB write, so its row lags: the seed
/// comes up to its committed twin, while a row that caught up seeds as read.
#[rstest]
#[tokio::test]
async fn a_cold_counter_seeds_no_lower_than_its_committed_twin(
    #[values(LostSeed::ReturnSeed, LostSeed::Increment)] lost: LostSeed,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let [lagging, caught_up] = [team("lagging"), team("caught_up")];
    for counter in [&lagging, &caught_up] {
        let twin = committed(counter.clone());
        pod.seed(&twin, Number::Float(0.0), LostSeed::ReturnSeed)
            .await
            .unwrap();
        pod.increment(&twin, Number::Float(20.0)).await.unwrap();
    }

    let seeds = [
        pod.seed(&lagging, Number::Float(5.0), lost).await.unwrap(),
        pod.seed(&caught_up, Number::Float(25.0), lost)
            .await
            .unwrap(),
    ];

    assert_eq!(seeds.map(|seed| seed.as_f64()), [20.0, 25.0]);
    for (counter, total) in [(&lagging, 20.0), (&caught_up, 25.0)] {
        assert_eq!(
            raw.send(commands::get::<String>(&counter.key()))
                .await
                .unwrap()
                .map(|stored| stored.parse::<f64>().unwrap()),
            Some(total)
        );
    }
}

/// A worker's wall clock, moved by the test.
#[derive(Clone)]
struct WallClock(Arc<std::sync::atomic::AtomicU64>);

impl WallClock {
    fn at(at: Duration) -> Self {
        Self(Arc::new(std::sync::atomic::AtomicU64::new(
            u64::try_from(at.as_millis()).unwrap(),
        )))
    }

    fn move_to(&self, at: Duration) {
        self.0.store(
            u64::try_from(at.as_millis()).unwrap(),
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    fn worker(&self, deployment: &RedisDeployment) -> Arc<SpendCounters> {
        let now = Arc::clone(&self.0);
        let worker = Arc::new(SpendCounters::with_clock(
            Some(remote(connect(deployment))),
            Arc::new(move || Duration::from_millis(now.load(std::sync::atomic::Ordering::SeqCst))),
        ));
        worker.set_committed_ttl(COMMITTED_TTL);
        worker
    }
}

const STARTED: Duration = Duration::from_secs(1_800_000_000);
const A_MINUTE_LATER: Duration = Duration::from_secs(1_800_000_060);

/// A worker started at [`STARTED`] charges `twin`, whose TTL then tells a reader its last charge
/// was a minute before [`A_MINUTE_LATER`].
async fn charged_a_minute_ago(
    deployment: &RedisDeployment,
    twin: &SpendCounter,
) -> (WallClock, Arc<SpendCounters>) {
    let clock = WallClock::at(STARTED);
    let writer = clock.worker(deployment);
    writer.beat_writers().await.unwrap();
    writer
        .seed(twin, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    writer.increment(twin, Number::Float(20.0)).await.unwrap();
    assert!(
        connect(deployment)
            .send(commands::expire(
                &twin.key(),
                COMMITTED_TTL - Duration::from_secs(60)
            ))
            .await
            .unwrap()
    );
    (clock, writer)
}

/// Every worker that charged a twin has stopped, so its charges never reach the DB and a reset
/// Redis refused for the twin is never sent again: a worker started after the twin's last charge
/// seeds the cold counter from its row, and finds no twin under a counter without one.
#[rstest]
#[tokio::test]
async fn a_twin_whose_every_writer_stopped_no_longer_holds_a_cold_counter_up(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let counter = team("t");
    drop(charged_a_minute_ago(&deployment, &committed(counter.clone())).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    restarted.beat_writers().await.unwrap();

    assert_eq!(restarted.committed_spend(&counter).await.unwrap(), None);
    assert_eq!(
        restarted
            .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
            .await
            .unwrap()
            .as_f64(),
        5.0
    );
}

/// A worker that was running at the twin's last charge still beats, so its charges may still be on
/// their way to the DB. A reader that has not seen two of its own heartbeats reach Redis in a row,
/// the last one recent, cannot tell a stopped worker from one Redis refused. Both keep the twin,
/// but only a counter held up by a running writer lives its whole TTL.
#[rstest]
#[case::its_writer_still_runs(true, 2, Duration::ZERO)]
#[case::the_reader_beat_once(false, 1, Duration::ZERO)]
#[case::the_readers_last_beat_is_old(false, 2, Duration::from_secs(30))]
#[tokio::test]
async fn a_twin_holds_a_cold_counter_up_unless_every_writer_is_known_to_have_stopped(
    #[case] writer_still_runs: bool,
    #[case] reader_beats: usize,
    #[case] since_readers_last_beat: Duration,
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let counter = team("t");
    let (writer_clock, writer) =
        charged_a_minute_ago(&deployment, &committed(counter.clone())).await;
    let reader_clock = WallClock::at(A_MINUTE_LATER - since_readers_last_beat);
    let reader = reader_clock.worker(&deployment);
    for _ in 0..reader_beats {
        reader.beat_writers().await.unwrap();
    }
    reader_clock.move_to(A_MINUTE_LATER);
    if writer_still_runs {
        writer_clock.move_to(A_MINUTE_LATER);
        writer.beat_writers().await.unwrap();
    }

    assert_eq!(
        reader
            .committed_spend(&counter)
            .await
            .unwrap()
            .map(Number::as_f64),
        Some(20.0)
    );
    assert_eq!(
        reader
            .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
            .await
            .unwrap()
            .as_f64(),
        20.0
    );
    let Ttl::Expires(lives_for) = connect(&deployment)
        .send(commands::ttl(&counter.key()))
        .await
        .unwrap()
    else {
        panic!("the seeded counter should expire");
    };
    assert_eq!(lives_for > Duration::from_secs(2), writer_still_runs);
}

/// A worker that charges a twin keeps its own heartbeat in Redis, so a reader can tell it still runs.
#[tokio::test]
async fn a_worker_charging_a_twin_keeps_a_heartbeat_in_redis_on_its_own() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));

    pod.increment(&committed(team("t")), Number::Float(1.0))
        .await
        .unwrap();

    litellm_redis_testing::eventually(async || {
        let writers: i64 = raw
            .send(commands::eval_source(
                "return redis.call('ZCARD', KEYS[1])",
                &["spend_counter_writers"],
                0,
            ))
            .await
            .unwrap();
        (writers == 1).then_some(())
    })
    .await;
}

/// A heartbeat Redis refused means the next ones may be refused too, so the reader keeps the twin
/// until two in a row reach Redis again.
#[tokio::test]
async fn a_refused_heartbeat_keeps_the_twin_until_two_beats_in_a_row_reach_redis_again() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let counter = team("t");
    drop(charged_a_minute_ago(&deployment, &committed(counter.clone())).await);
    let reader = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    reader.beat_writers().await.unwrap();
    reader.beat_writers().await.unwrap();
    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "-eval"])
        .await
        .unwrap();
    let refused = reader.beat_writers().await;
    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "+eval"])
        .await
        .unwrap();
    let after_the_refusal = reader.committed_spend(&counter).await.unwrap();
    reader.beat_writers().await.unwrap();
    reader.beat_writers().await.unwrap();

    assert!(refused.is_err());
    assert_eq!(after_the_refusal.map(Number::as_f64), Some(20.0));
    assert_eq!(reader.committed_spend(&counter).await.unwrap(), None);
}

/// A worker restarted after every writer of a twin stopped seeds a cold counter from the twin
/// until it can judge the writers, but that counter lives only two heartbeats, so the next seed
/// drops the twin instead of keeping a reset key blocked for the counter's whole TTL.
#[tokio::test]
async fn a_counter_seeded_before_the_reader_can_judge_the_twins_writers_lives_two_heartbeats() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    drop(charged_a_minute_ago(&deployment, &committed(counter.clone())).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    let lives_for = async || match raw.send(commands::ttl(&counter.key())).await.unwrap() {
        Ttl::Expires(remaining) => remaining,
        other => panic!("the seeded counter should expire, found {other:?}"),
    };

    let unsure = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    let unsure_lives_for = lives_for().await;
    raw.send(commands::del(&[&counter.key()])).await.unwrap();
    restarted.beat_writers().await.unwrap();
    let judged = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(unsure.as_f64(), 20.0);
    assert!(
        unsure_lives_for <= Duration::from_secs(2),
        "{unsure_lives_for:?}"
    );
    assert_eq!(judged.as_f64(), 5.0);
    assert!(lives_for().await > Duration::from_secs(2));
}

/// A worker restarted after every writer of a twin stopped, as once Redis takes writes again after
/// all workers restarted, waits for its own heartbeat to reach Redis twice before it judges the
/// twin's writers, so its first seed already drops the twin instead of blocking a reset key.
#[rstest]
#[tokio::test]
async fn a_restarted_worker_judges_a_twins_writers_once_its_own_heartbeat_reaches_redis(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let counter = team("t");
    drop(charged_a_minute_ago(&deployment, &committed(counter.clone())).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);

    let seeded = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(seeded.as_f64(), 5.0);
}

/// Every writer of a twin stopped, taking a reset Redis refused with them, and a worker restarted
/// before it could judge the twin's writers charges it, as a request admitted before Redis took
/// writes again and finished after does. The charge leaves the twin's expiry alone, so once the
/// worker can judge, it still finds every writer stopped and seeds the cold counter from its row
/// instead of blocking the reset key for the twin's whole TTL.
#[rstest]
#[tokio::test]
async fn a_charge_from_a_worker_that_cannot_judge_a_twins_writers_does_not_renew_the_twin(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    let twin = committed(counter.clone());
    drop(charged_a_minute_ago(&deployment, &twin).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    assert!(restarted.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]));
    request.flush_post().await;
    let Ttl::Expires(left) = raw.send(commands::ttl(&twin.key())).await.unwrap() else {
        panic!("the twin should expire");
    };
    restarted.beat_writers().await.unwrap();
    let seeded = restarted
        .seed(&counter, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert!(left <= COMMITTED_TTL - Duration::from_secs(60), "{left:?}");
    assert_eq!(seeded.as_f64(), 0.0);
}

/// Every worker restarted at once, so none vouches for a twin the stopped workers charged. The
/// first charge of a restarted worker finds every writer stopped and drops the twin, and the worker
/// holds that charge and the next one back until the next request seeds the twin from its row, so
/// every charge of the restarted workers that has not reached the DB still holds the cold counter
/// up.
#[rstest]
#[tokio::test]
async fn a_restarted_workers_charges_hold_the_next_cold_counter_up_after_every_worker_restarted(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let counter = team("t");
    let twin = committed(counter.clone());
    drop(charged_a_minute_ago(&deployment, &twin).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    let read_twin = async || {
        restarted
            .read_many(RedisSend::Now, std::slice::from_ref(&twin))
            .unwrap()
            .await
            .unwrap()
            .unwrap()
            .remove(0)
    };
    let charge_twin = async || {
        let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
        assert!(
            restarted.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))])
        );
        request.flush_post().await;
    };

    assert!(read_twin().await.is_some());
    charge_twin().await;
    litellm_redis_testing::eventually(async || read_twin().await.is_none().then_some(())).await;
    charge_twin().await;
    let after_a_charge_while_it_is_gone = read_twin().await;
    let reseeded = restarted
        .seed(&twin, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    charge_twin().await;
    litellm_redis_testing::eventually(async || {
        (read_twin().await.map(Number::as_f64) == Some(8.0)).then_some(())
    })
    .await;
    let cold = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(after_a_charge_while_it_is_gone, None);
    assert_eq!([reseeded, cold].map(Number::as_f64), [5.0, 8.0]);
}

/// A worker that joins while a writer of a twin still runs holds its first charge back until it
/// finds that writer running, then adds it to the twin and renews it, so once the old writer stops
/// the twin still holds the cold counter up with the joined worker's charge.
#[rstest]
#[tokio::test]
async fn a_charge_held_back_until_a_writer_is_found_running_outlives_that_writer(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    let twin = committed(counter.clone());
    let (writer_clock, writer) = charged_a_minute_ago(&deployment, &twin).await;
    writer_clock.move_to(A_MINUTE_LATER);
    writer.beat_writers().await.unwrap();
    let joined_clock = WallClock::at(A_MINUTE_LATER);
    let joined = joined_clock.worker(&deployment);
    joined.beat_writers().await.unwrap();
    joined.beat_writers().await.unwrap();
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    assert!(joined.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]));
    request.flush_post().await;
    litellm_redis_testing::eventually(async || {
        let total = raw
            .send(commands::get::<String>(&twin.key()))
            .await
            .unwrap();
        (total.map(|stored| stored.parse::<f64>().unwrap()) == Some(21.0)).then_some(())
    })
    .await;
    let later = A_MINUTE_LATER + Duration::from_secs(10);
    joined_clock.move_to(later);
    joined.beat_writers().await.unwrap();
    let reader = WallClock::at(later).worker(&deployment);
    reader.beat_writers().await.unwrap();
    reader.beat_writers().await.unwrap();

    assert_eq!(
        reader
            .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
            .await
            .unwrap()
            .as_f64(),
        21.0
    );
}

/// A worker whose seed of a twin lost to a twin the stopped workers left, as when its read of the
/// twin failed, does not vouch for it, so its charges cannot renew that twin and the next cold
/// counter still seeds from its row.
#[rstest]
#[tokio::test]
async fn a_seed_that_lost_to_a_twin_every_writer_left_does_not_vouch_for_it(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let counter = team("t");
    let twin = committed(counter.clone());
    drop(charged_a_minute_ago(&deployment, &twin).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    restarted.beat_writers().await.unwrap();
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    let lost = restarted
        .seed(&twin, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    assert!(restarted.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]));
    request.flush_post().await;
    let seeded = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!([lost, seeded].map(Number::as_f64), [20.0, 5.0]);
}

/// A charge held back from a twin that is gone, then reset by another worker, belongs to the spend
/// before the reset, so it never goes into the twin seeded after it, whether the worker's next
/// heartbeat or its next charge settles it once it vouches for that twin.
#[rstest]
#[tokio::test]
async fn a_charge_held_back_before_a_reset_never_counts_after_it(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
    #[values(true, false)] settled_on_a_heartbeat: bool,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    let twin = committed(counter.clone());
    let clock = WallClock::at(STARTED);
    let pod = clock.worker(&deployment);
    pod.beat_writers().await.unwrap();
    pod.beat_writers().await.unwrap();
    let charge_twin = async |worker: &Arc<SpendCounters>| {
        let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);
        assert!(worker.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]));
        request.flush_post().await;
    };
    charge_twin(&pod).await;
    let resetter = WallClock::at(STARTED).worker(&deployment);
    resetter
        .delete_after_reset(&[(twin.clone(), Some(Number::Float(0.0)))])
        .await
        .unwrap();
    resetter
        .seed(&twin, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    resetter.increment(&twin, Number::Float(3.0)).await.unwrap();
    clock.move_to(STARTED + Duration::from_secs(2));
    pod.seed(&counter, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    if settled_on_a_heartbeat {
        pod.beat_writers().await.unwrap();
    }
    charge_twin(&pod).await;

    assert_eq!(
        raw.send(commands::get::<String>(&twin.key()))
            .await
            .unwrap()
            .map(|stored| stored.parse::<f64>().unwrap()),
        Some(4.0)
    );
}

/// A worker that finds every writer of a twin stopped sets the twin to the row its counter seeds
/// from, so the charges that follow count on from there and hold the next cold counter up by
/// themselves alone.
#[rstest]
#[tokio::test]
async fn a_twin_whose_every_writer_stopped_counts_the_next_charges_from_the_row(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    let twin = committed(counter.clone());
    drop(charged_a_minute_ago(&deployment, &twin).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    restarted.beat_writers().await.unwrap();
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    let first = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    assert!(restarted.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]));
    request.flush_post().await;
    litellm_redis_testing::eventually(async || {
        let total = raw
            .send(commands::get::<String>(&twin.key()))
            .await
            .unwrap();
        (total.map(|stored| stored.parse::<f64>().unwrap()) == Some(6.0)).then_some(())
    })
    .await;
    raw.send(commands::del(&[&counter.key()])).await.unwrap();
    let second = restarted
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!([first, second].map(Number::as_f64), [5.0, 6.0]);
    let Ttl::Expires(left) = raw.send(commands::ttl(&twin.key())).await.unwrap() else {
        panic!("the twin should expire");
    };
    assert!(within(left, COMMITTED_TTL.as_secs()), "{left:?}");
}

/// A worker that finds every writer of a twin stopped while a reset's fence stands sets the twin
/// to the spend the reset left, as its seed does, so a row read before the reset cannot give the
/// twin the old total back.
#[tokio::test]
async fn a_twin_repaired_inside_a_resets_fence_takes_the_spend_the_reset_left() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let counter = team("t");
    let twin = committed(counter.clone());
    drop(charged_a_minute_ago(&deployment, &twin).await);
    let restarted = WallClock::at(A_MINUTE_LATER).worker(&deployment);
    restarted.beat_writers().await.unwrap();
    restarted.beat_writers().await.unwrap();
    restarted
        .delete_after_reset(&[(counter.clone(), Some(Number::Float(0.0)))])
        .await
        .unwrap();

    let seeded = restarted
        .seed(&counter, Number::Float(15.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(seeded.as_f64(), 0.0);
    assert_eq!(
        raw.send(commands::get::<String>(&twin.key()))
            .await
            .unwrap()
            .map(|stored| stored.parse::<f64>().unwrap()),
        Some(0.0)
    );
}

/// Python declares a request's post-call charges from its own threads, which have no Tokio
/// runtime, so a charge of a twin the worker does not vouch for yet still lands once the worker
/// finds a writer of the twin running, and starts the worker's heartbeat, on the request's runtime.
#[tokio::test]
async fn a_post_call_charge_declared_off_the_runtime_charges_the_twin_and_starts_the_heartbeat() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    pod.set_committed_ttl(COMMITTED_TTL);
    let twin = committed(team("t"));
    raw.send(commands::set(&twin.key(), "1.0", COMMITTED_TTL))
        .await
        .unwrap();
    let request = RequestRedis::new(Handle::current(), LONG_DEADLINE);

    let declared = std::thread::scope(|scope| {
        scope
            .spawn(|| pod.increment_many_post_call(&request, &[(twin.clone(), Number::Float(1.0))]))
            .join()
    });
    request.flush_post().await;

    assert!(matches!(declared, Ok(true)));
    litellm_redis_testing::eventually(async || {
        let total = raw
            .send(commands::get::<String>(&twin.key()))
            .await
            .unwrap();
        (total.map(|stored| stored.parse::<f64>().unwrap()) == Some(2.0)).then_some(())
    })
    .await;
    litellm_redis_testing::eventually(async || {
        let writers: i64 = raw
            .send(commands::eval_source(
                "return redis.call('ZCARD', KEYS[1])",
                &["spend_counter_writers"],
                0,
            ))
            .await
            .unwrap();
        (writers == 1).then_some(())
    })
    .await;
}

/// A seed Redis refused still starts the worker's heartbeat, so a worker restarted while Redis
/// refuses writes can judge twins soon after Redis takes writes again.
#[tokio::test]
async fn a_seed_redis_refused_starts_the_workers_heartbeat() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));

    refuse_writes(&deployment, true).await;
    let refused = pod
        .seed(&team("t"), Number::Float(0.0), LostSeed::ReturnSeed)
        .await;
    refuse_writes(&deployment, false).await;

    assert!(refused.is_err());
    litellm_redis_testing::eventually(async || {
        let writers: i64 = raw
            .send(commands::eval_source(
                "return redis.call('ZCARD', KEYS[1])",
                &["spend_counter_writers"],
                0,
            ))
            .await
            .unwrap();
        (writers == 1).then_some(())
    })
    .await;
}

/// A twin whose reset left a known spend is set to it rather than dropped, so it goes on counting
/// from there, and a Redis that refuses only deletes still takes it while the counter's drop fails.
/// Only the refused drop is sent again, so the twin keeps the charges that follow the reset.
#[tokio::test]
async fn a_twin_reset_sets_the_spend_it_left_even_when_redis_refuses_deletes() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    let twin = committed(counter.clone());
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();
    pod.seed(&twin, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    pod.increment(&twin, Number::Float(20.0)).await.unwrap();

    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "-del"])
        .await
        .unwrap();
    let reset = pod
        .delete_after_reset(&[
            (twin.clone(), Some(Number::Float(0.5))),
            (counter.clone(), Some(Number::Float(0.5))),
        ])
        .await;
    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "+del"])
        .await
        .unwrap();
    pod.increment(&twin, Number::Float(1.0)).await.unwrap();
    litellm_redis_testing::eventually(async || {
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap()
            .is_none()
            .then_some(())
    })
    .await;

    assert!(reset.is_err());
    assert_eq!(
        raw.send(commands::get::<String>(&twin.key()))
            .await
            .unwrap()
            .map(|stored| stored.parse::<f64>().unwrap()),
        Some(1.5)
    );
}

/// A reset never creates a twin for an entity that has none, so a scheduled reset over many idle
/// keys writes no twin for them.
#[tokio::test]
async fn a_twin_reset_leaves_a_missing_twin_missing() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let twin = committed(team("idle"));

    pod.delete_after_reset(&[(twin.clone(), Some(Number::Float(0.0)))])
        .await
        .unwrap();

    assert_eq!(
        raw.send(commands::get::<String>(&twin.key()))
            .await
            .unwrap(),
        None
    );
}

/// A reset dropped a counter and its twin, and a call in flight across it charged the twin: a seed
/// inside the reset's fence that read the row from before the reset still comes down, but keeps that
/// charge.
#[rstest]
#[tokio::test]
async fn a_seed_inside_a_resets_fence_keeps_the_charges_its_twin_took_after_the_reset(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    let twin = committed(counter.clone());
    pod.seed(&twin, Number::Float(0.0), LostSeed::ReturnSeed)
        .await
        .unwrap();
    pod.increment(&twin, Number::Float(20.0)).await.unwrap();

    pod.delete_after_reset(&[
        (counter.clone(), Some(Number::Float(0.0))),
        (twin.clone(), Some(Number::Float(0.0))),
    ])
    .await
    .unwrap();
    pod.increment(&twin, Number::Float(3.0)).await.unwrap();
    let seeded = pod
        .seed(&counter, Number::Float(20.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(seeded.as_f64(), 3.0);
}

#[tokio::test]
async fn repairs_and_seeds_write_as_before_once_a_resets_fence_has_passed() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let [zeroed, dropped] = [team("zeroed"), team("dropped")];
    pod.set(&zeroed, Number::Float(0.0), None).await.unwrap();
    pod.delete_after_reset(&[(dropped.clone(), Some(Number::Float(0.0)))])
        .await
        .unwrap();

    tokio::time::sleep(RESET_FENCE_TTL + Duration::from_secs(1)).await;
    let repaired = pod.set_max(&zeroed, Number::Float(3.0)).await.unwrap();
    pod.seed(&dropped, Number::Float(4.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(repaired, Some(Number::Float(3.0)));
    assert_eq!(
        raw.send(commands::get::<String>(&dropped.key()))
            .await
            .unwrap(),
        Some("4.0".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn a_reset_fences_only_its_own_counters(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let [reset, untouched] = [team("reset"), team("untouched")];

    pod.set(&reset, Number::Float(0.0), None).await.unwrap();
    pod.delete_after_reset(&[(reset.clone(), None)])
        .await
        .unwrap();
    let repaired = pod.set_max(&untouched, Number::Float(5.0)).await.unwrap();

    assert_eq!(repaired, Some(Number::Float(5.0)));
}

async fn refuse_writes(deployment: &RedisDeployment, refused: bool) {
    let replicas = if refused { "1" } else { "0" };
    deployment
        .cli_on_every_node(&["CONFIG", "SET", "min-replicas-to-write", replicas])
        .await
        .unwrap();
}

/// A reset during a Redis blip used to leave the old spend in force for as long as the counter
/// lived, and an expired counter now seeds from a twin that lives as long as the DB write that
/// holds its charges. Once Redis takes writes again the reset is resent as a drop, so the next
/// read reseeds from the row.
#[rstest]
#[case::zeroed(Some(Number::Float(0.0)))]
#[case::dropped(None)]
#[tokio::test]
async fn a_reset_redis_refused_lands_once_redis_takes_writes_again(
    #[case] reset_to: Option<Number>,
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();

    refuse_writes(&deployment, true).await;
    let refused = match reset_to {
        Some(spend) => pod.set(&counter, spend, None).await,
        None => pod.delete_after_reset(&[(counter.clone(), None)]).await,
    };
    refuse_writes(&deployment, false).await;

    assert!(refused.is_err());
    litellm_redis_testing::eventually(async || {
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap()
            .is_none()
            .then_some(())
    })
    .await;
}

/// A reset Redis refused through a long outage is sent again every second, so it lands within
/// about a second of Redis taking writes again, not after a wait that grew with the outage.
#[tokio::test]
async fn a_reset_refused_through_a_long_outage_lands_within_seconds_of_recovery() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();

    refuse_writes(&deployment, true).await;
    let refused = pod.set(&counter, Number::Float(0.0), None).await;
    tokio::time::sleep(Duration::from_millis(12_200)).await;
    refuse_writes(&deployment, false).await;
    let recovered = tokio::time::Instant::now();
    litellm_redis_testing::eventually(async || {
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap()
            .is_none()
            .then_some(())
    })
    .await;

    assert!(refused.is_err());
    assert!(
        recovered.elapsed() < Duration::from_secs(2),
        "{:?}",
        recovered.elapsed()
    );
}

/// The resend of a reset Redis refused lands after an admin set the spend again through another
/// pod: the counter is dropped rather than set back, and the newer reset's fence stays, so the
/// next read reseeds the newer spend from the row.
#[tokio::test]
async fn a_resent_reset_leaves_a_newer_reset_from_another_pod_standing() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let other_pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();

    refuse_writes(&deployment, true).await;
    assert!(pod.set(&counter, Number::Float(0.0), None).await.is_err());
    refuse_writes(&deployment, false).await;
    other_pod
        .set(&counter, Number::Float(5.0), None)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;
    let reseeded = other_pod
        .seed(&counter, Number::Float(5.0), LostSeed::ReturnSeed)
        .await
        .unwrap();

    assert_eq!(reseeded.as_f64(), 5.0);
}

/// While Redis refuses writes a cold counter's seed fails, so the reader answers the row it read,
/// the spend the reset left, and never a twin the reset could not drop.
#[tokio::test]
async fn a_seed_while_redis_refuses_writes_fails_rather_than_answering_the_twin() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&committed(counter.clone()), Number::Float(20.0))
        .await
        .unwrap();

    refuse_writes(&deployment, true).await;
    let seeded = pod
        .seed(&counter, Number::Float(0.0), LostSeed::ReturnSeed)
        .await;
    refuse_writes(&deployment, false).await;

    assert!(seeded.is_err(), "{seeded:?}");
}

/// A bulk reset Redis refused, many counters at once, is sent again in full once Redis takes writes.
#[tokio::test]
async fn every_counter_of_a_bulk_reset_redis_refused_is_dropped_once_redis_takes_writes() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let counters: Vec<SpendCounter> = (0..200).map(|index| team(&format!("t{index}"))).collect();
    for counter in &counters {
        pod.increment(counter, Number::Float(20.0)).await.unwrap();
    }
    let resets: Vec<(SpendCounter, Option<Number>)> = counters
        .iter()
        .map(|counter| (counter.clone(), Some(Number::Float(0.0))))
        .collect();

    refuse_writes(&deployment, true).await;
    assert!(pod.delete_after_reset(&resets).await.is_err());
    refuse_writes(&deployment, false).await;

    litellm_redis_testing::eventually(async || {
        let keys: Vec<String> = counters.iter().map(SpendCounter::key).collect();
        let left = raw
            .send(commands::mget::<String>(
                &keys.iter().map(String::as_str).collect::<Vec<_>>(),
            ))
            .await
            .unwrap();
        left.iter().all(Option::is_none).then_some(())
    })
    .await;
}

#[tokio::test]
async fn a_retried_reset_never_overwrites_a_newer_one() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let pod = store(Some(connect(&deployment)));
    let counter = team("t");
    pod.increment(&counter, Number::Float(20.0)).await.unwrap();

    refuse_writes(&deployment, true).await;
    assert!(pod.set(&counter, Number::Float(0.0), None).await.is_err());
    refuse_writes(&deployment, false).await;
    pod.set(&counter, Number::Float(5.0), None).await.unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;

    assert_eq!(
        raw.send(commands::get::<String>(&counter.key()))
            .await
            .unwrap(),
        Some("5.0".to_owned())
    );
}
