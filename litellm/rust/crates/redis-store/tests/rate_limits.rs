mod support;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use litellm_redis_client::commands;
use litellm_redis_client::{
    Credentials, Namespace, Operation, RedisClient, RedisConfig, Script, Standalone, Target,
    Timeouts, Ttl,
};
use litellm_redis_store::Send as RedisSend;
use litellm_redis_store::{
    Number, RequestRedis,
    rate_limits::{
        AcquireReply, Applied, AtomicCounter, AtomicReply, Counter, Entry, Gauge, GuardedIncrement,
        GuardedReply, Increment, Kind, Local, RateLimits, Scope, Settled, WindowCount,
    },
    router_cooldowns::RouterCooldowns,
};
use litellm_redis_testing::{RedisDeployment, RedisServer, TcpProxy, Topology};
use litellm_tracing::{Level, Logger, Metadata, Record, Sink};
use rstest::rstest;
use support::{COOLDOWN_POLICY, connect, connect_observed, connect_port, remote, within};
use tokio::runtime::Handle;

const SLOT_TTL: Duration = Duration::from_secs(3600);

struct WireScope {
    descriptor: &'static str,
    value: &'static str,
    window: &'static str,
    requests: &'static str,
    tokens: &'static str,
    gauge: &'static str,
}

const SCOPES: [WireScope; 4] = [
    WireScope {
        descriptor: "api_key",
        value: "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b",
        window: "{api_key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b}:window",
        requests: "{api_key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b}:requests",
        tokens: "{api_key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b}:tokens",
        gauge: "{api_key:88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b}:max_parallel_requests",
    },
    WireScope {
        descriptor: "team_member",
        value: "team-1:user@example.com",
        window: "{team_member:team-1:user@example.com}:window",
        requests: "{team_member:team-1:user@example.com}:requests",
        tokens: "{team_member:team-1:user@example.com}:tokens",
        gauge: "{team_member:team-1:user@example.com}:max_parallel_requests",
    },
    WireScope {
        descriptor: "model_per_key",
        value: "sk-hash:anthropic/claude-sonnet-5-5",
        window: "{model_per_key:sk-hash:anthropic/claude-sonnet-5-5}:window",
        requests: "{model_per_key:sk-hash:anthropic/claude-sonnet-5-5}:requests",
        tokens: "{model_per_key:sk-hash:anthropic/claude-sonnet-5-5}:tokens",
        gauge: "{model_per_key:sk-hash:anthropic/claude-sonnet-5-5}:max_parallel_requests",
    },
    WireScope {
        descriptor: "tag",
        value: "tier}é",
        window: "{tag:tier}é}:window",
        requests: "{tag:tier}é}:requests",
        tokens: "{tag:tier}é}:tokens",
        gauge: "{tag:tier}é}:max_parallel_requests",
    },
];

const SCRIPTS: [(&str, &str); 8] = [
    (
        "batch_rate_limiter",
        "1e1d6e80e9488215da3f8d4aefae5ee3fbe71663",
    ),
    (
        "batch_counter_read",
        "b272298fae5e83182e7719c6be8d1ef76a62465f",
    ),
    (
        "check_and_increment_by_n",
        "cbf6fb1b9184f1834b44b05bdeda3806fbc2da41",
    ),
    (
        "window_guarded_token_increment",
        "3a9b162fb0a333b5d77b76f67fa0477cdb0733c3",
    ),
    (
        "parallel_acquire",
        "86c5a792cfc23df2842c413908b3eb3f2b811ac3",
    ),
    (
        "parallel_release",
        "cb232fec078c0b66691670a16b84079139035b4e",
    ),
    ("parallel_count", "9ae6ae0ca54e4c1930356965275e1d442b2f25ba"),
    (
        "token_increment",
        "970f0cfed58c42d9b1c9e7c139839ed78bb0a930",
    ),
];

fn scope(descriptor: &str, value: &str) -> Scope {
    Scope {
        descriptor: descriptor.to_owned(),
        value: value.to_owned(),
    }
}

fn counter(scope: &Scope, kind: Kind) -> Counter {
    Counter {
        scope: scope.clone(),
        kind,
    }
}

fn atomic(scope: &Scope, kind: Kind, limit: i64, increment: i64) -> AtomicCounter {
    AtomicCounter {
        counter: counter(scope, kind),
        limit,
        increment,
        ttl_seconds: 60,
        window_size_seconds: 60,
    }
}

fn store(deployment: &RedisDeployment) -> Arc<RateLimits> {
    Arc::new(RateLimits::new(Some(remote(connect(deployment))), None))
}

async fn raw_text(raw: &RedisClient, key: &str) -> Option<String> {
    raw.send(commands::get(key)).await.unwrap()
}

async fn seed(raw: &RedisClient, key: &str, value: &str, ttl: Duration) {
    raw.send(commands::set(key, value, ttl)).await.unwrap();
}

async fn ttl_of(raw: &RedisClient, key: &str) -> Duration {
    let Ttl::Expires(ttl) = raw.send(commands::ttl(key)).await.unwrap() else {
        panic!("{key} has no TTL");
    };
    ttl
}

async fn zcard(raw: &RedisClient, key: &str) -> i64 {
    raw.send(commands::eval(
        &Script::new("return redis.call('ZCARD', KEYS[1])"),
        &[key],
        Vec::<String>::new(),
    ))
    .await
    .unwrap()
}

async fn redis_now(raw: &RedisClient) -> i64 {
    let time: Vec<String> = raw
        .send(commands::eval(
            &Script::new("return redis.call('TIME')"),
            &["any"],
            Vec::<String>::new(),
        ))
        .await
        .unwrap();
    time[0].parse().unwrap()
}

async fn cli(deployment: &RedisDeployment, args: &[&str]) -> Vec<String> {
    match deployment {
        RedisDeployment::Standalone(server) => vec![server.cli(args).await.unwrap()],
        RedisDeployment::Cluster(cluster) => cluster.cli_outputs(args).await.unwrap(),
    }
}

#[rstest]
#[tokio::test]
async fn every_script_runs_mains_bytes_under_mains_keys(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let now = redis_now(&raw).await;

    for wire in &SCOPES {
        let key = scope(wire.descriptor, wire.value);
        let requests = counter(&key, Kind::Requests);
        let tokens = counter(&key, Kind::Tokens);
        limits
            .sliding_window(RedisSend::Now, std::slice::from_ref(&requests), now, 60)
            .unwrap()
            .await
            .unwrap();
        limits
            .check_and_increment(RedisSend::Now, &[atomic(&key, Kind::Tokens, 1000, 40)])
            .unwrap()
            .await
            .unwrap();
        limits
            .token_increment(
                RedisSend::Now,
                &[Increment {
                    counter: tokens.clone(),
                    amount: Number::Float(2.5),
                    ttl: Some(Duration::from_secs(60)),
                }],
            )
            .unwrap()
            .await
            .unwrap();
        limits
            .parallel_acquire(
                RedisSend::Now,
                &[Gauge {
                    scope: key.clone(),
                    limit: 5,
                }],
                SLOT_TTL,
                "slot-1",
            )
            .unwrap()
            .await
            .unwrap();

        assert_eq!(raw_text(&raw, wire.window).await, Some(now.to_string()));
        assert_eq!(raw_text(&raw, wire.requests).await, Some("1".to_owned()));
        assert_eq!(raw_text(&raw, wire.tokens).await, Some("42.5".to_owned()));
        assert_eq!(zcard(&raw, wire.gauge).await, 1);
        assert_eq!(
            limits
                .read_counters(RedisSend::Now, &[requests, tokens])
                .unwrap()
                .await
                .unwrap(),
            vec![
                Some(now.to_string()),
                Some("1".to_owned()),
                Some(now.to_string()),
                Some("42.5".to_owned()),
            ]
        );
    }

    let guarded = scope("api_key", "sha-check");
    limits
        .guarded_increment(
            RedisSend::Now,
            &GuardedIncrement {
                counter: counter(&guarded, Kind::Tokens),
                expected_window_start: "0".to_owned(),
                amount: Number::Int(1),
                ttl: None,
            },
        )
        .unwrap()
        .await
        .unwrap();
    for pending in [
        limits.parallel_release(RedisSend::Now, std::slice::from_ref(&guarded), "slot-1"),
        limits.parallel_count(RedisSend::Now, std::slice::from_ref(&guarded), SLOT_TTL),
    ] {
        pending.unwrap().await.unwrap();
    }
    for (name, sha) in SCRIPTS {
        let cached = cli(&deployment, &["SCRIPT", "EXISTS", sha]).await;
        assert!(
            cached.iter().any(|reply| reply.trim() == "1"),
            "{name} ran under a different SHA than {sha}"
        );
    }
}

#[rstest]
#[case::window("window", Some(Entry::Window(scope("api_key", "k"))))]
#[case::gauge("max_parallel_requests", Some(Entry::Gauge(scope("api_key", "k"))))]
#[case::requests("requests", Some(Entry::Counter(counter(&scope("api_key", "k"), Kind::Requests))))]
#[case::tokens("tokens", Some(Entry::Counter(counter(&scope("api_key", "k"), Kind::Tokens))))]
#[case::unknown("token", None)]
#[case::wrong_case("Requests", None)]
fn entries_are_named_by_their_key_suffix(#[case] suffix: &str, #[case] expected: Option<Entry>) {
    assert_eq!(Entry::new(suffix, scope("api_key", "k")).ok(), expected);
}

#[rstest]
#[case::requests(Kind::Requests, "requests")]
#[case::tokens(Kind::Tokens, "tokens")]
fn a_counter_kind_round_trips_through_its_key_suffix(#[case] kind: Kind, #[case] suffix: &str) {
    assert_eq!(<&str>::from(kind), suffix);
    assert_eq!(suffix.parse::<Kind>().unwrap(), kind);
}

#[rstest]
#[case::epoch("1730000000", Number::Int(1730000000))]
#[case::int("7", Number::Int(7))]
#[case::float("7.5", Number::Float(7.5))]
#[case::negative("-3", Number::Int(-3))]
#[tokio::test]
async fn reads_values_python_wrote_and_backfills_memory(
    #[case] raw_value: &str,
    #[case] expected: Number,
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let wire = &SCOPES[0];
    raw.send(commands::set(
        wire.tokens,
        raw_value,
        Duration::from_secs(60),
    ))
    .await
    .unwrap();
    let entry = Entry::Counter(counter(&scope(wire.descriptor, wire.value), Kind::Tokens));

    assert_eq!(
        limits
            .get(None, &entry, Some(Duration::from_secs(30)))
            .await
            .unwrap(),
        Some(Local::Number(expected))
    );
    assert_eq!(
        limits.get_local(&entry).unwrap(),
        Some(Local::Number(expected))
    );
}

#[rstest]
#[tokio::test]
async fn sliding_window_opens_counts_and_resets_with_its_sibling(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("api_key", "k1");
    let requests = counter(&key, Kind::Requests);
    let run = |now: i64| {
        let pending = limits
            .sliding_window(RedisSend::Now, std::slice::from_ref(&requests), now, 60)
            .unwrap();
        async move { pending.await.unwrap() }
    };

    assert_eq!(
        run(1_000).await,
        vec![WindowCount {
            window_start: "1000".to_owned(),
            count: 1
        }]
    );
    assert_eq!(run(1_059).await[0].count, 2);
    raw.send(commands::set(
        "{api_key:k1}:tokens",
        "500",
        Duration::from_secs(60),
    ))
    .await
    .unwrap();
    let Ttl::Expires(ttl) = raw
        .send(commands::ttl("{api_key:k1}:requests"))
        .await
        .unwrap()
    else {
        panic!("the counter has no TTL");
    };
    assert!(within(ttl, 60), "{ttl:?}");

    assert_eq!(
        run(1_060).await,
        vec![WindowCount {
            window_start: "1060".to_owned(),
            count: 1
        }]
    );
    assert_eq!(raw_text(&raw, "{api_key:k1}:tokens").await, None);
}

#[rstest]
#[tokio::test]
async fn check_and_increment_is_all_or_nothing(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("model_per_key", "k1:gpt");
    let now = redis_now(&raw).await;
    let both = |requests: i64, tokens: i64| {
        [
            atomic(&key, Kind::Requests, 2, requests),
            atomic(&key, Kind::Tokens, 100, tokens),
        ]
    };

    let first = limits
        .check_and_increment(RedisSend::Now, &both(1, 60))
        .unwrap()
        .await
        .unwrap();
    let AtomicReply::Applied(applied) = first else {
        panic!("{first:?}");
    };
    assert_eq!(applied.iter().map(|a| a.count).collect::<Vec<_>>(), [1, 60]);
    assert!(applied.iter().all(|a| (a.window_start - now).abs() <= 2));

    assert_eq!(
        limits
            .check_and_increment(RedisSend::Now, &both(1, 41))
            .unwrap()
            .await
            .unwrap(),
        AtomicReply::OverLimit {
            index: 1,
            current: 60,
            limit: 100
        }
    );
    assert_eq!(
        raw_text(&raw, "{model_per_key:k1:gpt}:requests").await,
        Some("1".to_owned())
    );
    assert_eq!(
        raw_text(&raw, "{model_per_key:k1:gpt}:tokens").await,
        Some("60".to_owned())
    );

    let at_limit = limits
        .check_and_increment(RedisSend::Now, &both(1, 40))
        .unwrap()
        .await
        .unwrap();
    assert!(
        matches!(at_limit, AtomicReply::Applied(ref applied) if applied[0].count == 2 && applied[1].count == 100)
    );
    assert_eq!(
        limits
            .check_and_increment(RedisSend::Now, &both(0, 0))
            .unwrap()
            .await
            .unwrap(),
        AtomicReply::OverLimit {
            index: 0,
            current: 2,
            limit: 2
        }
    );
}

#[rstest]
#[tokio::test]
async fn guarded_increment_only_settles_the_window_it_was_reserved_in(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("team", "t1");
    let tokens = counter(&key, Kind::Tokens);
    let reply = limits
        .check_and_increment(RedisSend::Now, &[atomic(&key, Kind::Tokens, 1000, 300)])
        .unwrap()
        .await
        .unwrap();
    let AtomicReply::Applied(applied) = reply else {
        panic!("{reply:?}");
    };
    let Applied { window_start, .. } = applied[0];
    let guarded = |expected_window_start: String, amount: i64| {
        let pending = limits
            .guarded_increment(
                RedisSend::Now,
                &GuardedIncrement {
                    counter: tokens.clone(),
                    expected_window_start,
                    amount: Number::Int(amount),
                    ttl: Some(Duration::from_secs(60)),
                },
            )
            .unwrap();
        async move { pending.await.unwrap() }
    };

    assert_eq!(
        guarded(window_start.to_string(), -120).await,
        GuardedReply {
            applied: true,
            count: 180
        }
    );
    assert_eq!(
        guarded((window_start - 60).to_string(), -180).await,
        GuardedReply {
            applied: false,
            count: 180
        }
    );
    assert_eq!(
        raw_text(&raw, "{team:t1}:tokens").await,
        Some("180".to_owned())
    );

    let _: i64 = raw
        .send(commands::eval(
            &Script::new("return redis.call('DEL', KEYS[1])"),
            &["{team:t1}:tokens"],
            Vec::<String>::new(),
        ))
        .await
        .unwrap();
    assert_eq!(
        guarded(window_start.to_string(), -180).await,
        GuardedReply {
            applied: true,
            count: 0
        }
    );
    assert_eq!(
        raw_text(&raw, "{team:t1}:tokens").await,
        Some("0".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn gauge_slots_are_acquired_released_by_id_and_expire(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let limits = store(&deployment);
    let key = scope("api_key", "k1");
    let gauges = [Gauge {
        scope: key.clone(),
        limit: 2,
    }];
    let acquire = |slot_id: &'static str, slot_ttl: Duration| {
        let pending = limits
            .parallel_acquire(RedisSend::Now, &gauges, slot_ttl, slot_id)
            .unwrap();
        async move { pending.await.unwrap() }
    };
    let release = |slot_id: &'static str| {
        let pending = limits
            .parallel_release(RedisSend::Now, std::slice::from_ref(&key), slot_id)
            .unwrap();
        async move { pending.await.unwrap() }
    };
    let count = |slot_ttl: Duration| {
        let pending = limits
            .parallel_count(RedisSend::Now, std::slice::from_ref(&key), slot_ttl)
            .unwrap();
        async move { pending.await.unwrap() }
    };

    assert_eq!(
        acquire("a", SLOT_TTL).await,
        AcquireReply::Acquired(vec![1])
    );
    assert_eq!(
        acquire("b", SLOT_TTL).await,
        AcquireReply::Acquired(vec![2])
    );
    assert_eq!(
        acquire("c", SLOT_TTL).await,
        AcquireReply::OverLimit {
            index: 0,
            in_flight: 2,
            limit: 2
        }
    );
    assert_eq!(release("never-acquired").await, vec![2]);
    assert_eq!(release("a").await, vec![1]);
    assert_eq!(release("a").await, vec![1]);
    assert_eq!(count(SLOT_TTL).await, vec![1]);

    tokio::time::sleep(Duration::from_millis(2_100)).await;
    assert_eq!(count(Duration::from_secs(1)).await, vec![0]);
    assert_eq!(
        acquire("d", SLOT_TTL).await,
        AcquireReply::Acquired(vec![1])
    );
}

#[rstest]
#[tokio::test]
async fn token_increment_sets_a_ttl_only_on_a_key_without_one(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("user", "u1");
    let increment = |amount: Number| Increment {
        counter: counter(&key, Kind::Tokens),
        amount,
        ttl: Some(Duration::from_secs(60)),
    };
    let now = redis_now(&raw).await;
    raw.send(commands::set(
        "{user:u1}:window",
        now.to_string(),
        Duration::from_secs(600),
    ))
    .await
    .unwrap();
    raw.send(commands::set(
        "{user:u1}:tokens",
        "10",
        Duration::from_secs(600),
    ))
    .await
    .unwrap();

    let totals = limits
        .token_increment(
            RedisSend::Now,
            &[increment(Number::Float(0.5)), increment(Number::Int(-3))],
        )
        .unwrap()
        .await
        .unwrap();

    assert_eq!(totals, vec![10.5, 7.5]);
    let Ttl::Expires(ttl) = raw.send(commands::ttl("{user:u1}:tokens")).await.unwrap() else {
        panic!("the counter lost its TTL");
    };
    assert!(within(ttl, 600), "{ttl:?}");
}

#[rstest]
#[tokio::test]
async fn token_increment_into_a_closed_window_opens_it_so_admission_counts_the_tokens(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("api_key", "relay-first");
    let charge = |amount: i64| {
        let pending = limits
            .token_increment(
                RedisSend::Now,
                &[Increment {
                    counter: counter(&key, Kind::Tokens),
                    amount: Number::Int(amount),
                    ttl: Some(Duration::from_secs(60)),
                }],
            )
            .unwrap();
        async move { pending.await.unwrap() }
    };
    let ten_minutes = Duration::from_secs(600);
    seed(&raw, "{api_key:relay-first}:tokens", "900", ten_minutes).await;
    seed(&raw, "{api_key:relay-first}:requests", "7", ten_minutes).await;

    assert_eq!(charge(-50).await, vec![0.0]);
    assert_eq!(raw_text(&raw, "{api_key:relay-first}:window").await, None);
    assert_eq!(charge(360).await, vec![360.0]);
    let now = redis_now(&raw).await;
    let window_start: i64 = raw_text(&raw, "{api_key:relay-first}:window")
        .await
        .expect("the charge opened no window")
        .parse()
        .unwrap();
    assert!((now - window_start).abs() <= 2, "{window_start} vs {now}");
    assert_eq!(raw_text(&raw, "{api_key:relay-first}:requests").await, None);
    let window_ttl = ttl_of(&raw, "{api_key:relay-first}:window").await;
    assert!(within(window_ttl, 60), "{window_ttl:?}");
    let tokens_ttl = ttl_of(&raw, "{api_key:relay-first}:tokens").await;
    assert!(within(tokens_ttl, 60), "{tokens_ttl:?}");
    assert_eq!(charge(720).await, vec![1080.0]);

    assert_eq!(
        limits
            .check_and_increment(RedisSend::Now, &[atomic(&key, Kind::Tokens, 1000, 13)])
            .unwrap()
            .await
            .unwrap(),
        AtomicReply::OverLimit {
            index: 0,
            current: 1080,
            limit: 1000
        }
    );
}

#[rstest]
#[tokio::test]
async fn token_increment_keeps_a_live_window_that_outlasts_its_ttl(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let key = scope("api_key_tpd", "daily");
    let window_start = (redis_now(&raw).await - 120).to_string();
    let day = Duration::from_secs(86_400);
    seed(&raw, "{api_key_tpd:daily}:window", &window_start, day).await;
    seed(&raw, "{api_key_tpd:daily}:tokens", "500", day).await;
    seed(&raw, "{api_key_tpd:daily}:requests", "3", day).await;

    let charged = limits
        .token_increment(
            RedisSend::Now,
            &[Increment {
                counter: counter(&key, Kind::Tokens),
                amount: Number::Int(100),
                ttl: Some(Duration::from_secs(60)),
            }],
        )
        .unwrap()
        .await
        .unwrap();

    assert_eq!(charged, vec![600.0]);
    assert_eq!(
        raw_text(&raw, "{api_key_tpd:daily}:window").await,
        Some(window_start)
    );
    assert_eq!(
        raw_text(&raw, "{api_key_tpd:daily}:requests").await,
        Some("3".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn slot_groups_follow_the_cluster_slot_of_each_hash_tag(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let limits = store(&deployment);
    let scopes = [
        scope("api_key", "a"),
        scope("team", "t"),
        scope("api_key", "a"),
        scope("user", "u"),
    ];
    let slot = |key: String| {
        let deployment = &deployment;
        async move {
            match deployment {
                RedisDeployment::Cluster(cluster) => cluster
                    .cli_outputs(&["CLUSTER", "KEYSLOT", &key])
                    .await
                    .unwrap()[0]
                    .trim()
                    .to_owned(),
                RedisDeployment::Standalone(_) => key,
            }
        }
    };
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    for (index, scope) in scopes.iter().enumerate() {
        let slot = slot(format!("{{{}:{}}}:window", scope.descriptor, scope.value)).await;
        match expected.iter_mut().find(|(seen, _)| *seen == slot) {
            Some((_, members)) => members.push(index),
            None => expected.push((slot, vec![index])),
        }
    }
    let by_slot = expected
        .into_iter()
        .map(|(_, members)| members)
        .collect::<Vec<_>>();

    let grouped = limits.slot_groups(&scopes, false);
    match deployment {
        RedisDeployment::Cluster(_) => assert_eq!(grouped, by_slot),
        RedisDeployment::Standalone(_) => assert_eq!(grouped, vec![vec![0, 1, 2, 3]]),
    }
    assert_eq!(
        limits.slot_groups(&scopes, true),
        vec![vec![0, 2], vec![1], vec![3]]
    );
}

#[rstest]
#[tokio::test]
async fn gauges_of_different_slots_in_one_call_fail_only_on_a_cluster(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let limits = store(&deployment);
    let gauges = ["a", "b", "c", "d"].map(|value| Gauge {
        scope: scope("api_key", value),
        limit: 5,
    });

    let acquired = limits
        .parallel_acquire(RedisSend::Now, &gauges, SLOT_TTL, "slot")
        .unwrap()
        .await;

    match deployment {
        RedisDeployment::Standalone(_) => {
            assert_eq!(acquired.unwrap(), AcquireReply::Acquired(vec![1, 1, 1, 1]))
        }
        RedisDeployment::Cluster(_) => assert!(acquired.is_err(), "{acquired:?}"),
    }
}

#[tokio::test]
async fn a_cross_slot_token_script_on_the_post_call_batch_falls_back_to_plain_increments() {
    let deployment = RedisDeployment::start(Topology::Cluster).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let increments = ["a", "b", "c", "d"].map(|value| Increment {
        counter: counter(&scope("api_key", value), Kind::Tokens),
        amount: Number::Int(25),
        ttl: Some(Duration::from_secs(60)),
    });

    assert!(limits.token_increment_post_call(&request, increments.to_vec()));
    assert_eq!(raw_text(&raw, "{api_key:a}:tokens").await, None);
    request.flush_post().await;

    for value in ["a", "b", "c", "d"] {
        let key = format!("{{api_key:{value}}}:tokens");
        let written = litellm_redis_testing::eventually(async || raw_text(&raw, &key).await).await;
        assert_eq!(written, "25");
    }
    let local = limits
        .get_local(&Entry::Counter(counter(
            &scope("api_key", "a"),
            Kind::Tokens,
        )))
        .unwrap();
    assert_eq!(local, Some(Local::Number(Number::Int(25))));
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    UnansweredAfterRunning,
    ClosedAfterRunning,
    NeverArrived,
    RetryUnansweredToo,
}

struct FaultyRedis {
    deployment: RedisDeployment,
    proxy: TcpProxy,
    limits: Arc<RateLimits>,
}

impl FaultyRedis {
    async fn start() -> Self {
        let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
        let RedisDeployment::Standalone(server) = &deployment else {
            unreachable!("started standalone");
        };
        let proxy = TcpProxy::start(server.port()).await.unwrap();
        let limits = Arc::new(RateLimits::new(
            Some(remote(connect_port(proxy.port()))),
            None,
        ));
        Self {
            deployment,
            proxy,
            limits,
        }
    }

    // A cold script cache answers the first EVALSHA with NOSCRIPT, and a lost NOSCRIPT leaves the
    // script unrun, so both scripts run once before the fault, as in a proxy already serving
    async fn inject_once_the_scripts_are_cached(&self, fault: Fault) {
        let warm = counter(&scope("api_key", "warm"), Kind::Tokens);
        let ttl = Some(Duration::from_secs(60));
        self.limits
            .token_increment(
                RedisSend::Now,
                &[Increment {
                    counter: warm.clone(),
                    amount: Number::Int(1),
                    ttl,
                }],
            )
            .unwrap()
            .await
            .unwrap();
        self.limits
            .guarded_increment(
                RedisSend::Now,
                &GuardedIncrement {
                    counter: warm,
                    expected_window_start: "0".to_owned(),
                    amount: Number::Int(1),
                    ttl,
                },
            )
            .unwrap()
            .await
            .unwrap();
        match fault {
            Fault::UnansweredAfterRunning => self.proxy.drop_replies_on_open_connections(),
            Fault::ClosedAfterRunning => self.proxy.close_open_connections_after_their_next_reply(),
            Fault::NeverArrived => self.proxy.blackhole_open_connections(),
            Fault::RetryUnansweredToo => self.proxy.drop_every_reply(),
        }
    }
}

#[rstest]
#[case::redis_ran_it_and_the_reply_was_lost(Fault::UnansweredAfterRunning, None)]
#[case::redis_ran_it_and_the_connection_closed(Fault::ClosedAfterRunning, None)]
#[case::the_send_never_reached_redis(Fault::NeverArrived, None)]
#[case::the_retry_got_no_reply_either(
    Fault::RetryUnansweredToo,
    Some(Local::Number(Number::Int(25)))
)]
#[tokio::test]
async fn a_post_call_token_script_that_times_out_is_counted_once(
    #[case] fault: Fault,
    #[case] in_memory: Option<Local>,
) {
    let redis = FaultyRedis::start().await;
    let raw = connect(&redis.deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let increment = Increment {
        counter: counter(&scope("api_key", "slow"), Kind::Tokens),
        amount: Number::Int(25),
        ttl: Some(Duration::from_secs(60)),
    };
    redis.inject_once_the_scripts_are_cached(fault).await;

    assert!(
        redis
            .limits
            .token_increment_post_call(&request, vec![increment.clone()])
    );
    request.flush_post().await;

    assert_eq!(
        raw_text(&raw, "{api_key:slow}:tokens").await,
        Some("25".to_owned())
    );
    assert_eq!(
        redis
            .limits
            .get_local(&Entry::Counter(increment.counter))
            .unwrap(),
        in_memory
    );
}

#[rstest]
#[case::redis_ran_it_and_the_reply_was_lost(Fault::UnansweredAfterRunning, None)]
#[case::redis_ran_it_and_the_connection_closed(Fault::ClosedAfterRunning, None)]
#[case::the_send_never_reached_redis(Fault::NeverArrived, None)]
#[case::the_retry_got_no_reply_either(
    Fault::RetryUnansweredToo,
    Some(Local::Number(Number::Int(50)))
)]
#[tokio::test]
async fn a_post_call_guarded_adjustment_that_times_out_is_counted_once(
    #[case] fault: Fault,
    #[case] in_memory: Option<Local>,
) {
    let redis = FaultyRedis::start().await;
    let raw = connect(&redis.deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let key = scope("team", "slow");
    let tokens = counter(&key, Kind::Tokens);
    let AtomicReply::Applied(applied) = redis
        .limits
        .check_and_increment(RedisSend::Now, &[atomic(&key, Kind::Tokens, 1000, 300)])
        .unwrap()
        .await
        .unwrap()
    else {
        panic!("the reservation was refused");
    };
    redis.inject_once_the_scripts_are_cached(fault).await;

    assert!(redis.limits.guarded_increment_post_call(
        &request,
        GuardedIncrement {
            counter: tokens.clone(),
            expected_window_start: applied[0].window_start.to_string(),
            amount: Number::Int(50),
            ttl: Some(Duration::from_secs(60)),
        },
        "RateLimitCounter(team)".to_owned(),
    ));
    request.flush_post().await;

    assert_eq!(
        raw_text(&raw, "{team:slow}:tokens").await,
        Some("350".to_owned())
    );
    assert_eq!(
        redis.limits.get_local(&Entry::Counter(tokens)).unwrap(),
        in_memory
    );
}

fn client_with_timeouts(
    deployment: &RedisDeployment,
    response: Duration,
    connect: Duration,
) -> RedisClient {
    let RedisDeployment::Standalone(server) = deployment else {
        unreachable!("started standalone");
    };
    RedisClient::new(RedisConfig {
        target: Target::Standalone(Standalone {
            host: "127.0.0.1".to_owned(),
            port: server.port(),
            tls: None,
            db: 0,
        }),
        credentials: Credentials::NONE,
        namespace: Namespace::default(),
        timeouts: Timeouts::new(response, Some(connect)),
        breaker: None,
        events: None,
        health_check: None,
        keepalive: true,
    })
    .unwrap()
}

async fn settlement_keys(raw: &RedisClient) -> Vec<String> {
    raw.send(commands::eval(
        &Script::new("return redis.call('KEYS', ARGV[1])"),
        &[],
        vec!["*:settled:*".to_owned()],
    ))
    .await
    .unwrap()
}

#[rstest]
#[case::default_timeouts(Duration::from_secs(5), Duration::from_secs(5))]
#[case::a_socket_timeout_past_a_minute(Duration::from_secs(61), Duration::from_secs(5))]
#[tokio::test]
async fn a_settlement_that_may_be_sent_again_outlives_its_retry(
    #[case] response_timeout: Duration,
    #[case] connect_timeout: Duration,
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let limits = RateLimits::new(
        Some(remote(client_with_timeouts(
            &deployment,
            response_timeout,
            connect_timeout,
        ))),
        None,
    );

    let settled = limits
        .token_increment_now(&[Increment {
            counter: counter(&scope("api_key", "k"), Kind::Tokens),
            amount: Number::Int(25),
            ttl: Some(Duration::from_secs(60)),
        }])
        .await;

    assert!(matches!(settled, Some(Settled::Applied)), "{settled:?}");
    let keys = settlement_keys(&raw).await;
    assert_eq!(keys.len(), 1, "{keys:?}");
    let latest_retry = response_timeout * 2 + connect_timeout;
    let lives = ttl_of(&raw, &keys[0]).await;
    assert!(lives >= latest_retry, "{lives:?} < {latest_retry:?}");
}

#[rstest]
#[tokio::test]
async fn a_send_that_never_goes_out_again_writes_no_settlement_key() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let tokens = counter(&scope("team", "t1"), Kind::Tokens);

    limits
        .token_increment(
            RedisSend::Now,
            &[Increment {
                counter: tokens.clone(),
                amount: Number::Int(25),
                ttl: Some(Duration::from_secs(60)),
            }],
        )
        .unwrap()
        .await
        .unwrap();
    limits
        .guarded_increment(
            RedisSend::Now,
            &GuardedIncrement {
                counter: tokens,
                expected_window_start: "0".to_owned(),
                amount: Number::Int(-5),
                ttl: Some(Duration::ZERO),
            },
        )
        .unwrap()
        .await
        .unwrap();

    assert_eq!(
        raw_text(&raw, "{team:t1}:tokens").await,
        Some("25".to_owned())
    );
    assert_eq!(settlement_keys(&raw).await, Vec::<String>::new());
}

#[rstest]
#[tokio::test]
async fn a_post_call_token_script_sent_again_logs_the_timeout_it_recovered_from() {
    let redis = FaultyRedis::start().await;
    // While a single dispatcher is registered, tracing-core asks only the calling thread's dispatcher about a new
    // callsite, so a parallel test reaching this log line first would turn it off for this logger. A second
    // registered dispatcher makes it ask every live one
    let _second_dispatcher = Logger::new(FailureLines::default());
    let lines = FailureLines::default();
    let request = Logger::new(lines.clone())
        .scope(|| RequestRedis::new(Handle::current(), Duration::from_secs(60)));
    redis
        .inject_once_the_scripts_are_cached(Fault::UnansweredAfterRunning)
        .await;

    assert!(redis.limits.token_increment_post_call(
        &request,
        vec![Increment {
            counter: counter(&scope("api_key", "slow"), Kind::Tokens),
            amount: Number::Int(25),
            ttl: Some(Duration::from_secs(60)),
        }],
    ));
    request.flush_post().await;

    let logged = std::mem::take(&mut *lines.0.lock().unwrap());
    assert_eq!(
        logged
            .iter()
            .map(|line| (line.level, line.target, line.failure.as_str()))
            .collect::<Vec<_>>(),
        vec![(Level::WARN, "litellm_redis_store::rate_limits", "timeout")]
    );
}

#[rstest]
#[tokio::test]
async fn a_post_call_increment_from_a_thread_without_a_runtime_reaches_redis(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let increment = Increment {
        counter: counter(&scope("end_user", "e1"), Kind::Tokens),
        amount: Number::Int(40),
        ttl: Some(Duration::from_secs(60)),
    };

    std::thread::spawn({
        let (limits, request, increment) =
            (Arc::clone(&limits), request.clone(), increment.clone());
        move || limits.increment_many_post_call(&request, std::slice::from_ref(&increment))
    })
    .join()
    .expect("a Python thread has no Tokio context, and declaring there must not panic");
    request.flush_post().await;

    let written =
        litellm_redis_testing::eventually(async || raw_text(&raw, "{end_user:e1}:tokens").await)
            .await;
    assert_eq!(written, "40");
}

#[rstest]
#[tokio::test]
async fn post_call_increments_count_in_memory_now_and_reach_redis_with_the_batch(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let increment = Increment {
        counter: counter(&scope("end_user", "e1"), Kind::Tokens),
        amount: Number::Int(-40),
        ttl: Some(Duration::from_secs(60)),
    };
    raw.send(commands::set(
        "{end_user:e1}:tokens",
        "100",
        Duration::from_secs(600),
    ))
    .await
    .unwrap();

    limits.increment_many_post_call(&request, std::slice::from_ref(&increment));
    assert_eq!(
        limits
            .get_local(&Entry::Counter(increment.counter.clone()))
            .unwrap(),
        Some(Local::Number(Number::Int(-40)))
    );
    assert_eq!(
        raw_text(&raw, "{end_user:e1}:tokens").await,
        Some("100".to_owned())
    );
    request.flush_post().await;

    let written = litellm_redis_testing::eventually(async || {
        raw_text(&raw, "{end_user:e1}:tokens")
            .await
            .filter(|value| value != "100")
    })
    .await;
    assert_eq!(written, "60");
    let Ttl::Expires(ttl) = raw
        .send(commands::ttl("{end_user:e1}:tokens"))
        .await
        .unwrap()
    else {
        panic!("the counter lost its TTL");
    };
    // RedisBatch refreshes the TTL in a pipeline, and on a cluster runs async_increment, which
    // keeps the TTL the counter already had
    match topology {
        Topology::Standalone => assert!(within(ttl, 60), "{ttl:?}"),
        Topology::Cluster => assert!(ttl > Duration::from_secs(60), "{ttl:?}"),
    }
}

#[rstest]
#[tokio::test]
async fn increment_keeps_an_existing_ttl_and_counts_in_memory(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    let increment = Increment {
        counter: counter(&scope("organization", "o1"), Kind::Tokens),
        amount: Number::Int(5),
        ttl: Some(Duration::from_secs(60)),
    };
    raw.send(commands::set(
        "{organization:o1}:tokens",
        "10",
        Duration::from_secs(600),
    ))
    .await
    .unwrap();

    assert_eq!(
        limits.increment(&increment).await.unwrap(),
        Number::Float(15.0)
    );
    let Ttl::Expires(ttl) = raw
        .send(commands::ttl("{organization:o1}:tokens"))
        .await
        .unwrap()
    else {
        panic!("the counter lost its TTL");
    };
    assert!(within(ttl, 600), "{ttl:?}");
    assert_eq!(
        limits
            .get_local(&Entry::Counter(increment.counter.clone()))
            .unwrap(),
        Some(Local::Number(Number::Int(5)))
    );
}

#[tokio::test]
async fn increment_answers_with_memory_while_redis_is_down() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let limits = store(&deployment);
    let increment = Increment {
        counter: counter(&scope("user", "u1"), Kind::Tokens),
        amount: Number::Int(7),
        ttl: Some(Duration::from_secs(60)),
    };
    deployment.stop().await.unwrap();

    assert_eq!(limits.increment(&increment).await.unwrap(), Number::Int(7));
    assert_eq!(limits.increment(&increment).await.unwrap(), Number::Int(14));
    assert!(
        limits
            .sliding_window(
                RedisSend::Now,
                std::slice::from_ref(&increment.counter),
                1_000,
                60
            )
            .unwrap()
            .await
            .is_err()
    );
}

#[tokio::test]
async fn scripts_need_redis() {
    let limits = Arc::new(RateLimits::new(None, None));
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    assert!(
        limits
            .sliding_window(
                RedisSend::Now,
                &[counter(&scope("api_key", "k"), Kind::Requests)],
                0,
                60
            )
            .is_none()
    );
    assert!(!limits.token_increment_post_call(&request, Vec::new()));
    assert!(!limits.parallel_release_post_call(&request, &[scope("api_key", "k")], "slot", || ()));
    assert_eq!(
        limits.slot_groups(&[scope("a", "1"), scope("b", "2")], false),
        vec![vec![0, 1]]
    );
}

#[rstest]
#[tokio::test]
async fn the_limiter_script_and_the_armed_cooldown_read_share_one_pipeline(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let (client, trips) = connect_observed(&deployment);
    let cooldowns = std::sync::Arc::new(RouterCooldowns::new(
        Some(remote(client.clone())),
        COOLDOWN_POLICY,
    ));
    let limits = RateLimits::new(Some(remote(client)), None);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));

    let armed = cooldowns
        .active(RedisSend::PreCall(&request), &["dep-a".to_owned()])
        .unwrap();
    let admission = limits
        .sliding_window(
            RedisSend::PreCall(&request),
            &[counter(&scope("api_key", "k1"), Kind::Requests)],
            1_000,
            60,
        )
        .unwrap();
    let counts = admission.await.unwrap();
    let active = armed.await.unwrap();

    assert_eq!(counts[0].count, 1);
    assert!(active.is_empty());
    let mut seen = trips.seen();
    seen.sort_by_key(|operation| format!("{operation:?}"));
    let expected = match topology {
        Topology::Standalone => vec![Operation::Pipeline { ops: 2 }],
        Topology::Cluster => vec![Operation::Command("MGET"), Operation::Script],
    };
    assert_eq!(seen, expected);
}

// DualCache.async_increment_cache without a TTL still passes RedisCache.default_ttl, so
// async_increment sends INCRBYFLOAT and TTL, then EXPIRE on a key that has none, never a script
#[rstest]
#[tokio::test]
async fn an_increment_without_a_ttl_takes_the_redis_default_like_async_increment(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let limits = store(&deployment);
    deployment
        .cli_on_every_node(&["CONFIG", "RESETSTAT"])
        .await
        .unwrap();

    limits
        .increment(&Increment {
            counter: counter(&scope("api_key", "k"), Kind::Tokens),
            amount: Number::Int(3),
            ttl: None,
        })
        .await
        .unwrap();

    let Ttl::Expires(ttl) = raw.send(commands::ttl("{api_key:k}:tokens")).await.unwrap() else {
        panic!("the counter has no TTL");
    };
    assert!(within(ttl, 60), "{ttl:?}");
    assert_eq!(support::calls(&deployment, "incrbyfloat").await, 1);
    assert_eq!(support::calls(&deployment, "expire").await, 1);
    assert_eq!(
        support::calls(&deployment, "eval").await + support::calls(&deployment, "evalsha").await,
        0
    );
}

async fn command_calls(deployment: &RedisDeployment, command: &str) -> u64 {
    let prefix = format!("cmdstat_{command}:calls=");
    cli(deployment, &["INFO", "commandstats"])
        .await
        .iter()
        .flat_map(|reply| reply.lines())
        .filter_map(|line| line.strip_prefix(prefix.as_str()))
        .map(|stats| stats.split(',').next().unwrap().parse::<u64>().unwrap())
        .sum()
}

// A redis-py Script called on its own answers NOSCRIPT with SCRIPT LOAD and EVALSHA; inside a
// RedisBatch pipeline the NOSCRIPT reply is retried through that same Script call
#[rstest]
#[case::direct(false, 2)]
#[case::request_batch(true, 3)]
#[tokio::test]
async fn a_cold_script_cache_costs_the_evalshas_redis_py_sends(
    #[case] on_request: bool,
    #[case] evalshas: u64,
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let limits = store(&deployment);
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let gauges = [Gauge {
        scope: scope("api_key", "k1"),
        limit: 5,
    }];

    let reply = limits
        .parallel_acquire(
            match on_request {
                true => RedisSend::PreCall(&request),
                false => RedisSend::Now,
            },
            &gauges,
            SLOT_TTL,
            "slot-1",
        )
        .unwrap()
        .await
        .unwrap();

    assert_eq!(reply, AcquireReply::Acquired(vec![1]));
    assert_eq!(command_calls(&deployment, "evalsha").await, evalshas);
    assert_eq!(command_calls(&deployment, "script|load").await, 1);
}

#[derive(Debug, PartialEq)]
struct FailureLine {
    level: Level,
    target: &'static str,
    file: &'static str,
    failure: String,
}

#[derive(Clone, Default)]
struct FailureLines(Arc<Mutex<Vec<FailureLine>>>);

impl Sink for FailureLines {
    fn is_enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn emit(&self, record: &Record) {
        let Some(failure) = record
            .fields
            .get("redis.failure")
            .and_then(|failure| failure.as_str())
        else {
            return;
        };
        self.0.lock().unwrap().push(FailureLine {
            level: *record.metadata.level(),
            target: record.metadata.target(),
            file: record.metadata.file().unwrap_or_default(),
            failure: failure.to_owned(),
        });
    }
}

// An outage, so standalone only. The release is declared with no subscriber in scope, the way a
// Python thread declares it, so the line reaches only the logger the request was built under
#[rstest]
#[tokio::test]
async fn a_post_call_release_that_times_out_logs_from_its_store_to_the_requests_logger() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let RedisDeployment::Standalone(server) = &deployment else {
        unreachable!("started standalone");
    };
    let proxy = TcpProxy::start(server.port()).await.unwrap();
    let client = RedisClient::new(RedisConfig {
        target: Target::Standalone(Standalone {
            host: "127.0.0.1".to_owned(),
            port: proxy.port(),
            tls: None,
            db: 0,
        }),
        credentials: Credentials::NONE,
        namespace: Namespace::default(),
        timeouts: Timeouts::new(Duration::from_millis(200), None),
        breaker: None,
        events: None,
        health_check: None,
        keepalive: true,
    })
    .unwrap();
    client.send(commands::get::<String>("warm")).await.unwrap();
    proxy.blackhole_open_connections();
    let lines = FailureLines::default();
    let request = Logger::new(lines.clone())
        .scope(|| RequestRedis::new(Handle::current(), Duration::from_secs(60)));
    let limits = RateLimits::new(Some(remote(client)), None);

    assert!(limits.parallel_release_post_call(&request, &[scope("api_key", "k")], "slot", || ()));
    request.flush_post().await;

    let logged = std::mem::take(&mut *lines.0.lock().unwrap());
    assert_eq!(
        logged
            .iter()
            .map(|line| (line.level, line.target, line.failure.as_str()))
            .collect::<Vec<_>>(),
        vec![(Level::WARN, "litellm_redis_store::rate_limits", "timeout")]
    );
    assert!(
        logged[0].file.ends_with("src/rate_limits/mod.rs"),
        "{}",
        logged[0].file
    );
}

#[rstest]
#[case::redis_did_not_get_it(true)]
#[case::redis_accepted_it(false)]
#[tokio::test]
async fn a_post_call_release_is_handed_back_to_its_caller_only_when_redis_did_not_accept_it(
    #[case] redis_is_away: bool,
) {
    let server = RedisServer::start().await.unwrap();
    let proxy = TcpProxy::start(server.port()).await.unwrap();
    let client = connect_port(proxy.port());
    client.send(commands::get::<String>("warm")).await.unwrap();
    if redis_is_away {
        proxy.blackhole_open_connections();
    }
    let request = RequestRedis::new(Handle::current(), Duration::from_secs(60));
    let limits = RateLimits::new(Some(remote(client)), None);
    let handed_back = Arc::new(AtomicBool::new(false));

    assert!(
        limits.parallel_release_post_call(&request, &[scope("api_key", "k")], "slot", {
            let handed_back = handed_back.clone();
            move || handed_back.store(true, Ordering::SeqCst)
        })
    );
    request.flush_post().await;

    assert_eq!(handed_back.load(Ordering::SeqCst), redis_is_away);
}
