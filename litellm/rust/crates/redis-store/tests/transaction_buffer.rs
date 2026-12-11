mod support;

use std::time::Duration;

use litellm_redis_client::{Namespace, Operation, RedisClient, Ttl, commands};
use litellm_redis_store::transaction_buffer::{LegacySpendBatch, Queue, TransactionBuffer};
use litellm_redis_testing::{RedisCluster, RedisDeployment, RedisServer, Topology};
use rstest::rstest;
use support::{connect, connect_observed, redis_config};

/// The Redis a test runs on. `RedisCache` pops a list by count from major version 7 and one value
/// at a time before it.
#[derive(Clone, Copy, Debug)]
enum Redis {
    Standalone,
    Cluster,
    BeforeSeven,
}

async fn start(redis: Redis) -> RedisDeployment {
    match redis {
        Redis::Standalone => RedisDeployment::Standalone(RedisServer::start().await.unwrap()),
        Redis::Cluster => RedisDeployment::Cluster(RedisCluster::start().await.unwrap()),
        Redis::BeforeSeven => {
            RedisDeployment::Standalone(RedisServer::start_before_seven().await.unwrap())
        }
    }
}

fn values(texts: &[&str]) -> Vec<String> {
    texts.iter().map(|text| (*text).to_owned()).collect()
}

/// What `key` holds, oldest first, read without the store.
async fn listed(raw: &RedisClient, key: &str) -> Vec<String> {
    raw.send(commands::eval_source(
        "return redis.call('LRANGE', KEYS[1], 0, -1)",
        &[key],
        Vec::<String>::new(),
    ))
    .await
    .unwrap()
}

#[rstest]
#[tokio::test]
async fn values_one_pod_pushes_are_popped_oldest_first_by_another_under_mains_key(
    #[values(Redis::Standalone, Redis::Cluster, Redis::BeforeSeven)] redis: Redis,
) {
    let deployment = start(redis).await;
    let raw = connect(&deployment);
    let writer = TransactionBuffer::new(connect(&deployment));
    let reader = TransactionBuffer::new(connect(&deployment));

    let first = writer.push(Queue::Balances, &values(&["a", "b"])).await;
    let second = writer.push(Queue::Balances, &values(&["c"])).await;
    let held = listed(&raw, "litellm_spend_update_buffer").await;
    let taken = reader.pop(Queue::Balances, 2).await;
    let rest = reader.pop(Queue::Balances, 5).await;
    let none = reader.pop(Queue::Balances, 5).await;

    assert_eq!(
        (
            first.unwrap(),
            second.unwrap(),
            held,
            taken.unwrap(),
            rest.unwrap(),
            none.unwrap()
        ),
        (
            2,
            3,
            values(&["a", "b", "c"]),
            values(&["a", "b"]),
            values(&["c"]),
            values(&[])
        )
    );
}

#[rstest]
#[tokio::test]
async fn every_queue_of_a_pipeline_takes_its_own_values_and_gives_up_to_its_own_count(
    #[values(Redis::Standalone, Redis::Cluster, Redis::BeforeSeven)] redis: Redis,
) {
    let deployment = start(redis).await;
    let buffer = TransactionBuffer::new(connect(&deployment));

    let lengths = buffer
        .push_all(&[
            (Queue::DailyUser, values(&["u1", "u2", "u3"])),
            (Queue::DailyTeam, values(&["t1"])),
        ])
        .await;
    let popped = buffer
        .pop_all(&[
            (Queue::DailyUser, 2),
            (Queue::DailyTag, 2),
            (Queue::DailyTeam, 2),
        ])
        .await;
    let left = buffer.pop(Queue::DailyUser, 5).await;

    assert_eq!(
        (lengths.unwrap(), popped.unwrap(), left.unwrap()),
        (
            vec![3, 1],
            vec![values(&["u1", "u2"]), values(&[]), values(&["t1"])],
            values(&["u3"])
        )
    );
}

#[rstest]
#[tokio::test]
async fn a_trimmed_push_keeps_the_newest_values_and_answers_the_length_before_the_trim(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let buffer = TransactionBuffer::new(connect(&deployment));

    let first = buffer
        .push_trimmed(Queue::SpendLogs, &values(&["a", "b"]), 3)
        .await;
    let second = buffer
        .push_trimmed(Queue::SpendLogs, &values(&["c", "d"]), 3)
        .await;

    assert_eq!(
        (
            first.unwrap(),
            second.unwrap(),
            listed(&raw, "litellm_spend_logs_buffer").await
        ),
        (2, 4, values(&["b", "c", "d"]))
    );
}

#[rstest]
#[tokio::test]
async fn bounded_writes_refresh_expiry_and_report_each_queue_length(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let buffer = TransactionBuffer::new(connect(&deployment));
    let key = "litellm_spend_update_buffer";
    buffer
        .push_bounded(
            Queue::Balances,
            &values(&["old"]),
            1,
            Duration::from_secs(30),
        )
        .await
        .unwrap();

    let ttl = Duration::from_secs(3600);
    let pre_trim = buffer
        .push_all_bounded(
            &[
                (Queue::Balances, values(&["new"])),
                (Queue::DailyUser, values(&["day"])),
            ],
            1,
            ttl,
        )
        .await
        .unwrap();

    assert_eq!(pre_trim, [2, 1]);
    assert_eq!(
        buffer
            .lengths(&[Queue::Balances, Queue::DailyUser, Queue::DailyTeam])
            .await
            .unwrap(),
        [1, 1, 0]
    );
    assert_eq!(listed(&raw, key).await, values(&["new"]));
    assert!(
        matches!(raw.send(commands::ttl(key)).await.unwrap(), Ttl::Expires(left) if left > Duration::from_secs(30) && left <= ttl)
    );
    assert!(
        matches!(raw.send(commands::ttl("litellm_daily_spend_update_buffer")).await.unwrap(), Ttl::Expires(left) if !left.is_zero() && left <= ttl)
    );
}

#[rstest]
#[case::seven_or_later(Redis::Standalone, vec![Operation::Command("LPOP")], vec![Operation::Pipeline { ops: 2 }])]
#[case::before_seven(
    Redis::BeforeSeven,
    vec![Operation::Command("LPOP"); 3],
    vec![Operation::Pipeline { ops: 5 }],
)]
#[tokio::test]
async fn a_pop_makes_the_round_trips_redis_cache_makes_for_the_servers_version(
    #[case] redis: Redis,
    #[case] alone: Vec<Operation>,
    #[case] pipelined: Vec<Operation>,
) {
    let deployment = start(redis).await;
    let (client, trips) = connect_observed(&deployment);
    client.server_version_at_startup().await.unwrap();
    let buffer = TransactionBuffer::new(client);

    buffer.pop(Queue::Balances, 3).await.unwrap();
    let after_one = trips.seen();
    buffer
        .pop_all(&[(Queue::Balances, 3), (Queue::DailyUser, 2)])
        .await
        .unwrap();

    assert_eq!(
        (after_one.clone(), trips.seen()[after_one.len()..].to_vec()),
        (alone, pipelined)
    );
}

#[rstest]
#[tokio::test]
async fn a_redis_that_is_down_fails_every_push_and_pop() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let buffer = TransactionBuffer::new(connect(&deployment));
    deployment.stop().await.unwrap();

    let pushed = buffer.push(Queue::Balances, &values(&["a"])).await;
    let pushed_all = buffer.push_all(&[(Queue::Balances, values(&["a"]))]).await;
    let trimmed = buffer
        .push_trimmed(Queue::SpendLogs, &values(&["a"]), 1)
        .await;
    let popped = buffer.pop(Queue::Balances, 1).await;
    let popped_all = buffer.pop_all(&[(Queue::Balances, 1)]).await;

    assert!(
        pushed.is_err()
            && pushed_all.is_err()
            && trimmed.is_err()
            && popped.is_err()
            && popped_all.is_err(),
        "{pushed:?} {pushed_all:?} {trimmed:?} {popped:?} {popped_all:?}"
    );
}

#[rstest]
#[case::opening("billing{region")]
#[case::closing("billing}region")]
#[tokio::test]
async fn a_namespace_with_an_unmatched_brace_can_publish_and_retry_legacy_spend(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
    #[case] namespace: &str,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let mut config = redis_config(&deployment);
    config.namespace = Namespace::new(namespace);
    let buffer = TransactionBuffer::new(RedisClient::new(config).unwrap());
    let batch = LegacySpendBatch::fresh([(Queue::Balances, "charge".to_owned())]);

    let first = buffer.publish_legacy(&batch).await.unwrap();
    let retry = buffer.publish_legacy(&batch).await.unwrap();
    let held = listed(
        &connect(&deployment),
        &format!("{namespace}:litellm_spend_update_buffer"),
    )
    .await;

    assert_eq!(
        (first, retry, held),
        (vec![1], vec![1], values(&["charge"]))
    );
}

#[rstest]
#[tokio::test]
async fn a_client_denied_scripting_can_still_publish_bounded_legacy_spend(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    raw.send(commands::rpush(
        "litellm_spend_update_buffer",
        &values(&["old charge"]),
    ))
    .await
    .unwrap();
    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "-@scripting"])
        .await
        .unwrap();
    let eval = raw
        .send(commands::eval_source::<i64>(
            "return 1",
            &["litellm_spend_update_buffer"],
            Vec::<String>::new(),
        ))
        .await;
    assert!(eval.is_err(), "{eval:?}");
    let ttl = Duration::from_secs(90);
    let buffer = TransactionBuffer::new(raw.clone()).with_limits(1, ttl);
    let batch = LegacySpendBatch::fresh([(Queue::Balances, "new charge".to_owned())]);

    let lengths = buffer.publish_legacy(&batch).await.unwrap();

    assert_eq!(lengths, vec![2]);
    assert!(
        matches!(raw.send(commands::ttl("litellm_spend_update_buffer")).await.unwrap(), Ttl::Expires(left) if !left.is_zero() && left <= ttl)
    );
    assert_eq!(
        buffer.pop(Queue::Balances, 2).await.unwrap(),
        values(&["new charge"])
    );
}

#[rstest]
#[tokio::test]
async fn a_retry_without_receipts_sends_only_the_lists_redis_refused(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let daily_key = "litellm_daily_spend_update_buffer";
    raw.send(commands::set(
        daily_key,
        "wrong type",
        Duration::from_secs(90),
    ))
    .await
    .unwrap();
    deployment
        .cli_on_every_node(&["ACL", "SETUSER", "default", "-@scripting"])
        .await
        .unwrap();
    let buffer = TransactionBuffer::new(raw.clone());
    let mut batch = LegacySpendBatch::fresh([
        (Queue::Balances, "charge".to_owned()),
        (Queue::DailyUser, "day".to_owned()),
    ]);

    let refused = buffer.publish_legacy_owed(&mut batch).await;
    raw.send(commands::del(&[daily_key])).await.unwrap();
    let retried = buffer.publish_legacy_owed(&mut batch).await;

    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(
        (
            retried.unwrap(),
            batch.is_empty(),
            buffer.pop(Queue::Balances, 2).await.unwrap(),
            buffer.pop(Queue::DailyUser, 2).await.unwrap(),
        ),
        ((), true, values(&["charge"]), values(&["day"]))
    );
}

#[rstest]
#[tokio::test]
async fn retrying_a_partial_legacy_batch_only_publishes_the_missing_family(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();
    let raw = connect(&deployment);
    let ttl = Duration::from_secs(90);
    let writer = TransactionBuffer::new(connect(&deployment)).with_limits(1, ttl);
    let balances = r#"{"key_list_transactions":{"test-key":1.25}}"#;
    let daily = r#"{"test-day":{"user_id":"test-user","api_requests":1}}"#;
    let logs = [r#"{"request_id":"first"}"#, r#"{"request_id":"second"}"#];
    let entries = [
        (Queue::Balances, balances.to_owned()),
        (Queue::SpendLogs, logs[0].to_owned()),
        (Queue::DailyUser, daily.to_owned()),
        (Queue::SpendLogs, logs[1].to_owned()),
    ];
    let first = LegacySpendBatch::fresh(entries.clone());
    let second = LegacySpendBatch::delivered("a-second-delivery".to_owned(), entries);
    let daily_key = "litellm_daily_spend_update_buffer";
    let balance_key = "litellm_spend_update_buffer";
    raw.send(commands::set(
        daily_key,
        "wrong type",
        Duration::from_secs(90),
    ))
    .await
    .unwrap();

    let refused = writer.publish_legacy(&first).await;
    raw.send(commands::del(&[daily_key])).await.unwrap();
    let retried = writer.publish_legacy(&first).await;
    let next = writer.publish_legacy(&second).await;

    assert!(refused.is_err(), "{refused:?}");
    assert_eq!(
        (
            retried.unwrap(),
            next.unwrap(),
            listed(&raw, balance_key).await,
            listed(&raw, daily_key).await,
            listed(&raw, "litellm_spend_logs_buffer").await,
        ),
        (
            vec![1, 2, 1],
            vec![2, 4, 2],
            values(&[balances]),
            values(&[daily]),
            values(&[logs[0], logs[1], logs[0], logs[1]]),
        )
    );
    assert!(
        matches!(raw.send(commands::ttl(balance_key)).await.unwrap(), Ttl::Expires(left) if !left.is_zero() && left <= ttl)
    );
}

#[rstest]
#[tokio::test]
async fn a_drain_keeps_what_its_working_queues_gave_up_when_another_queue_fails(
    #[values(Redis::Standalone, Redis::BeforeSeven)] redis: Redis,
) {
    let deployment = start(redis).await;
    let raw = connect(&deployment);
    let buffer = TransactionBuffer::new(connect(&deployment));
    let takes = [
        (Queue::Balances, 2),
        (Queue::DailyUser, 2),
        (Queue::DailyTeam, 2),
    ];
    raw.send(commands::set(
        "litellm_daily_spend_update_buffer",
        "wrong type",
        Duration::from_secs(90),
    ))
    .await
    .unwrap();
    buffer
        .push_all(&[
            (Queue::Balances, values(&["charge"])),
            (Queue::DailyTeam, values(&["request"])),
        ])
        .await
        .unwrap();

    let kept = buffer.pop_all(&takes).await;
    let nothing_left = buffer.pop_all(&takes).await;

    assert_eq!(
        kept.unwrap(),
        vec![values(&["charge"]), values(&[]), values(&["request"])]
    );
    assert!(nothing_left.is_err(), "{nothing_left:?}");
}
